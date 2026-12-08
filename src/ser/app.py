"""Clinic call assistant: web UI in Ukrainian and English.

Tabs:
- Call analysis: speech recognition (Whisper) + emotion of every phrase
  (compressed WavLM) + signs of critical conditions in the words -> alert
  level and advice for the operator; personal data masked.
- Will the patient come: no-show risk (LightGBM) with the factors behind it.
- Voice emotion lab: one clip, clean vs telephone channel.
- How it works.

Run:  streamlit run src/ser/app.py      (from the project root; run_ui.bat on Windows)
"""
from __future__ import annotations

import html
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ser.augment import telephone                                          # noqa: E402
from ser.call import ASR_MODEL, RED_FLAGS, analyse, mask_pii               # noqa: E402
from ser.data import EMOTIONS, SAMPLE_RATE, load_audio, parse_name         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
SAMPLES = ROOT / "data" / "raw" / "ravdess"
DEMO = ROOT / "data" / "demo"
HELD_OUT = (1, 2, 13, 14)          # speakers not used to train the exported emotion model
MAX_CALL_S = 300
LANGS = ("Українська", "English")

EMO = {   # emotion -> (emoji, colour, Ukrainian, English)
    "neutral": ("😐", "#8A94A6", "Нейтрально", "Neutral"),
    "calm": ("😌", "#14B8A6", "Спокійно", "Calm"),
    "happy": ("😄", "#F59E0B", "Радісно", "Happy"),
    "sad": ("😢", "#3B82F6", "Сумно", "Sad"),
    "angry": ("😠", "#EF4444", "Роздратовано", "Angry"),
    "fearful": ("😨", "#8B5CF6", "Тривожно", "Fearful"),
    "disgust": ("🤢", "#22A35A", "Відраза", "Disgust"),
    "surprised": ("😲", "#F97316", "Здивовано", "Surprised"),
}
LEVELS = {  # level -> (colour, background, icon)
    0: ("#15803D", "#ECFDF3", "🟢"), 1: ("#B45309", "#FFFBEB", "🟡"), 2: ("#B91C1C", "#FEF2F2", "🔴")}
ASR_LANG = {"auto": None, "uk": "ukrainian", "en": "english", "pl": "polish", "de": "german", "ru": "russian"}
LANG_NAMES = {"ukrainian": ("українська", "Ukrainian"), "english": ("англійська", "English"),
              "polish": ("польська", "Polish"), "german": ("німецька", "German"),
              "russian": ("російська", "Russian")}
FEATURE_NAMES = {
    "age": ("Вік", "Age"), "female": ("Стать", "Sex"), "lead_days": ("Днів до прийому", "Days until the visit"),
    "weekday": ("День тижня", "Weekday"), "sms": ("SMS-нагадування", "SMS reminder"),
    "welfare": ("Соціальна допомога", "Welfare programme"), "hypertension": ("Гіпертонія", "Hypertension"),
    "diabetes": ("Діабет", "Diabetes"), "alcoholism": ("Алкоголізм", "Alcoholism"),
    "disability": ("Інвалідність", "Disability"), "prior_visits": ("Записів раніше", "Earlier appointments"),
    "prior_noshows": ("Неявок раніше", "Earlier no-shows"),
    "prior_noshow_rate": ("Частка неявок раніше", "Share of earlier no-shows"),
}
WEEKDAYS = (("Понеділок", "Monday"), ("Вівторок", "Tuesday"), ("Середа", "Wednesday"),
            ("Четвер", "Thursday"), ("П'ятниця", "Friday"), ("Субота", "Saturday"))
DEMO_CALLS = {"urgent_symptoms": ("🚨 Тривожний дзвінок", "🚨 Urgent call"),
              "routine_booking": ("📅 Звичайний запис", "📅 Routine booking")}
PHRASES = {1: "Kids are talking by the door.", 2: "Dogs are sitting by the door."}

TEXT = {
    "title": ("Асистент оператора клініки", "Clinic call assistant"),
    "subtitle": ("Слухає дзвінок пацієнта — <b>що</b> сказано і <b>як</b> сказано — і підказує оператору, "
                 "коли потрібен лікар. Прогнозує, чи прийде пацієнт на прийом.",
                 "Listens to a patient's call — <b>what</b> is said and <b>how</b> it is said — and tells the "
                 "operator when a doctor is needed. Predicts whether the patient will come to the appointment."),
    "tab_call": ("📞 Аналіз дзвінка", "📞 Call analysis"),
    "tab_noshow": ("📅 Чи прийде пацієнт", "📅 Will the patient come"),
    "tab_lab": ("🎭 Емоції в голосі", "🎭 Voice emotions"),
    "tab_how": ("ℹ️ Як це працює", "ℹ️ How it works"),
    # call
    "call_intro": ("Оберіть демо-дзвінок, завантажте запис або скажіть кілька фраз у мікрофон — "
                   "українською, англійською, польською чи німецькою.",
                   "Pick a demo call, upload a recording or say a few phrases into the microphone — "
                   "in Ukrainian, English, Polish or German."),
    "src_demo": ("🎧 Демо-дзвінки", "🎧 Demo calls"),
    "src_upload": ("📁 Свій запис", "📁 Your recording"),
    "src_sample": ("🎧 Готові приклади", "🎧 Ready examples"),
    "src_mic": ("🎙 Мікрофон", "🎙 Microphone"),
    "demo_note": ("Демо-дзвінки озвучено синтезатором мовлення і пропущено через імітацію телефонної "
                  "лінії. Тон синтетичного голосу не оцінюється — модель такого голосу не чула; "
                  "щоб перевірити голос, скористайтеся мікрофоном або своїм записом.",
                  "Demo calls are voiced by a speech synthesiser and passed through a simulated phone "
                  "line. The tone of a synthetic voice is not assessed — the model has never heard one; "
                  "use the microphone or your own recording to test the voice."),
    "no_demo": ("Демо-дзвінків немає: виконайте `python -m ser.demo_calls`.",
                "No demo calls: run `python -m ser.demo_calls`."),
    "upload_call": ("Файл WAV, FLAC, OGG або MP3, до 5 хвилин", "A WAV, FLAC, OGG or MP3 file, up to 5 minutes"),
    "mic_call": ("Натисніть на мікрофон, опишіть скаргу як пацієнт і зупиніть запис",
                 "Press the microphone, describe a complaint as a patient would and stop the recording"),
    "mic_example": ("💡 Спробуйте: «Добрий день, у мене з ранку сильно болить у грудях і важко дихати».",
                    "💡 Try: “Hello, since this morning I've had strong chest pain and it's hard to breathe.”"),
    "settings": ("⚙ Налаштування", "⚙ Settings"),
    "asr_lang": ("Мова розмови", "Call language"),
    "auto": ("визначити автоматично", "detect automatically"),
    "mask": ("Приховувати персональні дані (телефони, дати, e-mail, номери)",
             "Hide personal data (phones, dates, e-mails, numbers)"),
    "working": ("Розпізнаю мовлення й аналізую голос… це займає приблизно стільки, скільки триває запис.",
                "Recognising speech and analysing the voice… takes about as long as the recording."),
    "lvl0": ("Звичайний дзвінок", "Routine call"),
    "lvl1": ("Зверніть увагу", "Pay attention"),
    "lvl2": ("Потрібна увага лікаря", "A doctor is needed"),
    "adv0": ("Ознак критичного стану не виявлено. Обслуговуйте як зазвичай.",
             "No signs of a critical condition. Handle as usual."),
    "adv1": ("Пацієнт схвильований або є тривожні ознаки. Уточніть симптоми й запропонуйте найближчий "
             "вільний прийом.",
             "The patient is distressed or there are warning signs. Clarify the symptoms and offer the "
             "nearest free appointment."),
    "adv2": ("Не завершуйте дзвінок: з'єднайте з черговим лікарем. Якщо є загроза життю — порадьте "
             "негайно викликати швидку (103 / 112).",
             "Do not end the call: connect the on-duty doctor. If life is at risk, advise calling an "
             "ambulance immediately (112)."),
    "why": ("Чому:", "Why:"),
    "voice_reason": ("голос: {}", "voice: {}"),
    "stat_dur": ("Тривалість", "Duration"),
    "stat_phr": ("Фраз", "Phrases"),
    "stat_lang": ("Мова", "Language"),
    "stat_time": ("Аналіз зайняв", "Analysis took"),
    "sec": ("{:.0f} с", "{:.0f} s"),
    "timeline": ("Перебіг розмови: тон голосу по фразах (⚠ — тривожні слова)",
                 "Course of the call: tone of voice per phrase (⚠ — warning words)"),
    "transcript": ("Розшифровка", "Transcript"),
    "no_text": ("(мовлення не розпізнано)", "(no speech recognised)"),
    "download": ("⬇ Завантажити звіт (JSON)", "⬇ Download report (JSON)"),
    "no_asr": ("Модель розпізнавання мовлення недоступна — аналізую лише голос (вікна по 3 с).",
               "Speech recognition model unavailable — analysing the voice only (3 s windows)."),
    "voice_note": ("Тон голосу оцінює модель, навчена на акторському англійському мовленні: на живих "
                   "розмовах і інших мовах вона менш точна, тому голос лише піднімає рівень до "
                   "«Зверніть увагу», а «Потрібен лікар» вмикають тільки слова.",
                   "The tone of voice comes from a model trained on acted English speech: it is less "
                   "accurate on real calls and other languages, so the voice alone can only raise the "
                   "level to “Pay attention”; “A doctor is needed” is triggered by words only."),
    "empty_call": ("Оберіть або запишіть дзвінок — тут з'явиться аналіз.", "Choose or record a call — the analysis will appear here."),
    "bad_audio": ("Не вдалося прочитати звук. Спробуйте файл WAV.", "Could not read the audio. Try a WAV file."),
    "short": ("Запис закороткий: потрібно хоча б пів секунди.", "The clip is too short: at least half a second is needed."),
    "long": ("Довгий запис: проаналізовано перші {} с.", "Long recording: the first {} s were analysed."),
    # no-show
    "ns_intro": ("Модель оцінює ризик, що пацієнт не прийде, — щоб клініка вчасно нагадала, підтвердила "
                 "візит або віддала час іншому. Змініть параметри й подивіться, як змінюється ризик.",
                 "The model estimates the risk that a patient will not come, so the clinic can remind, "
                 "confirm or give the slot to someone else in time. Change the inputs and watch the risk."),
    "ns_patient": ("Пацієнт", "Patient"),
    "ns_visit": ("Запис", "Appointment"),
    "ns_history": ("Історія", "History"),
    "age": ("Вік", "Age"),
    "sex": ("Стать", "Sex"), "f": ("жінка", "female"), "m": ("чоловік", "male"),
    "lead": ("Через скільки днів прийом", "Days until the visit"),
    "weekday": ("День тижня", "Weekday"),
    "sms": ("Надіслано SMS-нагадування", "SMS reminder sent"),
    "welfare": ("Отримує соціальну допомогу", "Receives welfare support"),
    "conditions": ("Хронічні стани", "Chronic conditions"),
    "hypertension": ("гіпертонія", "hypertension"), "diabetes": ("діабет", "diabetes"),
    "alcoholism": ("алкоголізм", "alcoholism"), "disability": ("інвалідність", "disability"),
    "prior_visits": ("Скільки разів записувався раніше", "Earlier appointments"),
    "prior_noshows": ("Зі них не прийшов", "Of them, did not come"),
    "risk": ("Ризик неявки", "No-show risk"),
    "risk_low": ("низький", "low"), "risk_mid": ("середній", "medium"), "risk_high": ("високий", "high"),
    "avg": ("у середньому {:.0%} пацієнтів не приходять", "on average {:.0%} of patients do not come"),
    "act_low": ("Достатньо звичайного нагадування.", "A regular reminder is enough."),
    "act_mid": ("Надішліть нагадування за день до візиту й попросіть підтвердити.",
                "Send a reminder the day before and ask to confirm."),
    "act_high": ("Зателефонуйте за день, підтвердьте візит або запропонуйте ближчу дату; тримайте "
                 "пацієнта з листа очікування на цей час.",
                 "Call the day before, confirm or offer an earlier date; keep a waiting-list patient "
                 "ready for this slot."),
    "factors": ("Що вплинуло на прогноз", "What drove the prediction"),
    "yes": ("так", "yes"), "no": ("ні", "no"), "no_history": ("немає історії", "no history"),
    "up": ("підвищує ризик", "raises the risk"), "down": ("знижує ризик", "lowers the risk"),
    "ns_quality": ("Якість моделі на днях, яких вона не бачила", "Model quality on days it never saw"),
    "ns_quality_body": (
        "LightGBM, 13 ознак, навчання на {train:,} записах, перевірка на {test:,} записах останніх {days} днів. "
        "ROC-AUC **{auc:.3f}** (логістична регресія {lr:.3f}). Серед 20 % найризикованіших записів — "
        "**{top:.0%}** усіх неявок, тобто вдвічі більше, ніж при випадковому виборі. Дані: 110 тис. "
        "записів державних клінік Бразилії (OpenML 43439).",
        "LightGBM, 13 features, trained on {train:,} appointments, tested on {test:,} appointments of the last "
        "{days} days. ROC-AUC **{auc:.3f}** (logistic regression {lr:.3f}). The 20 % riskiest appointments "
        "hold **{top:.0%}** of all no-shows, twice as many as a random pick. Data: 110k appointments of "
        "public clinics in Brazil (OpenML 43439)."),
    "sms_note": ("Зверніть увагу: у цих даних SMS пов'язане з вищим ризиком — нагадування надсилали "
                 "переважно на далекі записи. Модель бачить кореляцію, а не причину.",
                 "Note: in this data an SMS goes with a higher risk — reminders were sent mostly for "
                 "distant appointments. The model sees correlation, not cause."),
    "no_ns": ("Модель неявки не знайдено: виконайте `python -m ser.noshow`.", "No no-show model: run `python -m ser.noshow`."),
    # lab
    "lab_intro": ("Окрема перевірка голосової моделі на одній фразі: емоція в оригіналі та після "
                  "телефонної лінії. Приклади — актори RAVDESS, яких модель під час навчання не чула.",
                  "A separate check of the voice model on one phrase: the emotion in the original and "
                  "after a phone line. Examples are RAVDESS actors the model never heard in training."),
    "filter": ("Яку емоцію послухати?", "Which emotion to hear?"),
    "any": ("🎲 Будь-яку", "🎲 Any"),
    "another": ("🔀 Інший приклад", "🔀 Another example"),
    "clip": ("Актор {n} ({sex}) · «{phrase}» · {level} інтенсивність",
             "Actor {n} ({sex}) · “{phrase}” · {level} intensity"),
    "male": ("чоловік", "male"), "female": ("жінка", "female"),
    "normal": ("звичайна", "normal"), "strong": ("сильна", "strong"),
    "original": ("Оригінал", "Original"), "phone": ("Телефоном", "Over the phone"),
    "confident": ("впевнено", "confident"), "likely": ("ймовірно", "likely"),
    "unsure": ("невпевнено", "unsure"),
    "correct": ("✓ Правильно", "✓ Correct"), "wrong": ("✗ Насправді: {}", "✗ Actually: {}"),
    "upload_clip": ("Файл WAV, FLAC або OGG з однією фразою", "A WAV, FLAC or OGG file with one phrase"),
    "mic_clip": ("Скажіть фразу з емоцією", "Say a phrase with an emotion"),
    "timing": ("{s:.1f} с звуку · {ms:.0f} мс на процесорі", "{s:.1f} s of audio · {ms:.0f} ms on CPU"),
    # how
    "how_body": (
        "#### Аналіз дзвінка\n"
        "1. **Розпізнавання мовлення** — Whisper (small) перетворює дзвінок на текст і ділить його на фрази "
        "з часом початку й кінця.\n"
        "2. **Тон голосу** — для кожної фрази: WavLM (нижні 6 шарів із 12) + класифікатор, стиснені в ONNX "
        "int8 (76 МБ, ~150 мс на фразу на звичайному процесорі). Навчено зокрема на звуці, пропущеному через "
        "імітацію телефонної лінії: без цього точність на телефонному звуці падає з 0,77 до 0,35, з ним — 0,73.\n"
        "3. **Тривожні слова** — словник ознак критичних станів п'ятьма мовами: біль у грудях, задишка, "
        "ознаки інсульту, кровотеча, втрата свідомості, думки про самогубство, тяжка алергія, висока температура.\n"
        "4. **Рішення** — слова й голос зводяться в рівень 🟢 / 🟡 / 🔴 з поясненням і порадою оператору.\n"
        "5. **Персональні дані** — телефони, дати, e-mail і довгі номери в розшифровці маскуються.\n\n"
        "#### Чи прийде пацієнт\n"
        "Градієнтний бустинг (LightGBM) на 110 тис. записів. Класи незбалансовані (≈ 20 % неявок), тому "
        "метрики — ROC-AUC, PR-AUC і частка неявок серед найризикованіших. Перевірка — за часом: навчання на "
        "ранніх днях, тест на останніх. Історія пацієнта враховує лише візити, що вже відбулися на момент "
        "запису, щоб у модель не потрапила інформація з майбутнього.\n\n"
        "#### Інженерія\n"
        "Усі експерименти записано в MLflow; є модульні тести (pytest) і Dockerfile для інференсу без PyTorch.\n\n"
        "#### Обмеження\n"
        "Демонстраційний проєкт, не медичний виріб. Голосову модель навчено на акторських англійських "
        "фразах (RAVDESS), дані про неявки — з Бразилії 2016 року. Словник тривожних слів — прозора "
        "базова лінія; у реальній системі його заміняє модель «аудіо + текст», навчена на розмічених дзвінках.",
        "#### Call analysis\n"
        "1. **Speech recognition** — Whisper (small) turns the call into text and splits it into phrases with "
        "start and end times.\n"
        "2. **Tone of voice** — for every phrase: WavLM (lower 6 of 12 layers) + a classifier, compressed to "
        "ONNX int8 (76 MB, ~150 ms per phrase on an ordinary CPU). Trained also on audio passed through a "
        "simulated phone line: without it accuracy on telephone audio drops from 0.77 to 0.35, with it 0.73.\n"
        "3. **Warning words** — a lexicon of critical-condition signs in five languages: chest pain, "
        "breathlessness, stroke signs, bleeding, loss of consciousness, suicidal thoughts, severe allergy, "
        "high fever.\n"
        "4. **Decision** — words and voice are fused into 🟢 / 🟡 / 🔴 with reasons and advice for the operator.\n"
        "5. **Personal data** — phones, dates, e-mails and long numbers are masked in the transcript.\n\n"
        "#### Will the patient come\n"
        "Gradient boosting (LightGBM) on 110k appointments. Classes are imbalanced (≈ 20 % no-shows), so the "
        "metrics are ROC-AUC, PR-AUC and the share of no-shows among the riskiest. Validation is temporal: "
        "trained on earlier days, tested on the last ones. Patient history counts only visits that had "
        "already happened when the appointment was booked, so no future information leaks in.\n\n"
        "#### Engineering\n"
        "All experiments are tracked in MLflow; there are unit tests (pytest) and a Dockerfile for inference "
        "without PyTorch.\n\n"
        "#### Limitations\n"
        "A demonstration project, not a medical device. The voice model was trained on acted English phrases "
        "(RAVDESS); the no-show data comes from Brazil, 2016. The warning-word lexicon is a transparent "
        "baseline; in a real system an audio + text model trained on labelled calls replaces it."),
    "foot": ("Демонстраційний проєкт, не медичний виріб. Записи обробляються локально на цьому комп'ютері.",
             "A demonstration project, not a medical device. Recordings are processed locally on this computer."),
}

CSS = """
<style>
.block-container {max-width: 1000px; padding-top: 2rem;}
.hero h1 {font-size: 2.2rem; margin: 0 0 .25rem 0; line-height: 1.15;}
.hero p {color: #5B6475; font-size: 1.03rem; margin: 0;}
.muted {color: #6B7280; font-size: .92rem;}
.alert {border-radius: 16px; padding: 1.1rem 1.3rem; margin: .6rem 0 1rem 0; border: 1px solid;}
.alert .t {font-size: 1.6rem; font-weight: 800; line-height: 1.2;}
.alert .a {font-size: 1.02rem; margin-top: .35rem; color: #1F2937;}
.chips {margin-top: .55rem;}
.chip {display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .85rem;
       margin: .15rem .3rem .15rem 0; background: #fff; border: 1px solid #E5E7EB;}
.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin-bottom: 1rem;}
.stat {background: #fff; border-radius: 12px; padding: .6rem .8rem; box-shadow: 0 1px 6px rgba(30,41,59,.06);}
.stat .k {font-size: .78rem; color: #8A94A6; text-transform: uppercase; letter-spacing: .04em;}
.stat .v {font-size: 1.25rem; font-weight: 700;}
.tl {display: flex; height: 30px; border-radius: 8px; overflow: hidden; background: #E9ECF2; margin: .3rem 0 .2rem 0;}
.tl div {height: 100%; display: flex; align-items: center; justify-content: center; font-size: .8rem;
         color: #fff; border-right: 2px solid #F6F7FB;}
.tl .gap {background: transparent;}
.legend {font-size: .8rem; color: #6B7280; margin-bottom: 1rem;}
.legend span {margin-right: .8rem;}
.row {display: grid; grid-template-columns: 3.6rem 9.5rem 1fr; gap: .6rem; align-items: baseline;
      padding: .55rem .2rem; border-bottom: 1px solid #ECEFF5;}
.row .tm {color: #8A94A6; font-variant-numeric: tabular-nums; font-size: .88rem;}
.row .em {font-size: .88rem; font-weight: 600;}
.row .tx {font-size: .98rem;}
.row.flag {background: #FEF2F2; border-radius: 8px;}
mark {background: #FECACA; color: #7F1D1D; padding: 0 .15rem; border-radius: 4px; font-weight: 600;}
.card {background: #fff; border-radius: 18px; padding: 1.2rem 1.3rem 1rem 1.3rem;
       box-shadow: 0 2px 14px rgba(30,41,59,.08); border-top: 6px solid var(--c); margin-bottom: .7rem;}
.card .tag {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #8A94A6;}
.card .main {display: flex; align-items: center; gap: .9rem; margin: .3rem 0 .2rem 0;}
.card .emoji {font-size: 3rem; line-height: 1;}
.card .name {font-size: 1.8rem; font-weight: 800; color: var(--c); line-height: 1.1;}
.card .conf {color: #5B6475; font-size: .95rem;}
.verdict {display: inline-block; margin-top: .4rem; padding: .15rem .6rem; border-radius: 999px; font-size: .85rem; font-weight: 600;}
.verdict.ok {background: #DCFCE7; color: #166534;}
.verdict.bad {background: #FEE2E2; color: #991B1B;}
.bar {display: grid; grid-template-columns: 9rem 1fr 3rem; align-items: center; gap: .5rem; font-size: .9rem; margin: .2rem 0;}
.bar .track {background: #EEF1F6; border-radius: 999px; height: 9px; overflow: hidden;}
.bar .fill {height: 100%; border-radius: 999px;}
.bar .pct {text-align: right; color: #5B6475; font-variant-numeric: tabular-nums;}
.risk {font-size: 3rem; font-weight: 800; line-height: 1;}
.gauge {height: 14px; border-radius: 999px; background: linear-gradient(90deg, #22C55E 0%, #F59E0B 45%, #EF4444 100%);
        position: relative; margin: .8rem 0 .3rem 0;}
.gauge .pin {position: absolute; top: -6px; width: 4px; height: 26px; background: #111827; border-radius: 2px;}
.gauge .avg {position: absolute; top: -3px; width: 2px; height: 20px; background: #fff; opacity: .9;}
.factor {display: grid; grid-template-columns: 12rem 1fr; gap: .6rem; align-items: center; font-size: .92rem; margin: .3rem 0;}
.factor .f {height: 10px; border-radius: 999px;}
.foot {color: #8A94A6; font-size: .82rem; margin-top: 2rem; border-top: 1px solid #E5E7EB; padding-top: .8rem;}
@media (max-width: 700px) {.stats {grid-template-columns: repeat(2, 1fr);} .row {grid-template-columns: 3rem 1fr;}
  .row .tx {grid-column: 1 / -1;} .factor {grid-template-columns: 8rem 1fr;} .hero h1 {font-size: 1.7rem;}}
</style>
"""


# ---------------------------------------------------------------- helpers
def lang() -> int:
    return 1 if st.session_state.get("lang") == LANGS[1] else 0


def t(key: str, **kw) -> str:
    s = TEXT[key][lang()]
    return s.format(**kw) if kw else s


def pick(pair: tuple[str, str]) -> str:
    return pair[lang()]


def emo_name(e: str) -> str:
    return EMO[e][2 + lang()]


def esc(s: str) -> str:
    return html.escape(s)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def wav_bytes(wave: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, SAMPLE_RATE, format="WAV")
    return buf.getvalue()


def read_wave(data: bytes, max_s: float) -> np.ndarray | None:
    try:
        wave = load_audio(io.BytesIO(data))
    except Exception:          # libsndfile raises several error types for unreadable input
        st.error(t("bad_audio"))
        return None
    if len(wave) < SAMPLE_RATE // 2:
        st.warning(t("short"))
        return None
    if len(wave) > max_s * SAMPLE_RATE:
        st.caption(t("long").format(int(max_s)))
        wave = wave[:int(max_s * SAMPLE_RATE)]
    return wave


# ---------------------------------------------------------------- models
@st.cache_resource
def emotion_session() -> ort.InferenceSession | None:
    path = ARTIFACTS / "emotion_int8.onnx"
    if not path.exists():
        return None
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def labels() -> list[str]:
    path = ARTIFACTS / "labels.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else EMOTIONS


def emotion_probs(wave: np.ndarray) -> np.ndarray:
    logits = emotion_session().run(None, {"waveform": wave[None].astype(np.float32)})[0][0]
    e = np.exp(logits - logits.max())
    return e / e.sum()


@st.cache_resource(show_spinner=False)
def asr_pipeline():
    try:
        import torch
        from transformers import pipeline
        torch.set_num_threads(4)
        return pipeline("automatic-speech-recognition", model=ASR_MODEL, device="cpu")
    except Exception:          # model not downloaded or transformers missing: voice-only mode
        return None


@st.cache_data(show_spinner=False, max_entries=20)
def analyse_call(data: bytes, language: str | None, voice: bool = True) -> dict | None:
    wave = load_audio(io.BytesIO(data))[:MAX_CALL_S * SAMPLE_RATE]
    t0 = time.perf_counter()
    report = analyse(wave, asr_pipeline(), emotion_probs, labels(), language, voice=voice)
    out = report.to_dict()
    out["voice"] = voice
    out["seconds"] = time.perf_counter() - t0
    out["asr"] = asr_pipeline() is not None
    return out


@st.cache_resource
def noshow_model():
    path = ARTIFACTS / "noshow_lgbm.txt"
    if not path.exists():
        return None, None
    import lightgbm as lgb
    report = json.loads((ARTIFACTS / "noshow_report.json").read_text("utf-8"))
    return lgb.Booster(model_file=str(path)), report


# ---------------------------------------------------------------- call tab
def highlight(text: str, spans: list[tuple[int, int]], mask: bool) -> str:
    """Escape, mask personal data and mark warning words."""
    out, pos = [], 0
    clean = (lambda s: esc(mask_pii(s))) if mask else esc
    for a, b in spans:
        if a < pos:
            continue
        out.append(clean(text[pos:a]))
        out.append(f"<mark>{clean(text[a:b])}</mark>")
        pos = b
    out.append(clean(text[pos:]))
    return "".join(out)


def mmss(s: float) -> str:
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def render_call(res: dict, mask: bool) -> None:
    level = res["level"]
    colour, bg, icon = LEVELS[level]
    chips = []
    for kind, key in res["reasons"]:
        if kind == "flag":
            chips.append(f'<span class="chip">⚠ {esc(RED_FLAGS[key][1 + lang()])}</span>')
        else:
            chips.append(f'<span class="chip">{EMO[key][0]} {esc(t("voice_reason").format(emo_name(key).lower()))}</span>')
    why = f'<div class="chips"><b>{t("why")}</b> {"".join(chips)}</div>' if chips else ""
    html_block(f'<div class="alert" style="background:{bg};border-color:{colour}33">'
               f'<div class="t" style="color:{colour}">{icon} {esc(t(f"lvl{level}"))}</div>'
               f'<div class="a">{esc(t(f"adv{level}"))}</div>{why}</div>')

    language = LANG_NAMES.get(res["language"], (res["language"] or "—",) * 2)
    stats = [(t("stat_dur"), t("sec").format(res["duration_s"])), (t("stat_phr"), str(len(res["phrases"]))),
             (t("stat_lang"), pick(language) if res["asr"] else "—"),
             (t("stat_time"), t("sec").format(res["seconds"]))]
    html_block('<div class="stats">' + "".join(
        f'<div class="stat"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in stats)
        + "</div>")

    if not res["asr"]:
        st.info(t("no_asr"))
    phrases = res["phrases"]
    total = max(res["duration_s"], 1e-6)
    parts, pos = [], 0.0
    for ph in phrases:
        if ph["start"] > pos:
            parts.append(f'<div class="gap" style="width:{(ph["start"] - pos) / total * 100:.2f}%"></div>')
        colour_e = EMO[ph["emotion"]][1] if ph["emotion"] else ("#F87171" if ph["flags"] else "#94A3B8")
        mark = "⚠" if ph["flags"] else ""
        title = esc(f'{mmss(ph["start"])} {emo_name(ph["emotion"]) if ph["emotion"] else ""}')
        parts.append(f'<div title="{title}" style="width:{(ph["end"] - ph["start"]) / total * 100:.2f}%;'
                     f'background:{colour_e}">{mark}</div>')
        pos = ph["end"]
    used = list(dict.fromkeys(ph["emotion"] for ph in phrases if ph["emotion"]))
    st.markdown(f"**{t('timeline')}**")
    html_block(f'<div class="tl">{"".join(parts)}</div><div class="legend">' + "".join(
        f'<span><span style="color:{EMO[e][1]}">●</span> {esc(emo_name(e))}</span>' for e in used) + "</div>")

    st.markdown(f"**{t('transcript')}**")
    rows = []
    for ph in phrases:
        emo = (f'<span style="color:{EMO[ph["emotion"]][1]}">{EMO[ph["emotion"]][0]} {esc(emo_name(ph["emotion"]))}'
               f' {ph["emotion_p"]:.0%}</span>') if ph["emotion"] else "—"
        text = highlight(ph["text"], [tuple(s) for s in ph["spans"]], mask) if ph["text"] else \
            f'<span class="muted">{esc(t("no_text"))}</span>'
        rows.append(f'<div class="row{" flag" if ph["flags"] else ""}"><span class="tm">{mmss(ph["start"])}</span>'
                    f'<span class="em">{emo}</span><span class="tx">{text}</span></div>')
    html_block("".join(rows))
    st.caption(t("voice_note") if res.get("voice", True) else t("demo_note"))

    export = dict(res)
    if mask:
        export["phrases"] = [{**ph, "text": mask_pii(ph["text"])} for ph in phrases]
    st.download_button(t("download"), json.dumps(export, ensure_ascii=False, indent=1),
                       file_name="call_report.json", mime="application/json")


def call_tab() -> None:
    st.markdown(f'<p class="muted">{esc(t("call_intro"))}</p>', unsafe_allow_html=True)
    if emotion_session() is None:
        st.error("artifacts/emotion_int8.onnx — `python -m ser.export_onnx`")
        return
    source = st.segmented_control("source", ["demo", "upload", "mic"], default="demo", key="call_src",
                                  format_func=lambda s: t(f"src_{s}"), label_visibility="collapsed") or "demo"
    data = None
    if source == "demo":
        demos = [k for k in DEMO_CALLS if (DEMO / f"{k}.wav").exists()]
        if not demos:
            st.info(t("no_demo"))
        else:
            name = st.segmented_control("demo", demos, default=demos[0], key="demo_call",
                                        format_func=lambda k: pick(DEMO_CALLS[k]),
                                        label_visibility="collapsed") or demos[0]
            data = (DEMO / f"{name}.wav").read_bytes()
            st.audio(data, format="audio/wav")
            st.caption(t("demo_note"))
    elif source == "upload":
        f = st.file_uploader(t("upload_call"), type=["wav", "flac", "ogg", "mp3"], key="call_file")
        data = f.getvalue() if f else None
    else:
        st.caption(t("mic_example"))
        rec = st.audio_input(t("mic_call"), key="call_mic")
        data = rec.getvalue() if rec else None

    with st.expander(t("settings")):
        code = st.selectbox(t("asr_lang"), list(ASR_LANG), key="asr_lang",
                            format_func=lambda c: t("auto") if c == "auto" else pick(LANG_NAMES[ASR_LANG[c]]))
        mask = st.toggle(t("mask"), value=True, key="mask")

    if data is None:
        st.info(t("empty_call"))
        return
    if read_wave(data, MAX_CALL_S) is None:
        return
    with st.spinner(t("working")):
        res = analyse_call(data, ASR_LANG[code], voice=source != "demo")
    render_call(res, mask)


# ---------------------------------------------------------------- no-show tab
def noshow_tab() -> None:
    model, report = noshow_model()
    if model is None:
        st.info(t("no_ns"))
        return
    st.markdown(f'<p class="muted">{esc(t("ns_intro"))}</p>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.markdown(f"**{t('ns_patient')}**")
        age = st.slider(t("age"), 0, 100, 34, key="ns_age")
        sex = st.radio(t("sex"), ["f", "m"], format_func=t, horizontal=True, key="ns_sex")
        welfare = st.checkbox(t("welfare"), key="ns_welfare")
        conds = st.pills(t("conditions"), ["hypertension", "diabetes", "alcoholism", "disability"],
                         selection_mode="multi", format_func=t, key="ns_conds") or []
        st.markdown(f"**{t('ns_visit')}**")
        lead = st.slider(t("lead"), 0, 90, 14, key="ns_lead")
        weekday = st.selectbox(t("weekday"), range(6), format_func=lambda d: pick(WEEKDAYS[d]), key="ns_wd")
        sms = st.checkbox(t("sms"), key="ns_sms")
        st.markdown(f"**{t('ns_history')}**")
        c1, c2 = st.columns(2)
        visits = c1.number_input(t("prior_visits"), 0, 50, 0, key="ns_visits")
        noshows = c2.number_input(t("prior_noshows"), 0, 50, 0, key="ns_noshows")
        noshows = min(noshows, visits)

    row = {"age": age, "female": int(sex == "f"), "lead_days": lead, "weekday": weekday, "sms": int(sms),
           "welfare": int(welfare), "hypertension": int("hypertension" in conds),
           "diabetes": int("diabetes" in conds), "alcoholism": int("alcoholism" in conds),
           "disability": int("disability" in conds), "prior_visits": visits, "prior_noshows": noshows,
           "prior_noshow_rate": noshows / visits if visits else -1.0}
    x = np.array([[row[f] for f in report["features"]]], dtype=float)
    p = float(model.predict(x)[0])
    contrib = model.predict(x, pred_contrib=True)[0][:-1]
    base = report["base_rate"]

    with right:
        if p < 0.15:
            word, colour, act = t("risk_low"), "#15803D", t("act_low")
        elif p < 0.3:
            word, colour, act = t("risk_mid"), "#B45309", t("act_mid")
        else:
            word, colour, act = t("risk_high"), "#B91C1C", t("act_high")
        html_block(f'<div class="card" style="--c:{colour}"><div class="tag">{esc(t("risk"))}</div>'
                   f'<div class="risk" style="color:{colour}">{p:.0%} <span style="font-size:1.3rem">{esc(word)}</span></div>'
                   f'<div class="gauge"><div class="avg" style="left:{base * 100:.1f}%"></div>'
                   f'<div class="pin" style="left:calc({min(p, 1) * 100:.1f}% - 2px)"></div></div>'
                   f'<div class="muted">{esc(t("avg").format(base))}</div>'
                   f'<div style="margin-top:.7rem;font-size:1.02rem">👉 {esc(act)}</div></div>')
        st.markdown(f"**{t('factors')}**")
        order = np.argsort(-np.abs(contrib))[:5]
        scale = max(np.abs(contrib[order]).max(), 1e-6)
        bars = []
        for k in order:
            c = contrib[k]
            if abs(c) < 0.01:
                continue
            feat = report["features"][k]
            name = f"{pick(FEATURE_NAMES[feat])}: {feature_value(feat, row[feat])}"
            col = "#EF4444" if c > 0 else "#22C55E"
            bars.append(f'<div class="factor"><span>{"↑" if c > 0 else "↓"} {esc(name)}<br>'
                        f'<span class="muted">{esc(t("up") if c > 0 else t("down"))}</span></span>'
                        f'<div class="f" style="width:{abs(c) / scale * 100:.0f}%;background:{col}"></div></div>')
        html_block("".join(bars))
        if sms:
            st.caption(t("sms_note"))
    res = report["results"]
    with st.expander(t("ns_quality")):
        st.markdown(t("ns_quality_body", train=report["train_rows"], test=report["test_rows"],
                      days=report["test_days"], auc=res["lightgbm"]["roc_auc"],
                      lr=res["logistic_regression"]["roc_auc"], top=res["lightgbm"]["recall_at_top20"]))


def feature_value(feat: str, v: float) -> str:
    """Human-readable value of a no-show feature."""
    if feat == "female":
        return t("f") if v else t("m")
    if feat == "weekday":
        return pick(WEEKDAYS[int(v)])
    if feat == "prior_noshow_rate":
        return t("no_history") if v < 0 else f"{v:.0%}"
    if feat in ("sms", "welfare", "hypertension", "diabetes", "alcoholism", "disability"):
        return t("yes") if v else t("no")
    return str(int(v))


# ---------------------------------------------------------------- lab tab
@st.cache_data
def held_out_clips() -> list[str]:
    return [str(p) for p in sorted(SAMPLES.rglob("*.wav")) if parse_name(p).actor in HELD_OUT]


def emotion_card(tag: str, wave: np.ndarray, truth: str | None) -> None:
    t0 = time.perf_counter()
    probs = emotion_probs(wave)
    ms = (time.perf_counter() - t0) * 1000
    labs = labels()
    order = np.argsort(-probs)
    top, p = labs[order[0]], float(probs[order[0]])
    conf = t("confident") if p >= 0.6 else t("likely") if p >= 0.35 else t("unsure")
    verdict = ""
    if truth is not None:
        verdict = (f'<span class="verdict ok">{esc(t("correct"))}</span>' if top == truth else
                   f'<span class="verdict bad">{esc(t("wrong").format(emo_name(truth)))}</span>')
    bars = "".join(
        f'<div class="bar"><span>{EMO[labs[k]][0]} {esc(emo_name(labs[k]))}</span><div class="track">'
        f'<div class="fill" style="width:{probs[k] * 100:.1f}%;background:{EMO[labs[k]][1]}"></div></div>'
        f'<span class="pct">{probs[k] * 100:.0f}%</span></div>' for k in order)
    html_block(f'<div class="card" style="--c:{EMO[top][1]}"><div class="tag">{esc(tag)}</div>'
               f'<div class="main"><div class="emoji">{EMO[top][0]}</div><div><div class="name">'
               f'{esc(emo_name(top))}</div><div class="conf">{p:.0%} · {esc(conf)}</div></div></div>{verdict}'
               f'<div style="margin-top:.8rem">{bars}</div>'
               f'<div class="muted" style="margin-top:.5rem;font-size:.8rem">'
               f'{esc(t("timing", s=len(wave) / SAMPLE_RATE, ms=ms))}</div></div>')
    st.audio(wav_bytes(wave), format="audio/wav")


def lab_tab() -> None:
    st.markdown(f'<p class="muted">{esc(t("lab_intro"))}</p>', unsafe_allow_html=True)
    if emotion_session() is None:
        return
    sources = (["sample"] if SAMPLES.exists() else []) + ["upload", "mic"]
    names = {"sample": t("src_sample"), "upload": t("src_upload"), "mic": t("src_mic")}
    source = st.segmented_control("lab", sources, default=sources[0], key="lab_src",
                                  format_func=names.get, label_visibility="collapsed") or sources[0]
    data, truth = None, None
    if source == "sample":
        chosen = st.pills(t("filter"), ["any", *EMOTIONS], default="any", key="lab_emo",
                          format_func=lambda e: t("any") if e == "any" else f"{EMO[e][0]} {emo_name(e)}")
        clips = held_out_clips()
        if chosen not in (None, "any"):
            clips = [c for c in clips if EMOTIONS[parse_name(Path(c)).emotion] == chosen]
        cur = st.session_state.get("lab_clip")
        if cur not in clips or st.session_state.get("lab_filter") != chosen or st.session_state.pop("lab_next", False):
            options = [c for c in clips if c != cur] or clips
            st.session_state["lab_clip"] = str(np.random.default_rng().choice(options))
            st.session_state["lab_filter"] = chosen
        path = Path(st.session_state["lab_clip"])
        clip = parse_name(path)
        a, b = st.columns([4, 1.4], vertical_alignment="center")
        a.caption(t("clip", n=clip.actor, sex=t("male") if clip.actor % 2 else t("female"),
                    phrase=PHRASES.get(clip.statement, "?"),
                    level=t("strong") if clip.intensity == 2 else t("normal")))
        if b.button(t("another"), use_container_width=True, key="lab_another"):
            st.session_state["lab_next"] = True
            st.rerun()
        data, truth = path.read_bytes(), EMOTIONS[clip.emotion]
    elif source == "upload":
        f = st.file_uploader(t("upload_clip"), type=["wav", "flac", "ogg"], key="lab_file")
        data = f.getvalue() if f else None
    else:
        rec = st.audio_input(t("mic_clip"), key="lab_mic")
        data = rec.getvalue() if rec else None
    if data is None:
        return
    wave = read_wave(data, 30)
    if wave is None:
        return
    left, right = st.columns(2)
    with left:
        emotion_card(t("original"), wave, truth)
    with right:
        emotion_card(t("phone"), telephone(wave, SAMPLE_RATE, 20.0, seed=0), truth)


# ---------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="Clinic call assistant · Асистент оператора", page_icon="🩺", layout="wide")
    html_block(CSS)
    head, switch = st.columns([4, 1.3], vertical_alignment="top")
    with switch:
        st.segmented_control("Language", LANGS, default=LANGS[0], key="lang", label_visibility="collapsed")
    with head:
        html_block(f'<div class="hero"><h1>🩺 {esc(t("title"))}</h1><p>{t("subtitle")}</p></div>')
    st.write("")
    call, noshow, lab, how = st.tabs([t("tab_call"), t("tab_noshow"), t("tab_lab"), t("tab_how")])
    with call:
        call_tab()
    with noshow:
        noshow_tab()
    with lab:
        lab_tab()
    with how:
        st.markdown(t("how_body"))
    html_block(f'<div class="foot">{esc(t("foot"))}</div>')


main()
