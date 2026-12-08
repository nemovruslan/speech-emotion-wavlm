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

import base64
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
from ser.booking import extract_booking                                    # noqa: E402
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
              "routine_booking": ("📅 Звичайний запис", "📅 Routine booking"),
              "long_booking": ("🗓 Запис через три тижні", "🗓 Booking in three weeks")}
SUNDAY = ("Неділя", "Sunday")
NS_DEFAULTS = {"age": 34, "female": 1, "lead_days": 14, "weekday": 0, "sms": 0, "welfare": 0, "hypertension": 0,
               "diabetes": 0, "alcoholism": 0, "disability": 0, "prior_visits": 0, "prior_noshows": 0,
               "prior_noshow_rate": -1.0}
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
    "badge": ("Демо · працює на процесорі, без відеокарти", "Demo · runs on CPU, no GPU"),
    "kpi_langs": ("мов, якими шукаємо тривожні ознаки", "languages of the warning-sign lexicon"),
    "kpi_uar": ("точність емоцій на телефонному звуці (UAR)", "emotion recall on phone audio (UAR)"),
    "kpi_size": ("голосова модель після стиснення", "voice model after compression"),
    "kpi_auc": ("ROC-AUC прогнозу неявки", "ROC-AUC of the no-show forecast"),
    "leg_flag": ("тривожні слова", "warning words"),
    "leg_speech": ("мовлення", "speech"),
    "how_pipe": ("Шлях одного дзвінка", "The path of one call"),
    "how_models": ("Три моделі", "Three models"),
    "how_more": ("Докладніше: дані, перевірка, обмеження", "More: data, validation, limitations"),
    "bk_title": ("Запис на прийом із цієї розмови", "Appointment heard in this call"),
    "bk_age": ("Вік: {}", "Age: {}"),
    "bk_date": ("Прийом: {date}, {wd}", "Visit: {date}, {wd}"),
    "bk_lead": ("До прийому, днів: {}", "Days until the visit: {}"),
    "bk_note": ("Вік і дату знайдено в розшифровці правилами; решта полів — типові значення (жінка, без "
                "історії відвідувань, без SMS). Уточнити їх можна у формі.",
                "Age and date were found in the transcript by rules; the other fields are defaults (female, no "
                "visit history, no SMS). Refine them in the form."),
    "bk_fill": ("📋 Заповнити форму «Чи прийде пацієнт»", "📋 Fill the “Will the patient come” form"),
    "bk_filled": ("Готово: відкрийте вкладку «Чи прийде пацієнт» — вік і дату вже підставлено.",
                  "Done: open the “Will the patient come” tab — age and date are already filled in."),
    "foot": ("Демонстраційний проєкт, не медичний виріб. Записи обробляються в пам'яті застосунку й не зберігаються.",
             "A demonstration project, not a medical device. Recordings are processed in the app's memory and are not stored."),
}

HOW_STEPS = (
    ("📞", ("Дзвінок", "Call"), ("телефонний звук", "phone audio")),
    ("📝", ("Whisper", "Whisper"), ("мовлення → фрази з часом", "speech → timed phrases")),
    ("🎭", ("WavLM, 6 шарів", "WavLM, 6 layers"), ("тон голосу кожної фрази", "tone of every phrase")),
    ("⚠️", ("Словник, 5 мов", "Lexicon, 5 languages"), ("ознаки критичних станів", "signs of critical conditions")),
    ("🚦", ("Рішення", "Decision"), ("рівень тривоги й порада", "alert level and advice")),
)
HOW_MODELS = (   # background, role, name, description, facts
    ("linear-gradient(135deg,#4338CA,#6366F1)", ("Мовлення в текст", "Speech to text"), "Whisper small",
     ("Готова модель OpenAI. Розпізнає мовлення десятками мов і ділить розмову на фрази з часом.",
      "A ready OpenAI model. Recognises speech in dozens of languages and splits the call into timed phrases."),
     (("244M", ("параметрів", "parameters")), ("CPU", ("без відеокарти", "no GPU needed")))),
    ("linear-gradient(135deg,#0E7490,#06B6D4)", ("Емоції в голосі", "Voice emotion"), "WavLM + MLP → ONNX int8",
     ("Нижні 6 шарів WavLM із 12 і власний класифікатор на 8 емоцій, навчений зі звуком телефонної лінії.",
      "The lower 6 of 12 WavLM layers and a custom 8-emotion classifier trained with phone-line audio."),
     (("0.73", ("UAR телефоном", "UAR over the phone")), ("76 MB", ("у 4,7 раза менша", "4.7× smaller")),
      ("×25", ("від реального часу", "faster than real time")))),
    ("linear-gradient(135deg,#B45309,#F59E0B)", ("Прогноз неявки", "No-show prediction"), "LightGBM",
     ("Градієнтний бустинг на 110 тис. записів на прийом, перевірка на днях, яких модель не бачила.",
      "Gradient boosting on 110k appointments, validated on days the model never saw."),
     (("0.749", ("ROC-AUC", "ROC-AUC")), ("39 %", ("неявок у топ-20 % ризику", "of no-shows in the top 20 %")))),
)

CSS = "<style>" + Path(__file__).with_name("app.css").read_text("utf-8") + "</style>"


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


def audio_player(data: bytes) -> None:
    """Player with the audio inside the page, so playback does not depend on the media endpoint
    (it answers 500 for WAV files on Streamlit Community Cloud)."""
    b64 = base64.b64encode(data).decode("ascii")
    st.html(f'<audio controls preload="metadata" style="width:100%" src="data:audio/wav;base64,{b64}"></audio>')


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


@st.cache_data(show_spinner=False, max_entries=20)
def envelope(data: bytes, bins: int = 150) -> list[float]:
    """Loudness profile of a recording for the waveform picture (0..1 per bin)."""
    wave = load_audio(io.BytesIO(data))[:MAX_CALL_S * SAMPLE_RATE]
    edges = np.linspace(0, len(wave), bins + 1).astype(int)
    rms = np.array([np.sqrt(np.mean(wave[a:b] ** 2)) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    return np.sqrt(rms / max(float(rms.max()), 1e-9)).tolist()


def waveform(res: dict, env: list[float]) -> str:
    """The call as a waveform: bars coloured by the tone of the phrase, warning phrases in red."""
    phrases, total = res["phrases"], max(res["duration_s"], 1e-6)
    n, w = len(env), 1000 / len(env)

    def colour(sec: float) -> str:
        for ph in phrases:
            if ph["start"] <= sec < ph["end"]:
                if ph["flags"]:
                    return "#EF4444"
                return EMO[ph["emotion"]][1] if ph["emotion"] else "#6366F1"
        return "#CBD5E1"

    zones = "".join(
        f'<rect x="{ph["start"] / total * 1000:.1f}" y="0" width="{(ph["end"] - ph["start"]) / total * 1000:.1f}" '
        f'height="120" rx="8" fill="#EF4444" opacity=".1"></rect>' for ph in phrases if ph["flags"])
    bars = "".join(
        f'<rect class="wb" x="{i * w + w * .2:.1f}" y="{60 - max(3.0, v * 100) / 2:.1f}" width="{w * .6:.1f}" '
        f'height="{max(3.0, v * 100):.1f}" rx="{w * .3:.1f}" fill="{colour((i + .5) / n * total)}" '
        f'style="animation-delay:{i * 5}ms"></rect>' for i, v in enumerate(env))
    marks = "".join(f'<span class="wm" style="left:{(ph["start"] + ph["end"]) / 2 / total * 100:.1f}%">⚠️</span>'
                    for ph in phrases if ph["flags"])
    ticks = "".join(f"<span>{mmss(total * k / 4)}</span>" for k in range(5))
    return (f'<div class="wavebox">{marks}<svg class="wave" viewBox="0 0 1000 120" preserveAspectRatio="none">'
            f'{zones}{bars}</svg></div><div class="axis">{ticks}</div>')


def risk_band(p: float) -> tuple[str, str, str, str]:
    """Word, colour, tint and advice for a no-show probability."""
    if p < 0.15:
        return t("risk_low"), "#16A34A", "#F0FDF4", t("act_low")
    if p < 0.3:
        return t("risk_mid"), "#D97706", "#FFFBEB", t("act_mid")
    return t("risk_high"), "#DC2626", "#FEF2F2", t("act_high")


def booking_block(res: dict) -> None:
    """Age and visit date heard in the call -> no-show risk and a pre-filled form."""
    model, report = noshow_model()
    b = extract_booking(" ".join(ph["text"] for ph in res["phrases"]))
    if model is None or not b.found:
        return
    row, chips = dict(NS_DEFAULTS), []
    if b.age is not None:
        row["age"] = b.age
        chips.append(t("bk_age").format(b.age))
    if b.visit is not None:
        row["lead_days"], row["weekday"] = min(b.lead_days, 90), min(b.weekday, 5)
        chips.append(t("bk_date", date=b.visit.strftime("%d.%m.%Y"),
                       wd=pick(WEEKDAYS[b.weekday] if b.weekday < 6 else SUNDAY).lower()))
        chips.append(t("bk_lead").format(b.lead_days))
    p = float(model.predict(np.array([[row[f] for f in report["features"]]], dtype=float))[0])
    word, colour, tint, act = risk_band(p)
    html_block(f'<h5 class="sec">📅 {esc(t("bk_title"))}</h5><div class="panel bk"><div>'
               + "".join(f'<span class="pill" style="color:#3730A3;background:#EEF2FF">{esc(c)}</span> ' for c in chips)
               + f'<div class="action" style="--c:{colour};background:{tint}">👉 {esc(act)}</div>'
               f'<div class="muted" style="margin-top:.6rem;font-size:.84rem">{esc(t("bk_note"))}</div></div>'
               f'<div class="bkrisk"><div class="tag">{esc(t("risk"))}</div><div class="risknum" '
               f'style="color:{colour};margin-top:.2rem">{p:.0%}</div><div class="riskword"><span '
               f'style="background:{colour}">{esc(word)}</span></div></div></div>')
    if st.button(t("bk_fill"), key="bk_fill"):
        # a new version re-creates the form widgets, so they pick up these values as defaults
        st.session_state["ns_prefill"] = {"age": row["age"], "lead_days": row["lead_days"]}
        st.session_state["ns_wd_value"] = row["weekday"]
        st.session_state["ns_version"] = st.session_state.get("ns_version", 0) + 1
        st.success(t("bk_filled"))


def render_call(res: dict, mask: bool, env: list[float]) -> None:
    level = res["level"]
    chips = []
    for kind, key in res["reasons"]:
        if kind == "flag":
            chips.append(f'<span class="chip">⚠ {esc(RED_FLAGS[key][1 + lang()])}</span>')
        else:
            chips.append(f'<span class="chip">{EMO[key][0]} {esc(t("voice_reason").format(emo_name(key).lower()))}</span>')
    why = f'<div class="chips">{"".join(chips)}</div>' if chips else ""
    html_block(f'<div class="alert l{level}"><div class="ico">{("✅", "⚠️", "🚨")[level]}</div><div>'
               f'<div class="t">{esc(t(f"lvl{level}"))}</div><div class="a">{esc(t(f"adv{level}"))}</div>{why}'
               f'</div></div>')

    language = LANG_NAMES.get(res["language"], (res["language"] or "—",) * 2)
    stats = [("⏱", t("stat_dur"), t("sec").format(res["duration_s"])), ("💬", t("stat_phr"), str(len(res["phrases"]))),
             ("🌐", t("stat_lang"), pick(language) if res["asr"] else "—"),
             ("⚡", t("stat_time"), t("sec").format(res["seconds"]))]
    html_block('<div class="stats">' + "".join(
        f'<div class="stat" style="animation-delay:{i * 70}ms"><div class="i">{ico}</div><div><div class="k">{esc(k)}'
        f'</div><div class="v">{esc(v)}</div></div></div>' for i, (ico, k, v) in enumerate(stats)) + "</div>")

    if not res["asr"]:
        st.info(t("no_asr"))
    phrases = res["phrases"]
    used = list(dict.fromkeys(ph["emotion"] for ph in phrases if ph["emotion"]))
    legend = "".join(f'<span><span style="color:{EMO[e][1]}">●</span> {esc(emo_name(e))}</span>' for e in used)
    if any(ph["flags"] for ph in phrases):
        legend += f'<span><span style="color:#EF4444">●</span> ⚠ {esc(t("leg_flag"))}</span>'
    if not used:
        legend += f'<span><span style="color:#6366F1">●</span> {esc(t("leg_speech"))}</span>'
    html_block(f'<h5 class="sec">{esc(t("timeline"))}</h5><div class="panel">{waveform(res, env)}'
               f'<div class="legend">{legend}</div></div>')

    rows = []
    for ph in phrases:
        if ph["emotion"]:
            c = EMO[ph["emotion"]][1]
            emo = (f'<span class="pill" style="color:{c};background:{c}1F">{EMO[ph["emotion"]][0]} '
                   f'{esc(emo_name(ph["emotion"]))} {ph["emotion_p"]:.0%}</span>')
        elif ph["flags"]:
            emo = f'<span class="pill" style="color:#B91C1C;background:#FEE2E2">⚠ {esc(t("leg_flag"))}</span>'
        else:
            emo = '<span class="pill" style="color:#64748B;background:#F1F5F9">—</span>'
        text = highlight(ph["text"], [tuple(s) for s in ph["spans"]], mask) if ph["text"] else \
            f'<span class="muted">{esc(t("no_text"))}</span>'
        rows.append(f'<div class="row{" flag" if ph["flags"] else ""}"><span class="tm">{mmss(ph["start"])}</span>'
                    f'<span>{emo}</span><span class="tx">{text}</span></div>')
    html_block(f'<h5 class="sec">{esc(t("transcript"))}</h5><div class="panel">{"".join(rows)}</div>')
    st.caption(t("voice_note") if res.get("voice", True) else t("demo_note"))
    booking_block(res)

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
            audio_player(data)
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
        html_block(f'<div class="empty"><div class="big">🎧</div><div>{esc(t("empty_call"))}</div></div>')
        return
    if read_wave(data, MAX_CALL_S) is None:
        return
    with st.spinner(t("working")):
        res = analyse_call(data, ASR_LANG[code], voice=source != "demo")
    render_call(res, mask, envelope(data))


# ---------------------------------------------------------------- no-show tab
def gauge(p: float, base: float) -> str:
    """Half-circle risk gauge, 0..60 %; the white dot marks the average patient."""
    top = 0.6

    def pt(f: float) -> tuple[float, float]:
        a = np.pi * (1 - min(max(f, 0.0), 1.0))
        return 110 + 90 * np.cos(a), 110 - 90 * np.sin(a)

    def arc(f0: float, f1: float, col: str) -> str:
        (x0, y0), (x1, y1) = pt(f0), pt(f1)
        return (f'<path d="M{x0:.1f} {y0:.1f} A90 90 0 0 1 {x1:.1f} {y1:.1f}" stroke="{col}" stroke-width="16" '
                f'fill="none"></path>')

    bx, by = pt(base / top)
    return ('<div class="gaugebox"><svg viewBox="0 0 220 126">'
            + arc(0, .245, "#22C55E") + arc(.255, .495, "#F59E0B") + arc(.505, 1, "#EF4444")
            + f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="5" fill="#fff" stroke="#0F172A" stroke-width="2.5"></circle>'
            + f'<g class="needle" style="--a:{180 * min(p / top, 1):.1f}deg"><line x1="110" y1="110" x2="40" y2="110" '
              'stroke="#0F172A" stroke-width="4.5" stroke-linecap="round"></line></g>'
              '<circle cx="110" cy="110" r="9" fill="#0F172A"></circle><circle cx="110" cy="110" r="3.5" fill="#fff"></circle>'
              '<text x="12" y="125" font-size="9" fill="#64748B">0%</text>'
              '<text x="190" y="125" font-size="9" fill="#64748B">60%+</text></svg></div>')


def noshow_tab() -> None:
    model, report = noshow_model()
    if model is None:
        st.info(t("no_ns"))
        return
    st.markdown(f'<p class="muted">{esc(t("ns_intro"))}</p>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        html_block(f'<h5 class="sec">👤 {esc(t("ns_patient"))}</h5>')
        pre, ver = st.session_state.get("ns_prefill", {}), st.session_state.get("ns_version", 0)
        age = st.slider(t("age"), 0, 100, pre.get("age", NS_DEFAULTS["age"]), key=f"ns_age_{ver}")
        # option labels are translated, so the widget is re-created per language and keeps its value
        sex = st.radio(t("sex"), ["f", "m"], format_func=t, horizontal=True, key=f"ns_sex_{lang()}",
                       index=["f", "m"].index(st.session_state.get("ns_sex_value", "f")))
        st.session_state["ns_sex_value"] = sex
        welfare = st.checkbox(t("welfare"), key="ns_welfare")
        conds = st.pills(t("conditions"), ["hypertension", "diabetes", "alcoholism", "disability"],
                         selection_mode="multi", format_func=t, key="ns_conds") or []
        html_block(f'<h5 class="sec">📅 {esc(t("ns_visit"))}</h5>')
        lead = st.slider(t("lead"), 0, 90, pre.get("lead_days", NS_DEFAULTS["lead_days"]), key=f"ns_lead_{ver}")
        weekday = st.selectbox(t("weekday"), range(6), format_func=lambda d: pick(WEEKDAYS[d]),
                               key=f"ns_wd_{lang()}_{ver}", index=st.session_state.get("ns_wd_value", 0))
        st.session_state["ns_wd_value"] = weekday
        sms = st.checkbox(t("sms"), key="ns_sms")
        html_block(f'<h5 class="sec">🗂 {esc(t("ns_history"))}</h5>')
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
        word, colour, tint, act = risk_band(p)
        html_block(f'<div class="card" style="--c:{colour}"><div class="tag">{esc(t("risk"))}</div>{gauge(p, base)}'
                   f'<div class="risknum" style="color:{colour}">{p:.0%}</div>'
                   f'<div class="riskword"><span style="background:{colour}">{esc(word)}</span></div>'
                   f'<div class="muted" style="text-align:center">○ {esc(t("avg").format(base))}</div>'
                   f'<div class="action" style="background:{tint}">👉 {esc(act)}</div></div>')
        order = np.argsort(-np.abs(contrib))[:5]
        scale = max(np.abs(contrib[order]).max(), 1e-6)
        bars = [f'<div class="factor" style="border:0;padding:0"><span></span><div class="dvl"><span>↓ {esc(t("down"))}'
                f'</span><span>{esc(t("up"))} ↑</span></div></div>']
        for k in order:
            c = contrib[k]
            if abs(c) < 0.01:
                continue
            feat = report["features"][k]
            width = f'<i style="width:{abs(c) / scale * 100:.0f}%"></i>'
            bars.append(f'<div class="factor"><span><b>{esc(pick(FEATURE_NAMES[feat]))}</b><br><span class="muted">'
                        f'{esc(feature_value(feat, row[feat]))}</span></span><div class="dv"><div class="neg">'
                        f'{width if c < 0 else ""}</div><div class="pos">{width if c > 0 else ""}</div></div></div>')
        html_block(f'<h5 class="sec">{esc(t("factors"))}</h5><div class="panel">{"".join(bars)}</div>')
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
               f'<div class="main"><div class="ring" style="background:conic-gradient({EMO[top][1]} {p * 360:.0f}deg,'
               f'#EEF1F6 0)"><div class="in">{EMO[top][0]}</div></div><div><div class="name">'
               f'{esc(emo_name(top))}</div><div class="conf">{p:.0%} · {esc(conf)}</div>{verdict}</div></div>'
               f'<div style="margin-top:.8rem">{bars}</div>'
               f'<div class="muted" style="margin-top:.5rem;font-size:.8rem">'
               f'⚡ {esc(t("timing", s=len(wave) / SAMPLE_RATE, ms=ms))}</div></div>')
    audio_player(wav_bytes(wave))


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
def hero() -> None:
    _, report = noshow_model()
    onnx = ARTIFACTS / "emotion_int8.onnx"
    kpis = [("5", t("kpi_langs")), ("0.73", t("kpi_uar")),
            (f"{onnx.stat().st_size / 2 ** 20:.0f} MB" if onnx.exists() else "—", t("kpi_size")),
            (f'{report["results"]["lightgbm"]["roc_auc"]:.3f}' if report else "—", t("kpi_auc"))]
    html_block('<div class="hero"><div class="orb o1"></div><div class="orb o2"></div>'
               f'<div class="badge"><span class="dot"></span>{esc(t("badge"))}</div>'
               f'<h1>🩺 {esc(t("title"))}</h1><p>{t("subtitle")}</p><div class="kpis">'
               + "".join(f'<div class="kpi"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for v, k in kpis)
               + "</div></div>")


def how_tab() -> None:
    steps = "".join(
        f'<div class="step" style="animation-delay:{i * 90}ms"><span class="n">{i + 1}</span><div class="e">{ico}</div>'
        f'<div class="h">{esc(pick(head))}</div><div class="s">{esc(pick(sub))}</div></div>'
        for i, (ico, head, sub) in enumerate(HOW_STEPS))
    models = "".join(
        f'<div class="model" style="background:{bg};animation-delay:{i * 90}ms"><div class="r">{esc(pick(role))}</div>'
        f'<div class="m">{esc(name)}</div><div class="d">{esc(pick(desc))}</div><div class="f">'
        + "".join(f'<div><b>{esc(v)}</b><span>{esc(pick(k))}</span></div>' for v, k in facts) + "</div></div>"
        for i, (bg, role, name, desc, facts) in enumerate(HOW_MODELS))
    html_block(f'<h5 class="sec">{esc(t("how_pipe"))}</h5><div class="pipe">{steps}</div>'
               f'<h5 class="sec">{esc(t("how_models"))}</h5><div class="models">{models}</div>')
    with st.expander(t("how_more"), expanded=False):
        st.markdown(t("how_body"))


def main() -> None:
    st.set_page_config(page_title="Clinic call assistant · Асистент оператора", page_icon="🩺", layout="wide")
    html_block(CSS)
    _, switch = st.columns([2, 1])
    with switch:
        st.segmented_control("Language", LANGS, default=LANGS[0], key="lang", label_visibility="collapsed")
    hero()
    st.write("")
    call, noshow, lab, how = st.tabs([t("tab_call"), t("tab_noshow"), t("tab_lab"), t("tab_how")])
    with call:
        call_tab()
    with noshow:
        noshow_tab()
    with lab:
        lab_tab()
    with how:
        how_tab()
    html_block(f'<div class="foot">{esc(t("foot"))}</div>')


main()
