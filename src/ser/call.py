"""Call analysis for a clinic operator: voice + words -> alert level.

Pipeline for one recorded call:
1. Whisper transcribes the call and splits it into phrases with timestamps.
2. The compressed WavLM model classifies the emotion of every phrase (voice).
3. A multilingual lexicon finds signs of critical conditions in the words
   (Ukrainian, Russian, English, Polish, German).
4. Personal data in the transcript (phones, e-mails, dates, long numbers) is masked.
5. Voice and words are fused into an alert level with reasons for the operator.

The lexicon is a transparent baseline, not a medical triage protocol.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np

from ser.data import SAMPLE_RATE

ASR_MODEL = "openai/whisper-small"
DISTRESS = ("fearful", "sad", "angry")
MIN_PHRASE_S = 0.6

# category -> (severity 2 = urgent / 1 = attention, Ukrainian, English, patterns)
RED_FLAGS: dict[str, tuple[int, str, str, list[str]]] = {
    "chest_pain": (2, "Біль у грудях", "Chest pain", [
        r"бол\w* (у|в) груд", r"біль (у|в) груд", r"груд\w* (болить|болять|пече|тисне|стиска)",
        r"(тисне|пече|давит) (у|в) груд", r"chest pain", r"pain in (my|his|her|the) chest",
        r"chest (hurts|tightness|is tight)", r"b[oó]l w klatce", r"b[oó]l w piersi", r"brustschmerz",
        r"schmerz\w* in der brust", r"engegef[üu]hl in der brust"]),
    "breathing": (2, "Важко дихати", "Breathing difficulty", [
        r"(важко|тяжко|не можу|не може) дихати", r"задиха", r"задишк", r"не вистачає повітря",
        r"(трудно|тяжело|не могу|не может) дышать", r"задыха", r"одышк", r"не хватает воздуха",
        r"(can't|cannot|can not|hard to|trouble|difficulty|unable to) breath\w*", r"short(ness)? of breath",
        r"nie mo\w+ oddycha", r"duszno", r"duszno[śs][ćc]", r"brak tchu", r"atemnot",
        r"kann nicht (mehr )?atmen", r"bekommt keine luft", r"keine luft"]),
    "stroke": (2, "Ознаки інсульту", "Stroke signs", [
        r"онімі\w*", r"німіє", r"перекоси\w*", r"не (може|можу) (говорити|розмовляти)", r"заплітається",
        r"онеме\w*", r"перекосил\w*", r"не (может|могу) говорить", r"\bnumb", r"face (is )?droop",
        r"slurred", r"can't (speak|talk)", r"dr[eę]twie", r"be[lł]kot", r"taubheit", r"taub\b",
        r"gesicht h[äa]ngt", r"l[äa]hmung", r"kann nicht sprechen"]),
    "bleeding": (2, "Сильна кровотеча", "Heavy bleeding", [
        r"кровотеч", r"сильно кровить", r"кров не (зупиняється|спиняється)", r"багато крові",
        r"кровь не останавлива", r"heavy bleeding", r"bleeding (heavily|a lot|badly)",
        r"(won't|will not|doesn't) stop bleeding", r"krwotok", r"silne krwawienie", r"starke blutung",
        r"blutet stark"]),
    "consciousness": (2, "Втрата свідомості, судоми", "Loss of consciousness, seizure", [
        r"знепритом", r"втрати\w* свідомість", r"без свідомості", r"до тями", r"судом",
        r"потерял\w* сознани", r"без сознани", r"обморок", r"судорог", r"unconscious", r"passed out",
        r"\bfaint", r"seizure", r"convuls", r"straci\w+ przytomno", r"nieprzytomn", r"zemdla",
        r"drgawk", r"bewusstlos", r"ohnm[äa]cht", r"krampfanfall"]),
    "suicide": (2, "Думки про самогубство", "Suicidal thoughts", [
        r"не хочу жити", r"покінчити (з собою|з життям)", r"накласти на себе руки", r"суїцид",
        r"не хочу жить", r"покончить с собой", r"суицид", r"(kill|hurt) myself", r"suicid",
        r"(don't|do not) want to live", r"end my life", r"nie chc[eę] [żz]y[ćc]", r"zabi[ćc] si[eę]",
        r"samob[oó]j", r"nicht mehr leben", r"mich umbringen", r"suizid", r"selbstmord"]),
    "allergy": (2, "Тяжка алергічна реакція", "Severe allergic reaction", [
        r"набряк\w* (горл|язик|обличч)", r"набрякл\w* (горло|язик|обличчя)", r"анафіла", r"отек\w* (горл|язык|лиц)",
        r"анафила", r"(throat|tongue|face) (is )?swell", r"swollen (throat|tongue|face)", r"anaphyla",
        r"obrz[eę]k (gard[lł]a|j[eę]zyka|twarzy)", r"anafilak", r"geschwollene (zunge|kehle)",
        r"zunge schwillt"]),
    "high_fever": (1, "Висока температура", "High fever", [
        r"температур\w* (під |понад |вище |за |около |больше )?(39|40|41)", r"(fever|temperature) (of )?"
        r"(39|40|41|102|103|104|105)", r"gor[aą]czk\w* (39|40|41)", r"fieber (von )?(39|40|41)"]),
    "severe_pain": (1, "Сильний біль", "Severe pain", [
        r"(дуже|нестерпно|сильно) болить", r"нестерпн\w* біль", r"сильн\w* біль", r"сильн\w* бол",
        r"(severe|unbearable|terrible|strong) pain", r"silny b[oó]l", r"starke schmerzen"]),
}
_COMPILED = {k: [re.compile(p, re.IGNORECASE) for p in v[3]] for k, v in RED_FLAGS.items()}

_PII = [
    ("[EMAIL]", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("[PHONE]", re.compile(r"(?:\+|\b)\d[\d\s\-()]{7,}\d\b")),
    ("[DATE]", re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")),
    ("[ID]", re.compile(r"\b\d{6,}\b")),
]


@dataclass
class Phrase:
    start: float
    end: float
    text: str
    emotion: str = ""
    emotion_p: float = 0.0
    probs: dict[str, float] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Report:
    level: int                       # 0 routine, 1 attention, 2 urgent
    reasons: list[tuple[str, str]]   # (kind, key): ("flag", category) or ("voice", emotion)
    phrases: list[Phrase]
    language: str
    duration_s: float
    distress_share: float

    def to_dict(self) -> dict:
        return asdict(self)


def find_flags(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    """Red-flag categories in a text and the character spans that matched."""
    cats, spans = [], []
    for cat, patterns in _COMPILED.items():
        for pat in patterns:
            for m in pat.finditer(text):
                spans.append(m.span())
                if cat not in cats:
                    cats.append(cat)
    return cats, sorted(spans)


def mask_pii(text: str) -> str:
    for token, pat in _PII:
        text = pat.sub(token, text)
    return text


def phrases_from_asr(chunks: list[dict], duration: float) -> list[Phrase]:
    out = []
    for c in chunks:
        start, end = c["timestamp"]
        end = duration if end is None else min(end, duration)
        text = c["text"].strip()
        if text and end - start > 0.05:
            out.append(Phrase(float(start), float(end), text))
    return out


def fixed_phrases(duration: float, window: float = 3.0) -> list[Phrase]:
    """Fallback without speech recognition: fixed windows, no text."""
    starts = np.arange(0.0, max(duration - 0.5, 0.0) + 1e-9, window)
    return [Phrase(float(s), float(min(s + window, duration)), "") for s in starts]


def classify_phrases(phrases: list[Phrase], wave: np.ndarray, predict, labels: list[str]) -> None:
    """Fill emotion fields; predict maps a waveform to class probabilities."""
    for ph in phrases:
        a, b = int(ph.start * SAMPLE_RATE), int(ph.end * SAMPLE_RATE)
        seg = wave[a:b]
        if len(seg) < MIN_PHRASE_S * SAMPLE_RATE:     # too short for the voice model: widen symmetrically
            pad = int((MIN_PHRASE_S * SAMPLE_RATE - len(seg)) / 2)
            seg = wave[max(0, a - pad):min(len(wave), b + pad)]
        if len(seg) < 0.3 * SAMPLE_RATE:
            continue
        probs = predict(seg)
        k = int(np.argmax(probs))
        ph.emotion, ph.emotion_p = labels[k], float(probs[k])
        ph.probs = {lab: float(p) for lab, p in zip(labels, probs)}


def assess(phrases: list[Phrase], language: str, duration: float) -> Report:
    """Fuse words and voice into an alert level with reasons."""
    reasons: list[tuple[str, str]] = []
    level = 0
    for ph in phrases:
        ph.flags, ph.spans = find_flags(ph.text)
        for cat in ph.flags:
            if ("flag", cat) not in reasons:
                reasons.append(("flag", cat))
            level = max(level, RED_FLAGS[cat][0])

    voiced = [ph for ph in phrases if ph.emotion]
    total = sum(ph.end - ph.start for ph in voiced) or 1.0
    distress = [ph for ph in voiced if ph.emotion in DISTRESS and ph.emotion_p >= 0.5]
    share = sum(ph.end - ph.start for ph in distress) / total
    if share >= 0.3 or len(distress) >= 2:
        for emo in dict.fromkeys(ph.emotion for ph in distress):
            reasons.append(("voice", emo))
        level = max(level, 1)
    return Report(level, reasons, phrases, language, duration, share)


def analyse(wave: np.ndarray, asr, predict, labels: list[str], language: str | None = None,
            voice: bool = True) -> Report:
    """Full pipeline; asr is a transformers ASR pipeline or None (voice only).

    voice=False skips the tone of voice (e.g. for synthetic speech, which the
    emotion model has never seen and classifies with false confidence).
    """
    duration = len(wave) / SAMPLE_RATE
    detected = ""
    if asr is not None:
        kwargs = {"task": "transcribe"}
        if language:
            kwargs["language"] = language
        out = asr({"raw": wave, "sampling_rate": SAMPLE_RATE}, return_timestamps=True,
                  return_language=True, chunk_length_s=30, generate_kwargs=kwargs)
        chunks = out.get("chunks") or [{"timestamp": (0.0, duration), "text": out["text"]}]
        detected = next((c.get("language") or "" for c in chunks if c.get("language")), language or "")
        phrases = phrases_from_asr(chunks, duration)
    else:
        phrases = fixed_phrases(duration)
    if voice:
        classify_phrases(phrases, wave, predict, labels)
    return assess(phrases, detected, duration)
