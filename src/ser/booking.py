"""Appointment details said during a call: patient's age and the visit date.

The transcript of a booking call already holds part of what the no-show model
needs. Rules (regular expressions) for Ukrainian, English and Russian find
the age and the agreed date, from which the days until the visit and the
weekday follow. Priority for the date: an explicit date ("18 грудня",
"December 18th", "18.12") > a relative one ("in three weeks", "завтра") >
a weekday alone ("on Friday"). When several are said, the last mention wins,
because the agreed slot usually closes the conversation.

A transparent baseline, like the warning-sign lexicon: it handles typical
phrasing and leaves everything else to the operator.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

MONTHS = {
    1: ("січня", "января", "january", "jan"), 2: ("лютого", "февраля", "february", "feb"),
    3: ("березня", "марта", "march", "mar"), 4: ("квітня", "апреля", "april", "apr"),
    5: ("травня", "мая", "may"), 6: ("червня", "июня", "june", "jun"),
    7: ("липня", "июля", "july", "jul"), 8: ("серпня", "августа", "august", "aug"),
    9: ("вересня", "сентября", "september", "sept", "sep"), 10: ("жовтня", "октября", "october", "oct"),
    11: ("листопада", "ноября", "november", "nov"), 12: ("грудня", "декабря", "december", "dec"),
}
WEEKDAY_WORDS = {
    0: ("понеділ", "понедельник", "monday"), 1: ("вівтор", "вторник", "tuesday"),
    2: ("серед", "сред", "wednesday"), 3: ("четвер", "четверг", "thursday"),
    4: ("п'ятниц", "п’ятниц", "пятниц", "friday"), 5: ("субот", "суббот", "saturday"),
    6: ("неділ", "воскресен", "sunday"),
}
NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "один": 1, "одну": 1, "два": 2, "дві": 2, "две": 2, "три": 3, "чотири": 4,
    "четыре": 4, "п'ять": 5, "пять": 5, "шість": 6, "шесть": 6, "сім": 7, "семь": 7, "вісім": 8,
    "восемь": 8, "дев'ять": 9, "девять": 9, "десять": 10,
}
_NUM = r"(\d{1,2}|" + "|".join(sorted(map(re.escape, NUMBERS), key=len, reverse=True)) + r")"
_MONTH = {w: m for m, words in MONTHS.items() for w in words}
_MONTH_RE = "|".join(sorted(map(re.escape, _MONTH), key=len, reverse=True))

_AGE = [re.compile(p, re.IGNORECASE) for p in (
    r"\b(\d{1,3})[\s-]*years?[\s-]*old\b", r"\b(?:i am|i'm|he is|she is|aged?)\s+(\d{1,3})\b(?!\s*(?:days?|weeks?))",
    r"\bмені\s+(\d{1,3})\b", r"\b(\d{1,3})\s+(?:рік|роки|років)\b(?!\s+тому)",
    r"\bмне\s+(\d{1,3})\b", r"\b(\d{1,3})\s+(?:год|года|лет)\b(?!\s+назад)")]
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th|-го|-е)?\s+(?:of\s+)?({_MONTH_RE})\b", re.IGNORECASE)
_MONTH_DAY = re.compile(rf"\b({_MONTH_RE})\s+(?:the\s+)?(\d{{1,2}})(?:st|nd|rd|th)?\b", re.IGNORECASE)
_NUMERIC = re.compile(r"\b(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\b")
_RELATIVE = [(re.compile(p, re.IGNORECASE), unit) for p, unit in (
    (r"\b(?:day after tomorrow|післязавтра|послезавтра)\b", 2),
    (r"(?<![а-яіїє])(?:tomorrow|завтра)\b", 1),
    (r"\b(?:next week|наступного тижня|на наступний тиждень|на следующей неделе)\b", 7),
    (rf"\b(?:in|через)\s+{_NUM}\s+(?:weeks?|тиждень|тижні|тижнів|неделю|недели|недель)\b", "w"),
    (r"\b(?:через)\s+(?:тиждень|неделю)\b", 7),
    (rf"\b(?:in|через)\s+{_NUM}\s+(?:days?|день|дні|днів|дня|дней)\b", "d"))]
_WEEKDAY = re.compile(r"(?<![a-zа-яіїє])(" + "|".join(
    re.escape(w) for words in WEEKDAY_WORDS.values() for w in words) + ")", re.IGNORECASE)
_WEEKDAY_OF = {w: d for d, words in WEEKDAY_WORDS.items() for w in words}


@dataclass
class Booking:
    age: int | None = None
    visit: date | None = None
    lead_days: int | None = None
    weekday: int | None = None            # 0 = Monday

    @property
    def found(self) -> bool:
        return self.age is not None or self.visit is not None


def _number(token: str) -> int:
    return int(token) if token.isdigit() else NUMBERS[token.lower()]


def _next(today: date, month: int, day: int) -> date | None:
    """The nearest such calendar day that is not in the past."""
    for year in (today.year, today.year + 1):
        try:
            d = date(year, month, day)
        except ValueError:
            continue
        if d >= today:
            return d
    return None


def _last(matches: list[tuple[int, date]]) -> date | None:
    return max(matches, key=lambda m: m[0])[1] if matches else None


def extract_booking(text: str, today: date | None = None) -> Booking:
    """Age and visit date mentioned in a transcript."""
    today = today or date.today()
    out = Booking()
    for pat in _AGE:
        m = pat.search(text)
        if m and 0 < int(m.group(1)) <= 110:
            out.age = int(m.group(1))
            break

    explicit: list[tuple[int, date]] = []
    for m in _DAY_MONTH.finditer(text):
        d = _next(today, _MONTH[m.group(2).lower()], int(m.group(1)))
        if d:
            explicit.append((m.start(), d))
    for m in _MONTH_DAY.finditer(text):
        d = _next(today, _MONTH[m.group(1).lower()], int(m.group(2)))
        if d:
            explicit.append((m.start(), d))
    for m in _NUMERIC.finditer(text):
        day, month = int(m.group(1)), int(m.group(2))
        if 1 <= month <= 12 and not m.group(3):          # with a year it is more likely a birth date
            d = _next(today, month, day)
            if d:
                explicit.append((m.start(), d))

    relative: list[tuple[int, date]] = []
    for pat, unit in _RELATIVE:
        for m in pat.finditer(text):
            days = unit if isinstance(unit, int) else _number(m.group(1)) * (7 if unit == "w" else 1)
            relative.append((m.start(), today + timedelta(days=days)))
    named = [(m.start(), _WEEKDAY_OF[m.group(1).lower()]) for m in _WEEKDAY.finditer(text)]

    visit = _last(explicit)
    if visit is None and relative:
        visit = _last(relative)
        if named and (visit - today).days >= 7:           # "in three weeks, on Friday": snap to that weekday
            wanted = max(named, key=lambda m: m[0])[1]
            shift = (wanted - visit.weekday()) % 7
            visit += timedelta(days=shift if shift <= 3 else shift - 7)
    if visit is None and named:                            # "on Friday": the next such day
        wanted = max(named, key=lambda m: m[0])[1]
        visit = today + timedelta(days=(wanted - today.weekday() - 1) % 7 + 1)
    if visit is not None:
        out.visit, out.lead_days, out.weekday = visit, (visit - today).days, visit.weekday()
    return out
