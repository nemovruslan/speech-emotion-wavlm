"""Age and visit date extracted from a call transcript."""
from datetime import date

from ser.booking import extract_booking

TODAY = date(2026, 12, 8)          # a Tuesday


def test_english_relative_with_weekday():
    b = extract_booking("I am 62 years old. The nearest free appointment is in three weeks, on Friday.", TODAY)
    assert b.age == 62
    assert b.visit == date(2027, 1, 1) and b.weekday == 4 and b.lead_days == 24   # Friday nearest to +21 days


def test_ukrainian_explicit_date():
    b = extract_booking("Добрий день, мені 45 років, запишіть мене на 18 грудня.", TODAY)
    assert (b.age, b.visit, b.lead_days, b.weekday) == (45, date(2026, 12, 18), 10, 4)


def test_explicit_date_wins_and_rolls_to_next_year():
    b = extract_booking("Can I come tomorrow? No, only January 5th is free.", TODAY)
    assert b.visit == date(2027, 1, 5)


def test_weekday_alone_is_the_next_such_day():
    assert extract_booking("Запишіть мене на вівторок", TODAY).visit == date(2026, 12, 15)
    assert extract_booking("on Friday please", TODAY).visit == date(2026, 12, 11)


def test_relative_words():
    assert extract_booking("через два тижні", TODAY).lead_days == 14
    assert extract_booking("приходьте післязавтра", TODAY).lead_days == 2
    assert extract_booking("next week, Tuesday at ten", TODAY).visit == date(2026, 12, 15)


def test_no_false_alarms():
    b = extract_booking("He has had chest pain for 20 minutes. Це почалося 3 роки тому.", TODAY)
    assert not b.found
    assert extract_booking("народився 12.03.1980", TODAY).visit is None
