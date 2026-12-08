"""Lexicon, masking and fusion rules of the call analysis (no models needed)."""
import numpy as np

from ser.call import Phrase, assess, find_flags, fixed_phrases, mask_pii


def test_flags_in_several_languages():
    assert {"chest_pain", "breathing"} <= set(find_flags("У батька сильний біль у грудях і йому важко дихати")[0])
    assert find_flags("He can't breathe properly")[0] == ["breathing"]
    assert find_flags("Nie mogę oddychać")[0] == ["breathing"]
    assert find_flags("Er ist bewusstlos")[0] == ["consciousness"]
    assert find_flags("Хочу записатися до сімейного лікаря на вівторок")[0] == []


def test_mask_pii():
    text = mask_pii("Мій номер +380 67 123 45 67, пошта ivan@test.ua, народився 12.03.1980")
    assert "[PHONE]" in text and "[EMAIL]" in text and "[DATE]" in text
    assert "123" not in text and "ivan" not in text


def _phrase(text, emotion="neutral", p=0.9, start=0.0, end=2.0):
    return Phrase(start, end, text, emotion=emotion, emotion_p=p)


def test_levels():
    assert assess([_phrase("Добрий день, хочу записатися")], "uk", 2.0).level == 0
    urgent = assess([_phrase("He has chest pain")], "en", 2.0)
    assert urgent.level == 2 and ("flag", "chest_pain") in urgent.reasons
    voice = assess([_phrase("a", "fearful", 0.8), _phrase("b", "fearful", 0.7, 2, 4)], "en", 4.0)
    assert voice.level == 1 and ("voice", "fearful") in voice.reasons
    assert assess([_phrase("температура 39,5")], "uk", 2.0).level == 1


def test_fixed_phrases_cover_audio():
    ph = fixed_phrases(7.0)
    assert ph[0].start == 0 and ph[-1].end == 7.0 and np.all([p.text == "" for p in ph])
