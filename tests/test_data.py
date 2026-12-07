from pathlib import Path

import numpy as np
import pytest

from ser.data import EMOTIONS, class_weights, parse_name, speaker_folds


def test_parse_name():
    clip = parse_name(Path("Actor_12/03-01-05-02-01-02-12.wav"))
    assert EMOTIONS[clip.emotion] == "angry"
    assert (clip.intensity, clip.statement, clip.actor) == (2, 1, 12)


@pytest.mark.parametrize("name", ["readme.wav", "03-01-09-01-01-01-01.wav", "03-01-05-02-01-02.wav"])
def test_parse_name_rejects_foreign_files(name):
    with pytest.raises(ValueError):
        parse_name(Path(name))


def test_speaker_folds_are_speaker_independent_and_complete():
    actors = np.repeat(np.arange(1, 25), 60)
    folds = speaker_folds(actors, 6)
    assert sorted(np.concatenate(folds).tolist()) == list(range(len(actors)))
    for test_idx in folds:
        test_actors = set(actors[test_idx])
        train_actors = set(np.delete(actors, test_idx))
        assert not test_actors & train_actors
        assert len(test_actors) == 4
        assert {a % 2 for a in test_actors} == {0, 1}      # both sexes in every fold


def test_class_weights_favour_rare_class():
    labels = np.array([0] * 10 + [1] * 20 + [2] * 20)
    w = class_weights(labels, 3)
    assert w[0] == pytest.approx(2 * w[1])
    assert w.mean() == pytest.approx(1.0)
