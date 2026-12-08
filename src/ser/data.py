"""RAVDESS: manifest, audio loading and speaker-independent folds.

File name format: MM-VV-EE-II-SS-RR-AA.wav
(modality, vocal channel, emotion, intensity, statement, repetition, actor).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


@dataclass(frozen=True)
class Clip:
    path: Path
    emotion: int      # index in EMOTIONS
    intensity: int    # 1 normal, 2 strong
    statement: int
    actor: int        # 1..24, odd = male, even = female


def parse_name(path: Path) -> Clip:
    """Parse a RAVDESS file name; raises ValueError for anything else."""
    parts = path.stem.split("-")
    if len(parts) != 7 or not all(p.isdigit() for p in parts):
        raise ValueError(f"not a RAVDESS file name: {path.name}")
    _, _, emotion, intensity, statement, _, actor = (int(p) for p in parts)
    if not 1 <= emotion <= len(EMOTIONS):
        raise ValueError(f"unknown emotion code {emotion} in {path.name}")
    return Clip(path, emotion - 1, intensity, statement, actor)


def build_manifest(root: Path) -> list[Clip]:
    """All speech clips under root, in a stable order."""
    clips = [parse_name(p) for p in sorted(Path(root).rglob("*.wav"))]
    if not clips:
        raise FileNotFoundError(f"no .wav files under {root}")
    return clips


def load_audio(source, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mono float32 waveform at the target sample rate; source is a path or a binary file object."""
    target = source if hasattr(source, "read") else str(source)
    wave, sr = sf.read(target, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if sr != sample_rate:
        g = gcd(sr, sample_rate)
        wave = resample_poly(wave, sample_rate // g, sr // g).astype(np.float32)
    return wave


def speaker_folds(actors: np.ndarray, n_folds: int = 6) -> list[np.ndarray]:
    """Test index arrays of speaker-independent folds.

    Speakers are taken in (male, female) pairs and pairs are dealt to folds in
    turn, so every fold has both sexes and no speaker is ever in train and
    test at once.
    """
    unique = sorted(int(a) for a in np.unique(actors))
    if len(unique) < n_folds:
        raise ValueError("fewer speakers than folds")
    fold_of = {a: (rank // 2) % n_folds for rank, a in enumerate(unique)}
    fold = np.array([fold_of[int(a)] for a in actors])
    return [np.flatnonzero(fold == k) for k in range(n_folds)]


def class_weights(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Inverse-frequency weights normalised to mean 1 (for imbalanced classes)."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return (w / w.mean()).astype(np.float32)
