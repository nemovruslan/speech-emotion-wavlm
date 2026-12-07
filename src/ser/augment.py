"""Telephone-channel simulation: narrow band, 8 kHz, G.711 mu-law, noise.

Used both as an evaluation condition (how much does a model trained on studio
audio lose on telephone audio?) and as a training augmentation.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

MU = 255.0


def mu_law_roundtrip(wave: np.ndarray, bits: int = 8) -> np.ndarray:
    """Compress with mu-law, quantise to `bits`, expand back (G.711-like)."""
    x = np.clip(wave, -1.0, 1.0)
    y = np.sign(x) * np.log1p(MU * np.abs(x)) / np.log1p(MU)
    levels = 2 ** bits
    q = np.round((y + 1.0) / 2.0 * (levels - 1)) / (levels - 1) * 2.0 - 1.0
    return (np.sign(q) * np.expm1(np.abs(q) * np.log1p(MU)) / MU).astype(np.float32)


def add_noise(wave: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Additive white noise at the given signal-to-noise ratio."""
    power = float(np.mean(wave ** 2))
    if power <= 0.0:
        return wave.astype(np.float32)
    noise_power = power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=wave.shape)
    return (wave + noise).astype(np.float32)


def telephone(wave: np.ndarray, sample_rate: int = 16_000, snr_db: float | None = 20.0,
              seed: int = 0) -> np.ndarray:
    """Studio waveform -> what a narrow-band phone line would deliver.

    300-3400 Hz band-pass, resampling to 8 kHz, 8-bit mu-law, optional line
    noise, back to the original rate (the encoder expects 16 kHz input).
    The output has the same length as the input.
    """
    if sample_rate != 16_000:
        raise ValueError("expected 16 kHz input")
    peak = float(np.max(np.abs(wave))) or 1.0
    x = wave / peak
    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=sample_rate, output="sos")
    x = sosfiltfilt(sos, x)
    x = resample_poly(x, 1, 2)                       # 8 kHz
    if snr_db is not None:
        x = add_noise(x, snr_db, np.random.default_rng(seed))
    x = mu_law_roundtrip(x)
    x = resample_poly(x, 2, 1)[: len(wave)]          # back to 16 kHz
    if len(x) < len(wave):
        x = np.pad(x, (0, len(wave) - len(x)))
    return (x * peak).astype(np.float32)
