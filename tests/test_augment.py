import numpy as np

from ser.augment import add_noise, mu_law_roundtrip, telephone


def _tone(freq, seconds=1.0, sr=16_000):
    t = np.arange(int(seconds * sr)) / sr
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_telephone_keeps_length_and_range():
    wave = _tone(1000)
    out = telephone(wave)
    assert out.shape == wave.shape and out.dtype == np.float32
    assert np.max(np.abs(out)) <= 1.0


def test_telephone_removes_out_of_band_tone():
    in_band = telephone(_tone(1000), snr_db=None)
    out_band = telephone(_tone(6000), snr_db=None)
    assert np.std(out_band) < 0.1 * np.std(in_band)


def test_mu_law_roundtrip_is_close():
    wave = _tone(440)
    assert np.max(np.abs(mu_law_roundtrip(wave) - wave)) < 0.03


def test_add_noise_hits_requested_snr():
    wave = _tone(440, seconds=2.0)
    noisy = add_noise(wave, 10.0, np.random.default_rng(0))
    snr = 10 * np.log10(np.mean(wave ** 2) / np.mean((noisy - wave) ** 2))
    assert abs(snr - 10.0) < 0.5
