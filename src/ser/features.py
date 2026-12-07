"""Feature extraction: WavLM layer embeddings and a log-mel baseline.

WavLM is frozen; for every clip the hidden states of all layers are
mean-pooled over time and cached, so that probing experiments take seconds.

Run:  python -m ser.features --condition clean
      python -m ser.features --condition telephone
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch
from transformers import WavLMModel
from transformers.audio_utils import mel_filter_bank, spectrogram, window_function

from ser.augment import telephone
from ser.data import SAMPLE_RATE, build_manifest, load_audio

MODEL_ID = "microsoft/wavlm-base-plus"
log = logging.getLogger("ser.features")


def condition_wave(wave: np.ndarray, condition: str, index: int) -> np.ndarray:
    if condition == "clean":
        return wave
    if condition == "telephone":
        return telephone(wave, SAMPLE_RATE, snr_db=20.0, seed=index)
    raise ValueError(f"unknown condition: {condition}")


@torch.inference_mode()
def wavlm_layers(model: WavLMModel, wave: np.ndarray) -> np.ndarray:
    """[n_layers + 1, hidden] time-averaged hidden states (0 = CNN output)."""
    out = model(torch.from_numpy(wave)[None], output_hidden_states=True)
    return torch.stack([h[0].mean(dim=0) for h in out.hidden_states]).numpy()


_MEL = mel_filter_bank(num_frequency_bins=201, num_mel_filters=40, min_frequency=50.0,
                       max_frequency=8000.0, sampling_rate=SAMPLE_RATE, norm="slaney",
                       mel_scale="slaney")
_WINDOW = window_function(400, "hann")


def logmel_stats(wave: np.ndarray) -> np.ndarray:
    """Classical baseline: mean/std of 40 log-mel bands and of their deltas."""
    mel = spectrogram(wave, _WINDOW, frame_length=400, hop_length=160, power=2.0,
                      mel_filters=_MEL, log_mel="dB").T          # [frames, 40]
    delta = np.diff(mel, axis=0) if len(mel) > 1 else np.zeros_like(mel)
    return np.concatenate([mel.mean(0), mel.std(0), delta.mean(0), delta.std(0)]).astype(np.float32)


def extract(data_root: Path, out_dir: Path, condition: str, limit: int | None = None) -> Path:
    clips = build_manifest(data_root)[:limit]
    model = WavLMModel.from_pretrained(MODEL_ID).eval()
    layers, mels = [], []
    started = time.time()
    for i, clip in enumerate(clips):
        wave = condition_wave(load_audio(clip.path), condition, i)
        layers.append(wavlm_layers(model, wave))
        mels.append(logmel_stats(wave))
        if (i + 1) % 100 == 0:
            log.info("%d/%d clips, %.0f s", i + 1, len(clips), time.time() - started)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"features_{condition}.npz"
    np.savez_compressed(
        out,
        wavlm=np.stack(layers).astype(np.float32),
        logmel=np.stack(mels),
        label=np.array([c.emotion for c in clips]),
        actor=np.array([c.actor for c in clips]),
        intensity=np.array([c.intensity for c in clips]),
        path=np.array([str(c.path.relative_to(data_root)) for c in clips]),
    )
    log.info("saved %s (%d clips)", out, len(clips))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/raw/ravdess"))
    ap.add_argument("--out", type=Path, default=Path("data/features"))
    ap.add_argument("--condition", choices=["clean", "telephone"], default="clean")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    extract(args.data, args.out, args.condition, args.limit)


if __name__ == "__main__":
    main()
