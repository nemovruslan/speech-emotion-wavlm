"""Inference with the exported model. Needs only onnxruntime, numpy, soundfile, scipy.

Run:  python -m ser.predict path/to/clip.wav [--model artifacts/emotion_int8.onnx]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ser.data import load_audio


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def predict(model: Path, labels: list[str], wav: Path, threads: int = 1) -> dict[str, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    logits = sess.run(None, {"waveform": load_audio(wav)[None]})[0][0]
    return dict(sorted(zip(labels, softmax(logits).round(4).tolist()), key=lambda kv: -kv[1]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--model", type=Path, default=Path("artifacts/emotion_int8.onnx"))
    ap.add_argument("--labels", type=Path, default=Path("artifacts/labels.json"))
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text("utf-8"))
    print(json.dumps(predict(args.model, labels, args.wav), indent=1))


if __name__ == "__main__":
    main()
