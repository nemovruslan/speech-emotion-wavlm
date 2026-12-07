"""Compress the model for CPU and export it: layer cut -> ONNX -> int8.

The head is trained on all speakers except a held-out fold; the held-out
speakers are then used to compare the variants end to end (waveform in,
emotion out): PyTorch, ONNX float32, ONNX with dynamic int8 quantization.
Reported: UAR on clean and telephone audio, latency per clip on CPU, size.

Run:  python -m ser.export_onnx            (layer from artifacts/results.json)
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import WavLMModel

from ser.augment import telephone
from ser.data import EMOTIONS, SAMPLE_RATE, build_manifest, load_audio, speaker_folds
from ser.features import MODEL_ID
from ser.model import EmotionNet, fit_head
from ser.train import N_CLASSES, metrics

log = logging.getLogger("ser.export")


def export(net: EmotionNet, path: Path) -> None:
    dummy = torch.zeros(1, SAMPLE_RATE * 3)
    torch.onnx.export(net, (dummy,), str(path), input_names=["waveform"], output_names=["logits"],
                      dynamic_axes={"waveform": {0: "batch", 1: "samples"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)


def session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def evaluate(predict, waves: list[np.ndarray], y: np.ndarray) -> dict[str, float]:
    """UAR and per-clip latency of a waveform -> logits callable."""
    predict(waves[0])                                   # warm-up
    pred, times = [], []
    for wave in waves:
        t0 = time.perf_counter()
        logits = predict(wave)
        times.append(time.perf_counter() - t0)
        pred.append(int(np.argmax(logits)))
    out = metrics(y, np.array(pred))
    out["latency_ms_median"] = float(np.median(times) * 1000)
    out["latency_ms_p95"] = float(np.percentile(times, 95) * 1000)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/raw/ravdess"))
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    layer = args.layer or json.loads((args.out / "results.json").read_text("utf-8"))["best_layer"]
    clean = np.load(args.features / "features_clean.npz")
    phone = np.load(args.features / "features_telephone.npz")
    y, actors = clean["label"], clean["actor"]
    test_idx = speaker_folds(actors)[0]
    train_idx = np.setdiff1d(np.arange(len(y)), test_idx)

    # head: clean + telephone views of the training speakers
    x = np.concatenate([clean["wavlm"][train_idx, layer], phone["wavlm"][train_idx, layer]])
    head = fit_head(x, np.concatenate([y[train_idx], y[train_idx]]), N_CLASSES, seed=args.seed)

    clips = build_manifest(args.data)
    waves = [load_audio(clips[i].path) for i in test_idx]
    waves_phone = [telephone(w, SAMPLE_RATE, 20.0, seed=int(i)) for w, i in zip(waves, test_idx)]
    y_test = y[test_idx]
    seconds = float(np.mean([len(w) for w in waves]) / SAMPLE_RATE)

    full_layers = WavLMModel.from_pretrained(MODEL_ID).config.num_hidden_layers
    net = EmotionNet(WavLMModel.from_pretrained(MODEL_ID), head, layer).eval()
    fp32, int8 = args.out / "emotion_fp32.onnx", args.out / "emotion_int8.onnx"
    export(net, fp32)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul", "Gemm"])

    def torch_predict(model):
        def run(wave):
            with torch.inference_mode():
                return model(torch.from_numpy(wave)[None]).numpy()[0]
        return run

    def onnx_predict(path):
        sess = session(path, args.threads)
        return lambda wave: sess.run(None, {"waveform": wave[None]})[0][0]

    # reference for the speed of the uncut encoder (its head is not trained: timing only)
    uncut = WavLMModel.from_pretrained(MODEL_ID).eval()

    def uncut_predict(wave):
        with torch.inference_mode():
            return uncut(torch.from_numpy(wave)[None]).last_hidden_state.mean(1).numpy()[0, :N_CLASSES]

    t = evaluate(uncut_predict, waves[:60], y_test[:60])
    report: dict = {"layer": layer, "encoder_layers_total": full_layers, "test_actors":
                    sorted(int(a) for a in set(actors[test_idx])), "test_clips": len(test_idx),
                    "mean_clip_seconds": seconds, "threads": args.threads,
                    "uncut_encoder_torch_latency_ms": t["latency_ms_median"], "variants": {}}
    variants = {"torch_fp32": (torch_predict(net), None), "onnx_fp32": (onnx_predict(fp32), fp32),
                "onnx_int8": (onnx_predict(int8), int8)}
    for name, (predict, path) in variants.items():
        res = {"clean": evaluate(predict, waves, y_test),
               "telephone": evaluate(predict, waves_phone, y_test)}
        if path is not None:
            res["size_mb"] = path.stat().st_size / 2 ** 20
        report["variants"][name] = res
        log.info("%s: UAR clean %.3f, telephone %.3f, %.0f ms/clip", name, res["clean"]["uar"],
                 res["telephone"]["uar"], res["clean"]["latency_ms_median"])

    (args.out / "labels.json").write_text(json.dumps(EMOTIONS), encoding="utf-8")
    (args.out / "export_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ravdess-ser")
    with mlflow.start_run(run_name="export_onnx"):
        mlflow.log_params({"layer": layer, "threads": args.threads, "seed": args.seed,
                           "quantization": "dynamic int8 (MatMul, Gemm)"})
        for name, res in report["variants"].items():
            for cond in ("clean", "telephone"):
                mlflow.log_metric(f"{name}_{cond}_uar", res[cond]["uar"])
            mlflow.log_metric(f"{name}_latency_ms", res["clean"]["latency_ms_median"])
            if "size_mb" in res:
                mlflow.log_metric(f"{name}_size_mb", res["size_mb"])
        mlflow.log_artifact(str(args.out / "export_report.json"))
        mlflow.log_artifact(str(int8))


if __name__ == "__main__":
    main()
