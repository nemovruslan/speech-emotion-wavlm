"""Experiments on cached features, tracked in MLflow.

All numbers are speaker-independent: 6 folds, no actor in train and test at
once, repeated for several seeds. Main metric is UAR (unweighted average
recall = balanced accuracy), the standard for emotion recognition with
imbalanced classes.

Run:  python -m ser.train            (all experiments)
      mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import mlflow
import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from ser.data import EMOTIONS, speaker_folds
from ser.model import fit_head, predict_head

log = logging.getLogger("ser.train")
N_CLASSES = len(EMOTIONS)
Fit = Callable[[np.ndarray, np.ndarray, int], Callable[[np.ndarray], np.ndarray]]


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {"uar": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro")),
            "accuracy": float((y == pred).mean())}


def head_fit(x: np.ndarray, y: np.ndarray, seed: int):
    head = fit_head(x, y, N_CLASSES, seed=seed)
    return lambda xt: predict_head(head, xt)


def lgbm_fit(x: np.ndarray, y: np.ndarray, seed: int):
    model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                               class_weight="balanced", random_state=seed, verbose=-1, n_jobs=4)
    model.fit(x, y)
    return model.predict


def cross_validate(fit: Fit, x_train: np.ndarray, y: np.ndarray, actors: np.ndarray,
                   tests: dict[str, np.ndarray], seeds: list[int],
                   x_extra: np.ndarray | None = None) -> dict:
    """Speaker-independent CV.

    x_train - features to train on; x_extra - a second view of the same clips
    added to the training part only (augmentation); tests - named feature
    sets to score on the held-out speakers.
    """
    folds = speaker_folds(actors)
    per_seed = {name: [] for name in tests}
    pooled = {name: np.zeros_like(y) for name in tests}
    for seed in seeds:
        pred = {name: np.zeros_like(y) for name in tests}
        for test_idx in folds:
            train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
            xt, yt = x_train[train_idx], y[train_idx]
            if x_extra is not None:
                xt, yt = np.concatenate([xt, x_extra[train_idx]]), np.concatenate([yt, yt])
            predict = fit(xt, yt, seed)
            for name, x_test in tests.items():
                pred[name][test_idx] = predict(x_test[test_idx])
        for name in tests:
            per_seed[name].append(metrics(y, pred[name]))
            pooled[name] = pred[name]            # confusion matrix of the last seed
    out = {}
    for name, runs in per_seed.items():
        out[name] = {k: {"mean": float(np.mean([r[k] for r in runs])),
                         "std": float(np.std([r[k] for r in runs]))} for k in runs[0]}
        out[name]["confusion"] = confusion_matrix(y, pooled[name], labels=range(N_CLASSES)).tolist()
    return out


def log_run(name: str, params: dict, result: dict, out_dir: Path) -> None:
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        for test, res in result.items():
            for metric in ("uar", "macro_f1", "accuracy"):
                mlflow.log_metric(f"{test}_{metric}", res[metric]["mean"])
                mlflow.log_metric(f"{test}_{metric}_std", res[metric]["std"])
            path = out_dir / f"confusion_{name}_{test}.csv"
            np.savetxt(path, np.array(res["confusion"]), fmt="%d", delimiter=",",
                       header=",".join(EMOTIONS), comments="")
            mlflow.log_artifact(str(path))
    log.info("%s: %s", name, {t: round(r["uar"]["mean"], 4) for t, r in result.items()})


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, default=Path("data/features"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    clean = np.load(args.features / "features_clean.npz")
    phone = np.load(args.features / "features_telephone.npz")
    y, actors = clean["label"], clean["actor"]
    seeds = list(range(args.seeds))
    base = {"folds": 6, "seeds": args.seeds, "encoder": "microsoft/wavlm-base-plus", "clips": len(y)}

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("ravdess-ser")
    results: dict[str, dict] = {}

    # 1. classical baseline: log-mel statistics + gradient boosting
    results["logmel_lgbm"] = cross_validate(
        lgbm_fit, clean["logmel"], y, actors,
        {"clean": clean["logmel"], "telephone": phone["logmel"]}, seeds[:3])
    log_run("logmel_lgbm", {**base, "model": "LightGBM", "features": "log-mel stats"},
            results["logmel_lgbm"], args.out)

    # 2. layer probe: which WavLM layer carries emotion
    n_layers = clean["wavlm"].shape[1]
    for layer in range(n_layers):
        name = f"layer_{layer:02d}"
        results[name] = cross_validate(
            head_fit, clean["wavlm"][:, layer], y, actors,
            {"clean": clean["wavlm"][:, layer], "telephone": phone["wavlm"][:, layer]}, seeds)
        log_run(name, {**base, "model": "MLP head", "features": "wavlm", "layer": layer},
                results[name], args.out)
    best = max(range(1, n_layers), key=lambda k: results[f"layer_{k:02d}"]["clean"]["uar"]["mean"])

    # 3. learned mixture of all layers
    results["layer_mix"] = cross_validate(
        head_fit, clean["wavlm"], y, actors,
        {"clean": clean["wavlm"], "telephone": phone["wavlm"]}, seeds)
    log_run("layer_mix", {**base, "model": "MLP head", "features": "wavlm", "layer": "mix"},
            results["layer_mix"], args.out)

    # 4. telephone augmentation on the best layer
    results["best_layer_phone_aug"] = cross_validate(
        head_fit, clean["wavlm"][:, best], y, actors,
        {"clean": clean["wavlm"][:, best], "telephone": phone["wavlm"][:, best]}, seeds,
        x_extra=phone["wavlm"][:, best])
    log_run("best_layer_phone_aug", {**base, "model": "MLP head", "features": "wavlm",
                                     "layer": best, "augmentation": "telephone"},
            results["best_layer_phone_aug"], args.out)

    results["best_layer"] = best
    (args.out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    log.info("best layer: %d; results in %s", best, args.out / "results.json")


if __name__ == "__main__":
    main()
