"""No-show prediction: will the patient come to the appointment?

Data: "Medical Appointment No Shows" (110k appointments, public clinics of
Vitória, Brazil, 2016; OpenML 43439, CC BY-NC-SA 4.0). About 20 % no-shows,
so the classes are imbalanced: the metrics are ROC-AUC, PR-AUC (against the
base rate) and the share of no-shows caught among the 20 % riskiest.

Validation is temporal: the model is trained on earlier appointment days and
tested on the last ones, as it would be used in a clinic. Patient history
features count only appointments that took place before the booking moment,
so no outcome from the future leaks in.

Run:  python -m ser.noshow            (writes artifacts/noshow_*, logs to MLflow)
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("ser.noshow")

FEATURES = ["age", "female", "lead_days", "weekday", "sms", "welfare", "hypertension", "diabetes",
            "alcoholism", "disability", "prior_visits", "prior_noshows", "prior_noshow_rate"]


def load_arff(path: Path) -> pd.DataFrame:
    """The OpenML ARFF file as a DataFrame (a CSV body after the @DATA line)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip().upper() == "@DATA":
                break
        rows = [r for r in csv.reader(f, quotechar="'", skipinitialspace=True) if r]
    cols = ["patient", "appointment_id", "gender", "scheduled", "appointment", "age", "neighbourhood",
            "scholarship", "hypertension", "diabetes", "alcoholism", "handicap", "sms", "no_show"]
    return pd.DataFrame(rows, columns=cols)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per appointment with model features, the label and the appointment day."""
    df = pd.DataFrame({
        "patient": raw["patient"].astype(float).astype(np.int64),
        "scheduled": pd.to_datetime(raw["scheduled"], utc=True).dt.tz_localize(None),
        "day": pd.to_datetime(raw["appointment"], utc=True).dt.tz_localize(None).dt.normalize(),
        "age": raw["age"].astype(int),
        "female": (raw["gender"] == "F").astype(int),
        "sms": raw["sms"].astype(int),
        "welfare": raw["scholarship"].astype(int),
        "hypertension": raw["hypertension"].astype(int),
        "diabetes": raw["diabetes"].astype(int),
        "alcoholism": raw["alcoholism"].astype(int),
        "disability": (raw["handicap"].astype(int) > 0).astype(int),
        "label": (raw["no_show"] == "Yes").astype(int),
    })
    df["lead_days"] = (df["day"] - df["scheduled"].dt.normalize()).dt.days
    df = df[(df["lead_days"] >= 0) & (df["age"].between(0, 110))].copy()
    df["weekday"] = df["day"].dt.weekday

    # history known at booking time: appointments of the same patient that already happened
    df = df.sort_values(["patient", "day", "scheduled"]).reset_index(drop=True)
    visits = np.zeros(len(df), dtype=int)
    noshows = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby("patient").indices.items():
        days = df["day"].values[idx]
        booked = df["scheduled"].values[idx]
        labels = df["label"].values[idx]
        for j, i in enumerate(idx):
            past = days < booked[j]
            visits[i] = int(past.sum())
            noshows[i] = int(labels[past].sum())
    df["prior_visits"] = visits
    df["prior_noshows"] = noshows
    df["prior_noshow_rate"] = np.where(visits > 0, noshows / np.maximum(visits, 1), -1.0)
    return df


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    k = int(round(0.2 * len(y)))
    top = np.argsort(-p)[:k]
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "base_rate": float(y.mean()), "recall_at_top20": float(y[top].sum() / max(y.sum(), 1))}


def lgbm(balanced: bool, seed: int = 0) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              class_weight="balanced" if balanced else None,
                              random_state=seed, verbose=-1, n_jobs=4)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/raw/noshow/noshow.arff"))
    ap.add_argument("--out", type=Path, default=Path("artifacts"))
    ap.add_argument("--test-days", type=int, default=8, help="last appointment days held out")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = build_features(load_arff(args.data))
    days = np.sort(df["day"].unique())
    cut = days[-args.test_days]
    train, test = df[df["day"] < cut], df[df["day"] >= cut]
    xtr, ytr = train[FEATURES].to_numpy(float), train["label"].to_numpy()
    xte, yte = test[FEATURES].to_numpy(float), test["label"].to_numpy()
    log.info("train %d (until %s), test %d, no-show rate %.3f", len(train), str(cut)[:10], len(test), ytr.mean())

    results = {}
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    logreg.fit(xtr, ytr)
    results["logistic_regression"] = metrics(yte, logreg.predict_proba(xte)[:, 1])
    for balanced in (False, True):
        name = "lightgbm_balanced" if balanced else "lightgbm"
        model = lgbm(balanced).fit(xtr, ytr)
        results[name] = metrics(yte, model.predict_proba(xte)[:, 1])
    for name, res in results.items():
        log.info("%s: %s", name, {k: round(v, 4) for k, v in res.items()})

    # final model for the UI: unweighted LightGBM keeps calibrated probabilities
    final = lgbm(False).fit(xtr, ytr)
    final.booster_.save_model(str(args.out / "noshow_lgbm.txt"))
    report = {"features": FEATURES, "train_rows": len(train), "test_rows": len(test),
              "test_from": str(cut)[:10], "test_days": args.test_days, "results": results,
              "ui_model": "lightgbm", "base_rate": float(df["label"].mean())}
    (args.out / "noshow_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("noshow")
    for name, res in results.items():
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"model": name, "validation": f"temporal, last {args.test_days} days",
                               "features": len(FEATURES)})
            mlflow.log_metrics(res)
            if name == "lightgbm":
                mlflow.log_artifact(str(args.out / "noshow_lgbm.txt"))
                mlflow.log_artifact(str(args.out / "noshow_report.json"))


if __name__ == "__main__":
    main()
