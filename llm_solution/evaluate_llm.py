#!/usr/bin/env python
"""Evaluate LLM pilot predictions vs CNN baseline on the same blind beats.

Usage: python evaluate_llm.py
Reads results/ground_truth.csv, results/llm_predictions.csv; writes evaluation.json/report.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = HERE / "results"
CLASSES = [0, 1, 2, 3]
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def compute(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=CLASSES, target_names=NAMES, zero_division=0),
        "per_class": {},
    }


def main():
    truth = pd.read_csv(RESULTS / "ground_truth.csv")
    pred = pd.read_csv(RESULTS / "llm_predictions.csv")
    df = truth.merge(pred, on="case_id", how="left")
    valid = df["predicted_class"].notna()
    print(f"predictions valid: {valid.sum()}/{len(df)}")
    dfv = df[valid].copy()
    y_true = dfv["true_class"].astype(int).values
    y_llm = dfv["predicted_class"].astype(int).values
    llm = compute(y_true, y_llm)
    for c in CLASSES:
        p, r, f1, sup = precision_recall_fscore_support(y_true, y_llm, labels=[c], zero_division=0)
        llm["per_class"][str(c)] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])}

    # majority baseline
    base_pred = np.zeros_like(y_true)
    base = compute(y_true, base_pred)

    # CNN ensemble baseline on the exact same test beats
    sys.path.insert(0, str(PROJECT / "deploy"))
    import inference as inf
    cache = PROJECT / "solution_outputs" / "cache"
    X_all = np.load(cache / "mitbih_test_X.npy")
    y_all = np.load(cache / "mitbih_test_y.npy").astype(np.int64)
    mask = y_all < 4
    X_f = X_all[mask]; y_f = y_all[mask]
    idx = dfv["test_filtered_index"].astype(int).values
    models = inf.load_bundle([inf.DEFAULT_MODELS["full_os10"], inf.DEFAULT_MODELS["full_os15"]])
    probs = inf.predict_probs(models, X_f[idx])
    y_cnn = probs.argmax(1)
    cnn = compute(y_true, y_cnn)
    for c in CLASSES:
        p, r, f1, sup = precision_recall_fscore_support(y_true, y_cnn, labels=[c], zero_division=0)
        cnn["per_class"][str(c)] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])}

    summary = {
        "n_cases": int(len(truth)), "n_valid_predictions": int(valid.sum()),
        "llm": llm, "cnn_ensemble_same_beats": cnn, "majority_baseline": base,
    }
    (RESULTS / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    df.to_csv(RESULTS / "evaluation_merged.csv", index=False)

    lines = [
        "# LLM ECG pilot — evaluation report", "",
        f"- Blind cases: {len(truth)}; valid LLM predictions: {int(valid.sum())}",
        "", "## Headline comparison (same beats)", "",
        "| Method | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---:|---:|---:|",
        f"| DeepSeek LLM (feature-case prompt) | {llm['accuracy']:.4f} | {llm['balanced_accuracy']:.4f} | {llm['macro_f1']:.4f} |",
        f"| CNN ensemble (same beats) | {cnn['accuracy']:.4f} | {cnn['balanced_accuracy']:.4f} | {cnn['macro_f1']:.4f} |",
        f"| Majority baseline (always Normal) | {base['accuracy']:.4f} | {base['balanced_accuracy']:.4f} | {base['macro_f1']:.4f} |",
        "", "## Per-class F1", "",
        "| Class | LLM precision | LLM recall | LLM F1 | CNN F1 |", "|---|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        lc = llm["per_class"][str(c)]; cc = cnn["per_class"][str(c)]
        lines.append(f"| {c} {NAMES[c]} | {lc['precision']:.3f} | {lc['recall']:.3f} | {lc['f1']:.3f} | {cc['f1']:.3f} |")
    lines += ["", "## LLM classification report", "", "```text", llm["classification_report"].strip(), "```",
              "", "## CNN classification report (same beats)", "", "```text", cnn["classification_report"].strip(), "```", ""]
    (RESULTS / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:25]))
    print("saved:", RESULTS / "report.md", RESULTS / "evaluation.json")


if __name__ == "__main__":
    main()
