#!/usr/bin/env python
"""Evaluate prompt-v2 LLM predictions vs v1 and CNN baseline on the same 160 blind beats.

Reads results_v2/ground_truth.csv + results_v2/llm_predictions.csv; reads results/ for v1 comparison.
Writes results_v2/evaluation.json, report.md, evaluation_merged.csv, v1_vs_v2_vs_cnn.png.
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
V1 = HERE / "results"
V2 = HERE / "results_v2"
CLASSES = [0, 1, 2, 3]
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def compute(y_true, y_pred):
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=CLASSES, target_names=NAMES, zero_division=0),
        "per_class": {},
    }
    for c in CLASSES:
        p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[c], zero_division=0)
        out["per_class"][str(c)] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])}
    return out


def main():
    truth = pd.read_csv(V2 / "ground_truth.csv")
    pred_v2 = pd.read_csv(V2 / "llm_predictions.csv")
    df = truth.merge(pred_v2, on="case_id", how="left", suffixes=("", "_v2"))
    valid = df["predicted_class"].notna()
    dfv = df[valid].copy()
    y = dfv["true_class"].astype(int).values
    v2 = compute(y, dfv["predicted_class"].astype(int).values)
    # confidence stats
    corr = (dfv["predicted_class"].astype(int).values == y).astype(int)
    conf_stats = {
        "mean_conf_correct": float(dfv.loc[corr == 1, "confidence"].mean()) if (corr == 1).any() else None,
        "mean_conf_wrong": float(dfv.loc[corr == 0, "confidence"].mean()) if (corr == 0).any() else None,
        "n_wrong_conf_ge_0.8": int(((corr == 0) & (dfv["confidence"] >= 0.8)).sum()),
        "accuracy_conf_gt_0.75": float(corr[dfv["confidence"].values > 0.75].mean()) if (dfv["confidence"] > 0.75).any() else None,
    }

    # v1 for comparison
    pred_v1 = pd.read_csv(V1 / "llm_predictions.csv")
    d1 = truth.merge(pred_v1, on="case_id", how="left", suffixes=("", "_v1"))
    v1 = compute(d1["true_class"].astype(int).values, d1["predicted_class"].astype(int).values)

    # CNN on same beats
    sys.path.insert(0, str(PROJECT / "deploy"))
    import inference as inf
    cache = PROJECT / "solution_outputs" / "cache"
    X_all = np.load(cache / "mitbih_test_X.npy")
    y_all = np.load(cache / "mitbih_test_y.npy").astype(int)
    mask = y_all < 4
    Xf = X_all[mask]
    idx = dfv["test_filtered_index"].astype(int).values
    models = inf.load_bundle([inf.DEFAULT_MODELS["full_os10"], inf.DEFAULT_MODELS["full_os15"]])
    probs = inf.predict_probs(models, Xf[idx])
    cnn = compute(y, probs.argmax(1))

    summary = {
        "n_cases": int(len(truth)), "n_valid_predictions": int(valid.sum()),
        "llm_v2": v2, "llm_v1": v1, "cnn_ensemble_same_beats": cnn,
        "v2_confidence_stats": conf_stats,
        "run_summary_v2": json.loads((V2 / "run_summary.json").read_text()) if (V2 / "run_summary.json").exists() else None,
    }
    (V2 / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    dfv.assign(correct=(dfv["predicted_class"].astype(int).values == y).astype(int)).to_csv(V2 / "evaluation_merged.csv", index=False)

    lines = [
        "# Prompt-v2 LLM ECG pilot — evaluation report", "",
        f"- Blind cases: {len(truth)}; valid v2 predictions: {int(valid.sum())}",
        "- Same 160 case IDs / rows / hidden labels as v1. Model: `opencode-go/deepseek-v4.1-flash`.", "",
        "## Headline comparison (same 160 balanced blind beats)", "",
        "| Method | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---:|---:|---:|",
        f"| **LLM prompt v2 (revised)** | **{v2['accuracy']:.4f}** | **{v2['balanced_accuracy']:.4f}** | **{v2['macro_f1']:.4f}** |",
        f"| LLM prompt v1 (original) | {v1['accuracy']:.4f} | {v1['balanced_accuracy']:.4f} | {v1['macro_f1']:.4f} |",
        f"| CNN ensemble (same beats) | {cnn['accuracy']:.4f} | {cnn['balanced_accuracy']:.4f} | {cnn['macro_f1']:.4f} |",
        "", "## Per-class F1 (v2 vs v1 vs CNN)", "",
        "| Class | v2 F1 | v1 F1 | CNN F1 | v2 recall | v2 precision |", "|---|---:|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        a = v2["per_class"][str(c)]; b = v1["per_class"][str(c)]; cc = cnn["per_class"][str(c)]
        lines.append(f"| {c} {NAMES[c]} | {a['f1']:.3f} | {b['f1']:.3f} | {cc['f1']:.3f} | {a['recall']:.3f} | {a['precision']:.3f} |")
    lines += ["", "## v2 confusion matrix (rows true 0..3, cols pred 0..3)", "", "```text", str(np.array(v2["confusion_matrix"])), "```",
              "", "## v2 classification report", "", "```text", v2["classification_report"].strip(), "```",
              "", "## Confidence stats v2", "", "```text", json.dumps(conf_stats, indent=2), "```", ""]
    (V2 / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, cm, title in [(axes[0], np.array(v1["confusion_matrix"]), "v1 prompt"),
                          (axes[1], np.array(v2["confusion_matrix"]), "v2 prompt")]:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["0 N", "1 S", "2 V", "3 F"], yticklabels=["0 N", "1 S", "2 V", "3 F"])
        m = v1 if title.startswith("v1") else v2
        ax.set_title(f"LLM {title}\nacc={m['accuracy']:.3f}, macroF1={m['macro_f1']:.3f}", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    x = np.arange(4); w = 0.27
    axes[2].bar(x - w, [v1["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"v1 ({v1['macro_f1']:.3f})", color="#95A5A6")
    axes[2].bar(x, [v2["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"v2 ({v2['macro_f1']:.3f})", color="#E67E22")
    axes[2].bar(x + w, [cnn["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"CNN ({cnn['macro_f1']:.3f})", color="#2471A3")
    axes[2].set_xticks(x); axes[2].set_xticklabels([f"{c} {NAMES[c]}" for c in CLASSES], fontsize=8)
    axes[2].set_ylim(0, 1.05); axes[2].set_ylabel("F1"); axes[2].set_title("Per-class F1 on same 160 blind beats")
    axes[2].legend(fontsize=8); axes[2].grid(axis="y", alpha=0.3)
    plt.suptitle("Prompt v2 revision vs v1 vs CNN — same 160 blind balanced beats", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(V2 / "v1_vs_v2_vs_cnn.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("\n".join(lines[:22]))
    print("saved:", V2 / "report.md", V2 / "evaluation.json", V2 / "v1_vs_v2_vs_cnn.png")


if __name__ == "__main__":
    main()
