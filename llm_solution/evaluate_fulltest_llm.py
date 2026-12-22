#!/usr/bin/env python
"""
Evaluate the actual LLM full-test run (compact v6 deterministic-rule prompt, 20,284 beats)
against the exact v6 rule, raw waveform kNN, and CNN.
Writes results_fulltest_v6_llm/evaluation.json, evaluation_merged.csv, fulltest_llm_report.md, figure.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_fulltest_v6_llm"
RULE = HERE / "results_fulltest_v6"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]
CLASSES = [0, 1, 2, 3]


def compute(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)),
           "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
           "classification_report": classification_report(y_true, y_pred, labels=CLASSES, target_names=NAMES, zero_division=0),
           "predicted_distribution": {int(c): int((np.asarray(y_pred) == c).sum()) for c in CLASSES},
           "per_class": {}}
    for c in CLASSES:
        p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[c], zero_division=0)
        out["per_class"][str(c)] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])}
    return out


def main():
    gt = pd.read_csv(OUT / "ground_truth.csv")
    pred = pd.read_csv(OUT / "llm_predictions.csv")
    hints = pd.read_csv(OUT / "retrieval_hints.csv")
    rule_preds = pd.read_csv(RULE / "fulltest_predictions.csv")[["test_filtered_index", "cnn_pred"]]
    d = gt.merge(pred, on="case_id", how="left").merge(hints, on=["case_id", "test_filtered_index"], how="left").merge(rule_preds, on="test_filtered_index", how="left")
    d = d[d["predicted_class"].notna()].copy()
    d["predicted_class"] = d["predicted_class"].astype(int)
    y = d["true_class"].astype(int).values
    llm = compute(y, d["predicted_class"].values)
    rule = compute(y, d["rule_pred"].astype(int).values)
    wave = compute(y, d["wave_knn_pred"].astype(int).values)
    summ = compute(y, d["sum_knn_pred"].astype(int).values)
    cnn = compute(y, d["cnn_pred"].astype(int).values)

    same = d["predicted_class"].astype(int).values == d["rule_pred"].astype(int).values
    mism = d[~same].copy()
    agree = {"n_cases": int(len(d)), "n_valid": int(len(d)),
             "n_same_as_rule": int(same.sum()), "agreement_with_rule": float(same.mean()),
             "acc_when_same": float((d["predicted_class"].values[same] == y[same]).mean()) if same.any() else None,
             "n_diff": int((~same).sum()),
             "acc_when_diff": float((d["predicted_class"].values[~same] == y[~same]).mean()) if (~same).any() else None,
             "llm_right_rule_wrong": int(((~same) & (d["predicted_class"].values == y) & (d["rule_pred"].values != y)).sum()),
             "llm_wrong_rule_right": int(((~same) & (d["predicted_class"].values != y) & (d["rule_pred"].values == y)).sum()),
             "both_wrong_diff": int(((~same) & (d["predicted_class"].values != y) & (d["rule_pred"].values != y)).sum())}
    if (OUT / "run_summary.json").exists():
        agree["run_summary"] = json.loads((OUT / "run_summary.json").read_text(encoding="utf-8"))

    out = {"n_beats": int(len(d)), "class_counts": {int(c): int((y == c).sum()) for c in CLASSES},
           "llm_fulltest_actual": llm, "v6_rule": rule, "waveform_cosine_knn11": wave, "summary_knn11": summ, "cnn_ensemble": cnn,
           "llm_vs_rule": agree}
    (OUT / "evaluation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    d["correct"] = (d["predicted_class"] == d["true_class"]).astype(int)
    d.to_csv(OUT / "evaluation_merged.csv", index=False)
    mism.to_csv(OUT / "llm_vs_rule_mismatches.csv", index=False)

    lines = [
        "# Actual LLM run on full 4-class test set (20,284 beats)", "",
        f"- Valid LLM predictions: {len(d)}/{len(gt)}",
        "- Model: `opencode-go/deepseek-v4.1-flash`; prompt: compact v6 deterministic rule; ~22 cases per call.",
        "", "## Headline (full 4-class official test, class 4 excluded)", "",
        "| Method | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---:|---:|---:|",
        f"| **LLM (actual full-test run)** | **{llm['accuracy']:.4f}** | **{llm['balanced_accuracy']:.4f}** | **{llm['macro_f1']:.4f}** |",
        f"| v6 deterministic rule (computed) | {rule['accuracy']:.4f} | {rule['balanced_accuracy']:.4f} | {rule['macro_f1']:.4f} |",
        f"| Waveform cosine kNN11 | {wave['accuracy']:.4f} | {wave['balanced_accuracy']:.4f} | {wave['macro_f1']:.4f} |",
        f"| Summary kNN11 | {summ['accuracy']:.4f} | {summ['balanced_accuracy']:.4f} | {summ['macro_f1']:.4f} |",
        f"| CNN ensemble | {cnn['accuracy']:.4f} | {cnn['balanced_accuracy']:.4f} | {cnn['macro_f1']:.4f} |",
        "", "## Per-class (LLM actual vs CNN)", "",
        "| Class | LLM P | LLM R | LLM F1 | CNN P | CNN R | CNN F1 |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        a = llm["per_class"][str(c)]; b = cnn["per_class"][str(c)]
        lines.append(f"| {c} {NAMES[c]} | {a['precision']:.3f} | {a['recall']:.3f} | {a['f1']:.3f} | {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} |")
    lines += ["", "## LLM vs rule agreement", "", "```text", json.dumps(agree, indent=2), "```",
              "", "## LLM confusion matrix", "", "```text", str(np.array(llm["confusion_matrix"])), "```",
              "", "## Predicted distribution", "",
              f"- LLM: {llm['predicted_distribution']}",
              f"- rule: {rule['predicted_distribution']}",
              f"- CNN: {cnn['predicted_distribution']}",
              "", "## LLM vs rule mismatches", ""]
    if len(mism):
        cols = ["case_id", "true_class", "predicted_class", "rule_pred", "wave_knn_pred", "sum_knn_pred", "confidence", "reason"]
        lines += ["```text", mism[cols].head(40).to_string(index=False), "```", f"total mismatches: {len(mism)}"]
    else:
        lines += ["None: LLM matched the deterministic rule on all cases."]
    (OUT / "fulltest_llm_report.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, cm, title in [(axes[0], np.array(llm["confusion_matrix"]), f"LLM actual\nacc={llm['accuracy']:.3f} macroF1={llm['macro_f1']:.3f}"),
                          (axes[1], np.array(cnn["confusion_matrix"]), f"CNN\nacc={cnn['accuracy']:.3f} macroF1={cnn['macro_f1']:.3f}")]:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["0 N", "1 S", "2 V", "3 F"], yticklabels=["0 N", "1 S", "2 V", "3 F"])
        ax.set_title(title, fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.suptitle("Full 20,284-beat test: actual LLM vs CNN", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "fulltest_llm_vs_cnn.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("\n".join(lines[:35]))
    print("saved:", OUT / "evaluation.json", OUT / "fulltest_llm_report.md", OUT / "fulltest_llm_vs_cnn.png")


if __name__ == "__main__":
    main()
