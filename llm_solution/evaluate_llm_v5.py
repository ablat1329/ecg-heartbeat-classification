#!/usr/bin/env python
"""Evaluate prompt-v5 (dual-retrieval) predictions vs v1-v4, retrieval baselines, and CNN.

Writes results_v5/evaluation.json, report.md, evaluation_merged.csv, v1..v5_vs_baselines.png.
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
V1, V2, V3, V4, V5 = [HERE / f"results{s}" for s in ["", "_v2", "_v3", "_v4", "_v5"]]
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


def load_run(folder):
    truth = pd.read_csv(V5 / "ground_truth.csv")
    pred = pd.read_csv(folder / "llm_predictions.csv")
    d = truth.merge(pred, on="case_id", how="left")
    d = d[d["predicted_class"].notna()].copy()
    d["predicted_class"] = d["predicted_class"].astype(int)
    y = d["true_class"].astype(int).values
    return d, compute(y, d["predicted_class"].values)


def conf_stats(d):
    corr = (d["predicted_class"].astype(int).values == d["true_class"].astype(int).values).astype(int)
    return {
        "mean_conf_correct": float(d.loc[corr == 1, "confidence"].mean()) if (corr == 1).any() else None,
        "mean_conf_wrong": float(d.loc[corr == 0, "confidence"].mean()) if (corr == 0).any() else None,
        "n_wrong_conf_ge_0.8": int(((corr == 0) & (d["confidence"] >= 0.8)).sum()),
        "n_wrong_conf_ge_0.9": int(((corr == 0) & (d["confidence"] >= 0.9)).sum()),
        "accuracy_conf_gt_0.75": float(corr[d["confidence"].values > 0.75].mean()) if (d["confidence"] > 0.75).any() else None,
    }


def main():
    d5, v5 = load_run(V5)
    d4, v4 = load_run(V4)
    d3, v3 = load_run(V3)
    d2, v2 = load_run(V2)
    d1, v1 = load_run(V1)
    truth = pd.read_csv(V5 / "ground_truth.csv")

    hints = pd.read_csv(V5 / "retrieval_hints.csv")
    d5 = d5.merge(hints, on="case_id", how="left")
    y = d5["true_class"].astype(int).values
    wave = compute(y, d5["wave_knn_pred"].astype(int).values)
    summ = compute(y, d5["sum_knn_pred"].astype(int).values)

    pred = d5["predicted_class"].astype(int).values
    wav = d5["wave_knn_pred"].astype(int).values
    sm = d5["sum_knn_pred"].astype(int).values
    same_w = pred == wav
    agree = {
        "vs_waveform_knn": {
            "n_same": int(same_w.sum()), "agreement_rate": float(same_w.mean()),
            "acc_when_same": float((pred[same_w] == y[same_w]).mean()) if same_w.any() else None,
            "n_diff": int((~same_w).sum()),
            "acc_when_diff": float((pred[~same_w] == y[~same_w]).mean()) if (~same_w).any() else None,
            "llm_right_wave_wrong": int(((pred != wav) & (pred == y) & (wav != y)).sum()),
            "llm_wrong_wave_right": int(((pred != wav) & (pred != y) & (wav == y)).sum()),
        },
        "wave_and_summary_conflicts": int((wav != sm).sum()),
        "wave_right_in_conflicts": int(((wav == y) & (wav != sm)).sum()),
        "summary_right_in_conflicts": int(((sm == y) & (wav != sm)).sum()),
        "llm_right_in_conflicts": int(((pred == y) & (wav != sm)).sum()),
    }

    sys.path.insert(0, str(PROJECT / "deploy"))
    import inference as inf
    cache = PROJECT / "solution_outputs" / "cache"
    X_all = np.load(cache / "mitbih_test_X.npy")
    y_all = np.load(cache / "mitbih_test_y.npy").astype(int)
    Xf = X_all[y_all < 4]
    idx = d5["test_filtered_index"].astype(int).values
    models = inf.load_bundle([inf.DEFAULT_MODELS["full_os10"], inf.DEFAULT_MODELS["full_os15"]])
    probs = inf.predict_probs(models, Xf[idx])
    cnn = compute(y, probs.argmax(1))

    summary = {
        "n_cases": int(len(truth)), "n_valid_predictions": int(len(d5)),
        "llm_v5_dual_retrieval": v5, "llm_v4": v4, "llm_v3": v3, "llm_v2": v2, "llm_v1": v1,
        "retrieval_waveform_knn11": wave, "retrieval_summary_knn11": summ,
        "cnn_ensemble_same_beats": cnn, "v5_agreement": agree,
        "v5_confidence_stats": conf_stats(d5),
        "run_summary_v5": json.loads((V5 / "run_summary.json").read_text()) if (V5 / "run_summary.json").exists() else None,
    }
    (V5 / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    d5.assign(correct=(pred == y).astype(int)).to_csv(V5 / "evaluation_merged.csv", index=False)

    lines = [
        "# Prompt-v5 (dual-retrieval) LLM ECG pilot - evaluation report", "",
        f"- Blind cases: {len(truth)}; valid v5 predictions: {len(d5)}",
        "- Same 160 case IDs / hidden labels as v1-v4. Model: `opencode-go/deepseek-v4.1-flash`.", "",
        "## Headline comparison (same 160 balanced blind beats)", "",
        "| Method | Accuracy | Balanced accuracy | Macro-F1 |", "|---|---:|---:|---:|",
        f"| **LLM prompt v5 (waveform + summary retrieval)** | **{v5['accuracy']:.4f}** | **{v5['balanced_accuracy']:.4f}** | **{v5['macro_f1']:.4f}** |",
        f"| Retrieval-only waveform kNN11 (raw187 cosine) | {wave['accuracy']:.4f} | {wave['balanced_accuracy']:.4f} | {wave['macro_f1']:.4f} |",
        f"| Retrieval-only summary kNN11 | {summ['accuracy']:.4f} | {summ['balanced_accuracy']:.4f} | {summ['macro_f1']:.4f} |",
        f"| CNN ensemble (same beats) | {cnn['accuracy']:.4f} | {cnn['balanced_accuracy']:.4f} | {cnn['macro_f1']:.4f} |",
        f"| LLM prompt v4 (summary retrieval only) | {v4['accuracy']:.4f} | {v4['balanced_accuracy']:.4f} | {v4['macro_f1']:.4f} |",
        f"| LLM prompt v3 (text-only) | {v3['accuracy']:.4f} | {v3['balanced_accuracy']:.4f} | {v3['macro_f1']:.4f} |",
        f"| LLM prompt v2 | {v2['accuracy']:.4f} | {v2['balanced_accuracy']:.4f} | {v2['macro_f1']:.4f} |",
        f"| LLM prompt v1 | {v1['accuracy']:.4f} | {v1['balanced_accuracy']:.4f} | {v1['macro_f1']:.4f} |",
        "", "## Per-class F1 (v5 vs waveform kNN vs v4 vs CNN)", "",
        "| Class | v5 F1 | wave kNN F1 | summary kNN F1 | v4 F1 | CNN F1 | v5 precision | v5 recall |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CLASSES:
        a = v5["per_class"][str(c)]; w = wave["per_class"][str(c)]; s = summ["per_class"][str(c)]; b = v4["per_class"][str(c)]; cc = cnn["per_class"][str(c)]
        lines.append(f"| {c} {NAMES[c]} | {a['f1']:.3f} | {w['f1']:.3f} | {s['f1']:.3f} | {b['f1']:.3f} | {cc['f1']:.3f} | {a['precision']:.3f} | {a['recall']:.3f} |")
    lines += [
        "", "## Predicted class distribution (true = 40 each)", "",
        f"- v1: {d1['predicted_class'].value_counts().sort_index().to_dict()}",
        f"- v2: {d2['predicted_class'].value_counts().sort_index().to_dict()}",
        f"- v3: {d3['predicted_class'].value_counts().sort_index().to_dict()}",
        f"- v4: {d4['predicted_class'].value_counts().sort_index().to_dict()}",
        f"- v5: {d5['predicted_class'].value_counts().sort_index().to_dict()}",
        f"- waveform kNN11: {pd.Series(wav).value_counts().sort_index().to_dict()}",
        f"- summary kNN11: {pd.Series(sm).value_counts().sort_index().to_dict()}",
        "", "## Confusion matrices (rows true 0..3, cols pred 0..3)", "",
        "v4:", "```text", str(np.array(v4["confusion_matrix"])), "```",
        "v5:", "```text", str(np.array(v5["confusion_matrix"])), "```",
        "waveform kNN11:", "```text", str(np.array(wave["confusion_matrix"])), "```",
        "CNN:", "```text", str(np.array(cnn["confusion_matrix"])), "```",
        "", "## v5 vs retrieval channels", "", "```text", json.dumps(agree, indent=2), "```", "",
        "## v5 classification report", "", "```text", v5["classification_report"].strip(), "```",
        "", "## Confidence stats v5", "", "```text", json.dumps(conf_stats(d5), indent=2), "```", "",
    ]
    (V5 / "report.md").write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, axes = plt.subplots(1, 4, figsize=(22, 5), gridspec_kw={"width_ratios": [1, 1, 1.35, 1.2]})
    for ax, cm, title, m in [(axes[0], np.array(v4["confusion_matrix"]), "v4 summary retrieval", v4),
                             (axes[1], np.array(v5["confusion_matrix"]), "v5 dual retrieval", v5)]:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["0 N", "1 S", "2 V", "3 F"], yticklabels=["0 N", "1 S", "2 V", "3 F"])
        ax.set_title(f"LLM {title}\nacc={m['accuracy']:.3f}, macroF1={m['macro_f1']:.3f}", fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    x = np.arange(4); w = 0.20
    axes[2].bar(x - 1.5 * w, [v3["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"v3 ({v3['macro_f1']:.3f})", color="#8E44AD")
    axes[2].bar(x - 0.5 * w, [v4["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"v4 ({v4['macro_f1']:.3f})", color="#16A085")
    axes[2].bar(x + 0.5 * w, [v5["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"v5 ({v5['macro_f1']:.3f})", color="#C0392B")
    axes[2].bar(x + 1.5 * w, [cnn["per_class"][str(c)]["f1"] for c in CLASSES], w, label=f"CNN ({cnn['macro_f1']:.3f})", color="#2471A3")
    axes[2].set_xticks(x); axes[2].set_xticklabels([f"{c} {NAMES[c]}" for c in CLASSES], fontsize=8)
    axes[2].set_ylim(0, 1.05); axes[2].set_ylabel("F1"); axes[2].set_title("Per-class F1 on same 160 blind beats")
    axes[2].legend(fontsize=7, ncol=2); axes[2].grid(axis="y", alpha=0.3)
    labels = ["v1", "v2", "v3", "v4", "v5", "wave\nkNN", "sum\nkNN", "CNN"]
    accs = [v1["accuracy"], v2["accuracy"], v3["accuracy"], v4["accuracy"], v5["accuracy"], wave["accuracy"], summ["accuracy"], cnn["accuracy"]]
    f1s = [v1["macro_f1"], v2["macro_f1"], v3["macro_f1"], v4["macro_f1"], v5["macro_f1"], wave["macro_f1"], summ["macro_f1"], cnn["macro_f1"]]
    xx = np.arange(len(labels)); ww = 0.38
    axes[3].bar(xx - ww / 2, accs, ww, label="Accuracy", color="#2471A3")
    axes[3].bar(xx + ww / 2, f1s, ww, label="Macro-F1", color="#E67E22")
    axes[3].set_xticks(xx); axes[3].set_xticklabels(labels, fontsize=7)
    axes[3].set_ylim(0, 1.05); axes[3].set_title("Headline metrics"); axes[3].legend(fontsize=8); axes[3].grid(axis="y", alpha=0.3)
    plt.suptitle("Prompt v5 (dual retrieval) vs v4 vs retrieval baselines vs CNN - same 160 blind beats", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(V5 / "v1_to_v5_vs_baselines.png", dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("\n".join(lines[:39]))
    print("saved:", V5 / "report.md", V5 / "evaluation.json", V5 / "v1_to_v5_vs_baselines.png")


if __name__ == "__main__":
    main()
