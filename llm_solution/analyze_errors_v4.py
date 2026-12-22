#!/usr/bin/env python
"""
Audit of prompt-v4 (retrieval-augmented) misclassifications, retrieval agreement,
and v3 -> v4 transitions. Writes results_v4/error_analysis_enriched.csv.

Usage: python analyze_errors_v4.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE / "results_v3"
V4 = HERE / "results_v4"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def main():
    base = pd.read_csv(V3 / "error_analysis_enriched.csv")
    p4 = pd.read_csv(V4 / "llm_predictions.csv")
    hints = pd.read_csv(V4 / "retrieval_hints.csv")
    keep = ["case_id", "true_class", "true_label", "test_filtered_index", "predicted_class", "confidence", "correct",
            "energy", "amp_sum", "width50", "width80", "above50", "above80", "argmax", "thr_cross", "late_peak_val", "early", "mid", "late"]
    d = base[keep].rename(columns={"predicted_class": "predicted_class_v3", "confidence": "confidence_v3", "correct": "correct_v3"})
    d = d.merge(p4[["case_id", "predicted_class", "confidence", "reason"]], on="case_id", how="left")
    d = d.merge(hints[["case_id", "knn_pred", "knn_max_vote", "knn_margin", "nearest3"]], on="case_id", how="left")
    d = d[d["predicted_class"].notna()].copy()
    d["predicted_class"] = d["predicted_class"].astype(int)
    d["predicted_class_v3"] = d["predicted_class_v3"].astype(int)
    d["knn_pred"] = d["knn_pred"].astype(int)
    d["correct"] = (d.predicted_class == d.true_class).astype(int)
    d["correct_v3"] = (d.predicted_class_v3 == d.true_class).astype(int)
    d["knn_correct"] = (d.knn_pred == d.true_class).astype(int)

    print("=== v4 confusion (rows true 0..3, cols pred 0..3) ===")
    print(pd.crosstab(d.true_class, d.predicted_class).reindex(index=range(4), columns=range(4), fill_value=0))
    print("predicted distribution v4:", d.predicted_class.value_counts().sort_index().to_dict())
    print("predicted distribution kNN:", d.knn_pred.value_counts().sort_index().to_dict())

    print("\n=== v3 -> v4 transitions ===")
    print(pd.crosstab(d.correct_v3, d.correct, rownames=["v3 correct"], colnames=["v4 correct"]))
    fixed = d[(d.correct_v3 == 0) & (d.correct == 1)]
    broken = d[(d.correct_v3 == 1) & (d.correct == 0)]
    print(f"fixed={len(fixed)}, broken={len(broken)}")
    print("fixed by true class:", fixed.true_class.value_counts().sort_index().to_dict())
    print("broken by true class:", broken.true_class.value_counts().sort_index().to_dict())
    print("broken transitions (true,pred_v3 -> pred_v4):")
    print(broken.groupby(["true_class", "predicted_class_v3", "predicted_class"]).size().to_string())

    print("\n=== Per-class error flow v4 ===")
    for c in range(4):
        s = d[d.true_class == c]
        e = s[s.correct == 0]
        print(f"true {NAMES[c]}: correct {len(s)-len(e)}/40; errors -> " +
              ", ".join(f"{NAMES[int(k)]}:{v}" for k, v in e.predicted_class.value_counts().sort_index().items()))

    print("\n=== Retrieval agreement / overrides ===")
    same = d.predicted_class == d.knn_pred
    print("same as kNN:", int(same.sum()), "| LLM acc when same:", round(float(d.loc[same, "correct"].mean()), 3))
    print("differs from kNN:", int((~same).sum()), "| LLM acc when differ:", round(float(d.loc[~same, "correct"].mean()), 3) if (~same).any() else None)
    diff = d[~same].copy()
    print("override outcomes: LLM right / kNN wrong =", int(((diff.correct == 1) & (diff.knn_correct == 0)).sum()),
          "| LLM wrong / kNN right =", int(((diff.correct == 0) & (diff.knn_correct == 1)).sum()),
          "| both wrong =", int(((diff.correct == 0) & (diff.knn_correct == 0)).sum()))
    print(diff[["case_id", "true_class", "predicted_class_v3", "predicted_class", "knn_pred", "knn_max_vote", "knn_margin", "confidence", "reason"]].to_string(index=False))

    print("\n=== kNN11 errors on 160 ===")
    print("kNN errors:", int((d.knn_correct == 0).sum()), "/160")
    for c in range(4):
        s = d[d.true_class == c]
        e = s[s.knn_correct == 0]
        print(f"true {NAMES[c]}: kNN errors {len(e)}/40 -> " + ", ".join(f"{NAMES[int(k)]}:{v}" for k, v in e.knn_pred.value_counts().sort_index().items()))
    print("v4 fixes kNN errors:", int(((d.knn_correct == 0) & (d.correct == 1)).sum()), "/", int((d.knn_correct == 0).sum()))
    print("v4 breaks kNN-correct:", int(((d.knn_correct == 1) & (d.correct == 0)).sum()), "/", int((d.knn_correct == 1).sum()))

    cols = ["energy", "amp_sum", "width50", "above50", "above80", "argmax", "thr_cross", "late_peak_val", "mid"]
    print("\n=== Feature means correct vs wrong (v4) ===")
    for c in range(4):
        s = d[d.true_class == c]
        print(f"\nclass {c} {NAMES[c]}: correct={int(s.correct.sum())}/{len(s)}")
        print(s.groupby("correct")[cols].mean().round(2).to_string())

    print("\n=== Fusion predictions v4 ===")
    fp = d[(d.predicted_class == 3) & (d.true_class != 3)]
    tp = d[(d.predicted_class == 3) & (d.true_class == 3)]
    print("Fusion FP:", len(fp), "TP:", len(tp), "FN:", int(((d.true_class == 3) & (d.predicted_class != 3)).sum()))
    print("FP true classes:", fp.groupby("true_class").size().to_dict())
    print("TP/FP means:")
    print(pd.concat([tp[cols].mean().rename("TP"), fp[cols].mean().rename("FP")], axis=1).round(2).to_string())

    print("\n=== Confidence calibration v4 ===")
    bins = [0, 0.55, 0.65, 0.75, 0.85, 1.0]
    d["conf_bin"] = pd.cut(d.confidence, bins, include_lowest=True)
    print(d.groupby("conf_bin", observed=True).agg(n=("correct", "size"), acc=("correct", "mean"), mean_conf=("confidence", "mean")).round(3))
    print(d.groupby("correct").confidence.agg(["mean", "median", "std", "count"]).round(3))
    print("wrong with conf>=0.8:", int(((d.correct == 0) & (d.confidence >= 0.8)).sum()),
          "| >=0.9:", int(((d.correct == 0) & (d.confidence >= 0.9)).sum()))

    print("\n=== Reason keywords (all/errors) ===")
    for label, sub in [("all", d), ("errors", d[d.correct == 0])]:
        txt = " ".join(sub.reason.fillna("").str.lower())
        print(f"{label} n={len(sub)}: " + "; ".join(
            f"{kw}={txt.count(kw)}" for kw in ["retriev", "neighbor", "vote", "knn", "broad", "wide", "narrow", "energy", "hybrid", "fusion", "sveb", "veb", "exemplar", "bbb"]))
    print("\nreason words per true class (errors):")
    for c in range(4):
        e = d[(d.true_class == c) & (d.correct == 0)]
        txt = " ".join(e.reason.fillna("").str.lower())
        print(f"true {NAMES[c]} errors={len(e)}: retrieval={txt.count('retriev')+txt.count('vote')+txt.count('neighbor')}, narrow={txt.count('narrow')}, wide/broad={txt.count('wide')+txt.count('broad')}, energy={txt.count('energy')}, fusion={txt.count('fusion')}")

    d.to_csv(V4 / "error_analysis_enriched.csv", index=False)
    print("\nsaved", V4 / "error_analysis_enriched.csv")


if __name__ == "__main__":
    main()
