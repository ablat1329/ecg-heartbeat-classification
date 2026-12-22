#!/usr/bin/env python
"""
Audit of prompt-v5 (dual retrieval) misclassifications, channel agreements/overrides,
and v4 -> v5 transitions. Writes results_v5/error_analysis_enriched.csv.

Usage: python analyze_errors_v5.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V4 = HERE / "results_v4"
V5 = HERE / "results_v5"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def main():
    base = pd.read_csv(V4 / "error_analysis_enriched.csv")
    base = base.rename(columns={"predicted_class": "predicted_class_v4", "confidence": "confidence_v4", "correct": "correct_v4"})
    p5 = pd.read_csv(V5 / "llm_predictions.csv")
    hints = pd.read_csv(V5 / "retrieval_hints.csv")
    keep = ["case_id", "true_class", "test_filtered_index", "predicted_class_v4", "confidence_v4", "correct_v4", "knn_pred", "knn_max_vote", "knn_margin",
            "energy", "amp_sum", "width50", "width80", "above50", "above80", "argmax", "thr_cross", "late_peak_val", "early", "mid", "late", "reason"]
    base = base[keep].rename(columns={"reason": "reason_v4"})
    hcols = ["case_id", "wave_knn_pred", "wave_max_vote", "wave_margin", "sum_knn_pred", "sum_max_vote", "sum_margin", "wave_nearest3", "sum_nearest3"]
    d = base.merge(p5[["case_id", "predicted_class", "confidence", "reason"]], on="case_id", how="left").merge(hints[hcols], on="case_id", how="left")
    d = d[d["predicted_class"].notna()].copy()
    for c in ["predicted_class", "predicted_class_v4", "wave_knn_pred", "sum_knn_pred", "knn_pred"]:
        d[c] = d[c].astype(int)
    d["correct"] = (d.predicted_class == d.true_class).astype(int)
    d["correct_v4"] = (d.correct_v4 == 1).astype(int)
    d["wave_correct"] = (d.wave_knn_pred == d.true_class).astype(int)
    d["sum_correct"] = (d.sum_knn_pred == d.true_class).astype(int)

    print("=== v5 confusion (rows true 0..3, cols pred 0..3) ===")
    print(pd.crosstab(d.true_class, d.predicted_class).reindex(index=range(4), columns=range(4), fill_value=0))
    print("predicted distribution v5:", d.predicted_class.value_counts().sort_index().to_dict())
    print("predicted distribution wave:", d.wave_knn_pred.value_counts().sort_index().to_dict())
    print("predicted distribution summary:", d.sum_knn_pred.value_counts().sort_index().to_dict())

    print("\n=== v4 -> v5 transitions ===")
    print(pd.crosstab(d.correct_v4, d.correct, rownames=["v4 correct"], colnames=["v5 correct"]))
    fixed = d[(d.correct_v4 == 0) & (d.correct == 1)]
    broken = d[(d.correct_v4 == 1) & (d.correct == 0)]
    print(f"fixed={len(fixed)}, broken={len(broken)}")
    print("fixed by true class:", fixed.true_class.value_counts().sort_index().to_dict())
    print("broken by true class:", broken.true_class.value_counts().sort_index().to_dict())

    print("\n=== Per-class error flow v5 ===")
    for c in range(4):
        s = d[d.true_class == c]
        e = s[s.correct == 0]
        print(f"true {NAMES[c]}: correct {len(s)-len(e)}/40; errors -> " +
              ", ".join(f"{NAMES[int(k)]}:{v}" for k, v in e.predicted_class.value_counts().sort_index().items()))

    print("\n=== Agreement with waveform retrieval ===")
    same_w = d.predicted_class == d.wave_knn_pred
    print("same as wave:", int(same_w.sum()), "acc", round(float(d.loc[same_w, "correct"].mean()), 3))
    print("diff from wave:", int((~same_w).sum()), "acc", round(float(d.loc[~same_w, "correct"].mean()), 3) if (~same_w).any() else None)
    diff = d[~same_w].copy()
    print("override outcomes: LLM right/wave wrong =", int(((diff.correct == 1) & (diff.wave_correct == 0)).sum()),
          "| LLM wrong/wave right =", int(((diff.correct == 0) & (diff.wave_correct == 1)).sum()),
          "| both wrong =", int(((diff.correct == 0) & (diff.wave_correct == 0)).sum()))
    print(diff[["case_id", "true_class", "predicted_class_v4", "predicted_class", "wave_knn_pred", "wave_max_vote", "wave_margin", "sum_knn_pred", "sum_max_vote", "confidence", "reason"]].to_string(index=False))

    print("\n=== Channel conflict cases (wave != summary) ===")
    conf = d[d.wave_knn_pred != d.sum_knn_pred]
    print("n conflicts:", len(conf), "wave right:", int(conf.wave_correct.sum()), "summary right:", int(conf.sum_correct.sum()))
    print("v5 right on conflicts:", int(conf.correct.sum()), "/", len(conf), "| v5 matching wave on conflicts:", int((conf.predicted_class == conf.wave_knn_pred).sum()))
    print(conf[["case_id", "true_class", "predicted_class", "wave_knn_pred", "wave_max_vote", "sum_knn_pred", "sum_max_vote", "wave_correct", "sum_correct", "correct"]].to_string(index=False))

    print("\n=== Remaining v5 errors ===")
    err = d[d.correct == 0]
    print("n errors:", len(err))
    print(err[["case_id", "true_class", "predicted_class", "wave_knn_pred", "sum_knn_pred", "wave_max_vote", "sum_max_vote", "confidence", "energy", "above50", "width50", "argmax", "late_peak_val", "reason"]].sort_values(["true_class", "predicted_class"]).to_string(index=False))

    cols = ["energy", "amp_sum", "width50", "above50", "above80", "argmax", "thr_cross", "late_peak_val", "mid"]
    print("\n=== Feature means correct vs wrong (v5) ===")
    for c in range(4):
        s = d[d.true_class == c]
        print(f"\nclass {c} {NAMES[c]}: correct={int(s.correct.sum())}/{len(s)}")
        print(s.groupby("correct")[cols].mean().round(2).to_string())

    print("\n=== Confidence calibration v5 ===")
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
            f"{kw}={txt.count(kw)}" for kw in ["waveform", "summary", "retriev", "neighbor", "vote", "broad", "wide", "narrow", "energy", "hybrid", "fusion", "sveb", "veb", "exemplar", "bbb"]))

    d.to_csv(V5 / "error_analysis_enriched.csv", index=False)
    print("\nsaved", V5 / "error_analysis_enriched.csv")


if __name__ == "__main__":
    main()
