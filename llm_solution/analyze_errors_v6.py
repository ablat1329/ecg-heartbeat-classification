#!/usr/bin/env python
"""
Audit of prompt-v6 (waveform-authoritative dual retrieval): compare v6 output to the
deterministic evidence rule, list residual errors, v5 -> v6 transitions, confidence.
Writes results_v6/error_analysis_enriched.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V5 = HERE / "results_v5"
V6 = HERE / "results_v6"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def main():
    base = pd.read_csv(V5 / "error_analysis_enriched.csv")
    base = base.rename(columns={"predicted_class": "predicted_class_v5", "confidence": "confidence_v5", "correct": "correct_v5"})
    p6 = pd.read_csv(V6 / "llm_predictions.csv")
    hints = pd.read_csv(V6 / "retrieval_hints.csv")
    keep = ["case_id", "true_class", "test_filtered_index", "predicted_class_v5", "confidence_v5", "correct_v5",
            "energy", "amp_sum", "width50", "width80", "above50", "above80", "argmax", "thr_cross", "late_peak_val", "early", "mid", "late"]
    d = base[keep].merge(p6[["case_id", "predicted_class", "confidence", "reason"]], on="case_id", how="left")
    d = d.merge(hints[["case_id", "wave_knn_pred", "wave_max_vote", "wave_margin", "sum_knn_pred", "sum_max_vote", "sum_margin"]], on="case_id", how="left")
    d = d[d["predicted_class"].notna()].copy()
    for c in ["predicted_class", "predicted_class_v5", "wave_knn_pred", "sum_knn_pred"]:
        d[c] = d[c].astype(int)
    d["correct"] = (d.predicted_class == d.true_class).astype(int)
    d["correct_v5"] = (d.correct_v5 == 1).astype(int)
    d["wave_correct"] = (d.wave_knn_pred == d.true_class).astype(int)
    d["sum_correct"] = (d.sum_knn_pred == d.true_class).astype(int)

    # deterministic rule
    rescue = (d.wave_max_vote < 0.60) & (d.wave_margin < 0.25) & (d.sum_max_vote >= 0.90)
    d["rule_rescue"] = rescue.astype(int)
    d["rule_pred"] = np.where(rescue, d.sum_knn_pred, d.wave_knn_pred)
    d["rule_correct"] = (d.rule_pred == d.true_class).astype(int)

    print("=== Deterministic rule vs v6 output ===")
    print("rule accuracy:", round(float(d.rule_correct.mean()), 4), "macroF1:", round(float(pd.Series(d.rule_pred).pipe(lambda s: __import__('sklearn.metrics').metrics.f1_score(d.true_class, s, average='macro'))), 4))
    print("v6 accuracy:", round(float(d.correct.mean()), 4))
    print("v6 matches rule:", int((d.predicted_class == d.rule_pred).sum()), "/160")
    mism = d[d.predicted_class != d.rule_pred]
    if len(mism):
        print(mism[["case_id", "true_class", "predicted_class", "rule_pred", "wave_knn_pred", "wave_max_vote", "wave_margin", "sum_knn_pred", "sum_max_vote", "rule_rescue", "rule_correct", "correct", "reason"]].to_string(index=False))
    print("rescue cases:")
    print(d[rescue][["case_id", "true_class", "wave_knn_pred", "wave_max_vote", "wave_margin", "sum_knn_pred", "sum_max_vote", "rule_pred", "predicted_class", "correct"]].to_string(index=False))

    print("\n=== v6 confusion (rows true 0..3, cols pred 0..3) ===")
    print(pd.crosstab(d.true_class, d.predicted_class).reindex(index=range(4), columns=range(4), fill_value=0))
    print("predicted distribution v6:", d.predicted_class.value_counts().sort_index().to_dict())

    print("\n=== v5 -> v6 transitions ===")
    print(pd.crosstab(d.correct_v5, d.correct, rownames=["v5 correct"], colnames=["v6 correct"]))
    fixed = d[(d.correct_v5 == 0) & (d.correct == 1)]
    broken = d[(d.correct_v5 == 1) & (d.correct == 0)]
    print(f"fixed={len(fixed)}, broken={len(broken)}")
    print("fixed cases:", fixed.case_id.tolist())
    print("broken cases:", broken.case_id.tolist())

    print("\n=== Per-class error flow v6 ===")
    for c in range(4):
        s = d[d.true_class == c]
        e = s[s.correct == 0]
        print(f"true {NAMES[c]}: correct {len(s)-len(e)}/40; errors -> " +
              ", ".join(f"{NAMES[int(k)]}:{v}" for k, v in e.predicted_class.value_counts().sort_index().items()))

    print("\n=== Remaining v6 errors ===")
    err = d[d.correct == 0]
    print("n errors:", len(err))
    print(err[["case_id", "true_class", "predicted_class", "wave_knn_pred", "sum_knn_pred", "wave_max_vote", "sum_max_vote", "confidence", "energy", "above50", "width50", "argmax", "late_peak_val", "reason"]].sort_values(["true_class", "predicted_class"]).to_string(index=False))

    print("\n=== Confidence calibration v6 ===")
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
            f"{kw}={txt.count(kw)}" for kw in ["waveform", "summary", "retriev", "vote", "rule", "exception", "fusion", "sveb", "veb"]))

    d.to_csv(V6 / "error_analysis_enriched.csv", index=False)
    print("\nsaved", V6 / "error_analysis_enriched.csv")


if __name__ == "__main__":
    main()
