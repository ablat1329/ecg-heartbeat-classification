#!/usr/bin/env python
"""
Scientific audit of prompt-v2 misclassifications + v1->v2 transition analysis.
Writes results_v2/error_analysis_enriched.csv (does not touch results/ or results_v3/).

Usage: python analyze_errors_v2.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
V1 = HERE / "results"
V2 = HERE / "results_v2"
V3 = HERE / "results_v3"
sys.path.insert(0, str(HERE))
from ecg_case_features import extract_features  # noqa: E402
from ecg_case_features_v2 import extract_features_v2  # noqa: E402

NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def main():
    truth = pd.read_csv(V2 / "ground_truth.csv")
    p2 = pd.read_csv(V2 / "llm_predictions.csv")
    p1 = pd.read_csv(V1 / "llm_predictions.csv")
    d = truth.merge(p2, on="case_id", how="left").merge(
        p1[["case_id", "predicted_class", "confidence"]], on="case_id", how="left", suffixes=("", "_v1"))
    d["predicted_class"] = d["predicted_class"].astype(int)
    d["predicted_class_v1"] = d["predicted_class_v1"].astype(int)
    d["correct"] = (d.predicted_class == d.true_class).astype(int)
    d["correct_v1"] = (d.predicted_class_v1 == d.true_class).astype(int)

    cache = PROJECT / "solution_outputs" / "cache"
    X = np.load(cache / "mitbih_test_X.npy")
    y = np.load(cache / "mitbih_test_y.npy").astype(int)
    X = X[y < 4]
    rows = []
    for r in d.itertuples():
        idx = int(r.test_filtered_index)
        f = extract_features(X[idx])
        f2 = extract_features_v2(X[idx])
        rows.append({
            "energy": f["energy"], "amp_sum": f["sum"], "width50": f["width50"], "width80": f["width80"],
            "above50": f2["above50_total"], "above80": f2["above80_total"],
            "argmax": f["argmax"], "zero_cross": f["zero_cross"], "thr_cross": f["zero_cross"],
            "late_peak_val": f["secondary_peak"][1], "late_peak_idx": f["secondary_peak"][0],
            "early": f["energy_share"][0], "mid": f["energy_share"][1], "late": f["energy_share"][2],
        })
    d = pd.concat([d.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    print("=== v2 confusion (rows true 0..3, cols pred 0..3) ===")
    print(pd.crosstab(d.true_class, d.predicted_class).reindex(index=range(4), columns=range(4), fill_value=0))
    print("predicted distribution:", d.predicted_class.value_counts().sort_index().to_dict())

    print("\n=== v1 -> v2 transitions ===")
    print(pd.crosstab(d.correct_v1, d.correct, rownames=["v1 correct"], colnames=["v2 correct"]))
    fixed = d[(d.correct_v1 == 0) & (d.correct == 1)]
    broken = d[(d.correct_v1 == 1) & (d.correct == 0)]
    print(f"fixed (wrong->right)={len(fixed)}, broken (right->wrong)={len(broken)}")
    print("fixed by true class:", fixed.true_class.value_counts().sort_index().to_dict())
    print("broken by true class:", broken.true_class.value_counts().sort_index().to_dict())
    print("broken transitions (true,pred_v1 -> pred_v2):")
    print(broken.groupby(["true_class", "predicted_class_v1", "predicted_class"]).size().to_string())
    print("fixed transitions (true,pred_v1 -> pred_v2):")
    print(fixed.groupby(["true_class", "predicted_class_v1", "predicted_class"]).size().to_string())

    print("\n=== Per-class error flow v2 ===")
    for c in range(4):
        s = d[d.true_class == c]
        e = s[s.correct == 0]
        print(f"true {NAMES[c]}: correct {len(s)-len(e)}/40; errors -> " +
              ", ".join(f"{NAMES[int(k)]}:{v}" for k, v in e.predicted_class.value_counts().sort_index().items()))

    print("\n=== Feature means (correct vs wrong) in v2 ===")
    cols = ["energy", "amp_sum", "width50", "above50", "above80", "argmax", "thr_cross", "late_peak_val", "mid"]
    for c in range(4):
        s = d[d.true_class == c]
        g = s.groupby("correct")[cols].mean().round(2)
        print(f"\nclass {c} {NAMES[c]}: correct={int(s.correct.sum())}/{len(s)}")
        print(g.to_string())

    print("\n=== Over-called Fusion: predicted 3 but true != 3 ===")
    fp = d[(d.predicted_class == 3) & (d.true_class != 3)]
    tp = d[(d.predicted_class == 3) & (d.true_class == 3)]
    print("Fusion FP:", len(fp), "TP:", len(tp), "FN:", int(((d.true_class == 3) & (d.predicted_class != 3)).sum()))
    print(fp.groupby("true_class").size().to_dict())
    print("reason keyword share in Fusion FP:")
    reasons = fp.reason.fillna("").str.lower()
    for kw in ["later peak", "two", "early", "late", "hybrid", "mixed", "distinct", "second", "exemplar", "example"]:
        print(f"  {kw}: {int(reasons.str.contains(kw, regex=False).sum())}/{len(fp)}")
    print("sample Fusion FP reasons:")
    for r in fp[["case_id", "true_class", "confidence", "reason", "energy", "late_peak_val", "above50"]].head(12).itertuples(index=False):
        print(f"  {r.case_id} true={NAMES[r.true_class]} conf={r.confidence} E={r.energy:.1f} late={r.late_peak_val:.2f} ab50={r.above50} | {r.reason}")
    print("Fusion TP vs FP feature means:")
    print(pd.concat([tp[cols].mean().rename("TP"), fp[cols].mean().rename("FP")], axis=1).round(2).to_string())

    print("\n=== Class 0 wide/high-energy (scientific AAMI-N concern) ===")
    c0 = d[d.true_class == 0]
    print("class 0 n=", len(c0))
    print("class 0 above50 >= 30:", int((c0.above50 >= 30).sum()), "| >=50:", int((c0.above50 >= 50).sum()),
          "| width50 >= 15:", int((c0.width50 >= 15).sum()), "| energy >= 20:", int((c0.energy >= 20).sum()))
    wide0 = c0[c0.above50 >= 30]
    print("wide class-0 predictions:", wide0.predicted_class.value_counts().sort_index().to_dict(),
          "accuracy:", round(float(wide0.correct.mean()), 2) if len(wide0) else None)
    for r in wide0[["case_id", "predicted_class", "correct", "confidence", "above50", "width50", "energy", "reason"]].head(10).itertuples(index=False):
        print(f"  {r.case_id} pred={NAMES[r.predicted_class]} ok={r.correct} b50={r.above50} w50={r.width50} E={r.energy:.1f} | {r.reason}")

    print("\n=== Class 0 errors predicted VEB: features ===")
    c0v = d[(d.true_class == 0) & (d.predicted_class == 2)]
    print(c0v[["case_id", "confidence", "above50", "width50", "energy", "argmax", "reason"]].to_string(index=False))

    print("\n=== Class 2 VEB errors to Normal/SVEB: features ===")
    c2e = d[(d.true_class == 2) & (d.predicted_class.isin([0, 1]))]
    print(c2e[["case_id", "predicted_class", "confidence", "above50", "width50", "energy", "argmax", "reason"]].to_string(index=False))

    print("\n=== Confidence calibration v2 ===")
    bins = [0, 0.55, 0.65, 0.75, 0.85, 1.0]
    d["conf_bin"] = pd.cut(d.confidence, bins, include_lowest=True)
    print(d.groupby("conf_bin", observed=True).agg(n=("correct", "size"), acc=("correct", "mean"), mean_conf=("confidence", "mean")).round(3))
    print(d.groupby("correct").confidence.agg(["mean", "median", "std", "count"]).round(3))
    print("wrong with conf>=0.8:", int(((d.correct == 0) & (d.confidence >= 0.8)).sum()),
          "| >=0.9:", int(((d.correct == 0) & (d.confidence >= 0.9)).sum()))

    print("\n=== Reason keywords (all / errors) ===")
    for label, sub in [("all", d), ("errors", d[d.correct == 0])]:
        txt = " ".join(sub.reason.fillna("").str.lower())
        print(label, "n=", len(sub))
        for kw in ["narrow", "wide", "broad", "energy", "area", "later", "two", "peak", "mixed", "hybrid",
                   "normal", "sveb", "veb", "fusion", "exemplar", "example", "wide/high", "bundle", "bbb", "noisy"]:
            print(f"  {kw}: {txt.count(kw)}", end=";")
        print()

    print("\n=== v2 reason words per true class (errors) ===")
    for c in range(4):
        e = d[(d.true_class == c) & (d.correct == 0)]
        txt = " ".join(e.reason.fillna("").str.lower())
        print(f"true {NAMES[c]} errors={len(e)}: narrow={txt.count('narrow')}, wide/broad={txt.count('wide')+txt.count('broad')}, "
              f"energy/area={txt.count('energy')+txt.count('area')}, later/two={txt.count('later')+txt.count('two')}, fusion={txt.count('fusion')}")

    d.to_csv(V2 / "error_analysis_enriched.csv", index=False)
    print("\nsaved", V2 / "error_analysis_enriched.csv")


if __name__ == "__main__":
    main()
