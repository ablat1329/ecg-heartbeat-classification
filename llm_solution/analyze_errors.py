#!/usr/bin/env python
"""
Error / prompt analysis for the LLM ECG pilot.
Reads results/ground_truth.csv, llm_predictions.csv, fewshot_examples.json and computes
the enriched per-case feature table used in PROMPT_AND_ERROR_ANALYSIS.md.

Usage: python analyze_errors.py
Output: results/error_analysis_enriched.csv + console summary
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RES = HERE / "results"
sys.path.insert(0, str(HERE))
from ecg_case_features import extract_features  # noqa: E402


def main():
    truth = pd.read_csv(RES / "ground_truth.csv")
    pred = pd.read_csv(RES / "llm_predictions.csv")
    df = truth.merge(pred, on="case_id", how="left")
    df["predicted_class"] = df["predicted_class"].astype(int)
    df["correct"] = (df.predicted_class == df.true_class).astype(int)

    cache = PROJECT / "solution_outputs" / "cache"
    X = np.load(cache / "mitbih_test_X.npy")
    y = np.load(cache / "mitbih_test_y.npy").astype(int)
    mask = y < 4
    X, y = X[mask], y[mask]

    feats = []
    for idx in df.test_filtered_index.astype(int):
        f = extract_features(X[idx])
        feats.append({
            "energy": f["energy"], "area": f["sum"], "width50": f["width50"], "width80": f["width80"],
            "argmax": f["argmax"], "zero_cross": f["zero_cross"],
            "early_share": f["energy_share"][0], "mid_share": f["energy_share"][1], "late_share": f["energy_share"][2],
            "later_peak_val": f["secondary_peak"][1],
        })
    df = pd.concat([df, pd.DataFrame(feats)], axis=1)

    print("=== True class distribution of LLM predictions ===")
    tab = pd.crosstab(df.true_class, df.predicted_class, margins=True)
    print(tab)
    print("\n=== LLM confusion matrix (rows true 0..3, cols pred 0..3) ===")
    print(pd.crosstab(df.true_class, df.predicted_class).reindex(index=range(4), columns=range(4), fill_value=0).values.tolist())
    print("\n=== Per-class correct vs wrong feature means ===")
    for c in range(4):
        sub = df[df.true_class == c]
        print(f"class {c}: correct={int(sub.correct.sum())}/{len(sub)}")
        print(sub.groupby("correct")[["energy", "area", "width50", "argmax", "zero_cross", "later_peak_val"]].mean().round(2).to_string())
    print("\n=== Confidence ===")
    print(df.groupby("correct")["confidence"].agg(["mean", "median", "std", "count"]).round(3))
    bins = [0, 0.55, 0.65, 0.75, 0.85, 1.0]
    df["conf_bin"] = pd.cut(df.confidence, bins)
    print(df.groupby("conf_bin", observed=True).agg(n=("correct", "size"), acc=("correct", "mean")).round(3))
    print("\n=== Reason keyword counts ===")
    words = Counter(" ".join(df.reason.fillna("")).lower().split())
    for w in ["narrow", "broad", "wide", "energy", "energy/area", "elevated", "plateau", "normal", "sveb", "veb", "fusion", "example", "matches", "qrs"]:
        print(f"  {w}: {words.get(w, 0)}")
    df.to_csv(RES / "error_analysis_enriched.csv", index=False)
    print("\nsaved", RES / "error_analysis_enriched.csv")


if __name__ == "__main__":
    main()
