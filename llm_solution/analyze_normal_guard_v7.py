#!/usr/bin/env python
"""
Offline analysis for the proposed v7 Normal-guard rule.

NO LLM CALLS. Uses the saved actual v6 full-test LLM predictions and retrieval hints
(20,284 official test beats), applies the proposed guard, and writes offline-only
artifacts to results_v7_offline/. Does not create/modify results_v7 or any existing run.

Usage: python analyze_normal_guard_v7.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
V6_LLM = HERE / "results_fulltest_v6_llm"
OUT = HERE / "results_v7_offline"
CACHE = PROJECT / "solution_outputs" / "cache"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]
CLASSES = [0, 1, 2, 3]


def compute(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
           "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
           "predicted_distribution": {int(c): int((np.asarray(y_pred) == c).sum()) for c in CLASSES},
           "n_normal_errors": int(((y_true == 0) & (y_pred != 0)).sum()),
           "normal_recall": float((np.asarray(y_pred)[y_true == 0] == 0).mean()),
           "per_class": {}}
    for c in CLASSES:
        p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[c], zero_division=0)
        out["per_class"][str(c)] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gt = pd.read_csv(V6_LLM / "ground_truth.csv")
    pred = pd.read_csv(V6_LLM / "llm_predictions.csv")
    hints = pd.read_csv(V6_LLM / "retrieval_hints.csv")
    d = gt.merge(pred, on="case_id", how="left").merge(hints, on=["case_id", "test_filtered_index"], how="left")
    d = d[d["predicted_class"].notna()].copy()
    for c in ["predicted_class", "true_class", "wave_knn_pred", "sum_knn_pred", "rule_pred"]:
        d[c] = d[c].astype(int)
    y = d["true_class"].values
    base = d["predicted_class"].values.copy()

    summary = {"note": "OFFLINE-ONLY projection from saved v6 LLM full-test predictions; NO v7 LLM calls made.",
               "n_beats": int(len(d)), "base_v6_actual_llm": compute(y, base),
               "guard_definition": "if v6_pred != 0 and summary_retrieval top == 0 and wave_max_vote < threshold -> predict Normal (0)",
               "thresholds": {}}
    variants = {}
    for t in [0.75, 0.80, 0.85]:
        p = base.copy()
        mask = (p != 0) & (d["sum_knn_pred"].values == 0) & (d["wave_max_vote"].values < t)
        p[mask] = 0
        summary["thresholds"][f"{t:.2f}"] = {"n_changed": int(mask.sum()), **compute(y, p)}
        variants[t] = p
    (OUT / "v7_offline_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # save row-level predictions for recommended threshold 0.80
    rec = variants[0.80]
    d_out = d[["case_id", "test_filtered_index", "true_class", "predicted_class", "confidence", "wave_knn_pred", "wave_max_vote", "wave_margin", "sum_knn_pred", "sum_max_vote"]].copy()
    d_out["v7_guard_080_pred"] = rec
    d_out["changed_by_guard"] = (d_out["v7_guard_080_pred"].values != base).astype(int)
    d_out.to_csv(OUT / "v7_offline_predictions.csv", index=False)

    # Normal-error relationship analysis
    n0 = d[d["true_class"] == 0].copy()
    n0["v6_pred"] = base[d["true_class"].values == 0]
    fp = n0[n0["v6_pred"] != 0]
    rel = {"true_normal_total": int(len(n0)), "normal_errors": int(len(fp)),
           "normal_error_rate": float(len(fp) / len(n0)),
           "errors_by_pred": {int(c): int((fp["v6_pred"] == c).sum()) for c in [1, 2, 3]},
           "by_predicted_class": {}}
    for pc in [1, 2, 3]:
        s = fp[fp["v6_pred"] == pc]
        rel["by_predicted_class"][NAMES[pc]] = {
            "n": int(len(s)),
            "wave_knn_pred_dist": {int(k): int(v) for k, v in s["wave_knn_pred"].value_counts().sort_index().items()},
            "sum_knn_pred_dist": {int(k): int(v) for k, v in s["sum_knn_pred"].value_counts().sort_index().items()},
            "both_channels_agree_with_pred": float(((s["wave_knn_pred"] == pc) & (s["sum_knn_pred"] == pc)).mean()),
            "wave_max_mean": float(s["wave_max_vote"].mean()), "wave_max_median": float(s["wave_max_vote"].median()),
            "sum_max_mean": float(s["sum_max_vote"].mean()), "sum_max_median": float(s["sum_max_vote"].median()),
            "rescue_triggered": int(s["rescue"].sum()),
        }
    # feature means for Normal correct vs Normal error groups (recompute features)
    sys.path.insert(0, str(HERE))
    from ecg_case_features import extract_features
    from ecg_case_features_v2 import extract_features_v2
    Xte_all = np.load(CACHE / "mitbih_test_X.npy")
    yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(int)
    Xf = Xte_all[yte_all < 4]
    n0_idx = n0["test_filtered_index"].astype(int).values
    feats = []
    for idx in n0_idx:
        w = Xf[idx]; f = extract_features(w); f2 = extract_features_v2(w)
        feats.append([f["energy"], f["sum"], f["width50"], f2["above50_total"], f2["above80_total"],
                      f["argmax"], f["zero_cross"], f["secondary_peak"][1], f["energy_share"][0], f["energy_share"][1]])
    fdf = pd.DataFrame(feats, columns=["energy", "amp_sum", "width50", "above50", "above80", "argmax", "thr_cross", "late_peak", "early", "mid"])
    fdf["group"] = "Normal_correct"
    fdf.loc[(n0["v6_pred"].values == 1), "group"] = "Normal_to_SVEB"
    fdf.loc[(n0["v6_pred"].values == 2), "group"] = "Normal_to_VEB"
    fdf.loc[(n0["v6_pred"].values == 3), "group"] = "Normal_to_Fusion"
    means = fdf.groupby("group").mean().round(2)
    means.to_csv(OUT / "normal_error_feature_means.csv")
    rel["feature_means"] = json.loads(means.to_json(orient="index"))
    (OUT / "normal_error_relationship.json").write_text(json.dumps(rel, indent=2), encoding="utf-8")

    print("v6 actual LLM: acc=%.4f bal=%.4f macroF1=%.4f Nerrors=%d" % (
        summary["base_v6_actual_llm"]["accuracy"], summary["base_v6_actual_llm"]["balanced_accuracy"],
        summary["base_v6_actual_llm"]["macro_f1"], summary["base_v6_actual_llm"]["n_normal_errors"]))
    for t in ["0.75", "0.80", "0.85"]:
        r = summary["thresholds"][t]
        print("guard wave<%.2f: changed=%d acc=%.4f bal=%.4f macroF1=%.4f Nerrors=%d" % (
            float(t), r["n_changed"], r["accuracy"], r["balanced_accuracy"], r["macro_f1"], r["n_normal_errors"]))
    print("Normal error relationship: N errors =", rel["normal_errors"], "rate =", round(rel["normal_error_rate"], 4), "by pred =", rel["errors_by_pred"])
    print("saved", OUT)


if __name__ == "__main__":
    main()
