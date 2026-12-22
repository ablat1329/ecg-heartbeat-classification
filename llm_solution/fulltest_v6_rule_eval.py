#!/usr/bin/env python
"""
Full 4-class official test set (20,284 beats) evaluation of the v6 deterministic rule
(waveform cosine kNN11 + one summary rescue), plus retrieval-only baselines and CNN.

This does NOT call the LLM; it computes the exact rule that v6 followed 160/160 on the pilot.
Writes results_fulltest_v6/ (new folder; no existing files overwritten).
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
OUT = HERE / "results_fulltest_v6"
CACHE = PROJECT / "solution_outputs" / "cache"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]
CLASSES = [0, 1, 2, 3]
K = 11


def compute(y_true, y_pred):
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
           "weighted_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)),
           "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
           "classification_report": classification_report(y_true, y_pred, labels=CLASSES, target_names=NAMES, zero_division=0),
           "predicted_distribution": {int(c): int((y_pred == c).sum()) for c in CLASSES},
           "per_class": {}}
    for c in CLASSES:
        p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[c], zero_division=0)
        out["per_class"][str(c)] = {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])}
    return out


def knn_votes_from_neighbors(labels, dists):
    w = 1.0 / np.maximum(dists, 1e-6)
    votes = np.zeros((len(labels), 4))
    for c in range(4):
        votes[:, c] = (w * (labels == c)).sum(axis=1)
    votes = votes / votes.sum(axis=1, keepdims=True)
    return votes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Xtr_all = np.load(CACHE / "mitbih_train_X.npy"); ytr_all = np.load(CACHE / "mitbih_train_y.npy").astype(np.int64)
    Xte_all = np.load(CACHE / "mitbih_test_X.npy"); yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(np.int64)
    Xtr = Xtr_all[ytr_all < 4].astype(np.float32); Xte = Xte_all[yte_all < 4].astype(np.float32)
    yte = yte_all[yte_all < 4]
    n = len(Xte)
    pool = pd.read_csv(HERE / "results_v2" / "train_feature_pool.csv")
    pool = pool.rename(columns={"area": "amp_sum", "zero_cross": "thr_cross", "later_peak_val": "late_peak_val"})
    pool["late"] = (1.0 - pool["early"] - pool["mid"]).clip(lower=0.0)
    FEATS = ["energy", "amp_sum", "width50", "above50", "above80", "thr_cross", "late_peak_val", "early", "mid", "late"]
    pool_labels = pool["class"].astype(int).values
    pool_idx = pool["train_index"].astype(int).values
    Rtr = Xtr[pool_idx]  # (10864,187)

    # normalized raw waveforms for cosine distance
    Rtr_n = Rtr / np.maximum(np.linalg.norm(Rtr, axis=1, keepdims=True), 1e-12)
    # summary features
    train_df = pool.rename(columns={})
    mu = pool[FEATS].mean().values; sd = pool[FEATS].std(ddof=0).values
    Ztr = (pool[FEATS].values - mu) / sd
    Ztr_norm2 = (Ztr ** 2).sum(axis=1)

    wave_pred = np.zeros(n, dtype=int); wave_vote = np.zeros((n, 4))
    sum_pred = np.zeros(n, dtype=int); sum_vote = np.zeros((n, 4))
    wave_max = np.zeros(n); wave_margin = np.zeros(n); sum_max = np.zeros(n)

    sys.path.insert(0, str(HERE))
    from ecg_case_features import extract_features
    from ecg_case_features_v2 import extract_features_v2

    chunk = 250
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        Xc = Xte[start:end]
        # raw cosine similarity
        Xc_n = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
        sim = Xc_n @ Rtr_n.T  # cosine similarity
        dist = 1.0 - sim
        part = np.argpartition(dist, K, axis=1)[:, :K]
        d = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(d, axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        d = np.take_along_axis(d, order, axis=1)
        labels = pool_labels[idx]
        v = knn_votes_from_neighbors(labels, d)
        wave_vote[start:end] = v
        wave_pred[start:end] = v.argmax(1)
        wave_max[start:end] = v.max(1)
        sv = np.sort(v, axis=1)
        wave_margin[start:end] = sv[:, -1] - sv[:, -2]

        # summary features for chunk
        rows = []
        for w in Xc:
            f = extract_features(w); f2 = extract_features_v2(w)
            late = max(0.0, 1.0 - f["energy_share"][0] - f["energy_share"][1])
            rows.append([f["energy"], f["sum"], f["width50"], f2["above50_total"], f2["above80_total"],
                         f["zero_cross"], f["secondary_peak"][1], f["energy_share"][0], f["energy_share"][1], late])
        Zc = (np.array(rows) - mu) / sd
        # euclidean squared distances = ||z||^2 + ||ztr||^2 - 2 z ztr^T
        d2 = (Zc ** 2).sum(axis=1, keepdims=True) + Ztr_norm2[None, :] - 2 * (Zc @ Ztr.T)
        d2 = np.maximum(d2, 0.0)
        part = np.argpartition(d2, K, axis=1)[:, :K]
        dd = np.take_along_axis(d2, part, axis=1)
        order = np.argsort(dd, axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        dd = np.sqrt(np.take_along_axis(dd, order, axis=1))
        v = knn_votes_from_neighbors(pool_labels[idx], dd)
        sum_vote[start:end] = v
        sum_pred[start:end] = v.argmax(1)
        sum_max[start:end] = v.max(1)
        if start % 2500 == 0:
            print(f"processed {end}/{n}", flush=True)

    rescue = (wave_max < 0.60) & (wave_margin < 0.25) & (sum_max >= 0.90)
    rule_pred = np.where(rescue, sum_pred, wave_pred)
    print("rescue count:", int(rescue.sum()), "| changed predictions vs wave:", int((rule_pred != wave_pred).sum()))

    # CNN on full filtered test
    sys.path.insert(0, str(PROJECT / "deploy"))
    import inference as inf
    models = inf.load_bundle([inf.DEFAULT_MODELS["full_os10"], inf.DEFAULT_MODELS["full_os15"]])
    cnn_probs = inf.predict_probs(models, Xte)
    cnn_pred = cnn_probs.argmax(1)

    results = {
        "n_beats": int(n),
        "class_counts": {int(c): int((yte == c).sum()) for c in CLASSES},
        "rule_description": "pred = waveform_cosine_knn11 unless (wave_max<0.60 and wave_margin<0.25 and summary_max>=0.90), then summary_knn11",
        "v6_rule": compute(yte, rule_pred),
        "waveform_cosine_knn11": compute(yte, wave_pred),
        "summary_knn11": compute(yte, sum_pred),
        "cnn_ensemble": compute(yte, cnn_pred),
        "agreement_rule_wave": float((rule_pred == wave_pred).mean()),
        "n_rescue": int(rescue.sum()), "n_changed_vs_wave": int((rule_pred != wave_pred).sum()),
    }
    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pred_df = pd.DataFrame({
        "test_filtered_index": np.arange(n, dtype=int),
        "true_class": yte,
        "wave_pred": wave_pred, "wave_max_vote": np.round(wave_max, 4), "wave_margin": np.round(wave_margin, 4),
        "summary_pred": sum_pred, "summary_max_vote": np.round(sum_max, 4),
        "rule_pred": rule_pred, "rescue": rescue.astype(int),
        "cnn_pred": cnn_pred,
    })
    pred_df.to_csv(OUT / "fulltest_predictions.csv", index=False)
    # compact hints with nearest distances and votes for audit
    print("\n=== FULL TEST RESULTS (20,284 filtered 4-class beats) ===")
    for k in ["v6_rule", "waveform_cosine_knn11", "summary_knn11", "cnn_ensemble"]:
        r = results[k]
        print(f"{k:24s} acc={r['accuracy']:.4f} bal_acc={r['balanced_accuracy']:.4f} macroF1={r['macro_f1']:.4f}")
    print("\nper-class F1 / P / R:")
    for k in ["v6_rule", "cnn_ensemble"]:
        print(k, {NAMES[int(c)]: (round(v['f1'], 3), round(v['precision'], 3), round(v['recall'], 3)) for c, v in results[k]["per_class"].items()})
    print("saved:", OUT / "evaluation.json", OUT / "fulltest_predictions.csv")


if __name__ == "__main__":
    main()
