#!/usr/bin/env python
"""
Build full 4-class test set (20,284 beats) data for a real LLM run of the v6 rule:
- retrieval hints (waveform cosine kNN11 + summary kNN11, training pool only)
- case texts with precise features + dual retrieval lines
- ground truth, manifest
Writes to results_fulltest_v6_llm/ (does not touch results_fulltest_v6 or earlier dirs).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ecg_case_features import extract_features  # noqa: E402
from ecg_case_features_v2 import extract_features_v2  # noqa: E402
from ecg_case_features_v5 import format_case_v5  # noqa: E402

PROJECT = HERE.parent
CACHE = PROJECT / "solution_outputs" / "cache"
OUT = HERE / "results_fulltest_v6_llm"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]
K = 11


def summary_vec(w):
    f = extract_features(w); f2 = extract_features_v2(w)
    late = max(0.0, 1.0 - f["energy_share"][0] - f["energy_share"][1])
    return [f["energy"], f["sum"], f["width50"], f2["above50_total"], f2["above80_total"],
            f["zero_cross"], f["secondary_peak"][1], f["energy_share"][0], f["energy_share"][1], late]


def votes_from_neighbors(labels, dists):
    w = 1.0 / np.maximum(dists, 1e-6)
    votes = np.zeros(4)
    for c in range(4):
        votes[c] = w[labels == c].sum()
    return votes / votes.sum()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Xtr_all = np.load(CACHE / "mitbih_train_X.npy"); ytr_all = np.load(CACHE / "mitbih_train_y.npy").astype(np.int64)
    Xte_all = np.load(CACHE / "mitbih_test_X.npy"); yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(np.int64)
    Xtr = Xtr_all[ytr_all < 4].astype(np.float64); Xte = Xte_all[yte_all < 4].astype(np.float64)
    yte = yte_all[yte_all < 4]
    n = len(Xte)

    pool = pd.read_csv(HERE / "results_v2" / "train_feature_pool.csv")
    pool = pool.rename(columns={"area": "amp_sum", "zero_cross": "thr_cross", "later_peak_val": "late_peak_val"})
    pool["late"] = (1.0 - pool["early"] - pool["mid"]).clip(lower=0.0)
    FEATS = ["energy", "amp_sum", "width50", "above50", "above80", "thr_cross", "late_peak_val", "early", "mid", "late"]
    pool_labels = pool["class"].astype(int).values
    pool_idx = pool["train_index"].astype(int).values
    Rtr = Xtr[pool_idx]
    Rtr_n = Rtr / np.maximum(np.linalg.norm(Rtr, axis=1, keepdims=True), 1e-12)
    mu = pool[FEATS].mean().values; sd = pool[FEATS].std(ddof=0).values
    Ztr = (pool[FEATS].values - mu) / sd
    Ztr_n2 = (Ztr ** 2).sum(axis=1)

    hints, cases, gt = [], [], []
    chunk = 200
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        Xc = Xte[start:end]
        # raw waveform cosine kNN
        Xc_n = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
        dist = 1.0 - (Xc_n @ Rtr_n.T)
        part = np.argpartition(dist, K, axis=1)[:, :K]
        d = np.take_along_axis(dist, part, axis=1)
        order = np.argsort(d, axis=1)
        idx = np.take_along_axis(part, order, axis=1)
        d = np.take_along_axis(d, order, axis=1)
        lab = pool_labels[idx]
        # summary features
        rows = np.array([summary_vec(w) for w in Xc], dtype=float)
        Zc = (rows - mu) / sd
        d2 = np.maximum((Zc ** 2).sum(axis=1, keepdims=True) + Ztr_n2[None, :] - 2 * (Zc @ Ztr.T), 0.0)
        apart = np.argpartition(d2, K, axis=1)[:, :K]
        dd = np.take_along_axis(d2, apart, axis=1)
        aorder = np.argsort(dd, axis=1)
        aidx = np.take_along_axis(apart, aorder, axis=1)
        dd = np.sqrt(np.take_along_axis(dd, aorder, axis=1))
        slab = pool_labels[aidx]
        for j in range(end - start):
            g = start + j
            cid = f"case_f{g:05d}"
            wv = votes_from_neighbors(lab[j], d[j])
            sv = votes_from_neighbors(slab[j], dd[j])
            wtop = int(wv.argmax()); stop = int(sv.argmax())
            wmax = float(wv.max()); smax = float(sv.max())
            wmargin = float(np.sort(wv)[-1] - np.sort(wv)[-2]); smargin = float(np.sort(sv)[-1] - np.sort(sv)[-2])
            rescue = (wmax < 0.60) and (wmargin < 0.25) and (smax >= 0.90)
            rule_pred = stop if rescue else wtop
            wtop3 = sorted(zip(lab[j][:3].tolist(), d[j][:3].tolist()), key=lambda t: t[1])
            stop3 = sorted(zip(slab[j][:3].tolist(), dd[j][:3].tolist()), key=lambda t: t[1])
            wline = ("waveform_retrieval: nearest3=[" + ", ".join(f"{NAMES[c]}(d={x:.2f})" for c, x in wtop3) +
                     "]; knn11_weighted_votes: " + ", ".join(f"{NAMES[c]}={wv[c]:.2f}" for c in range(4)))
            sline = ("summary_retrieval: nearest3=[" + ", ".join(f"{NAMES[c]}(d={x:.2f})" for c, x in stop3) +
                     "]; knn11_weighted_votes: " + ", ".join(f"{NAMES[c]}={sv[c]:.2f}" for c in range(4)))
            cases.append(format_case_v5(cid, Xc[j], wline + "\n  " + sline))
            hints.append({
                "case_id": cid, "test_filtered_index": g,
                "wave_knn_pred": wtop, **{f"wave_vote_{NAMES[c]}": round(float(wv[c]), 4) for c in range(4)},
                "wave_max_vote": round(wmax, 4), "wave_margin": round(wmargin, 4),
                "sum_knn_pred": stop, **{f"sum_vote_{NAMES[c]}": round(float(sv[c]), 4) for c in range(4)},
                "sum_max_vote": round(smax, 4), "sum_margin": round(smargin, 4),
                "rescue": int(rescue), "rule_pred": int(rule_pred),
            })
            gt.append({"case_id": cid, "test_filtered_index": g, "true_class": int(yte[g]), "true_label": NAMES[int(yte[g])]})
        print(f"built {end}/{n}", flush=True)

    (OUT / "pilot_cases.txt").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    hdf = pd.DataFrame(hints); gdf = pd.DataFrame(gt)
    hdf.to_csv(OUT / "retrieval_hints.csv", index=False)
    gdf.to_csv(OUT / "ground_truth.csv", index=False)
    (OUT / "pilot_manifest.json").write_text(json.dumps({
        "n_cases": n, "case_id_prefix": "case_f", "scope": "full 4-class official test (y<4)",
        "waveform_retrieval": "11-NN cosine, raw normalized 187 samples, training pool 10,864",
        "summary_retrieval": "11-NN Euclidean, 10 standardized features, same pool",
        "rule": "wave_top unless wave_max<0.60 & wave_margin<0.25 & sum_max>=0.90 -> sum_top",
    }, indent=2), encoding="utf-8")
    y = gdf.true_class.values
    for name, col in [("rule", "rule_pred"), ("wave", "wave_knn_pred"), ("summary", "sum_knn_pred")]:
        p = hdf[col].values
        print(f"{name}: acc={accuracy_score(y,p):.4f} macroF1={f1_score(y,p,average='macro'):.4f}")
    print("saved", OUT, "| cases file MB:", round((OUT/'pilot_cases.txt').stat().st_size/1e6, 1))


if __name__ == "__main__":
    main()
