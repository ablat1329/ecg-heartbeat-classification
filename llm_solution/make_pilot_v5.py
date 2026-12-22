#!/usr/bin/env python
"""
Build prompt-v5 artifacts in results_v5/ WITHOUT touching results/ .. results_v4/.

v5 = dual-channel retrieval-augmented prompt:
- Same 160 blind cases / hidden labels as v1-v4.
- Each case gets TWO training-only retrieval blocks:
  1. waveform_retrieval: 11-NN by cosine distance on the raw normalized 187-sample waveform
     (raw waveform shape; training pool only).
  2. summary_retrieval: 11-NN by Euclidean distance on 10 standardized summary features
     (same as v4).
- Same 12 training exemplars / reference tables as v4.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ecg_case_features import extract_features  # noqa: E402
from ecg_case_features_v2 import extract_features_v2  # noqa: E402
from ecg_case_features_v5 import format_case_v5  # noqa: E402

RES_V1 = HERE / "results"
RES_V4 = HERE / "results_v4"
RES_V5 = HERE / "results_v5"
CACHE = HERE.parent / "solution_outputs" / "cache"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def summary_vec(w):
    f = extract_features(w)
    f2 = extract_features_v2(w)
    late = max(0.0, 1.0 - f["energy_share"][0] - f["energy_share"][1])
    return [
        f["energy"], f["sum"], f["width50"], f2["above50_total"], f2["above80_total"],
        f["zero_cross"], f["secondary_peak"][1], f["energy_share"][0], f["energy_share"][1], late,
    ]


def knn_context(nn, Zquery, labels, k=11):
    dists, inds = nn.kneighbors(Zquery, n_neighbors=k)
    d, idx = dists[0], inds[0]
    lab = labels[idx]
    weights = 1.0 / np.maximum(d, 1e-6)
    votes = np.zeros(4)
    for c in range(4):
        votes[c] = weights[lab == c].sum()
    votes = votes / votes.sum()
    top3 = sorted(zip(lab[:3].tolist(), d[:3].tolist()), key=lambda t: t[1])
    top3_txt = ", ".join(f"{NAMES[c]}(d={x:.2f})" for c, x in top3)
    votes_txt = ", ".join(f"{NAMES[c]}={votes[c]:.2f}" for c in range(4))
    line = f"nearest3=[{top3_txt}]; knn11_weighted_votes: {votes_txt}"
    return line, votes, top3_txt, d[:3], idx[:3]


def main():
    RES_V5.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RES_V1 / "ground_truth.csv", RES_V5 / "ground_truth.csv")
    truth = pd.read_csv(RES_V5 / "ground_truth.csv")
    for f in ["train_reference_ranges.json", "train_mean_profiles.json", "fewshot_examples.json", "pilot_manifest.json"]:
        shutil.copy2(RES_V4 / f, RES_V5 / f)

    Xte_all = np.load(CACHE / "mitbih_test_X.npy")
    yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(np.int64)
    Xte = Xte_all[yte_all < 4]
    Xtr_all = np.load(CACHE / "mitbih_train_X.npy")
    ytr_all = np.load(CACHE / "mitbih_train_y.npy").astype(np.int64)
    Xtr = Xtr_all[ytr_all < 4]

    pool = pd.read_csv(HERE / "results_v2" / "train_feature_pool.csv")
    pool = pool.rename(columns={"area": "amp_sum", "zero_cross": "thr_cross", "later_peak_val": "late_peak_val"})
    pool["late"] = (1.0 - pool["early"] - pool["mid"]).clip(lower=0.0)
    FEATS = ["energy", "amp_sum", "width50", "above50", "above80", "thr_cross", "late_peak_val", "early", "mid", "late"]
    pool_labels = pool["class"].astype(int).values
    pool_idx = pool["train_index"].astype(int).values

    # summary retrieval index
    scaler = StandardScaler().fit(pool[FEATS].values)
    Zsum_tr = scaler.transform(pool[FEATS].values)
    nn_summary = NearestNeighbors(n_neighbors=11, metric="euclidean").fit(Zsum_tr)
    # raw-waveform cosine retrieval index
    Rtr = Xtr[pool_idx].astype(np.float64)
    nn_wave = NearestNeighbors(n_neighbors=11, metric="cosine").fit(Rtr)

    cases, hints = [], []
    for r in truth.itertuples():
        idx = int(r.test_filtered_index)
        w = Xte[idx].astype(np.float64)
        sline, svotes, s3, sd, si = knn_context(nn_summary, scaler.transform(np.array([summary_vec(w)])), pool_labels)
        wline, wvotes, w3, wd, wi = knn_context(nn_wave, w.reshape(1, -1), pool_labels)
        block = f"waveform_retrieval: {wline}\n  summary_retrieval: {sline}"
        cases.append(format_case_v5(r.case_id, w, block))
        hints.append({
            "case_id": r.case_id,
            "wave_nearest3": w3, "wave_votes_Normal": round(float(wvotes[0]), 4), "wave_votes_SVEB": round(float(wvotes[1]), 4),
            "wave_votes_VEB": round(float(wvotes[2]), 4), "wave_votes_Fusion": round(float(wvotes[3]), 4),
            "wave_knn_pred": int(np.argmax(wvotes)), "wave_max_vote": round(float(wvotes.max()), 4),
            "wave_margin": round(float(np.sort(wvotes)[-1] - np.sort(wvotes)[-2]), 4),
            "sum_nearest3": s3, "sum_votes_Normal": round(float(svotes[0]), 4), "sum_votes_SVEB": round(float(svotes[1]), 4),
            "sum_votes_VEB": round(float(svotes[2]), 4), "sum_votes_Fusion": round(float(svotes[3]), 4),
            "sum_knn_pred": int(np.argmax(svotes)), "sum_max_vote": round(float(svotes.max()), 4),
            "sum_margin": round(float(np.sort(svotes)[-1] - np.sort(svotes)[-2]), 4),
            "wave_top_train_idx": [int(pool_idx[i]) for i in wi],
        })
    (RES_V5 / "pilot_cases.txt").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    hdf = pd.DataFrame(hints)
    hdf.to_csv(RES_V5 / "retrieval_hints.csv", index=False)
    (RES_V5 / "pilot_manifest.json").write_text(json.dumps({
        "n_cases": len(cases), "n_per_class": 40, "seed": 42,
        "note": "Same 160 blind cases as v1-v4. v5 adds waveform-cosine and summary-feature training-only kNN retrieval lines; no test labels.",
        "waveform_retrieval": {"metric": "cosine", "k": 11, "space": "raw normalized 187 samples"},
        "summary_retrieval": {"metric": "euclidean", "k": 11, "features": FEATS, "standardized": True},
        "training_pool_size": len(pool), "training_pool_source": "official training CSV only",
    }, indent=2), encoding="utf-8")

    y = truth["true_class"].astype(int).values
    print("saved v5 dataset ->", RES_V5)
    for name, col in [("waveform kNN11 (raw187 cosine)", "wave_knn_pred"), ("summary kNN11 (10 features)", "sum_knn_pred")]:
        p = hdf[col].astype(int).values
        print(f"retrieval-only {name}: acc={accuracy_score(y, p):.4f} macroF1={f1_score(y, p, average='macro'):.4f}")
    print("sample case retrieval block:")
    print("\n".join(cases[0].splitlines()[-3:]))


if __name__ == "__main__":
    main()
