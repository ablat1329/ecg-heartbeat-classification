#!/usr/bin/env python
"""
Build prompt-v4 artifacts in results_v4/ WITHOUT touching results/, results_v2/, results_v3/.

v4 = retrieval-augmented prompt:
- Same 160 blind cases / ground truth as v1-v3.
- Precise v3 feature text + training-only kNN retrieval line per case
  (3 nearest training neighbors + distance-weighted 11-NN class votes; 10 standardized features).
- 12 vetted training exemplars (4 Normal, 3 SVEB, 3 VEB, 2 Fusion), adding targeted
  boundary examples for Normal/SVEB, wide SVEB, early+late VEB, and a later-dominant Fusion.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ecg_case_features import extract_features  # noqa: E402
from ecg_case_features_v2 import extract_features_v2  # noqa: E402
from ecg_case_features_v3 import format_case_v3  # noqa: E402
from ecg_case_features_v4 import format_case_v4  # noqa: E402

RES_V1 = HERE / "results"
RES_V3 = HERE / "results_v3"
RES_V4 = HERE / "results_v4"
CACHE = HERE.parent / "solution_outputs" / "cache"
NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def case_feature_vec(w):
    f = extract_features(w)
    f2 = extract_features_v2(w)
    late = max(0.0, 1.0 - f["energy_share"][0] - f["energy_share"][1])
    return [
        f["energy"], f["sum"], f["width50"], f2["above50_total"], f2["above80_total"],
        f["zero_cross"], f["secondary_peak"][1], f["energy_share"][0], f["energy_share"][1], late,
    ]


def main():
    RES_V4.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RES_V1 / "ground_truth.csv", RES_V4 / "ground_truth.csv")
    truth = pd.read_csv(RES_V4 / "ground_truth.csv")

    # training reference ranges / mean profiles are identical to v3 (same training pool)
    shutil.copy2(RES_V3 / "train_reference_ranges.json", RES_V4 / "train_reference_ranges.json")
    shutil.copy2(RES_V3 / "train_mean_profiles.json", RES_V4 / "train_mean_profiles.json")

    Xte_all = np.load(CACHE / "mitbih_test_X.npy")
    yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(np.int64)
    Xte = Xte_all[yte_all < 4]

    Xtr_all = np.load(CACHE / "mitbih_train_X.npy")
    ytr_all = np.load(CACHE / "mitbih_train_y.npy").astype(np.int64)
    Xtr = Xtr_all[ytr_all < 4]

    # training feature pool from v2 (4000/class sample, seed 123)
    pool = pd.read_csv(HERE / "results_v2" / "train_feature_pool.csv")
    pool = pool.rename(columns={"area": "amp_sum", "zero_cross": "thr_cross", "later_peak_val": "late_peak_val"})
    pool["late"] = (1.0 - pool["early"] - pool["mid"]).clip(lower=0.0)
    FEATS = ["energy", "amp_sum", "width50", "above50", "above80", "thr_cross", "late_peak_val", "early", "mid", "late"]
    Ztr = StandardScaler().fit(pool[FEATS].values)
    nn = NearestNeighbors(n_neighbors=11, metric="euclidean").fit(Ztr.transform(pool[FEATS].values))
    pool_labels = pool["class"].astype(int).values
    pool_idx = pool["train_index"].astype(int).values

    # ---- static exemplars (12), selected from the training pool by train_index
    # Indices were selected from training-only candidates by feature-profile conditions:
    #   c0_4 moderate/high-energy multi-peaked Normal (energy 22.8, above50 26, width50 3)
    #   c1_6 wide/high-energy aberrated SVEB (energy 37.2, above50 56, width50 48)
    #   c2_9 early-peak+late-wave VEB (energy 12.3, above50 10, width50 7, argmax 0, late 0.89)
    #   c3_11 later-dominant high-energy Fusion (energy 26.5, above50 43, argmax 80)
    exemplars = [
        (51877, 0, "Class 0 typical narrow Normal: modest energy, single dominant QRS"),
        (15052, 0, "Class 0 wide/high-energy AAMI-N (bundle-branch-block) beat: wide QRS/high energy alone does NOT mean VEB"),
        (34423, 0, "Class 0 low-energy noisy Normal variant with small fluctuations - still Normal, not SVEB/VEB"),
        (54559, 0, "Class 0 moderate/high-energy multi-peaked Normal: energy/above50 can overlap high-energy SVEB; still Normal when morphology is structured - do not call SVEB from energy/multiple peaks alone"),
        (74593, 1, "Class 1 SVEB, lower-energy subtle example: modest energy but abnormal early/mid shape compared with Normal"),
        (73269, 1, "Class 1 SVEB, higher-energy narrow example: multiple early/mid components and elevated energy; SVEB can be low- or high-energy"),
        (74455, 1, "Class 1 wide/high-energy aberrated SVEB (AAMI S includes aberrated atrial premature beats): broad complex can mimic VEB; label is SVEB"),
        (74948, 2, "Class 2 VEB classic wide-complex: high energy, broad early deflection/plateau and many samples above 50% of peak"),
        (76962, 2, "Class 2 VEB with narrow global peak: label is still VEB - use energy/summary morphology, not contiguous width50 alone"),
        (77621, 2, "Class 2 VEB with early sharp peak plus distinct later wave (not Fusion): broad abnormal early/plateau component; do not call Fusion from two peaks alone"),
        (80564, 3, "Class 3 Fusion pattern A: early sharp QRS plus distinct later peak"),
        (80868, 3, "Class 3 Fusion pattern B: higher-energy broad multi-component Fusion with later dominant peak (~sample 80); shows Fusion is not only early-peak+late-peak"),
    ]
    pool_set = set(pool_idx.tolist())
    for idx, c, note in exemplars:
        if idx not in pool_set:
            raise RuntimeError(f"exemplar train_index {idx} not in training pool")
        if int(pool.loc[pool.train_index == idx, "class"].iloc[0]) != c:
            raise RuntimeError(f"class mismatch for exemplar {idx}")
    fewshot = []
    for k, (idx, c, note) in enumerate(exemplars, 1):
        eid = f"train_example_c{c}_{k:02d}"
        fewshot.append({
            "example_id": eid, "true_class": c, "label": NAMES[c], "note": note,
            "train_index": int(idx),
            "features_text": format_case_v3(eid, Xtr[int(idx)]),
        })
    (RES_V4 / "fewshot_examples.json").write_text(json.dumps(fewshot, indent=2), encoding="utf-8")

    # ---- retrieval hints + case text for the 160 test cases
    cases = []
    hints = []
    for row in truth.itertuples():
        idx = int(row.test_filtered_index)
        w = Xte[idx]
        vec = np.array(case_feature_vec(w), dtype=float)
        dists, inds = nn.kneighbors(Ztr.transform(vec.reshape(1, -1)))
        dists, inds = dists[0], inds[0]
        labels = pool_labels[inds]
        weights = 1.0 / np.maximum(dists, 1e-6)
        votes = np.zeros(4)
        for c in range(4):
            votes[c] = weights[labels == c].sum()
        votes = votes / votes.sum()
        top3 = sorted(zip(labels[:3].tolist(), dists[:3].tolist()), key=lambda t: t[1])
        top3_txt = ", ".join(f"{NAMES[c]}(d={d:.2f})" for c, d in top3)
        votes_txt = ", ".join(f"{NAMES[c]}={votes[c]:.2f}" for c in range(4))
        rline = f"training_retrieval: nearest3=[{top3_txt}]; knn11_weighted_votes: {votes_txt}"
        cases.append(format_case_v4(row.case_id, w, rline))
        hints.append({
            "case_id": row.case_id,
            "nearest3": top3_txt,
            "votes_Normal": round(float(votes[0]), 4), "votes_SVEB": round(float(votes[1]), 4),
            "votes_VEB": round(float(votes[2]), 4), "votes_Fusion": round(float(votes[3]), 4),
            "knn_pred": int(np.argmax(votes)),
            "knn_max_vote": round(float(votes.max()), 4),
            "knn_margin": round(float(np.sort(votes)[-1] - np.sort(votes)[-2]), 4),
            "retrieval_line": rline,
        })
    (RES_V4 / "pilot_cases.txt").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    pd.DataFrame(hints).to_csv(RES_V4 / "retrieval_hints.csv", index=False)
    (RES_V4 / "pilot_manifest.json").write_text(json.dumps({
        "n_cases": len(cases), "n_per_class": 40, "seed": 42,
        "note": "Same 160 blind cases as v1-v3. v4 adds training-only kNN retrieval lines and 12 exemplars; no test labels used in features.",
        "retrieval_features": FEATS, "retrieval_k": 11, "retrieval_training_pool": len(pool),
        "retrieval_pool_source": "results_v2/train_feature_pool.csv (official training CSV only)",
    }, indent=2), encoding="utf-8")

    # retrieval-only baseline for reference (computed on the hidden labels; audit metric, not shown to LLM)
    knn_pred = np.array([h["knn_pred"] for h in hints])
    y = truth["true_class"].astype(int).values
    from sklearn.metrics import accuracy_score, f1_score
    print("saved v4 dataset ->", RES_V4)
    print(f"retrieval-only kNN11 on 160 blind beats: acc={accuracy_score(y, knn_pred):.4f} macroF1={f1_score(y, knn_pred, average='macro'):.4f}")
    print("sample case tail:")
    print(cases[0].splitlines()[-1])
    print("\nSelected v4 exemplars:")
    for e in fewshot:
        ls = e["features_text"].splitlines()
        print(f"- class {e['true_class']} train_idx={e['train_index']}: {e['note']}")
        print("   ", ls[1].strip())
        print("   ", ls[2].strip())


if __name__ == "__main__":
    main()
