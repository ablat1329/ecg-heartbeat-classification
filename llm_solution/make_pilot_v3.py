#!/usr/bin/env python
"""
Build prompt-v3 artifacts in results_v3/ without touching results/ or results_v2/:
- Same 160 blind cases/ground truth as v1/v2.
- v3 case text with scientifically precise feature names (ecg_case_features_v3).
- 9 scientifically vetted few-shot exemplars from the training CSV (3 Normal incl. wide/high-energy
  Normal-like BBB and low-energy noisy Normal; 2 SVEB; 2 VEB; 2 Fusion) with factual notes.
- Per-class mean condensed profiles and feature reference ranges from training data.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ecg_case_features import extract_features
from ecg_case_features_v3 import format_case_v3

RES_V1 = HERE / "results"
RES_V2 = HERE / "results_v2"
RES_V3 = HERE / "results_v3"
CACHE = HERE.parent / "solution_outputs" / "cache"


def main():
    RES_V3.mkdir(parents=True, exist_ok=True)
    shutil.copy2(RES_V1 / "ground_truth.csv", RES_V3 / "ground_truth.csv")
    truth = pd.read_csv(RES_V3 / "ground_truth.csv")

    Xte_all = np.load(CACHE / "mitbih_test_X.npy")
    yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(np.int64)
    mask_te = yte_all < 4
    Xte = Xte_all[mask_te]
    cases = [format_case_v3(row.case_id, Xte[int(row.test_filtered_index)]) for row in truth.itertuples()]
    (RES_V3 / "pilot_cases.txt").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    (RES_V3 / "pilot_manifest.json").write_text(json.dumps({
        "n_cases": len(cases), "n_per_class": 40, "seed": 42,
        "note": "Same 160 blind cases as v1/v2; v3 feature text (precise names) and v3 prompt.",
    }, indent=2), encoding="utf-8")

    # reuse v2 training feature pool (same 4000/class random sample seed 123)
    fdf = pd.read_csv(RES_V2 / "train_feature_pool.csv")
    Xtr_all = np.load(CACHE / "mitbih_train_X.npy")
    ytr_all = np.load(CACHE / "mitbih_train_y.npy").astype(np.int64)
    Xtr = Xtr_all[ytr_all < 4]

    # per-class reference ranges (same pool) and mean profile25
    names = {0: "0 Normal(AAMI N)", 1: "1 SVEB(AAMI S)", 2: "2 VEB(AAMI V)", 3: "3 Fusion(AAMI F)"}
    ref = {}
    mean_profiles = {}
    for c in range(4):
        sub = fdf[fdf["class"] == c]
        ref[str(c)] = {}
        for col in ["energy", "area", "above50", "above80", "argmax", "zero_cross", "later_peak_val"]:
            q = np.percentile(sub[col], [25, 50, 75])
            ref[str(c)][col] = [round(float(x), 2) for x in q]
        idxs = sub["train_index"].astype(int).values
        profs = []
        for idx in idxs:
            w = np.asarray(Xtr[idx], dtype=np.float64).ravel()
            profs.append(np.interp(np.linspace(0, 186, 25), np.arange(187), w))
        mean_profiles[str(c)] = [round(float(x), 2) for x in np.mean(profs, axis=0)]
    (RES_V3 / "train_reference_ranges.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
    (RES_V3 / "train_mean_profiles.json").write_text(json.dumps(mean_profiles, indent=2), encoding="utf-8")

    def pick(c, cond=None, targets=None):
        sub = fdf[fdf["class"] == c]
        if cond is not None:
            s2 = cond(sub)
            if len(s2) >= 3:
                sub = s2
        score = np.zeros(len(sub))
        for col, pct in targets.items():
            vals = sub[col].values.astype(float)
            ranks = vals.argsort().argsort() / max(1, len(vals) - 1)
            score += (ranks - pct) ** 2
        return sub.iloc[int(np.argmin(score))].to_dict()

    spec = [
        # class, cond, targets, note
        (0, lambda s: s[(s.width50 <= 4) & (s.later_peak_val <= 0.6)],
         {"width50": 0.4, "energy": 0.5, "above50": 0.5},
         "Class 0 typical narrow Normal: modest energy and width, single dominant early QRS"),
        (0, lambda s: s[(s.above50 >= s.above50.quantile(0.85)) & (s.energy >= s.energy.quantile(0.75))],
         {"above50": 0.85, "energy": 0.80, "width50": 0.75},
         "Class 0 wide/high-energy example (AAMI N includes bundle-branch-block beats): wide QRS/high energy alone does NOT mean VEB"),
        (0, lambda s: s[s.zero_cross >= s.zero_cross.quantile(0.65)],
         {"energy": 0.18, "zero_cross": 0.80},
         "Class 0 low-energy noisy Normal variant with small fluctuations — still Normal, not SVEB/VEB"),
        (1, lambda s: s[s.width50 <= 5],
         {"energy": 0.30, "area": 0.30},
         "Class 1 SVEB, lower-energy subtle example: modest energy but abnormal early/mid shape compared with Normal"),
        (1, lambda s: s[s.width50 <= 5],
         {"energy": 0.78, "area": 0.78, "zero_cross": 0.5},
         "Class 1 SVEB, higher-energy example: multiple early/mid components and elevated energy; SVEB can be low- or high-energy"),
        (2, lambda s: s[s.above50 >= s.above50.quantile(0.7)],
         {"above50": 0.85, "energy": 0.80, "width50": 0.8},
         "Class 2 VEB classic wide-complex: high energy, broad early deflection/plateau and many samples above 50% of peak"),
        (2, lambda s: s[s.width50 <= 5],
         {"energy": 0.45, "area": 0.45, "zero_cross": 0.3},
         "Class 2 VEB with narrow global peak (often boundary peak): label is still VEB — use energy/summary morphology, not contiguous width50 alone"),
        (3, lambda s: s[s.later_peak_val >= 0.7],
         {"energy": 0.35, "later_peak_val": 0.8},
         "Class 3 Fusion pattern A: early sharp QRS plus distinct later peak (classic fused appearance)"),
        (3, lambda s: s[s.energy >= s.energy.quantile(0.6)],
         {"energy": 0.75, "mid": 0.75, "argmax": 0.5},
         "Class 3 Fusion pattern B: higher-energy mixed morphology with varied peak timing/mid-beat activity"),
    ]
    fewshot = []
    for k, (c, cond, targets, note) in enumerate(spec, 1):
        row = pick(c, cond, targets)
        idx = int(row["train_index"])
        eid = f"train_example_c{c}_{k}"
        fewshot.append({
            "example_id": eid, "true_class": c,
            "label": ["Normal (AAMI N)", "Supraventricular ectopic (AAMI S)", "Ventricular ectopic (AAMI V)", "Fusion (AAMI F)"][c],
            "note": note, "train_index": idx,
            "features_text": format_case_v3(eid, Xtr[idx]),
        })
    (RES_V3 / "fewshot_examples.json").write_text(json.dumps(fewshot, indent=2), encoding="utf-8")
    print("saved v3 dataset ->", RES_V3)
    print("\nSelected v3 exemplars:")
    for e in fewshot:
        ls = e["features_text"].splitlines()
        print(f"- class {e['true_class']} train_idx={e['train_index']}: {e['note']}")
        print("   ", ls[1].strip())
        print("   ", ls[2].strip())
        print("   ", ls[3].strip()[:180])


if __name__ == "__main__":
    main()
