#!/usr/bin/env python
"""
Build prompt-v2 artifacts in results_v2/ WITHOUT touching results/:
- Same 160 blind cases (same case IDs / test rows / ground truth as v1).
- Regenerates case text with v2 features.
- Selects 8 diverse few-shot exemplars (2/class) from the official TRAINING CSV only.
- Computes training reference ranges (median, IQR) for key features.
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
from ecg_case_features_v2 import format_case_v2

RES_V1 = HERE / "results"
RES_V2 = HERE / "results_v2"
CACHE = HERE.parent / "solution_outputs" / "cache"


def main():
    RES_V2.mkdir(parents=True, exist_ok=True)
    # same ground truth / manifest as v1 (copy, preserving v1)
    shutil.copy2(RES_V1 / "ground_truth.csv", RES_V2 / "ground_truth.csv")
    truth = pd.read_csv(RES_V2 / "ground_truth.csv")

    Xte_all = np.load(CACHE / "mitbih_test_X.npy")
    yte_all = np.load(CACHE / "mitbih_test_y.npy").astype(np.int64)
    mask_te = yte_all < 4
    Xte = Xte_all[mask_te]

    cases = []
    for row in truth.itertuples():
        cases.append(format_case_v2(row.case_id, Xte[int(row.test_filtered_index)]))
    (RES_V2 / "pilot_cases.txt").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    (RES_V2 / "pilot_manifest.json").write_text(json.dumps({
        "n_cases": len(cases), "n_per_class": 40, "seed": 42,
        "note": "Same 160 blind cases as v1 (results/), regenerated with v2 features.",
    }, indent=2), encoding="utf-8")

    # ---- training features on a random sample for reference stats + fewshot selection
    Xtr_all = np.load(CACHE / "mitbih_train_X.npy")
    ytr_all = np.load(CACHE / "mitbih_train_y.npy").astype(np.int64)
    mask_tr = ytr_all < 4
    Xtr, ytr = Xtr_all[mask_tr], ytr_all[mask_tr]
    rng = np.random.RandomState(123)

    rows = []
    # sample up to 4000 per class for feature stats / exemplar candidate pool
    for c in range(4):
        idx_c = np.where(ytr == c)[0]
        sel = rng.choice(idx_c, size=min(4000, len(idx_c)), replace=False)
        for idx in sel:
            f = extract_features(Xtr[idx])
            mx = Xtr[idx].max()
            rows.append({
                "train_index": int(idx), "class": int(c),
                "energy": f["energy"], "area": f["sum"], "width50": f["width50"],
                "above50": int(np.sum(Xtr[idx] >= 0.5 * mx)) if mx > 0 else 0,
                "above80": int(np.sum(Xtr[idx] >= 0.8 * mx)) if mx > 0 else 0,
                "argmax": f["argmax"], "zero_cross": f["zero_cross"],
                "later_peak_val": f["secondary_peak"][1],
                "early": f["energy_share"][0], "mid": f["energy_share"][1],
            })
    fdf = pd.DataFrame(rows)
    fdf.to_csv(RES_V2 / "train_feature_pool.csv", index=False)

    # reference ranges per class (median [q25-q75]) for compact prompt table
    ref = {}
    for c in range(4):
        sub = fdf[fdf["class"] == c]
        ref[str(c)] = {}
        for col in ["energy", "area", "above50", "above80", "argmax", "zero_cross", "later_peak_val"]:
            q = np.percentile(sub[col], [25, 50, 75])
            ref[str(c)][col] = [round(float(x), 2) for x in q]
    (RES_V2 / "train_reference_ranges.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")

    # ---- select diverse exemplars (2 per class) from candidate pool
    # Criteria (percentile-targeted within class, deterministic nearest to target feature vector):
    # class0: (low energy, higher zero crossings) noisy normal; (higher energy) typical normal
    # class1: (lower energy) subtle SVEB; (higher energy) obvious SVEB
    # class2: (high above50/energy) wide VEB; (low above50, moderate energy) narrow-peak VEB
    # class3: (low energy, late peak high) fusion A; (higher energy, mid energy) fusion B
    def pick(c, cond=None, targets=None, desc=""):
        sub = fdf[fdf["class"] == c]
        if cond is not None:
            sub = cond(sub)
        if len(sub) == 0:
            sub = fdf[fdf["class"] == c]
        # normalize each target feature by IQR to compare percentile roughly
        score = np.zeros(len(sub))
        for col, target_pct in targets.items():
            vals = sub[col].values.astype(float)
            ranks = vals.argsort().argsort() / max(1, len(vals) - 1)
            score += (ranks - target_pct) ** 2
        row = sub.iloc[int(np.argmin(score))]
        return row.to_dict(), desc

    selections = []
    # class 0
    r0a = pick(0, cond=lambda s: s[s["zero_cross"] >= s["zero_cross"].quantile(0.6)],
               targets={"energy": 0.20, "area": 0.20, "zero_cross": 0.80},
               desc="low-energy Normal variant with mild multi-peak/noisy baseline — still Normal (do not call SVEB/VEB on minor fluctuations)")
    r0b = pick(0, targets={"energy": 0.65, "area": 0.65, "above50": 0.65}, desc="typical Normal with stronger R-peak/T-wave energy")
    # class 1
    r1a = pick(1, cond=lambda s: s[s["width50"] <= 5], targets={"energy": 0.30, "area": 0.30},
               desc="lower-energy, subtle SVEB overlapping Normal (abnormal early/mid shape despite modest energy)")
    r1b = pick(1, cond=lambda s: s[s["width50"] <= 5], targets={"energy": 0.80, "area": 0.80},
               desc="higher-energy SVEB: narrow QRS spike with elevated multiple early/mid components; not every SVEB has high energy")
    # class 2
    r2a = pick(2, cond=lambda s: s[s["width50"] >= 5], targets={"above50": 0.80, "energy": 0.80},
               desc="wide-complex VEB: many samples above 50%/80% peak, large energy/area and broad early deflection")
    r2b = pick(2, cond=lambda s: s[s["width50"] <= 5], targets={"energy": 0.45, "area": 0.45, "later_peak_val": 0.5},
               desc="VEB whose global peak is narrow/early (contiguous width small) but total energy/area and abnormal plateau still favor VEB — width50 alone can mislead")
    # class 3
    r3a = pick(3, targets={"energy": 0.35, "later_peak_val": 0.80}, desc="Fusion pattern A: early sharp QRS plus distinct later peak (like the classic fused beat)")
    r3b = pick(3, targets={"energy": 0.80, "mid": 0.80, "argmax": 0.60}, desc="Fusion pattern B: higher-energy mixture with different peak timing/mid-beat activity")

    fewshot = []
    for ex_letter, (row, desc) in zip("abcdefgh", [r0a, r0b, r1a, r1b, r2a, r2b, r3a, r3b]):
        c = int(row["class"])
        idx = int(row["train_index"])
        fewshot.append({
            "example_id": f"train_example_{c}_{ex_letter}",
            "true_class": c,
            "label": ["Normal", "Supraventricular ectopic (SVEB)", "Ventricular ectopic (VEB)", "Fusion"][c],
            "note": desc,
            "train_index": idx,
            "features_text": format_case_v2(f"train_example_{c}_{ex_letter}", Xtr[idx]),
        })
    (RES_V2 / "fewshot_examples.json").write_text(json.dumps(fewshot, indent=2), encoding="utf-8")
    print("saved v2 dataset ->", RES_V2)
    print("\nSelected few-shot exemplars:")
    for e in fewshot:
        first = e["features_text"].splitlines()
        print(f"- class {e['true_class']} train_idx={e['train_index']}: {e['note']}")
        print("   ", first[1].strip())
        print("   ", first[2].strip()[:180])


if __name__ == "__main__":
    main()
