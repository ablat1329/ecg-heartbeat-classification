#!/usr/bin/env python
"""
Build the blind LLM pilot dataset from the official test CSV.

- Selects a class-balanced sample from official test rows (4 classes, class 4 excluded).
- Assigns random shuffled case IDs; saves case texts ONLY (no labels in case file).
- Saves ground-truth labels separately in results/ground_truth.csv.
- Saves few-shot examples from the OFFICIAL TRAINING CSV only (with labels) for prompt use.

Usage:
  python make_pilot_dataset.py --n-per-class 40 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
import sys
sys.path.insert(0, str(HERE))
from ecg_case_features import format_case, extract_features

CLASS_NAMES = {0: "Normal", 1: "Supraventricular ectopic (SVEB)", 2: "Ventricular ectopic (VEB)", 3: "Fusion"}


def load_filtered_test():
    cache = PROJECT / "solution_outputs" / "cache"
    X = np.load(cache / "mitbih_test_X.npy")
    y = np.load(cache / "mitbih_test_y.npy").astype(np.int64)
    # need original CSV row index for reproducibility: row order preserved, class4 rows removed
    mask = y < 4
    return X[mask], y[mask]


def load_train():
    cache = PROJECT / "solution_outputs" / "cache"
    X = np.load(cache / "mitbih_train_X.npy")
    y = np.load(cache / "mitbih_train_y.npy").astype(np.int64)
    mask = y < 4
    return X[mask], y[mask]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    Xte, yte = load_filtered_test()
    rng = np.random.RandomState(args.seed)
    picked = []
    for c in range(4):
        idx_c = np.where(yte == c)[0]
        take = min(args.n_per_class, len(idx_c))
        picked.extend(rng.choice(idx_c, size=take, replace=False).tolist())
    picked = np.array(picked)
    rng.shuffle(picked)  # mixed order so case IDs don't reveal class order

    cases = []
    truth = []
    for k, idx in enumerate(picked, 1):
        case_id = f"case_{k:04d}"
        text = format_case(case_id, Xte[idx])
        cases.append(text)
        truth.append({
            "case_id": case_id,
            "test_filtered_index": int(idx),
            "true_class": int(yte[idx]),
            "true_label": CLASS_NAMES[int(yte[idx])],
        })

    # case file contains text only (no labels)
    (out / "pilot_cases.txt").write_text("\n\n".join(cases) + "\n", encoding="utf-8")
    # ground truth saved separately
    pd.DataFrame(truth).to_csv(out / "ground_truth.csv", index=False)
    (out / "pilot_manifest.json").write_text(json.dumps({
        "n_cases": len(cases), "n_per_class": args.n_per_class, "seed": args.seed,
        "class_counts": pd.Series([t["true_class"] for t in truth]).value_counts().sort_index().to_dict(),
    }, indent=2), encoding="utf-8")

    # few-shot examples from official training set (1 per class recommended)
    Xtr, ytr = load_train()
    rng_fs = np.random.RandomState(args.seed + 1)
    fewshot = []
    for c in range(4):
        idx_c = np.where(ytr == c)[0]
        # choose a beat with high peak early (typical) deterministically among a random subset
        idx = int(rng_fs.choice(idx_c))
        fewshot.append({
            "case_id": f"example_class_{c}",
            "true_class": c,
            "label": CLASS_NAMES[c],
            "features_text": format_case(f"example_class_{c}", Xtr[idx]),
            "train_index": idx,
        })
    (out / "fewshot_examples.json").write_text(json.dumps(fewshot, indent=2), encoding="utf-8")
    print(f"[pilot] saved {len(cases)} blind cases -> {out/'pilot_cases.txt'}")
    print("[pilot] class counts:", pd.Series([t['true_class'] for t in truth]).value_counts().sort_index().to_dict())
    print("[pilot] few-shot examples from training set:", len(fewshot))


if __name__ == "__main__":
    main()
