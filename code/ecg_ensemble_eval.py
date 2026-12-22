#!/usr/bin/env python
"""
Evaluate an ensemble of ecg_deep_solution.py checkpoints.

Usage:
  python ecg_ensemble_eval.py --checkpoints runs/a/model.pt runs/b/model.pt --tag ens1 --eval-test
  python ecg_ensemble_eval.py --checkpoints ... --tag ens1 --tune-multipliers --eval-test

The validation split is recreated exactly as in ecg_deep_solution.py (same val_frac/seed/classes
stored in each checkpoint). Class-probability multipliers (if requested) are tuned ONLY on the
validation split by coordinate search, then applied unchanged to the test set.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ecg_deep_solution import (  # noqa: E402
    Preprocessor,
    build_model,
    compute_metrics,
    load_datasets,
    predict_probs,
    save_plots,
)

PROJECT_ROOT = HERE.parent


def load_model_and_prep(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pmeta = ckpt["preprocess"]
    prep = Preprocessor(
        align=pmeta.get("align", "none"),
        r0_window=pmeta.get("r0_window", 45),
        channels=pmeta.get("channels", "raw"),
        scale_mode=pmeta.get("scale_mode", "raw"),
        center=pmeta.get("center", 93),
    )
    if pmeta.get("global_mean") is not None:
        prep.mean_ = np.array(pmeta["global_mean"], dtype=np.float32).reshape(1, -1, 1)
        prep.std_ = np.array(pmeta["global_std"], dtype=np.float32).reshape(1, -1, 1)
    model = build_model(ckpt["arch"], ckpt["in_ch"], ckpt["n_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return ckpt, prep, model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "solution_outputs" / "ensemble")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--tune-multipliers", action="store_true")
    ap.add_argument("--save-predictions", action="store_true", help="with --eval-test: write per-beat ensemble predictions CSV")
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    out_dir = args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = PROJECT_ROOT / "solution_outputs" / "cache"

    models = []
    include_class4 = None
    classes = None
    for ck in args.checkpoints:
        ckpt, prep, model = load_model_and_prep(ck)
        models.append((ckpt, prep, model))
        if include_class4 is None:
            include_class4 = len(ckpt["classes"]) == 5
            classes = list(ckpt["classes"])
        print(f"[load] {ck.name if hasattr(ck,'name') else ck} arch={ckpt['arch']} preprocess={ckpt['preprocess'].get('align')}/{ckpt['preprocess'].get('channels')}/{ckpt['preprocess'].get('scale_mode')}")

    X_train_full, y_train_full, X_test, y_test = load_datasets(PROJECT_ROOT / "data", include_class4, cache_dir)
    X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
        X_train_full, y_train_full, test_size=args.val_frac, random_state=args.seed, stratify=y_train_full
    )
    y_va = y_va.astype(np.int64)
    y_test = y_test.astype(np.int64)

    val_probs_list = []
    for ckpt, prep, model in models:
        Xv = torch.from_numpy(prep.transform(X_va_raw))
        val_probs_list.append(predict_probs(model, Xv, args.batch_size))
    val_probs = np.mean(val_probs_list, axis=0)
    base_metrics = compute_metrics(y_va, val_probs, classes)
    print(f"[val] ensemble macroF1={base_metrics['macro_f1']:.4f} acc={base_metrics['accuracy']:.4f} bal_acc={base_metrics['balanced_accuracy']:.4f}")

    mult = np.ones(len(classes), dtype=np.float32)
    if args.tune_multipliers:
        grid = np.round(np.arange(0.50, 2.01, 0.05), 2)
        best = f1_score(y_va, val_probs.argmax(1), labels=classes, average="macro", zero_division=0)
        for _ in range(4):
            improved = False
            for ci in range(1, len(classes)):  # fix class 0 multiplier to 1 (scale invariance)
                best_val = mult[ci]
                for g in grid:
                    cand = mult.copy()
                    cand[ci] = g
                    pred = (val_probs * cand).argmax(1)
                    s = f1_score(y_va, pred, labels=classes, average="macro", zero_division=0)
                    if s > best + 1e-6:
                        best = s
                        best_val = g
                        improved = True
                mult[ci] = best_val
            if not improved:
                break
        print(f"[tune] multipliers={np.round(mult,3).tolist()} val macroF1={best:.4f}")
        tuned_metrics = compute_metrics(y_va, val_probs * mult, classes)
        print(f"[val tuned] macroF1={tuned_metrics['macro_f1']:.4f} acc={tuned_metrics['accuracy']:.4f} bal_acc={tuned_metrics['balanced_accuracy']:.4f}")
        (out_dir / "multipliers.json").write_text(json.dumps({"multipliers": mult.tolist()}, indent=2), encoding="utf-8")
    else:
        tuned_metrics = None

    metrics = {
        "checkpoints": [str(c) for c in args.checkpoints],
        "val_base": base_metrics,
        "val_tuned": tuned_metrics,
        "multipliers": mult.tolist(),
    }

    if args.eval_test:
        test_probs_list = []
        for ckpt, prep, model in models:
            Xt = torch.from_numpy(prep.transform(X_test))
            test_probs_list.append(predict_probs(model, Xt, args.batch_size))
        test_probs = np.mean(test_probs_list, axis=0)
        metrics["test_base"] = compute_metrics(y_test, test_probs, classes)
        print(f"[test base] macroF1={metrics['test_base']['macro_f1']:.4f} acc={metrics['test_base']['accuracy']:.4f} bal_acc={metrics['test_base']['balanced_accuracy']:.4f}")
        if args.tune_multipliers:
            metrics["test_tuned"] = compute_metrics(y_test, test_probs * mult, classes)
            print(f"[test tuned] macroF1={metrics['test_tuned']['macro_f1']:.4f} acc={metrics['test_tuned']['accuracy']:.4f} bal_acc={metrics['test_tuned']['balanced_accuracy']:.4f}")
        if args.save_predictions:
            chosen_probs = test_probs * mult if args.tune_multipliers else test_probs
            preds = chosen_probs.argmax(axis=1)
            out = pd.DataFrame({
                "row_index": np.arange(len(preds)),
                "true_class": y_test,
                "predicted_class": preds,
                "correct": (preds == y_test).astype(int),
            })
            for j, c in enumerate(classes):
                out[f"prob_class_{c}"] = chosen_probs[:, j]
            pred_path = out_dir / "predictions.csv"
            out.to_csv(pred_path, index=False)
            print(f"[predictions] wrote {len(out)} rows -> {pred_path}")

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    chosen = metrics.get("test_tuned") or metrics.get("test_base") or (metrics.get("val_tuned") or metrics["val_base"])
    (out_dir / "report.txt").write_text(chosen["classification_report"], encoding="utf-8")
    print(f"[done] -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
