#!/usr/bin/env python
"""
Classify ECG beats with a trained checkpoint from ecg_deep_solution.py.

Usage:
  python ecg_dl_predict.py --checkpoint solution_outputs/runs/final/model.pt \
      --input data/mitbih_test.csv --output solution_outputs/final_predictions.csv \
      --report solution_outputs/final_prediction_report.txt

The checkpoint stores architecture name, classes, and preprocessing metadata, so the
same peak alignment / channel / scaling steps are reproduced exactly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ecg_deep_solution import (  # noqa: E402
    Preprocessor,
    build_model,
    compute_metrics,
    predict_probs,
)

PROJECT_ROOT = HERE.parent


def main() -> int:
    ap = argparse.ArgumentParser(description="Predict ECG heartbeat classes with a saved model")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--input", type=Path, default=PROJECT_ROOT / "data" / "mitbih_test.csv")
    ap.add_argument("--output", type=Path, default=PROJECT_ROOT / "solution_outputs" / "predictions.csv")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    try:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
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

        df = pd.read_csv(args.input, header=None, dtype=np.float32)
        arr = df.to_numpy(dtype=np.float32)
        X_raw = arr[:, :-1] if arr.shape[1] == 188 else arr
        y_true = np.rint(arr[:, -1]).astype(np.int64) if arr.shape[1] == 188 else None

        all_idx = np.arange(len(arr))
        row_index = all_idx
        classes = ckpt["classes"]
        if y_true is not None:
            # keep only rows whose label belongs to the checkpoint's task (e.g. exclude class 4 in 4-class models)
            mask = np.isin(y_true, classes)
            n_dropped = int((~mask).sum())
            X_raw, y_true, row_index = X_raw[mask], y_true[mask], all_idx[mask]
            if n_dropped:
                print(f"note: dropped {n_dropped} rows with labels outside model classes {classes}")

        X = torch.from_numpy(prep.transform(X_raw))
        model = build_model(ckpt["arch"], ckpt["in_ch"], ckpt["n_classes"])
        model.load_state_dict(ckpt["state_dict"])
        probs = predict_probs(model, X, args.batch_size)
        preds = probs.argmax(axis=1)

        out = pd.DataFrame({"row_index": row_index, "predicted_class": preds})
        if y_true is not None:
            out["true_class"] = y_true
            out["correct"] = (preds == y_true).astype(int)
        for j, c in enumerate(classes):
            out[f"prob_class_{c}"] = probs[:, j]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output, index=False)
        print(f"wrote {len(out)} predictions -> {args.output}")

        lines = [f"checkpoint={args.checkpoint}", f"input={args.input}", f"rows={len(out)}", f"classes={classes}"]
        if y_true is not None:
            metrics = compute_metrics(y_true, probs, classes)
            lines += [
                f"accuracy={metrics['accuracy']:.4f}",
                f"balanced_accuracy={metrics['balanced_accuracy']:.4f}",
                f"macro_f1={metrics['macro_f1']:.4f}",
                f"weighted_f1={metrics['weighted_f1']:.4f}",
                f"macro_ovr_auc={metrics.get('macro_ovr_auc')}",
                "",
                metrics["classification_report"],
            ]
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text("\n".join(lines), encoding="utf-8")
                (args.report.parent / "prediction_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                print(f"wrote report -> {args.report}")
            print("\n".join(lines[:6]))
        else:
            print("input has no label column; predictions only")
        return 0
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
