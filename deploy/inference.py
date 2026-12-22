#!/usr/bin/env python
"""
Standalone inference for the deployed ECG heartbeat ensemble (4 classes: 0-3).

Can be used as a library (imported by app.py) or CLI:
  python inference.py --input sample_beats.csv --output predictions.csv --report report.txt
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODELS = {
    "full_os10": BASE_DIR / "models" / "full_os10.pt",
    "full_os15": BASE_DIR / "models" / "full_os15.pt",
}
CLASS_IDS = [0, 1, 2, 3]
CLASS_NAMES = {
    0: "Normal",
    1: "Supraventricular ectopic (SVEB)",
    2: "Ventricular ectopic (VEB)",
    3: "Fusion",
}


class ConvBN(nn.Module):
    def __init__(self, in_ch, out_ch, k=3):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, k, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SmallCNN(nn.Module):
    """Same compact architecture used in training (42,388 parameters for 4 classes)."""

    def __init__(self, in_ch=1, n_classes=4, base=16):
        super().__init__()
        b = base
        self.features = nn.Sequential(
            ConvBN(in_ch, b, 7), nn.MaxPool1d(2),
            ConvBN(b, b * 2, 5), nn.MaxPool1d(2),
            ConvBN(b * 2, b * 4, 3), ConvBN(b * 4, b * 4, 3), nn.MaxPool1d(2),
            ConvBN(b * 4, b * 4, 3),
        )
        feat_dim = b * 4 * 2  # GAP + GMP
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(feat_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        pooled = torch.cat([F.adaptive_avg_pool1d(x, 1), F.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)
        return self.head(pooled)


def _load_ckpt(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoints come from this project's trusted training runs.
        return torch.load(path, map_location="cpu", weights_only=False)


def load_bundle(model_paths: list[Path]) -> list[nn.Module]:
    models = []
    for p in model_paths:
        ckpt = _load_ckpt(Path(p))
        if ckpt.get("arch") != "smallcnn":
            raise ValueError(f"Unsupported architecture in {p}: {ckpt.get('arch')}")
        prep = ckpt.get("preprocess", {})
        if prep.get("align", "none") != "none" or prep.get("scale_mode", "raw") != "raw" or prep.get("channels", "raw") != "raw":
            raise ValueError(f"Unsupported preprocessing for deployed inference in {p}: {prep}")
        if ckpt.get("classes") != CLASS_IDS:
            raise ValueError(f"Checkpoint {p} classes={ckpt.get('classes')} != {CLASS_IDS}")
        model = SmallCNN(ckpt.get("in_ch", 1), ckpt.get("n_classes", 4))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        models.append(model)
    return models


def predict_probs(models: list[nn.Module], X_raw: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Return averaged softmax probabilities, shape (N, 4). X_raw is (N, 187)."""
    X_raw = np.ascontiguousarray(np.asarray(X_raw, dtype=np.float32))
    if X_raw.ndim != 2 or X_raw.shape[1] != 187:
        raise ValueError(f"Expected waveforms with 187 samples, got shape {X_raw.shape}")
    if not np.isfinite(X_raw).all():
        raise ValueError("Input contains NaN or infinite values")
    xt = torch.from_numpy(X_raw)[:, None, :]
    all_probs = []
    for model in models:
        outs = []
        with torch.no_grad():
            for i in range(0, len(xt), batch_size):
                logits = model(xt[i:i + batch_size])
                outs.append(torch.softmax(logits, dim=1).numpy())
        all_probs.append(np.concatenate(outs, axis=0))
    return np.mean(all_probs, axis=0).astype(np.float32)


def read_csv_bytes(data: bytes) -> tuple[np.ndarray, np.ndarray | None]:
    """Parse an uploaded CSV: 187 feature columns, optionally 188th label column; header optional."""
    if not data or not data.strip():
        raise ValueError("Empty CSV file")
    try:
        df = pd.read_csv(io.BytesIO(data), header=None, dtype=np.float32)
    except ValueError:
        # first row was a header -> retry with header
        df = pd.read_csv(io.BytesIO(data), header=0, dtype=np.float32)
    df = df.dropna(how="all")
    arr = df.to_numpy(dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] not in (187, 188):
        raise ValueError(f"CSV must have 187 samples or 188 columns (187 samples + label); got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError("CSV has no data rows")
    X = np.ascontiguousarray(arr[:, :187], dtype=np.float32)
    y = np.rint(arr[:, 187]).astype(np.int64) if arr.shape[1] == 188 else None
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN/non-numeric values")
    return X, y


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int] = CLASS_IDS) -> dict:
    """Minimal numpy metrics (accuracy, per-class precision/recall/F1, macro F1, balanced accuracy)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {"accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0, "per_class": {}}
    f1s, recalls = [], []
    for c in classes:
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        support = int((y_true == c).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out["per_class"][str(c)] = {"precision": prec, "recall": rec, "f1": f1, "support": support}
        f1s.append(f1)
        if support > 0:
            recalls.append(rec)
    out["macro_f1"] = float(np.mean(f1s))
    out["balanced_accuracy"] = float(np.mean(recalls)) if recalls else 0.0
    return out


def format_metrics(metrics: dict) -> str:
    lines = [
        f"Accuracy: {metrics['accuracy']:.4f}",
        f"Macro F1: {metrics['macro_f1']:.4f}",
        f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}",
        "",
        f"{'Class':<32} {'Precision':>9} {'Recall':>8} {'F1':>8} {'Support':>8}",
    ]
    for c in CLASS_IDS:
        m = metrics["per_class"][str(c)]
        lines.append(f"{str(c) + ' ' + CLASS_NAMES[c]:<32} {m['precision']:9.3f} {m['recall']:8.3f} {m['f1']:8.3f} {m['support']:8d}")
    return "\n".join(lines)


def predict_dataframe(models, X_raw: np.ndarray, y_true: np.ndarray | None = None) -> pd.DataFrame:
    probs = predict_probs(models, X_raw)
    preds = probs.argmax(axis=1)
    out = pd.DataFrame({
        "row_index": np.arange(len(preds)),
        "predicted_class": preds,
        "predicted_label": [CLASS_NAMES[int(c)] for c in preds],
    })
    if y_true is not None:
        out["true_class"] = y_true
        out["true_label"] = [CLASS_NAMES.get(int(c), f"Unknown/excluded ({int(c)})") for c in y_true]
        out["correct"] = (preds == y_true).astype(int)
    for c in CLASS_IDS:
        out[f"prob_class_{c}"] = probs[:, c]
    return out


SHAP_BACKGROUND_PATH = BASE_DIR / "shap_background.npy"


def load_shap_background() -> np.ndarray:
    """80 class-balanced training beats bundled with the app for Gradient SHAP."""
    if not SHAP_BACKGROUND_PATH.exists():
        raise FileNotFoundError(f"Missing SHAP background file: {SHAP_BACKGROUND_PATH}")
    return np.load(SHAP_BACKGROUND_PATH).astype(np.float32)


def compute_shap_values(
    models: list[nn.Module],
    X_raw: np.ndarray,
    background: np.ndarray | None = None,
    nsamples: int = 25,
    seed: int = 42,
) -> np.ndarray:
    """GradientExplainer SHAP values (expected gradients on logits) averaged over models.

    Returns float32 array of shape (N, 187, 4): per-sample attribution of each of the
    187 ECG time indices to each of the 4 class logits (logit space, signed).
    """
    import shap  # lazy import so basic inference works even without shap installed

    X_raw = np.ascontiguousarray(np.asarray(X_raw, dtype=np.float32))
    if X_raw.ndim != 2 or X_raw.shape[1] != 187:
        raise ValueError(f"Expected waveforms with 187 samples, got shape {X_raw.shape}")
    if background is None:
        background = load_shap_background()
    background = np.ascontiguousarray(np.asarray(background, dtype=np.float32))
    bg_t = torch.from_numpy(background)[:, None, :]
    x_t = torch.from_numpy(X_raw)[:, None, :]
    all_shap = []
    for model in models:
        explainer = shap.GradientExplainer(model, bg_t, batch_size=32)
        sv = explainer.shap_values(x_t, nsamples=nsamples, rseed=seed)
        sv = np.asarray(sv, dtype=np.float32)
        if sv.ndim == 4:
            # GradientExplainer returns (N, 1, 187, 4) for input (N, 1, 187)
            if sv.shape[1] == 1 and sv.shape[2] == 187:
                sv = sv[:, 0, :, :]
            elif sv.shape[1] == 187 and sv.shape[2] == 1:
                sv = sv[:, :, 0, :]
            elif sv.shape[1] == 187 and sv.shape[3] == 1:
                sv = sv[:, :, :, 0]
            else:
                raise ValueError(f"Unexpected SHAP output shape {sv.shape}")
        elif sv.ndim == 3 and sv.shape[1] == 1 and sv.shape[2] == 187:
            sv = sv[:, 0, :]
        if sv.shape != (len(X_raw), 187, 4):
            raise ValueError(f"Unexpected SHAP output shape {sv.shape}")
        all_shap.append(sv)
    return np.mean(all_shap, axis=0).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description="ECG heartbeat 4-class inference")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=BASE_DIR / "predictions.csv")
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=[str(DEFAULT_MODELS["full_os10"]), str(DEFAULT_MODELS["full_os15"])])
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    try:
        X, y = read_csv_bytes(Path(args.input).read_bytes())
        models = load_bundle([Path(m) for m in args.models])
        probs = predict_probs(models, X, args.batch_size)
        preds = probs.argmax(1)
        df = pd.DataFrame({"row_index": np.arange(len(preds)), "predicted_class": preds,
                           "predicted_label": [CLASS_NAMES[int(c)] for c in preds]})
        if y is not None:
            df["true_class"] = y
            valid = np.isin(y, CLASS_IDS)
            df["in_training_label_set"] = valid.astype(int)
            df["correct"] = np.where(valid, (preds == y).astype(int), -1)
        for c in CLASS_IDS:
            df[f"prob_class_{c}"] = probs[:, c]
        df.to_csv(args.output, index=False)
        lines = [f"input={args.input}", f"rows={len(df)}", f"output={args.output}"]
        if y is not None:
            valid = np.isin(y, CLASS_IDS)
            if valid.any():
                metrics = classification_metrics(y[valid], preds[valid])
                lines += ["", f"metrics on {int(valid.sum())} rows with true labels in {CLASS_IDS} (excluded {int((~valid).sum())} rows with other labels such as class 4):", "", format_metrics(metrics)]
        print("\n".join(lines))
        if args.report:
            args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return 0
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
