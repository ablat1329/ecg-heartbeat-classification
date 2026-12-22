#!/usr/bin/env python
"""
ECG heartbeat deep-learning solution (MIT-BIH preprocessed Kaggle dataset).

Usage (run from anywhere; paths resolve relative to this file):
  python ecg_deep_solution.py --tag exp01 --arch smallcnn --loss ce --weighting none --epochs 15
  python ecg_deep_solution.py --tag final  --arch rescnn --loss focal --weighting sqrt --augment --align r0 --epochs 30 --eval-test
  python ecg_deep_solution.py --tag dev    --max-train 15000 --epochs 8 --arch smallcnn --eval-test

Design follows findings from ECG imbalance literature:
  * 1D CNN / residual CNN operating on the 187-sample beat waveform
  * imbalance handling via class-weighted / focal loss (optional oversampling)
  * optional R-peak alignment and derivative channels as feature engineering
  * augmentation (random shift / amplitude / noise) to improve generalization
  * stratified validation from the training split; official test evaluated only on demand
All artifacts (metrics.json, report.txt, history.csv, plots, model.pt) are written to:
  <project>/solution_outputs/runs/<tag>/
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_OUT_DIR = PROJECT_ROOT / "solution_outputs"

CLASS_NAMES_ALL = ["Normal", "Supraventricular ectopic", "Ventricular ectopic", "Fusion", "Unknown"]


# --------------------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)
    try:
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    except Exception:
        pass


# --------------------------------------------------------------------------------------
# Data loading (cached .npy for fast repeated experiments)
# --------------------------------------------------------------------------------------
def load_csv_cached(csv_path: Path, cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    x_cache = cache_dir / (csv_path.stem + "_X.npy")
    y_cache = cache_dir / (csv_path.stem + "_y.npy")
    if x_cache.exists() and y_cache.exists():
        return np.load(x_cache), np.load(y_cache)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    df = pd.read_csv(csv_path, header=None, dtype=np.float32)
    arr = df.to_numpy(dtype=np.float32)
    X = np.ascontiguousarray(arr[:, :-1])
    y = np.rint(arr[:, -1]).astype(np.int64)
    np.save(x_cache, X)
    np.save(y_cache, y)
    return X, y


def load_datasets(data_dir: Path, include_class4: bool, cache_dir: Path):
    Xtr, ytr = load_csv_cached(data_dir / "mitbih_train.csv", cache_dir)
    Xte, yte = load_csv_cached(data_dir / "mitbih_test.csv", cache_dir)
    if not include_class4:
        mtr = ytr < 4
        mte = yte < 4
        Xtr, ytr = Xtr[mtr], ytr[mtr]
        Xte, yte = Xte[mte], yte[mte]
    return Xtr, ytr, Xte, yte


# --------------------------------------------------------------------------------------
# Feature engineering: peak alignment, channels, scaling
# --------------------------------------------------------------------------------------
def shift_rows_to_anchor(X: np.ndarray, anchor_idx: np.ndarray, target_idx: int, pad_value: float = 0.0) -> np.ndarray:
    """Shift every 1-D row so that anchor_idx[i] lands on target_idx (zero/constant padding)."""
    n, length = X.shape
    out = np.full_like(X, pad_value)
    for i in range(n):
        shift = target_idx - int(anchor_idx[i])  # positive = move right
        src_start = max(0, -shift)
        src_end = min(length, length - shift)
        if src_end <= src_start:
            continue
        dst_start = src_start + shift
        out[i, dst_start:dst_start + (src_end - src_start)] = X[i, src_start:src_end]
    return out


def align_peaks(X: np.ndarray, mode: str, r0_window: int = 45, center: int = 93) -> tuple[np.ndarray, dict]:
    """Peak alignment options:
    - none        : leave waveforms unchanged
    - r0          : detect dominant peak in the first `r0_window` samples (R-peak region) and shift it to index 0
    - center      : detect global dominant peak and shift it to the center (index 93)
    """
    info = {"align_mode": mode}
    if mode == "none":
        return X.copy(), info
    if mode == "r0":
        idx = np.argmax(X[:, :r0_window], axis=1)
        info.update({"r0_window": r0_window, "target": 0, "median_peak_idx": float(np.median(idx))})
        return shift_rows_to_anchor(X, idx, 0, 0.0), info
    if mode == "center":
        idx = np.argmax(X, axis=1)
        info.update({"target": center, "median_peak_idx": float(np.median(idx))})
        return shift_rows_to_anchor(X, idx, center, 0.0), info
    raise ValueError(f"Unknown align mode: {mode}")


def build_channels(X: np.ndarray, channels: str) -> np.ndarray:
    """Return (n, C, 187). Supported: raw, raw_deriv (raw + first difference), raw_deriv2 (+ second diff)."""
    if channels == "raw":
        C = X[:, None, :]
    elif channels == "raw_deriv":
        d1 = np.gradient(X, axis=1)
        C = np.stack([X, d1], axis=1)
    elif channels == "raw_deriv2":
        d1 = np.gradient(X, axis=1)
        d2 = np.gradient(d1, axis=1)
        C = np.stack([X, d1, d2], axis=1)
    else:
        raise ValueError(f"Unknown channels option: {channels}")
    return np.ascontiguousarray(C.astype(np.float32))


class Preprocessor:
    """Fit on training data only, then apply identically to val/test."""

    def __init__(self, align: str = "none", r0_window: int = 45, channels: str = "raw",
                 scale_mode: str = "raw", center: int = 93):
        self.align = align
        self.r0_window = r0_window
        self.channels = channels
        self.scale_mode = scale_mode
        self.center = center
        self.mean_ = None
        self.std_ = None
        self.info_ = {}

    def _transform_array(self, X: np.ndarray) -> np.ndarray:
        Xa, info = align_peaks(X, self.align, self.r0_window, self.center)
        self.info_.update(info)
        C = build_channels(Xa, self.channels)  # (n,C,L)
        if self.scale_mode == "per_beat_zscore":
            mu = C.mean(axis=2, keepdims=True)
            sd = C.std(axis=2, keepdims=True) + 1e-6
            C = (C - mu) / sd
        elif self.scale_mode == "global_zscore":
            if self.mean_ is None:
                raise RuntimeError("Preprocessor not fitted")
            C = (C - self.mean_) / self.std_
        elif self.scale_mode != "raw":
            raise ValueError(f"Unknown scale mode: {self.scale_mode}")
        return np.ascontiguousarray(C.astype(np.float32))

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.mean_ = None
        self.std_ = None
        self.info_ = {}
        Xa, info = align_peaks(X, self.align, self.r0_window, self.center)
        self.info_.update(info)
        C = build_channels(Xa, self.channels)
        if self.scale_mode == "global_zscore":
            self.mean_ = C.mean(axis=(0, 2), keepdims=True).astype(np.float32)  # (1,C,1)
            self.std_ = (C.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
            C = (C - self.mean_) / self.std_
        elif self.scale_mode == "per_beat_zscore":
            mu = C.mean(axis=2, keepdims=True)
            sd = C.std(axis=2, keepdims=True) + 1e-6
            C = (C - mu) / sd
        elif self.scale_mode != "raw":
            raise ValueError(f"Unknown scale mode: {self.scale_mode}")
        return np.ascontiguousarray(C.astype(np.float32))

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._transform_array(X)

    def metadata(self) -> dict:
        d = {
            "align": self.align,
            "r0_window": self.r0_window,
            "center": self.center,
            "channels": self.channels,
            "scale_mode": self.scale_mode,
            "info": self.info_,
        }
        if self.mean_ is not None:
            d["global_mean"] = self.mean_.reshape(-1).tolist()
            d["global_std"] = self.std_.reshape(-1).tolist() if self.std_ is not None else None
        return d


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
class ConvBN(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1, dropout=0.0):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, k, stride=stride, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.drop(self.act(self.bn(self.conv(x))))


class SEBlock(nn.Module):
    def __init__(self, ch, reduction=4):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Linear(ch, mid)
        self.fc2 = nn.Linear(mid, ch)

    def forward(self, x):
        s = x.mean(dim=2)
        s = torch.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, use_se=True):
        super().__init__()
        self.c1 = ConvBN(in_ch, out_ch, k)
        self.c2 = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, k, padding=k // 2, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        if in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm1d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        h = self.c2(self.c1(x))
        h = self.se(h)
        return torch.relu(h + self.skip(x))


class SmallCNN(nn.Module):
    """Compact VGG-style 1D CNN (~30k params) for fast CPU training."""

    def __init__(self, in_ch=1, n_classes=4, base=16):
        super().__init__()
        b = base
        self.features = nn.Sequential(
            ConvBN(in_ch, b, 7), nn.MaxPool1d(2),
            ConvBN(b, b * 2, 5), nn.MaxPool1d(2),
            ConvBN(b * 2, b * 4, 3), ConvBN(b * 4, b * 4, 3), nn.MaxPool1d(2),
            ConvBN(b * 4, b * 4, 3),
        )
        feat_dim = b * 4 * 2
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


class ResECGNet(nn.Module):
    """Residual 1D CNN with squeeze-excitation blocks; designed for ~80-120k params on CPU."""

    def __init__(self, in_ch=1, n_classes=4, base=16, use_se=True):
        super().__init__()
        b = base
        self.stem = ConvBN(in_ch, b, 7)
        self.stage1 = ResBlock(b, b, 3, use_se)
        self.pool1 = nn.MaxPool1d(2)
        self.stage2 = ResBlock(b, b * 2, 3, use_se)
        self.pool2 = nn.MaxPool1d(2)
        self.stage3 = ResBlock(b * 2, b * 3, 3, use_se)
        self.pool3 = nn.MaxPool1d(2)
        self.stage4 = ResBlock(b * 3, b * 3, 3, use_se)
        feat_dim = b * 3 * 2
        self.head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(feat_dim, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(96, n_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.pool1(self.stage1(x))
        x = self.pool2(self.stage2(x))
        x = self.pool3(self.stage3(x))
        x = self.stage4(x)
        pooled = torch.cat([F.adaptive_avg_pool1d(x, 1), F.adaptive_max_pool1d(x, 1)], dim=1).flatten(1)
        return self.head(pooled)


class MLPBaseline(nn.Module):
    """Flattened dense baseline to quantify value of convolution/feature learning."""

    def __init__(self, in_ch=1, length=187, n_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * length, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def build_model(arch: str, in_ch: int, n_classes: int) -> nn.Module:
    if arch == "smallcnn":
        return SmallCNN(in_ch, n_classes, base=16)
    if arch == "rescnn":
        return ResECGNet(in_ch, n_classes, base=16, use_se=True)
    if arch == "rescnn_base24":
        return ResECGNet(in_ch, n_classes, base=24, use_se=True)
    if arch == "mlp":
        return MLPBaseline(in_ch, 187, n_classes)
    raise ValueError(f"Unknown arch: {arch}")


# --------------------------------------------------------------------------------------
# Losses
# --------------------------------------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = logpt.exp().clamp(1e-8, 1.0)
        loss = -((1.0 - pt) ** self.gamma) * logpt
        if self.alpha is not None:
            loss = loss * self.alpha.to(logits.device)[target]
        return loss.mean()


def compute_class_weights(y_train: np.ndarray, n_classes: int, mode: str,
                          power: float | None = None) -> np.ndarray | None:
    if power is not None:
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        inv = counts.sum() / counts
        w = inv ** float(power)
        w = w / w.mean()
        return w.astype(np.float32)
    if mode == "none":
        return None
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv = counts.sum() / counts
    if mode == "inverse":
        w = inv
    elif mode == "sqrt":
        w = np.sqrt(inv)
    elif mode == "fourth":
        w = inv ** 0.25
    else:
        raise ValueError(f"Unknown weighting mode: {mode}")
    w = w / w.mean()
    return w.astype(np.float32)


# --------------------------------------------------------------------------------------
# Training helpers
# --------------------------------------------------------------------------------------
def augment_batch(xb: torch.Tensor, shift_max: int, noise_std: float, scale_pct: float) -> torch.Tensor:
    """Vectorized augmentation on a batch (B,C,L). Applied in model input space."""
    if shift_max > 0:
        # per-batch random shift with zero fill (keeps edges clean)
        shift = int(torch.randint(-shift_max, shift_max + 1, (1,)).item())
        if shift != 0:
            rolled = torch.roll(xb, shifts=shift, dims=2)
            if shift > 0:
                rolled[:, :, :shift] = 0.0
            else:
                rolled[:, :, shift:] = 0.0
            xb = rolled
    if scale_pct > 0:
        factors = torch.empty((xb.shape[0], 1, 1), dtype=xb.dtype, device=xb.device).uniform_(1 - scale_pct, 1 + scale_pct)
        xb = xb * factors
    if noise_std > 0:
        xb = xb + torch.randn_like(xb) * noise_std
    return xb


def predict_probs(model: nn.Module, X: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits = model(X[i:i + batch_size])
            outs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, classes: list[int]) -> dict:
    y_pred = y_prob.argmax(axis=1)
    labels = list(classes)
    per_class = {}
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    for i, c in enumerate(labels):
        per_class[str(c)] = {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels,
        target_names=[f"{c}:{CLASS_NAMES_ALL[c]}" for c in labels],
        zero_division=0,
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "per_class": per_class,
        "minority_macro_recall": float(np.mean([per_class[str(c)]["recall"] for c in labels if c != 0])) if len(labels) > 1 else 0.0,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "n_samples": int(len(y_true)),
    }
    try:
        present = [c for c in labels if (y_true == c).any()]
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels)
        result["macro_ovr_auc"] = float(auc)
    except Exception as e:  # AUC undefined if a class has no samples
        result["macro_ovr_auc"] = None
        result["auc_note"] = str(e)
    return result


def save_plots(history: list[dict], cm: np.ndarray, classes: list[int], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_df = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="train loss")
    axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="val loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss curves")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(hist_df["epoch"], hist_df["val_macro_f1"], label="val macro F1", marker="o", ms=4)
    axes[1].plot(hist_df["epoch"], hist_df["val_accuracy"], label="val accuracy", marker="o", ms=4)
    axes[1].plot(hist_df["epoch"], hist_df["val_minority_recall"], label="val minority recall", marker="o", ms=4)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation metrics")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=[f"C{c}" for c in classes], yticklabels=[f"C{c}" for c in classes], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix (best checkpoint)")
    plt.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main training
# --------------------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deep learning ECG heartbeat classification")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--tag", type=str, default="run")
    p.add_argument("--include-class4", action="store_true", help="include class 4 (unknown) -> 5-class task; default is 4-class (0-3) as in project reports")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--max-train", type=int, default=0, help="debug: stratified subsample of training rows (0=all)")
    p.add_argument("--align", choices=["none", "r0", "center"], default="none")
    p.add_argument("--r0-window", type=int, default=45)
    p.add_argument("--channels", choices=["raw", "raw_deriv", "raw_deriv2"], default="raw")
    p.add_argument("--scale", choices=["raw", "per_beat_zscore", "global_zscore"], default="raw")
    p.add_argument("--arch", choices=["smallcnn", "rescnn", "rescnn_base24", "mlp"], default="smallcnn")
    p.add_argument("--loss", choices=["ce", "focal"], default="ce")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--weighting", choices=["none", "fourth", "sqrt", "inverse"], default="none")
    p.add_argument("--weight-power", type=float, default=None, help="optional custom inverse-frequency exponent, overrides --weighting")
    p.add_argument("--oversample-ratio", type=float, default=0.0, help="if >0: duplicate random samples of classes != 0 up to this fraction of majority count")
    p.add_argument("--augment", action="store_true")
    p.add_argument("--aug-shift", type=int, default=4)
    p.add_argument("--aug-noise", type=float, default=0.01)
    p.add_argument("--aug-scale", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--lr-patience", type=int, default=2)
    p.add_argument("--eval-test", action="store_true", help="evaluate the official held-out test set with the best val checkpoint")
    p.add_argument("--full-train", action="store_true", help="final retrain on all training rows (fixed epochs, no early stopping); use --epochs for schedule")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_start = time.time()
    set_seed(args.seed)
    run_dir = args.out_dir / "runs" / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache"

    try:
        print(f"[info] run tag={args.tag} dir={run_dir}")
        print(f"[info] torch={torch.__version__} threads={torch.get_num_threads()} project={PROJECT_ROOT}")
        X_train_full, y_train_full, X_test, y_test = load_datasets(args.data_dir, args.include_class4, cache_dir)
        classes = list(range(5 if args.include_class4 else 4))
        n_classes = len(classes)
        print(f"[data] train={X_train_full.shape} test={X_test.shape} classes={classes}")

        # stratified validation split (or full-train final retrain)
        if args.full_train:
            X_tr_raw, y_tr = X_train_full, y_train_full
            X_va_raw, y_va = None, None
            print("[data] full-train mode: using 100% of training rows")
        else:
            X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
                X_train_full, y_train_full, test_size=args.val_frac, random_state=args.seed, stratify=y_train_full
            )
            print(f"[data] train split={X_tr_raw.shape} val={X_va_raw.shape}")

        if args.max_train and args.max_train < len(X_tr_raw):
            X_tr_raw, _, y_tr, _ = train_test_split(
                X_tr_raw, y_tr, train_size=args.max_train, random_state=args.seed, stratify=y_tr
            )
            print(f"[data] debug subsample train={X_tr_raw.shape}")

        if args.oversample_ratio > 0:
            rng = np.random.RandomState(args.seed)
            counts = np.bincount(y_tr, minlength=n_classes)
            target = int(counts[0] * args.oversample_ratio)
            add_idx = []
            for c in range(1, n_classes):
                if counts[c] < target and counts[c] > 0:
                    add_idx.extend(rng.choice(np.where(y_tr == c)[0], size=target - counts[c], replace=True).tolist())
            if add_idx:
                X_tr_raw = np.concatenate([X_tr_raw, X_tr_raw[add_idx]], axis=0)
                y_tr = np.concatenate([y_tr, y_tr[add_idx]], axis=0)
                order = rng.permutation(len(y_tr))
                X_tr_raw, y_tr = X_tr_raw[order], y_tr[order]
                print(f"[data] after oversampling ratio={args.oversample_ratio}: train={X_tr_raw.shape} counts={np.bincount(y_tr, minlength=n_classes).tolist()}")

        # preprocessing fitted on training split only
        prep = Preprocessor(align=args.align, r0_window=args.r0_window, channels=args.channels, scale_mode=args.scale)
        X_tr = torch.from_numpy(prep.fit_transform(X_tr_raw))
        X_va = torch.from_numpy(prep.transform(X_va_raw)) if X_va_raw is not None else None
        X_te = torch.from_numpy(prep.transform(X_test)) if args.eval_test else None
        y_tr_t = torch.from_numpy(y_tr.astype(np.int64))
        y_va_np = y_va.astype(np.int64) if y_va is not None else None
        in_ch = X_tr.shape[1]
        print(f"[prep] shape train={tuple(X_tr.shape)} in_ch={in_ch} align={args.align} scale={args.scale} channels={args.channels}")

        # class weights / loss
        weights = compute_class_weights(y_tr, n_classes, args.weighting, args.weight_power)
        weight_t = torch.tensor(weights) if weights is not None else None
        if args.loss == "focal":
            criterion = FocalLoss(gamma=args.focal_gamma, alpha=weight_t)
        else:
            criterion = nn.CrossEntropyLoss(weight=weight_t)
        print(f"[loss] {args.loss} gamma={args.focal_gamma} weighting={args.weighting} power={args.weight_power} weights={None if weights is None else np.round(weights,3).tolist()}")

        model = build_model(args.arch, in_ch, n_classes)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model] arch={args.arch} params={n_params:,}")
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=args.lr_patience, min_lr=1e-5)

        history: list[dict] = []
        best_f1 = -1.0
        best_loss = math.inf
        best_epoch = 0
        best_state = None
        epochs_no_improve = 0
        rng = np.random.RandomState(args.seed)
        n_train = len(X_tr)

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            perm = torch.randperm(n_train)
            total_loss, total_correct = 0.0, 0
            n_seen = 0
            for i in range(0, n_train, args.batch_size):
                idx = perm[i:i + args.batch_size]
                xb = X_tr[idx]
                yb = y_tr_t[idx]
                if args.augment:
                    xb = augment_batch(xb, args.aug_shift, args.aug_noise, args.aug_scale)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                total_loss += float(loss.item()) * len(yb)
                total_correct += int((logits.argmax(1) == yb).sum().item())
                n_seen += len(yb)
            train_loss = total_loss / max(1, n_seen)
            train_acc = total_correct / max(1, n_seen)

            if X_va is not None:
                val_prob = predict_probs(model, X_va, 512)
                val_metrics = compute_metrics(y_va_np, val_prob, classes)
                val_loss = float(F.cross_entropy(torch.log(torch.clamp(torch.from_numpy(val_prob), 1e-8, 1.0)),
                                                 torch.from_numpy(y_va_np)).item())
                scheduler.step(val_metrics["macro_f1"])
                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "val_macro_f1": val_metrics["macro_f1"],
                    "val_weighted_f1": val_metrics["weighted_f1"],
                    "val_minority_recall": val_metrics["minority_macro_recall"],
                    "lr": optimizer.param_groups[0]["lr"],
                    "epoch_sec": time.time() - t0,
                }
                history.append(row)
                improved = val_metrics["macro_f1"] > best_f1 + 1e-5
                if improved:
                    best_f1 = val_metrics["macro_f1"]
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                print(
                    f"[ep {epoch:02d}/{args.epochs}] loss={train_loss:.4f} acc={train_acc:.4f} | "
                    f"val loss={val_loss:.4f} acc={val_metrics['accuracy']:.4f} bal_acc={val_metrics['balanced_accuracy']:.4f} "
                    f"macroF1={val_metrics['macro_f1']:.4f} minRec={val_metrics['minority_macro_recall']:.4f} "
                    f"lr={optimizer.param_groups[0]['lr']:.1e} best@{best_epoch} {'*' if improved else ''} ({row['epoch_sec']:.1f}s)",
                    flush=True,
                )
                if epochs_no_improve >= args.patience:
                    print(f"[early-stop] no val macro-F1 improvement for {args.patience} epochs")
                    break
            else:
                # full-train mode: no validation; cosine schedule not needed, step scheduler on train loss proxy off
                row = {
                    "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                    "lr": optimizer.param_groups[0]["lr"], "epoch_sec": time.time() - t0,
                }
                history.append(row)
                print(f"[ep {epoch:02d}/{args.epochs}] loss={train_loss:.4f} acc={train_acc:.4f} lr={optimizer.param_groups[0]['lr']:.1e} ({row['epoch_sec']:.1f}s)", flush=True)

        # restore best checkpoint
        if best_state is not None:
            model.load_state_dict(best_state)
        final_state = model.state_dict()
        torch.save({"state_dict": final_state, "arch": args.arch, "in_ch": in_ch, "n_classes": n_classes,
                    "classes": classes, "preprocess": prep.metadata(), "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                   run_dir / "model.pt")

        metrics: dict = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                         "n_params": int(n_params), "best_epoch": int(best_epoch) if best_state is not None else None,
                         "best_val_macro_f1": float(best_f1) if best_state is not None else None,
                         "history": history}
        # final validation report with best checkpoint
        if X_va is not None:
            val_prob = predict_probs(model, X_va, 512)
            metrics["val"] = compute_metrics(y_va_np, val_prob, classes)
            print("\n=== BEST VALIDATION REPORT ===")
            print(metrics["val"]["classification_report"])
        if args.eval_test and X_te is not None:
            te_prob = predict_probs(model, X_te, 512)
            metrics["test"] = compute_metrics(y_test.astype(np.int64), te_prob, classes)
            print("\n=== OFFICIAL TEST REPORT ===")
            print(metrics["test"]["classification_report"])

        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (run_dir / "preprocess.json").write_text(json.dumps(prep.metadata(), indent=2), encoding="utf-8")
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        target_key = "test" if ("test" in metrics) else "val"
        if target_key in metrics:
            report_txt = metrics[target_key]["classification_report"]
            cm = np.array(metrics[target_key]["confusion_matrix"])
            save_plots(history, cm, classes, run_dir)
            summary = (
                f"tag={args.tag}\nbest_epoch={best_epoch}\nparams={n_params}\n"
                f"accuracy={metrics[target_key]['accuracy']:.4f}\n"
                f"balanced_accuracy={metrics[target_key]['balanced_accuracy']:.4f}\n"
                f"macro_f1={metrics[target_key]['macro_f1']:.4f}\n"
                f"weighted_f1={metrics[target_key]['weighted_f1']:.4f}\n"
                f"macro_ovr_auc={metrics[target_key].get('macro_ovr_auc')}\n\n{report_txt}"
            )
            (run_dir / "report.txt").write_text(summary, encoding="utf-8")
            print(f"\n[done] {target_key} macroF1={metrics[target_key]['macro_f1']:.4f} acc={metrics[target_key]['accuracy']:.4f} -> {run_dir}")
        else:
            print(f"\n[done] full-train finished, best_epoch={best_epoch}, artifacts -> {run_dir}")
        print(f"[time] total {time.time()-t_start:.1f}s")
        return 0
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
