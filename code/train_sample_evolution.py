#!/usr/bin/env python
"""
Train a fresh SmallCNN with the full_os15 recipe while recording the logits/probabilities
of the bundled demo beats (deploy/sample_beats.csv) at epoch 0 and after every epoch.
Produces docs/figures/sample_logit_evolution.png and solution_outputs/sample_evolution/*.

Usage: python code/train_sample_evolution.py
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "deploy"))
from ecg_deep_solution import (  # noqa: E402
    Preprocessor, build_model, compute_class_weights, load_datasets,
    predict_probs, compute_metrics,
)
from inference import read_csv_bytes  # noqa: E402

OUT_DIR = ROOT / "solution_outputs" / "sample_evolution"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 25
PATIENCE = 7
BATCH = 256
OVERSAMPLE_RATIO = 0.15
CLASS_IDS = [0, 1, 2, 3]
CLASS_NAMES = ["Normal", "SVE B", "VEB", "Fusion"]
CLASS_NAMES = ["Normal", "SVEB", "VEB", "Fusion"]


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(8)
    t_start = time.time()

    X_all, y_all, _, _ = load_datasets(ROOT / "data", False, ROOT / "solution_outputs" / "cache")
    X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
        X_all, y_all, test_size=0.1, random_state=SEED, stratify=y_all
    )
    # random oversampling ratio 0.15, same as full_os15
    rng = np.random.RandomState(SEED)
    counts = np.bincount(y_tr, minlength=4)
    target = int(counts[0] * OVERSAMPLE_RATIO)
    add_idx = []
    for c in range(1, 4):
        if counts[c] < target:
            add_idx.extend(rng.choice(np.where(y_tr == c)[0], size=target - counts[c], replace=True).tolist())
    X_tr_o = np.concatenate([X_tr_raw, X_tr_raw[add_idx]], axis=0)
    y_tr_o = np.concatenate([y_tr, y_tr[add_idx]], axis=0)
    order = rng.permutation(len(y_tr_o))
    X_tr_o, y_tr_o = X_tr_o[order], y_tr_o[order]
    print(f"[data] train={len(y_tr):,} -> oversampled {len(y_tr_o):,}; val={len(y_va):,}", flush=True)

    prep = Preprocessor()  # raw, no alignment
    X_tr = torch.from_numpy(prep.fit_transform(X_tr_o))
    X_va = torch.from_numpy(prep.transform(X_va_raw))
    y_tr_t = torch.from_numpy(y_tr_o.astype(np.int64))
    y_va = y_va.astype(np.int64)

    # demo beats (bundled sample) - tracked at epoch 0 and every epoch
    demo_X_raw, demo_y = read_csv_bytes((ROOT / "deploy" / "sample_beats.csv").read_bytes())
    demo_X = torch.from_numpy(prep.transform(demo_X_raw))
    print(f"[demo] tracking {len(demo_X)} demo beats; true classes={demo_y.tolist() if demo_y is not None else None}", flush=True)

    weights = compute_class_weights(y_tr_o, 4, "fourth")
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    model = build_model("smallcnn", 1, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5)

    rows = []
    hist = []

    def record(epoch, train_loss=None, train_acc=None, val_loss=None, val_acc=None, val_f1=None, lr=None, epoch_sec=None):
        model.eval()
        with torch.no_grad():
            logits = model(demo_X).numpy()
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        for i in range(len(logits)):
            row = {
                "epoch": epoch, "demo_row": i,
                "true_class": int(demo_y[i]) if demo_y is not None else -1,
                "predicted_class": int(probs[i].argmax()),
                "train_loss": train_loss, "train_acc": train_acc,
                "val_loss": val_loss, "val_acc": val_acc, "val_macro_f1": val_f1,
                "lr": lr, "epoch_sec": epoch_sec,
            }
            for c in CLASS_IDS:
                row[f"logit_c{c}"] = float(logits[i, c])
                row[f"prob_c{c}"] = float(probs[i, c])
            rows.append(row)

    # epoch 0 = random initialization BEFORE any training
    record(0, lr=1e-3)
    print("[epoch 00] (untrained random init) row 5 logits/probs recorded", flush=True)
    best_f1 = -1.0; best_epoch = 0; no_improve = 0
    n_train = len(X_tr)
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_train)
        total_loss, correct = 0.0, 0
        for i in range(0, n_train, BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = X_tr[idx], y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(1) == yb).sum().item())
        train_loss = total_loss / n_train; train_acc = correct / n_train
        val_prob = predict_probs(model, X_va, 512)
        vm = compute_metrics(y_va, val_prob, CLASS_IDS)
        val_loss = float(-np.mean(np.log(np.clip(val_prob[np.arange(len(y_va)), y_va], 1e-8, 1.0))))
        scheduler.step(vm["macro_f1"])
        lr = optimizer.param_groups[0]["lr"]
        record(epoch, train_loss, train_acc, val_loss, vm["accuracy"], vm["macro_f1"], lr, time.time() - t0)
        hist.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                     "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"], "lr": lr})
        improved = vm["macro_f1"] > best_f1 + 1e-5
        if improved:
            best_f1 = vm["macro_f1"]; best_epoch = epoch; no_improve = 0
        else:
            no_improve += 1
        print(f"[ep {epoch:02d}/{EPOCHS}] loss={train_loss:.4f} val_acc={vm['accuracy']:.4f} val_macroF1={vm['macro_f1']:.4f} best@{best_epoch} {'*' if improved else ''} ({time.time()-t0:.1f}s)", flush=True)
        if no_improve >= PATIENCE:
            print(f"[early-stop] no improvement for {PATIENCE} epochs", flush=True)
            break

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "sample_evolution_all_rows.csv", index=False)
    pd.DataFrame(hist).to_csv(OUT_DIR / "training_history.csv", index=False)

    # ---------------- plot for demo row 5 (Fusion) and maybe also row 0
    target_row = 5
    sub = df[df["demo_row"] == target_row].reset_index(drop=True)
    sub.to_csv(OUT_DIR / "row5_evolution.csv", index=False)
    epochs = sub["epoch"].values
    wave = demo_X_raw[target_row]
    colors = ["#2471A3", "#E67E22", "#27AE60", "#C0392B"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), gridspec_kw={"width_ratios": [1.15, 1.25]})
    # (a) waveform
    ax = axes[0, 0]
    ax.plot(np.arange(187), wave, color="black", lw=1.4)
    ax.fill_between(np.arange(187), 0, wave, color="tab:gray", alpha=0.18)
    ax.set_title(f"(a) Demo beat row {target_row} — true class: Fusion (3)\n187 normalized ECG samples", fontsize=11)
    ax.set_xlabel("ECG sample index"); ax.set_ylabel("Amplitude"); ax.grid(alpha=0.3)

    # (b) probability evolution
    ax = axes[0, 1]
    for c in CLASS_IDS:
        ax.plot(epochs, sub[f"prob_c{c}"] * 100, marker="o", ms=3.5, lw=1.8, color=colors[c], label=f"{c} {CLASS_NAMES[c]}")
    ax.axhline(25, color="gray", ls=":", lw=1)
    ax.text(0.3, 26, "uniform random guess = 25% each", fontsize=8, color="gray")
    ax.set_ylim(-2, 103)
    ax.set_title("(b) Predicted probability of each class over training epochs\n(epoch 0 = before any training, random weights)", fontsize=11)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Softmax probability (%)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="center right")

    # (c) logit evolution
    ax = axes[1, 0]
    for c in CLASS_IDS:
        ax.plot(epochs, sub[f"logit_c{c}"], marker="o", ms=3.5, lw=1.8, color=colors[c], label=f"{c} {CLASS_NAMES[c]}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("(c) Raw logits of each class over training epochs\n(logits start near 0 from random init; gaps grow)", fontsize=11)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Logit (raw score)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")

    # (d) training curves
    ax = axes[1, 1]
    h = pd.DataFrame(hist)
    ax.plot(h["epoch"], h["val_macro_f1"], marker="o", ms=3.5, color="#8E44AD", label="val macro-F1")
    ax.plot(h["epoch"], h["val_acc"], marker="s", ms=3, color="#16A085", label="val accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score"); ax.set_ylim(0.7, 1.0)
    ax2 = ax.twinx()
    ax2.plot(h["epoch"], h["train_loss"], ls="--", color="#7F8C8D", label="train loss")
    ax2.set_ylabel("Training loss", color="#7F8C8D")
    ax.set_title("(d) Whole-model training progress (same recipe as full_os15)", fontsize=11)
    ax.grid(alpha=0.3)
    l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8, loc="center right")

    plt.suptitle("How one ECG beat's logits and probabilities evolve during training — fresh SmallCNN run (same recipe as full_os15, seed 42, oversampling 0.15)",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "sample_logit_evolution.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # quick numeric snapshots
    snap = sub[sub["epoch"].isin([0, 1, 2, 5, 10, 15, 20, int(sub["epoch"].max())])][
        ["epoch", "logit_c0", "logit_c1", "logit_c2", "logit_c3", "prob_c0", "prob_c1", "prob_c2", "prob_c3", "predicted_class"]
    ]
    snap.to_csv(OUT_DIR / "row5_snapshots.csv", index=False)
    print("\n=== Snapshots for demo row 5 (true Fusion) ===")
    print(snap.round(3).to_string(index=False))
    print("saved:", FIG_DIR / "sample_logit_evolution.png", "runtime:", round(time.time() - t_start, 1), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
