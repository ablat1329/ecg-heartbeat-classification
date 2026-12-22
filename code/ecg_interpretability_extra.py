#!/usr/bin/env python
"""
Extra interpretability suite for the final ECG deep-learning ensemble.

Tasks (all non-destructive; outputs in solution_outputs/interpretability/<tag>/):
  1. gradcam      : 1D Grad-CAM maps + comparison with SHAP
  2. ig           : Integrated Gradients + SmoothGrad + SHAP agreement
  3. occlusion    : sliding-window occlusion, region ablation, deletion/insertion faithfulness
  4. embedding    : penultimate embeddings, UMAP/t-SNE/PCA, class prototypes, nearest-neighbor error analysis
  5. calibration  : ROC/PR curves, reliability/calibration (ECE, Brier, temperature scaling on val),
                    confidence histogram, risk-coverage, ensemble disagreement uncertainty

Usage:
  python ecg_interpretability_extra.py --checkpoints runs/full_os10/model.pt runs/full_os15/model.pt ^
      --tag final_ensemble_interp
  python ecg_interpretability_extra.py ... --tasks gradcam ig
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, stats
from sklearn.metrics import (
    average_precision_score,
    auc,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ecg_deep_solution import CLASS_NAMES_ALL, load_datasets  # noqa: E402
from ecg_ensemble_eval import load_model_and_prep  # noqa: E402

PROJECT_ROOT = HERE.parent
ALL_TASKS = ["gradcam", "ig", "occlusion", "embedding", "calibration"]


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for num in plt.get_fignums():
        plt.figure(num).savefig(path, dpi=130, bbox_inches="tight")
    plt.close("all")


def transform_raw(preps, X_raw: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(prep.transform(X_raw)) for prep in preps]


def model_probs(model, xt: torch.Tensor, batch: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(xt), batch):
            logits = model(xt[i:i + batch])
            outs.append(torch.softmax(logits, dim=1).numpy())
    return np.concatenate(outs, axis=0)


def ensemble_probs(models, xt_list: list[torch.Tensor], batch: int = 512) -> np.ndarray:
    ps = [model_probs(m, xt, batch) for m, xt in zip(models, xt_list)]
    return np.mean(ps, axis=0)


def gradcam_maps(model, xt: torch.Tensor, targets: np.ndarray | None = None,
                 batch: int = 128, target_layer=None) -> np.ndarray:
    """Returns (N, 187) Grad-CAM maps (normalized 0..1) for target class (or predicted class)."""
    if target_layer is None:
        target_layer = model.features[7]
    model.eval()
    cams = []
    acts, grads = [], []
    h_f = target_layer.register_forward_hook(lambda m, i, o: acts.append(o))
    h_b = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0]))
    try:
        for i in range(0, len(xt), batch):
            xb = xt[i:i + batch]
            model.zero_grad(set_to_none=True)
            acts.clear(); grads.clear()
            out = model(xb)
            if targets is None:
                tb = out.argmax(dim=1)
            else:
                tb = torch.as_tensor(targets[i:i + batch]).long()
            loss = out.gather(1, tb.unsqueeze(1)).sum()
            loss.backward()
            act = acts[0].detach()   # (B,C,T)
            grad = grads[0].detach() # (B,C,T)
            w = grad.mean(dim=2, keepdim=True)
            cam = F.relu((w * act).sum(dim=1))  # (B,T)
            cam = cam / (cam.amax(dim=1, keepdim=True) + 1e-8)
            cam = F.interpolate(cam.unsqueeze(1), size=187, mode="linear", align_corners=False).squeeze(1)
            cams.append(cam.numpy())
    finally:
        h_f.remove(); h_b.remove()
    return np.concatenate(cams, axis=0)


def integrated_gradients(model, xt: torch.Tensor, targets: np.ndarray, steps: int = 32) -> np.ndarray:
    """IG for the target class logit, baseline=zeros. Returns (N,187) attributions."""
    model.eval()
    baseline = torch.zeros_like(xt)
    total_grad = torch.zeros_like(xt)
    tb = torch.as_tensor(targets).long()
    for s in range(steps):
        alpha = (s + 0.5) / steps
        xi = (baseline + alpha * (xt - baseline)).detach().requires_grad_(True)
        out = model(xi)
        loss = out.gather(1, tb.unsqueeze(1)).sum()
        grad = torch.autograd.grad(loss, xi)[0]
        total_grad += grad.detach()
    attr = (xt - baseline) * (total_grad / steps)
    return attr.sum(dim=1).numpy()


def smoothgrad(model, xt: torch.Tensor, targets: np.ndarray, n: int = 10, sigma: float = 0.02) -> np.ndarray:
    model.eval()
    tb = torch.as_tensor(targets).long()
    total = torch.zeros_like(xt)
    for _ in range(n):
        noisy = (xt + torch.randn_like(xt) * sigma).detach().requires_grad_(True)
        out = model(noisy)
        loss = out.gather(1, tb.unsqueeze(1)).sum()
        grad = torch.autograd.grad(loss, noisy)[0]
        total += grad.detach()
    return (total / n).abs().sum(dim=1).numpy()


def ece_top_label(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (conf >= lo) & (conf <= hi)
        else:
            m = (conf >= lo) & (conf < hi)
        if m.sum() > 0:
            ece += (m.sum() / len(y)) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def ece_classwise(probs: np.ndarray, y: np.ndarray, classes: list[int], n_bins: int = 10) -> dict:
    out = {}
    for ci, c in enumerate(classes):
        p = probs[:, ci]
        true = (y == c).astype(float)
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
            if m.sum() > 0:
                ece += (m.sum() / len(y)) * abs(true[m].mean() - p[m].mean())
        out[str(c)] = float(ece)
    return out


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-8, 1.0)) / T
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Extra interpretability analyses for ECG deep ensemble")
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="final_ensemble_interp")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "solution_outputs" / "interpretability")
    ap.add_argument("--shap-npz", type=Path, default=PROJECT_ROOT / "solution_outputs" / "shap" / "final_ensemble_shap" / "shap_values.npz")
    ap.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=ALL_TASKS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=512)
    args = ap.parse_args()

    t_start = time.time()
    out_dir = args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)

    # load models
    preps, models = [], []
    for ck in args.checkpoints:
        ckpt, prep, model = load_model_and_prep(ck)
        preps.append(prep); models.append(model)
    n_models = len(models)
    print(f"[info] models={n_models} tasks={args.tasks} -> {out_dir}")

    # load SHAP explanation sample (same 480 beats used for SHAP report)
    shap_data = np.load(args.shap_npz)
    X_exp_raw = shap_data["X_raw"].astype(np.float32)
    y_exp = shap_data["y_true"].astype(np.int64)
    shap_values = shap_data["shap_values"].astype(np.float32)  # (n,187,4)
    probs_exp = shap_data["probs"].astype(np.float32)
    y_pred_exp = shap_data["y_pred"].astype(np.int64)
    classes = [0, 1, 2, 3]
    print(f"[data] SHAP sample n={len(y_exp)} counts={np.bincount(y_exp, minlength=4).tolist()}")

    X_exp_t = transform_raw(preps, X_exp_raw)  # list of tensors per model
    # check raw preprocessing assumption for tensor-space masking
    maskable = all(p.scale_mode == "raw" and p.align == "none" and p.channels == "raw" for p in preps)
    print(f"[check] raw tensor-space masking supported: {maskable}")

    summary: dict = {"tag": args.tag, "checkpoints": [str(c) for c in args.checkpoints], "tasks": args.tasks}
    report_parts = [f"# Extra interpretability report — {args.tag}", "",
                    f"- Models: {', '.join(c.parent.name for c in args.checkpoints)}",
                    f"- SHAP explanation sample reused: {len(y_exp)} class-balanced test beats (120/class)", ""]

    # =====================================================================================
    # 1) Grad-CAM
    # =====================================================================================
    if "gradcam" in args.tasks:
        print("\n[task] Grad-CAM ...", flush=True)
        t0 = time.time()
        cams_models = [gradcam_maps(m, xt, targets=y_exp) for m, xt in zip(models, X_exp_t)]
        cams = np.mean(cams_models, axis=0)  # (n,187) normalized average
        # profiles per class and correlation with SHAP (true class attributions)
        cam_profiles = {}
        corr_cam = {}
        for c in classes:
            mask = y_exp == c
            cam_p = cams[mask].mean(axis=0)
            shap_p = np.mean(np.abs(shap_values[mask, :, c]), axis=0)
            cam_profiles[str(c)] = cam_p.tolist()
            rho, p = stats.spearmanr(cam_p, shap_p)
            corr_cam[str(c)] = {"spearman_rho": float(rho), "p_value": float(p)}
        # profile plot
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
        for ci, c in enumerate(classes):
            ax = axes.flatten()[ci]
            ax.plot(np.arange(187), cam_profiles[str(c)], color=colors[ci], lw=1.6)
            ax.fill_between(np.arange(187), 0, cam_profiles[str(c)], color=colors[ci], alpha=0.2)
            ax.set_title(f"Class {c}: {CLASS_NAMES_ALL[c]} (rho={corr_cam[str(c)]['spearman_rho']:.2f})")
            ax.set_xlabel("ECG sample index"); ax.set_ylabel("mean normalized Grad-CAM")
            ax.grid(alpha=0.3)
        plt.suptitle("Grad-CAM temporal profiles vs SHAP", y=1.02)
        plt.tight_layout(); save_fig(out_dir / "fig_gradcam_profiles_by_class.png")

        # representative examples from SHAP report (local indices 5,235,243,369) + most confident error 167
        rep_idx = {0: 5, 1: 235, 2: 243, 3: 369, "error": 167}
        fig, axes = plt.subplots(5, 1, figsize=(12, 15), sharex=True)
        for pi, key in enumerate([0, 1, 2, 3, "error"]):
            idx = rep_idx[key]
            if key == "error":
                target = int(y_pred_exp[idx])
                title = f"Most confident error: true C{y_exp[idx]} {CLASS_NAMES_ALL[y_exp[idx]]} -> pred C{y_pred_exp[idx]} {CLASS_NAMES_ALL[y_pred_exp[idx]]} (p={probs_exp[idx, y_pred_exp[idx]]:.3f})"
            else:
                target = int(key)
                title = f"Representative {CLASS_NAMES_ALL[key]} beat (true/pred C{key}, p={probs_exp[idx, key]:.3f})"
            cam_i = np.mean([
                gradcam_maps(m, xt[idx:idx + 1], targets=np.array([target]))[0]
                for m, xt in zip(models, X_exp_t)
            ], axis=0)
            ax = axes[pi]
            ax.plot(np.arange(187), X_exp_raw[idx], color="black", lw=1.3, label="ECG beat")
            ax.fill_between(np.arange(187), 0, 1, where=None, color="none")
            ax2 = ax.twinx()
            ax2.plot(np.arange(187), cam_i, color="tab:red", lw=1.6, alpha=0.85, label="Grad-CAM")
            ax2.fill_between(np.arange(187), 0, cam_i, color="tab:red", alpha=0.2)
            ax2.set_ylim(0, 1.05); ax2.set_ylabel("Grad-CAM", color="tab:red")
            ax.set_ylabel("Amplitude"); ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.25)
            lines = ax.get_lines() + ax2.get_lines()
            ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=8)
        axes[-1].set_xlabel("ECG sample index")
        plt.tight_layout(); save_fig(out_dir / "fig_gradcam_examples.png")
        # grad-cam target class was true class; for error example we used predicted class. Note in JSON.
        np.savez_compressed(out_dir / "gradcam_maps.npz", cams=cams, y_true=y_exp)
        summary["gradcam"] = {"correlation_with_shap_true_class": corr_cam, "runtime_sec": time.time() - t0,
                              "sample_accuracy_on_explained": float((y_pred_exp == y_exp).mean())}
        print(f"  gradcam done in {time.time()-t0:.1f}s; rho={ {k: round(v['spearman_rho'],2) for k,v in corr_cam.items()} }", flush=True)
        report_parts += ["## 1. Grad-CAM (1D)", "",
                         "Grad-CAM maps from the last convolutional block (`features[7]`), normalized per sample, averaged over both ensemble members; targeted at the true class for profile analysis and shown on 4 representative beats + the most confident error.",
                         "", "Spearman correlation of mean Grad-CAM profile with mean |SHAP| profile per class:",
                         "| Class | Spearman rho |", "|---|---:|"]
        for c in classes:
            report_parts.append(f"| {c} ({CLASS_NAMES_ALL[c]}) | {corr_cam[str(c)]['spearman_rho']:.3f} |")
        report_parts += ["", "Figures: `fig_gradcam_examples.png`, `fig_gradcam_profiles_by_class.png`", ""]

    # =====================================================================================
    # 2) Integrated Gradients + SmoothGrad
    # =====================================================================================
    if "ig" in args.tasks:
        print("\n[task] Integrated Gradients + SmoothGrad ...", flush=True)
        t0 = time.time()
        ig_models, sg_models = [], []
        for m, xt in zip(models, X_exp_t):
            ig_models.append(integrated_gradients(m, xt, y_exp, steps=32))
            sg_models.append(smoothgrad(m, xt, y_exp, n=10, sigma=0.02))
        ig_attr = np.mean(ig_models, axis=0)      # (n,187)
        sg_attr = np.mean(sg_models, axis=0)      # (n,187) abs
        # per-class profile correlations with SHAP
        ig_corr, sg_corr = {}, {}
        for c in classes:
            mask = y_exp == c
            shap_p = np.mean(np.abs(shap_values[mask, :, c]), axis=0)
            ig_p = np.mean(np.abs(ig_attr[mask]), axis=0)
            sg_p = np.mean(sg_attr[mask], axis=0)
            rho1, p1 = stats.spearmanr(shap_p, ig_p)
            rho2, p2 = stats.spearmanr(shap_p, sg_p)
            ig_corr[str(c)] = {"spearman_rho": float(rho1), "p_value": float(p1)}
            sg_corr[str(c)] = {"spearman_rho": float(rho2), "p_value": float(p2)}
        # global correlation across all sample-feature entries (true class)
        shap_true = np.stack([np.abs(shap_values[i, :, y_exp[i]]) for i in range(len(y_exp))])
        # IG is signed; compare signed and absolute correlations
        rho_signed, _ = stats.spearmanr(shap_true.ravel(), np.abs(ig_attr).ravel())
        rho_abs, _ = stats.spearmanr(shap_true.ravel(), np.abs(ig_attr).ravel())
        # profile comparison figure
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        for ci, c in enumerate(classes):
            mask = y_exp == c
            ax = axes.flatten()[ci]
            ax.plot(np.arange(187), np.mean(np.abs(shap_values[mask, :, c]), axis=0), label="mean |SHAP| (norm)", color="tab:blue")
            ax.plot(np.arange(187), np.mean(np.abs(ig_attr[mask]), axis=0), label="mean |IG| (norm)", color="tab:orange", ls="--")
            ax.plot(np.arange(187), np.mean(sg_attr[mask], axis=0), label="mean |SmoothGrad| (norm)", color="tab:green", ls=":")
            ax.set_title(f"Class {c}: {CLASS_NAMES_ALL[c]}")
            ax.set_xlabel("ECG sample index"); ax.set_ylabel("normalized attribution")
            ax.legend(fontsize=7); ax.grid(alpha=0.3)
        plt.suptitle("Attribution method comparison (per-class mean profiles)", y=1.02)
        plt.tight_layout(); save_fig(out_dir / "fig_ig_smoothgrad_vs_shap_profiles.png")
        # correlation bar chart
        fig, ax = plt.subplots(figsize=(8, 4.4))
        x = np.arange(4); w = 0.35
        ax.bar(x - w / 2, [ig_corr[str(c)]["spearman_rho"] for c in classes], w, label="IG vs SHAP")
        ax.bar(x + w / 2, [sg_corr[str(c)]["spearman_rho"] for c in classes], w, label="SmoothGrad vs SHAP")
        ax.set_xticks(x); ax.set_xticklabels([f"C{c} {CLASS_NAMES_ALL[c]}" for c in classes], fontsize=8)
        ax.set_ylabel("Spearman rho (profile)"); ax.set_ylim(0, 1)
        ax.set_title("Agreement of IG / SmoothGrad with SHAP per class")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout(); save_fig(out_dir / "fig_ig_smoothgrad_shap_agreement.png")
        np.savez_compressed(out_dir / "ig_smoothgrad_attributions.npz", ig_attr=ig_attr, smoothgrad_attr=sg_attr, y_true=y_exp)
        summary["ig"] = {"ig_vs_shap_spearman_by_class": ig_corr, "smoothgrad_vs_shap_spearman_by_class": sg_corr,
                         "global_abs_corr_all_entries": float(rho_abs), "runtime_sec": time.time() - t0}
        print(f"  IG/SmoothGrad done in {time.time()-t0:.1f}s; IG rho={ {k: round(v['spearman_rho'],2) for k,v in ig_corr.items()} }", flush=True)
        report_parts += ["## 2. Integrated Gradients & SmoothGrad", "",
                         "IG (baseline = zero/flatline beat, 32 steps) and SmoothGrad (10 noisy copies, sigma=0.02) were computed for the true class logit on the same 480 explained beats, averaged over the ensemble, and compared with SHAP profiles.",
                         "", "| Class | IG vs SHAP Spearman rho | SmoothGrad vs SHAP Spearman rho |", "|---|---:|---:|"]
        for c in classes:
            report_parts.append(f"| {c} ({CLASS_NAMES_ALL[c]}) | {ig_corr[str(c)]['spearman_rho']:.3f} | {sg_corr[str(c)]['spearman_rho']:.3f} |")
        report_parts += ["", f"Global entry-wise |IG| vs |SHAP| Spearman rho: {rho_abs:.3f}. Figures: `fig_ig_smoothgrad_vs_shap_profiles.png`, `fig_ig_smoothgrad_shap_agreement.png`.", ""]

    # =====================================================================================
    # 3) Occlusion, region ablation, deletion/insertion faithfulness
    # =====================================================================================
    if "occlusion" in args.tasks:
        print("\n[task] Occlusion / region ablation / deletion-insertion ...", flush=True)
        t0 = time.time()
        n = len(y_exp)
        p_true_base = probs_exp[np.arange(n), y_exp]
        acc_base = float((y_pred_exp == y_exp).mean())
        if not maskable:
            print("  [warn] checkpoints not raw/no-align; skipping tensor-space occlusion")
        else:
            # ---- sliding window occlusion (window=11, stride=4) ----
            win, stride = 11, 4
            starts = list(range(0, 187 - win + 1, stride))
            if starts[-1] + win < 187:
                starts.append(187 - win)
            p0 = ensemble_probs(models, X_exp_t, batch=args.batch)  # sanity
            drop_mat = np.zeros((len(starts), n), dtype=np.float32)
            for wi, st in enumerate(starts):
                xt_masked = []
                for xt in X_exp_t:
                    m = xt.clone(); m[:, :, st:st + win] = 0.0
                    xt_masked.append(m)
                pm = ensemble_probs(models, xt_masked, batch=args.batch)
                drop_mat[wi] = p0[np.arange(n), y_exp] - pm[np.arange(n), y_exp]
            centers = np.array(starts) + win / 2.0
            # save profile CSV
            prof_rows = []
            for c in classes:
                mask = y_exp == c
                mean_d = drop_mat[:, mask].mean(axis=1)
                sem_d = drop_mat[:, mask].std(axis=1) / np.sqrt(mask.sum())
                for wi, st in enumerate(starts):
                    prof_rows.append({"class": c, "window_start": st, "window_center": float(centers[wi]),
                                      "mean_true_prob_drop": float(mean_d[wi]), "sem": float(sem_d[wi])})
            pd.DataFrame(prof_rows).to_csv(out_dir / "occlusion_profiles.csv", index=False)
            fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
            for ci, c in enumerate(classes):
                mask = y_exp == c
                ax = axes.flatten()[ci]
                mean_d = drop_mat[:, mask].mean(axis=1); sem_d = drop_mat[:, mask].std(axis=1) / np.sqrt(mask.sum())
                ax.plot(centers, mean_d, color=colors[ci], lw=1.7)
                ax.fill_between(centers, mean_d - sem_d, mean_d + sem_d, color=colors[ci], alpha=0.2)
                ax.set_title(f"Occlusion ({win}-sample window) - Class {c} {CLASS_NAMES_ALL[c]}")
                ax.set_xlabel("Window center index"); ax.set_ylabel("Drop in true-class probability")
                ax.grid(alpha=0.3)
            plt.suptitle("Sliding-window occlusion importance (zeroing window)", y=1.02)
            plt.tight_layout(); save_fig(out_dir / "fig_occlusion_profiles.png")

            # ---- region ablation ----
            regions = {"early_0_45": (0, 46), "Rpeak_0_20": (0, 21), "middle_46_120": (46, 121),
                       "Fusion_mid_80_100": (80, 101), "late_121_186": (121, 187)}
            ablation = []
            for rname, (a, b) in regions.items():
                xt_masked = []
                for xt in X_exp_t:
                    m = xt.clone(); m[:, :, a:b] = 0.0
                    xt_masked.append(m)
                pm = ensemble_probs(models, xt_masked, batch=args.batch)
                acc_after = float((pm.argmax(1) == y_exp).mean())
                row = {"region": rname, "start": a, "end": b, "accuracy_after": acc_after,
                       "accuracy_drop": acc_base - acc_after,
                       "mean_true_prob_drop": float(np.mean(p_true_base - pm[np.arange(n), y_exp]))}
                for c in classes:
                    m_c = y_exp == c
                    row[f"prob_drop_class{c}"] = float(np.mean(p_true_base[m_c] - pm[m_c, y_exp[m_c]]))
                ablation.append(row)
            ablation_df = pd.DataFrame(ablation)
            ablation_df.to_csv(out_dir / "region_ablation.csv", index=False)

            # ---- deletion / insertion curves using SHAP ranking ----
            shap_true = np.stack([np.abs(shap_values[i, :, y_exp[i]]) for i in range(n)])  # (n,187)
            rank_shap = np.argsort(-shap_true, axis=1)  # descending importance
            rank_rand = np.argsort(rng.rand(n, 187), axis=1)

            def rank_to_pos(rank):
                pos = np.empty_like(rank)
                np.put_along_axis(pos, rank, np.arange(187)[None, :].repeat(n, axis=0), axis=1)
                return pos

            ks = [0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 110, 130, 150, 170, 187]
            di_rows = []
            di_summary = {}
            for ranking_name, rank in [("shap", rank_shap), ("random", rank_rand)]:
                pos = rank_to_pos(rank)  # pos[i, f] = rank position of feature f
                for mode in ["deletion", "insertion"]:
                    vals = {c: [] for c in classes}
                    prob_curves = []
                    for k in ks:
                        if mode == "deletion":
                            keep = torch.from_numpy((pos >= k).astype(np.float32))[:, None, :]
                        else:
                            keep = torch.from_numpy((pos < k).astype(np.float32))[:, None, :]
                        xt_masked = [xt * keep for xt in X_exp_t]
                        pm = ensemble_probs(models, xt_masked, batch=args.batch)
                        pt = pm[np.arange(n), y_exp]
                        prob_curves.append(pt)
                        for c in classes:
                            vals[c].append(float(pt[y_exp == c].mean()))
                    di_summary[f"{mode}_{ranking_name}"] = {
                        str(c): float(np.trapz(vals[c], ks) / 187.0) for c in classes
                    }
                    for c in classes:
                        for k, v in zip(ks, vals[c]):
                            di_rows.append({"ranking": ranking_name, "mode": mode, "class": c, "k": k, "mean_true_prob": v})
            di_df = pd.DataFrame(di_rows)
            di_df.to_csv(out_dir / "deletion_insertion_curves.csv", index=False)
            fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
            for ci, c in enumerate(classes):
                ax = axes.flatten()[ci]
                for mode, ls in [("deletion", "-"), ("insertion", "--")]:
                    for rk, lcol in [("shap", colors[ci]), ("random", "gray")]:
                        sub = di_df[(di_df["class"] == c) & (di_df["mode"] == mode) & (di_df["ranking"] == rk)]
                        ax.plot(sub["k"], sub["mean_true_prob"], ls=ls, color=lcol, lw=1.6,
                                label=f"{mode} ({rk})", alpha=0.9 if rk == "shap" else 0.6)
                ax.set_title(f"Faithfulness - Class {c} {CLASS_NAMES_ALL[c]}")
                ax.set_xlabel("k (number of features)"); ax.set_ylabel("Mean true-class probability")
                ax.legend(fontsize=6.5); ax.grid(alpha=0.3)
            plt.suptitle("Deletion / insertion curves by SHAP ranking vs random ranking", y=1.02)
            plt.tight_layout(); save_fig(out_dir / "fig_deletion_insertion_curves.png")

            summary["occlusion"] = {
                "window": win, "stride": stride, "baseline_acc": acc_base,
                "region_ablation": ablation,
                "deletion_insertion_auc": di_summary,
                "runtime_sec": time.time() - t0,
            }
            print(f"  occlusion/DI done in {time.time()-t0:.1f}s; baseline acc={acc_base:.3f}; shap del AUC class0/3={di_summary['deletion_shap']['0']:.2f}/{di_summary['deletion_shap']['3']:.2f} vs random {di_summary['deletion_random']['0']:.2f}/{di_summary['deletion_random']['3']:.2f}", flush=True)
            report_parts += ["## 3. Occlusion / Region Ablation / Deletion-Insertion Faithfulness", "",
                             f"Sliding-window occlusion (window=11, stride≈4) on 480 explained beats; region zeroing; deletion/insertion curves comparing SHAP ranking against random ranking (mean true-class probability; AUC via trapezoid over k/187).",
                             "", "Region ablation (zeroing region):", "",
                             "| Region | Acc after | Acc drop | Mean true-prob drop |", "|---|---:|---:|---:|"]
            for row in ablation:
                report_parts.append(f"| {row['region']} | {row['accuracy_after']:.4f} | {row['accuracy_drop']:.4f} | {row['mean_true_prob_drop']:.4f} |")
            report_parts += ["", "Deletion-insertion areas (mean over k, normalized by 187; lower deletion = more faithful; higher insertion = better):", "",
                             "| Ranking | Mode | C0 | C1 | C2 | C3 |", "|---|---|---:|---:|---:|---:|"]
            for key in ["deletion_shap", "deletion_random", "insertion_shap", "insertion_random"]:
                mode, rk = key.split("_")
                report_parts.append(f"| {rk} | {mode} | " + " | ".join(f"{di_summary[key][str(c)]:.3f}" for c in classes) + " |")
            report_parts += ["", "Figures: `fig_occlusion_profiles.png`, `fig_deletion_insertion_curves.png`; tables: `occlusion_profiles.csv`, `region_ablation.csv`, `deletion_insertion_curves.csv`.", ""]

    # =====================================================================================
    # 4) Embeddings: UMAP / t-SNE / PCA, prototypes, nearest-neighbor error analysis
    # =====================================================================================
    if "embedding" in args.tasks:
        print("\n[task] Embedding projections / prototypes / nearest neighbors ...", flush=True)
        t0 = time.time()
        try:
            import umap
            from sklearn.manifold import TSNE
            from sklearn.decomposition import PCA
        except Exception as e:
            print("  [warn] umap/sklearn import failed:", e); raise

        X_train, y_train, X_test, y_test = load_datasets(PROJECT_ROOT / "data", False, PROJECT_ROOT / "solution_outputs" / "cache")

        def extract_embeddings(model, xt: torch.Tensor, batch: int = 512) -> np.ndarray:
            feats = []
            h = model.head[2].register_forward_hook(lambda m, i, o: feats.append(o.detach().cpu().numpy()))
            model.eval()
            try:
                with torch.no_grad():
                    for i in range(0, len(xt), batch):
                        model(xt[i:i + batch])
            finally:
                h.remove()
            return np.concatenate(feats, axis=0)

        # stratified test subset: up to 500 per class (all 162 Fusion) -> 1662 beats
        sub_idx = []
        per_class = 500
        for c in classes:
            idx_c = np.where(y_test == c)[0]
            take = min(per_class, len(idx_c))
            sub_idx.extend(sorted(rng.choice(idx_c, size=take, replace=False).tolist()))
        sub_idx = np.array(sub_idx, dtype=np.int64)
        X_sub_raw, y_sub = X_test[sub_idx], y_test[sub_idx]
        X_sub_t = transform_raw(preps, X_sub_raw)
        X_tr_t = transform_raw(preps, X_train)
        # embeddings: concatenate 64-d penultimate ReLU features from both models
        emb_models_test, emb_models_train = [], []
        for m, xt_sub, xt_tr in zip(models, X_sub_t, X_tr_t):
            emb_models_test.append(extract_embeddings(m, xt_sub))
            emb_models_train.append(extract_embeddings(m, xt_tr))
        emb_sub = np.concatenate(emb_models_test, axis=1)
        emb_tr = np.concatenate(emb_models_train, axis=1)
        probs_sub = ensemble_probs(models, X_sub_t, batch=args.batch)
        pred_sub = probs_sub.argmax(1)
        wrong_sub = pred_sub != y_sub
        print(f"  extracted embeddings subset={emb_sub.shape} train={emb_tr.shape}; subset acc={((~wrong_sub).mean()):.4f}", flush=True)

        # standardized embedding space (fit scaler on train embeddings for consistent distance / viz)
        scaler = StandardScaler().fit(emb_tr)
        emb_tr_s = scaler.transform(emb_tr)
        emb_sub_s = scaler.transform(emb_sub)
        # silhouette on subset
        sil = float(silhouette_score(emb_sub_s, y_sub))
        # nearest-centroid classifier (fit on train embeddings)
        centroids = np.stack([emb_tr_s[y_train == c].mean(0) for c in classes])
        d_sub_c = np.linalg.norm(emb_sub_s[:, None, :] - centroids[None, :, :], axis=2)
        nc_pred = d_sub_c.argmin(1)
        nearest_centroid_acc = float((nc_pred == y_sub).mean())

        # projections on subset
        pca = PCA(n_components=2, random_state=args.seed)
        proj_pca = pca.fit_transform(emb_sub_s)
        tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=args.seed)
        proj_tsne = tsne.fit_transform(emb_sub_s)
        umap_model = umap.UMAP(n_neighbors=20, min_dist=0.1, n_components=2, random_state=args.seed)
        proj_umap = umap_model.fit_transform(emb_sub_s)
        sil2d = {
            "pca": float(silhouette_score(proj_pca, y_sub)),
            "tsne": float(silhouette_score(proj_tsne, y_sub)),
            "umap": float(silhouette_score(proj_umap, y_sub)),
        }
        # combined 1x3 plot
        fig, axes = plt.subplots(1, 3, figsize=(20, 6.2))
        sil_key = {"UMAP": "umap", "t-SNE": "tsne", "PCA": "pca"}
        for ax, (name, proj) in zip(axes, [("UMAP", proj_umap), ("t-SNE", proj_tsne), ("PCA", proj_pca)]):
            sc = ax.scatter(proj[:, 0], proj[:, 1], c=y_sub, cmap="tab10", s=8, alpha=0.55, vmin=-0.5, vmax=3.5)
            if wrong_sub.any():
                ax.scatter(proj[wrong_sub, 0], proj[wrong_sub, 1], facecolors="none", edgecolors="black", s=32, linewidths=0.9, label="misclassified")
                ax.legend(fontsize=8, loc="upper right")
            ax.set_title(f"{name} projection of penultimate embeddings\n(silhouette 128-D={sil:.3f}, 2-D={sil2d[sil_key[name]]:.3f})")
            ax.set_xlabel(f"{name} 1"); ax.set_ylabel(f"{name} 2"); ax.grid(alpha=0.2)
        plt.tight_layout(); save_fig(out_dir / "fig_embedding_projections.png")
        # save projection table
        pd.DataFrame({
            "test_row": sub_idx, "true_class": y_sub, "predicted_class": pred_sub, "correct": (~wrong_sub).astype(int),
            "umap_1": proj_umap[:, 0], "umap_2": proj_umap[:, 1],
            "tsne_1": proj_tsne[:, 0], "tsne_2": proj_tsne[:, 1],
            "pca_1": proj_pca[:, 0], "pca_2": proj_pca[:, 1],
        }).to_csv(out_dir / "embedding_projections.csv", index=False)
        np.savez_compressed(out_dir / "embedding_subset.npz", embeddings=emb_sub, y_true=y_sub, test_rows=sub_idx)

        # class prototypes: nearest real beat to class centroid (in standardized embedding space)
        proto_indices = {}
        fig, axes = plt.subplots(2, 2, figsize=(14, 7.5))
        for ci, c in enumerate(classes):
            mask_c = y_sub == c
            sub_indices_c = np.where(mask_c)[0]
            centroid_c = emb_sub_s[sub_indices_c].mean(0)
            dists = np.linalg.norm(emb_sub_s[sub_indices_c] - centroid_c, axis=1)
            pick = int(sub_indices_c[np.argmin(dists)])
            proto_indices[str(c)] = {"subset_index": pick, "test_row": int(sub_idx[pick]),
                                     "distance_to_centroid": float(dists.min()),
                                     "predicted_class": int(pred_sub[pick]), "prob": float(probs_sub[pick, c])}
            ax = axes.flatten()[ci]
            ax.plot(np.arange(187), X_sub_raw[pick], color=colors[ci], lw=1.6)
            ax.fill_between(np.arange(187), 0, X_sub_raw[pick], color=colors[ci], alpha=0.2)
            ax.set_title(f"Prototype (closest real beat to centroid) - Class {c} {CLASS_NAMES_ALL[c]}\ntest row {int(sub_idx[pick])}, pred C{pred_sub[pick]} (p={probs_sub[pick, c]:.3f})", fontsize=9)
            ax.set_xlabel("ECG sample index"); ax.set_ylabel("Amplitude"); ax.grid(alpha=0.3)
        plt.tight_layout(); save_fig(out_dir / "fig_embedding_prototypes.png")

        # nearest training neighbors for most confident misclassified test beats
        nn_info = []
        wrong_idx = np.where(wrong_sub)[0]
        if len(wrong_idx):
            wrong_conf = probs_sub[wrong_idx, pred_sub[wrong_idx]]
            top_wrong = wrong_idx[np.argsort(-wrong_conf)[:2]]
            fig, axes = plt.subplots(len(top_wrong), 6, figsize=(18, 5.6 if len(top_wrong) == 1 else 8.5))
            if len(top_wrong) == 1:
                axes = axes[None, :]
            for ri, wi in enumerate(top_wrong):
                d = np.linalg.norm(emb_tr_s - emb_sub_s[wi], axis=1)
                nn5 = np.argpartition(d, 5)[:5]
                nn5 = nn5[np.argsort(d[nn5])]
                axes[ri, 0].plot(np.arange(187), X_sub_raw[wi], color="black", lw=1.5)
                axes[ri, 0].set_title(f"TEST ERROR\nrow {int(sub_idx[wi])}: true C{y_sub[wi]} -> pred C{pred_sub[wi]}\n(p={probs_sub[wi, pred_sub[wi]]:.2f})", fontsize=8, color="tab:red")
                for ni, tri in enumerate(nn5):
                    ax = axes[ri, ni + 1]
                    ax.plot(np.arange(187), X_train[tri], color="tab:blue", lw=1.3)
                    ax.set_title(f"train NN{ni+1}\nlabel C{y_train[tri]}\nd={d[tri]:.2f}", fontsize=8)
                    ax.grid(alpha=0.2)
                for ax in axes[ri]:
                    ax.set_xticks([]); ax.set_yticks([])
                nn_info.append({
                    "test_subset_index": int(wi), "test_row": int(sub_idx[wi]),
                    "true_class": int(y_sub[wi]), "pred_class": int(pred_sub[wi]),
                    "prob_pred": float(probs_sub[wi, pred_sub[wi]]),
                    "neighbor_labels": [int(y_train[t]) for t in nn5],
                    "neighbor_distances": [float(d[t]) for t in nn5],
                    "neighbors_match_true": int(sum(y_train[t] == y_sub[wi] for t in nn5)),
                    "neighbors_match_pred": int(sum(y_train[t] == pred_sub[wi] for t in nn5)),
                })
            plt.suptitle("Nearest training neighbors (standardized penultimate embeddings) of the most confident test errors", y=1.0)
            plt.tight_layout(); save_fig(out_dir / "fig_error_nearest_training_neighbors.png")
        summary["embedding"] = {
            "subset_size": int(len(sub_idx)), "subset_class_counts": np.bincount(y_sub, minlength=4).tolist(),
            "subset_accuracy": float((~wrong_sub).mean()),
            "silhouette_128d": sil, "silhouette_2d": sil2d,
            "nearest_centroid_accuracy_on_subset": nearest_centroid_acc,
            "prototype_indices": proto_indices, "nearest_neighbor_error_analysis": nn_info,
            "runtime_sec": time.time() - t0,
        }
        print(f"  embedding done in {time.time()-t0:.1f}s; silhouette={sil:.3f}; nearest-centroid acc={nearest_centroid_acc:.3f}; errors={len(wrong_idx)}", flush=True)
        report_parts += ["## 4. Embedding Structure, Prototypes & Nearest Neighbors", "",
                         f"Penultimate 64-D ReLU features from both ensemble members concatenated (128-D). Stratified test subset n={len(sub_idx)} ({np.bincount(y_sub,minlength=4).tolist()} per class 0-3; all 162 Fusion beats). Standardized using training-set embedding statistics.",
                         f"- Silhouette score (128-D embedding, test subset): **{sil:.3f}**; nearest-centroid accuracy using training centroids: **{nearest_centroid_acc:.4f}** (subset accuracy of ensemble {float((~wrong_sub).mean()):.4f}).",
                         f"- Silhouette in 2-D projections — UMAP: {sil2d['umap']:.3f}, t-SNE: {sil2d['tsne']:.3f}, PCA: {sil2d['pca']:.3f}.",
                         "- Embedding projections: `fig_embedding_projections.png`; prototype real beats: `fig_embedding_prototypes.png`; error nearest-neighbor panel: `fig_error_nearest_training_neighbors.png`; tables: `embedding_projections.csv`, `embedding_subset.npz`.",
                         ""]
        if nn_info:
            report_parts += ["Most confident test errors — nearest training neighbors (5-NN):", ""]
            for rec in nn_info:
                report_parts.append(f"- Test row {rec['test_row']} true C{rec['true_class']} -> pred C{rec['pred_class']} (p={rec['prob_pred']:.3f}); neighbor labels {rec['neighbor_labels']} (match true: {rec['neighbors_match_true']}/5, match pred: {rec['neighbors_match_pred']}/5).")
            report_parts.append("")

    # =====================================================================================
    # 5) Calibration, uncertainty, ROC/PR curves
    # =====================================================================================
    if "calibration" in args.tasks:
        print("\n[task] Calibration / uncertainty / ROC-PR ...", flush=True)
        t0 = time.time()
        X_train, y_train, X_test, y_test = load_datasets(PROJECT_ROOT / "data", False, PROJECT_ROOT / "solution_outputs" / "cache")
        # test per-model probabilities for disagreement analysis
        X_test_t = transform_raw(preps, X_test)
        p_models = [model_probs(m, xt, args.batch) for m, xt in zip(models, X_test_t)]
        probs_test = np.mean(p_models, axis=0)
        pred_test = probs_test.argmax(1)
        correct_test = (pred_test == y_test).astype(int)

        # validation probabilities (same split as training: seed 42, val_frac 0.1, stratified)
        X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
            X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
        )
        X_va_t = transform_raw(preps, X_va_raw)
        p_models_va = [model_probs(m, xt, args.batch) for m, xt in zip(models, X_va_t)]
        probs_val = np.mean(p_models_va, axis=0)

        # ROC / PR curves per class
        fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13.5, 5.4))
        roc_aucs, pr_aucs = {}, {}
        for ci, c in enumerate(classes):
            y_bin = (y_test == c).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, probs_test[:, c])
            roc_a = auc(fpr, tpr); ap = average_precision_score(y_bin, probs_test[:, c])
            roc_aucs[str(c)] = float(roc_a); pr_aucs[str(c)] = float(ap)
            ax_roc.plot(fpr, tpr, color=colors[ci], lw=1.6, label=f"C{c} {CLASS_NAMES_ALL[c]} AUC={roc_a:.4f}")
            prec, rec, _ = precision_recall_curve(y_bin, probs_test[:, c])
            ax_pr.plot(rec, prec, color=colors[ci], lw=1.6, label=f"C{c} AP={ap:.4f}")
        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4); ax_roc.set_xlabel("False positive rate"); ax_roc.set_ylabel("True positive rate")
        ax_roc.set_title("ROC curves (one-vs-rest, test)"); ax_roc.legend(fontsize=7.5); ax_roc.grid(alpha=0.3)
        ax_pr.set_xlabel("Recall"); ax_pr.set_ylabel("Precision"); ax_pr.set_title("Precision-Recall curves (test)")
        ax_pr.legend(fontsize=7.5); ax_pr.grid(alpha=0.3)
        plt.tight_layout(); save_fig(out_dir / "fig_roc_pr_curves.png")
        print(f"  ROC/PR saved; per-class AUC={ {k: round(v,4) for k,v in roc_aucs.items()} }", flush=True)

        # Calibration metrics
        conf_test = probs_test.max(1)
        ece_before = ece_top_label(probs_test, y_test)
        classwise_ece_before = ece_classwise(probs_test, y_test, classes)
        brier_classes = {str(c): float(brier_score_loss((y_test == c).astype(int), probs_test[:, c])) for c in classes}
        nll_before = float(-np.mean(np.log(np.clip(probs_test[np.arange(len(y_test)), y_test], 1e-8, 1.0))))
        # temperature scaling fitted on validation only
        logits_val = np.log(np.clip(probs_val, 1e-8, 1.0))
        y_va = y_va.astype(int)
        def nll_for_T(T):
            p = apply_temperature(probs_val, T)
            return float(-np.mean(np.log(np.clip(p[np.arange(len(y_va)), y_va], 1e-8, 1.0))))
        res = optimize.minimize_scalar(nll_for_T, bounds=(0.2, 5.0), method="bounded")
        T_opt = float(res.x)
        probs_test_T = apply_temperature(probs_test, T_opt)
        ece_after = ece_top_label(probs_test_T, y_test)
        classwise_ece_after = ece_classwise(probs_test_T, y_test, classes)
        nll_after = float(-np.mean(np.log(np.clip(probs_test_T[np.arange(len(y_test)), y_test], 1e-8, 1.0))))
        brier_after = {str(c): float(brier_score_loss((y_test == c).astype(int), probs_test_T[:, c])) for c in classes}
        # test NLL before/after
        # reliability diagrams (top-label)
        def reliability_data(probs, y, n_bins=10):
            conf = probs.max(1); pred = probs.argmax(1); corr = (pred == y).astype(float)
            bins = np.linspace(0, 1, n_bins + 1)
            xs, accs, counts, confs = [], [], [], []
            for i in range(n_bins):
                lo, hi = bins[i], bins[i + 1]
                m = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
                xs.append((lo + hi) / 2)
                if m.sum() > 0:
                    accs.append(corr[m].mean()); confs.append(conf[m].mean()); counts.append(int(m.sum()))
                else:
                    accs.append(np.nan); confs.append(np.nan); counts.append(0)
            return np.array(xs), np.array(accs), np.array(confs), np.array(counts)

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
        for ax, (probs, title) in zip(axes, [(probs_test, f"Before temperature scaling (ECE={ece_before:.4f})"),
                                              (probs_test_T, f"After temperature scaling T={T_opt:.2f} (ECE={ece_after:.4f})")]):
            xs, accs, confs, counts = reliability_data(probs, y_test)
            ax.bar(xs, accs, width=0.085, alpha=0.55, color="tab:blue", label="empirical accuracy")
            ax.plot(xs[~np.isnan(confs)], confs[~np.isnan(confs)], "r--o", label="mean confidence")
            ax.plot([0, 1], [0, 1], "k:", alpha=0.4)
            ax.set_xlabel("Confidence bin"); ax.set_ylabel("Accuracy"); ax.set_title(title)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.05); ax.grid(alpha=0.3); ax.legend(fontsize=8)
        plt.tight_layout(); save_fig(out_dir / "fig_calibration_reliability.png")

        # Confidence histogram correct vs incorrect
        fig, ax = plt.subplots(figsize=(9, 4.8))
        bins = np.linspace(0, 1, 31)
        ax.hist(conf_test[correct_test == 1], bins=bins, alpha=0.65, label=f"Correct ({(correct_test==1).sum():,})", color="tab:green", density=True)
        ax.hist(conf_test[correct_test == 0], bins=bins, alpha=0.65, label=f"Incorrect ({(correct_test==0).sum():,})", color="tab:red", density=True)
        ax.set_yscale("log"); ax.set_xlabel("Max predicted probability (confidence)"); ax.set_ylabel("Density (log scale)")
        ax.set_title("Confidence distribution: correct vs incorrect predictions"); ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout(); save_fig(out_dir / "fig_confidence_histogram.png")

        # Risk-coverage curve
        order = np.argsort(-conf_test)
        sorted_corr = correct_test[order]
        cov = np.arange(1, len(sorted_corr) + 1) / len(sorted_corr)
        risk = 1.0 - np.cumsum(sorted_corr) / np.arange(1, len(sorted_corr) + 1)
        fig, ax = plt.subplots(figsize=(9, 4.8))
        ax.plot(cov, risk * 100, color="tab:red", lw=1.8)
        ax.set_xlabel("Coverage (fraction of most-confident predictions kept)")
        ax.set_ylabel("Error rate on kept predictions (%)")
        ax.set_title("Risk–coverage curve (test set)"); ax.grid(alpha=0.3)
        # annotate selected coverages
        for target in [0.5, 0.8, 0.9, 0.95, 0.99]:
            idx = int(target * len(risk)) - 1
            ax.plot(cov[idx], risk[idx] * 100, "o", color="black", ms=3)
            ax.annotate(f"{target*100:.0f}%: {risk[idx]*100:.2f}% err", (cov[idx], risk[idx] * 100), fontsize=7, xytext=(3, 5), textcoords="offset points")
        plt.tight_layout(); save_fig(out_dir / "fig_risk_coverage.png")

        # Ensemble disagreement
        if n_models >= 2:
            dis = 0.5 * np.abs(p_models[0] - p_models[1]).sum(axis=1)  # total variation
            try:
                dis_auc = float(roc_auc_score((correct_test == 0).astype(int), dis))
            except Exception:
                dis_auc = None
            fig, ax = plt.subplots(figsize=(9, 4.8))
            bins_d = np.linspace(0, max(0.05, float(dis.max())), 40)
            ax.hist(dis[correct_test == 1], bins=bins_d, alpha=0.65, density=True, label="Correct", color="tab:green")
            ax.hist(dis[correct_test == 0], bins=bins_d, alpha=0.65, density=True, label="Incorrect", color="tab:red")
            ax.set_yscale("log"); ax.set_xlabel("Inter-model total-variation disagreement"); ax.set_ylabel("Density (log scale)")
            ax.set_title(f"Ensemble disagreement vs error (error-detection AUC={dis_auc if dis_auc is not None else float('nan'):.3f})")
            ax.legend(); ax.grid(alpha=0.3)
            plt.tight_layout(); save_fig(out_dir / "fig_ensemble_disagreement.png")
        else:
            dis = np.zeros(len(y_test)); dis_auc = None

        # entropy and uncertainty CSV
        entropy = -np.sum(probs_test * np.log(np.clip(probs_test, 1e-12, 1.0)), axis=1)
        unc_df = pd.DataFrame({
            "test_row": np.arange(len(y_test)), "true_class": y_test, "predicted_class": pred_test,
            "correct": correct_test, "prob_class_0": probs_test[:, 0], "prob_class_1": probs_test[:, 1],
            "prob_class_2": probs_test[:, 2], "prob_class_3": probs_test[:, 3],
            "confidence": conf_test, "entropy": entropy, "ensemble_disagreement": dis,
            "confidence_calibrated": probs_test_T.max(1),
        })
        unc_df.to_csv(out_dir / "test_uncertainty.csv", index=False)
        summary["calibration"] = {
            "roc_auc_per_class": roc_aucs, "pr_ap_per_class": pr_aucs,
            "ece_top_label_before": ece_before, "ece_top_label_after_temp": ece_after,
            "ece_classwise_before": classwise_ece_before, "ece_classwise_after_temp": classwise_ece_after,
            "brier_per_class_before": brier_classes, "brier_per_class_after_temp": brier_after,
            "nll_before": nll_before, "nll_after_temp": nll_after, "temperature_T": T_opt,
            "disagreement_error_detection_auc": dis_auc,
            "accuracy_at_90_coverage": float(1 - risk[int(0.9 * len(risk)) - 1]),
            "runtime_sec": time.time() - t0,
        }
        print(f"  calibration done in {time.time()-t0:.1f}s; ECE {ece_before:.4f} -> {ece_after:.4f} (T={T_opt:.2f}); disagreement AUC={dis_auc}", flush=True)
        report_parts += ["## 5. Calibration, Uncertainty, ROC/PR", "",
                         f"- Per-class ROC AUC: " + ", ".join(f"C{c}={roc_aucs[str(c)]:.4f}" for c in classes),
                         f"- Per-class PR average precision: " + ", ".join(f"C{c}={pr_aucs[str(c)]:.4f}" for c in classes),
                         f"- Top-label ECE before calibration: **{ece_before:.4f}**; after validation-fitted temperature scaling (T={T_opt:.3f}): **{ece_after:.4f}**.",
                         f"- NLL before: {nll_before:.4f}; after temperature scaling: {nll_after:.4f}.",
                         "- Classwise ECE before: " + ", ".join(f"C{c}={classwise_ece_before[str(c)]:.4f}" for c in classes),
                         "- Classwise ECE after: " + ", ".join(f"C{c}={classwise_ece_after[str(c)]:.4f}" for c in classes),
                         "- Brier score per class before: " + ", ".join(f"C{c}={brier_classes[str(c)]:.4f}" for c in classes),
                         f"- Error-detection AUC using inter-model disagreement: {dis_auc if dis_auc is not None else 'n/a'} (higher = disagreement flags errors).",
                         f"- Accuracy at 90% confidence coverage: {summary['calibration']['accuracy_at_90_coverage']:.4f}.",
                         "",
                         "Figures: `fig_roc_pr_curves.png`, `fig_calibration_reliability.png`, `fig_confidence_histogram.png`, `fig_risk_coverage.png`, `fig_ensemble_disagreement.png`. Per-beat uncertainty table: `test_uncertainty.csv`.",
                         ""]

    # ---------------------------------------------------------------------------------------
    # save summaries
    # ---------------------------------------------------------------------------------------
    summary["runtime_sec"] = time.time() - t_start
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text("\n".join(report_parts) + "\n", encoding="utf-8")
    print(f"\n[done] interpretability tasks={args.tasks} in {time.time()-t_start:.1f}s -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
