#!/usr/bin/env python
"""
SHAP explainability analysis for the new deep-learning ECG heartbeat models.

Uses shap.GradientExplainer (expected gradients, works for PyTorch CNNs) to explain
the logits of one or more checkpoints, averaging attributions for an ensemble.

What is produced (under <out-dir>/<tag>/):
  - shap_values.npz                 full arrays (sampled balanced test set; values (n,187,classes))
  - top_features_by_class.csv       ranked temporal features by mean |SHAP| per class
  - fig_shap_beeswarm_class*.png    per-class SHAP beeswarm (top features)
  - fig_shap_bar_4classes.png       2x2 SHAP bar summary per class (like original project summary)
  - fig_mean_abs_shap_by_class.png  mean |SHAP| across the 187 time indices per class
  - fig_top_features.png            overall top-15 time indices by mean |SHAP|
  - fig_single_beat_class*.png      representative correctly classified beat + SHAP bars (one per class)
  - fig_misclassified_example.png   most confident error, waveform + SHAP bars
  - fig_shap_heatmap_class3_example.png  sample x classes attribution heatmap (Fusion example)
  - fig_waterfall_class0.png / fig_waterfall_class3.png  local explanations (when supported)
  - shap_report.md / shap_report.json  written summary of findings & top indices

Usage:
  python ecg_shap_analysis.py --checkpoints solution_outputs/runs/full_os10/model.pt ^
      solution_outputs/runs/full_os15/model.pt --tag final_ensemble_shap --per-class 150
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ecg_deep_solution import (  # noqa: E402
    CLASS_NAMES_ALL,
    Preprocessor,
    build_model,
    load_datasets,
)
from ecg_ensemble_eval import load_model_and_prep  # noqa: E402

PROJECT_ROOT = HERE.parent
FEATURE_NAMES = [f"t{i}" for i in range(187)]


def save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for num in plt.get_fignums():
        plt.figure(num).savefig(path, dpi=130, bbox_inches="tight")
    plt.close("all")


def main() -> int:
    ap = argparse.ArgumentParser(description="Gradient SHAP analysis for ECG deep models")
    ap.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "solution_outputs" / "shap")
    ap.add_argument("--per-class", type=int, default=150, help="max explained test beats per class (balanced sampling)")
    ap.add_argument("--background", type=int, default=100, help="number of training beats used as SHAP background")
    ap.add_argument("--nsamples", type=int, default=40, help="GradientExplainer background samples per explanation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-display", type=int, default=15)
    args = ap.parse_args()

    t_start = time.time()
    out_dir = args.out_dir / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = PROJECT_ROOT / "solution_outputs" / "cache"
    rng = np.random.RandomState(args.seed)

    print(f"[info] SHAP analysis tag={args.tag} -> {out_dir}")
    X_train, y_train, X_test, y_test = load_datasets(PROJECT_ROOT / "data", False, cache_dir)
    classes = [0, 1, 2, 3]
    n_classes = len(classes)

    # balanced sample from the official test split for explanation
    sel_idx = []
    for c in classes:
        idx_c = np.where(y_test == c)[0]
        take = min(args.per_class, len(idx_c))
        sel_idx.extend(sorted(rng.choice(idx_c, size=take, replace=False).tolist()))
    sel_idx = np.array(sel_idx, dtype=np.int64)
    X_explain_raw = X_test[sel_idx].astype(np.float32)
    y_explain = y_test[sel_idx].astype(np.int64)

    # balanced background sample from training data
    bg_idx = []
    per_bg = max(1, args.background // n_classes)
    for c in classes:
        idx_c = np.where(y_train == c)[0]
        take = min(per_bg, len(idx_c))
        bg_idx.extend(sorted(rng.choice(idx_c, size=take, replace=False).tolist()))
    X_bg_raw = X_train[bg_idx].astype(np.float32)
    print(f"[data] explain n={len(sel_idx)} (class counts={np.bincount(y_explain, minlength=4).tolist()}), background n={len(bg_idx)}")

    # load all checkpoints; compute SHAP values and probabilities per model
    model_items = []
    for ck in args.checkpoints:
        ckpt, prep, model = load_model_and_prep(ck)
        if len(ckpt["classes"]) != n_classes:
            raise ValueError(f"{ck} has classes {ckpt['classes']}, expected {classes}")
        model_items.append((ck, ckpt, prep, model))
        print(f"[load] {ck.parent.name}: arch={ckpt['arch']} prep={ckpt['preprocess'].get('align')}/{ckpt['preprocess'].get('channels')}/{ckpt['preprocess'].get('scale_mode')}")

    sv_list, probs_list, base_list = [], [], []
    for mi, (ck, ckpt, prep, model) in enumerate(model_items):
        print(f"\n[shap {mi+1}/{len(model_items)}] {ck.parent.name}: background + explainer ...", flush=True)
        X_bg_t = torch.from_numpy(prep.transform(X_bg_raw))
        X_ex_t = torch.from_numpy(prep.transform(X_explain_raw))
        with torch.no_grad():
            bg_out = model(X_bg_t).cpu().numpy()
            ex_out = model(X_ex_t).cpu().numpy()
        base = bg_out.mean(axis=0)  # (classes,)
        probs = torch.softmax(torch.from_numpy(ex_out), dim=1).numpy()

        explainer = shap.GradientExplainer(model, X_bg_t, batch_size=args.batch_size)
        t0 = time.time()
        sv = explainer.shap_values(X_ex_t, nsamples=args.nsamples)
        sv = np.asarray(sv, dtype=np.float32)
        # expected output: (n, 1, 187, C); normalize to (n, 187, C)
        if sv.ndim == 4:
            if sv.shape[1] == 1 and sv.shape[2] == 187:
                sv = sv[:, 0, :, :]
            elif sv.shape[1] == 187 and sv.shape[2] == 1:
                sv = sv[:, :, 0, :]
            elif sv.shape[1] == 187 and sv.shape[3] == 1:
                sv = sv[:, :, :, 0]
            else:
                raise RuntimeError(f"Unexpected SHAP shape {sv.shape}")
        elif sv.ndim == 3 and sv.shape[1] == 1 and sv.shape[2] == 187:
            sv = sv[:, 0, :]
        if sv.shape != (len(sel_idx), 187, n_classes):
            raise RuntimeError(f"Unexpected normalized SHAP shape {sv.shape}")
        sv_list.append(sv); probs_list.append(probs); base_list.append(base)
        print(f"  shape={sv.shape} time={time.time()-t0:.1f}s", flush=True)

    shap_values = np.mean(sv_list, axis=0).astype(np.float32)
    probs = np.mean(probs_list, axis=0).astype(np.float32)
    base_values = np.mean(base_list, axis=0).astype(np.float32)
    y_pred = probs.argmax(axis=1)

    # save raw arrays
    np.savez_compressed(
        out_dir / "shap_values.npz",
        shap_values=shap_values, X_raw=X_explain_raw, y_true=y_explain, y_pred=y_pred,
        probs=probs, base_values=base_values, test_indices=sel_idx,
    )

    # ------------------------------------------------------------------ global analyses
    abs_mean = np.mean(np.abs(shap_values), axis=0)  # (187, C)
    rows = []
    for ci, c in enumerate(classes):
        order = np.argsort(abs_mean[:, ci])[::-1]
        total = float(abs_mean[:, ci].sum()) + 1e-12
        for rank, fi in enumerate(order, start=1):
            rows.append({
                "class": c, "rank": rank, "feature_index": int(fi),
                "mean_abs_shap": float(abs_mean[fi, ci]), "share_of_total": float(abs_mean[fi, ci] / total),
            })
    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(out_dir / "top_features_by_class.csv", index=False)

    # segment shares: early / middle / late relative to the 187-sample window
    segments = {"early_0_45": (0, 46), "middle_46_120": (46, 121), "late_121_186": (121, 187)}
    seg_shares = {}
    for ci, c in enumerate(classes):
        tot = float(abs_mean[:, ci].sum()) + 1e-12
        seg_shares[str(c)] = {k: float(abs_mean[a:b, ci].sum() / tot) for k, (a, b) in segments.items()}

    # beeswarm per class
    for ci, c in enumerate(classes):
        try:
            shap.summary_plot(shap_values[:, :, ci], X_explain_raw, feature_names=FEATURE_NAMES,
                              max_display=args.max_display, show=False)
            plt.title(f"SHAP beeswarm - output class {c} ({CLASS_NAMES_ALL[c]})", fontsize=11)
            save_fig(out_dir / f"fig_shap_beeswarm_class{c}.png")
        except Exception as e:
            plt.close("all")
            print(f"[warn] beeswarm class {c} failed: {e}")

    # 2x2 bar summary like original project's four-class SHAP summary
    try:
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        for ci, c in enumerate(classes):
            plt.sca(axes.flatten()[ci])
            shap.summary_plot(shap_values[:, :, ci], X_explain_raw, feature_names=FEATURE_NAMES,
                              plot_type="bar", show=False, plot_size=None, max_display=10)
            axes.flatten()[ci].set_title(f"Class {c} ({CLASS_NAMES_ALL[c]})", fontsize=12)
        plt.tight_layout()
        save_fig(out_dir / "fig_shap_bar_4classes.png")
    except Exception as e:
        plt.close("all")
        print(f"[warn] 2x2 bar summary failed: {e}")

    # mean |SHAP| curves per class
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for ci, c in enumerate(classes):
        ax = axes.flatten()[ci]
        ax.plot(np.arange(187), abs_mean[:, ci], color=colors[ci], lw=1.6)
        ax.fill_between(np.arange(187), 0, abs_mean[:, ci], color=colors[ci], alpha=0.2)
        ax.set_title(f"Class {c}: {CLASS_NAMES_ALL[c]}")
        ax.set_xlabel("ECG sample index (0-186)")
        ax.set_ylabel("mean |SHAP| (logit)")
        ax.grid(alpha=0.3)
    plt.suptitle("Temporal attribution profiles of the deep model", y=1.02)
    plt.tight_layout()
    save_fig(out_dir / "fig_mean_abs_shap_by_class.png")

    # overall top-15 temporal features (mean across classes)
    overall = abs_mean.mean(axis=1)
    top15 = np.argsort(overall)[::-1][:15]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(15)
    bottom = np.zeros(15)
    for ci, c in enumerate(classes):
        vals = abs_mean[top15, ci]
        ax.bar(x, vals, bottom=bottom, label=f"Class {c} ({CLASS_NAMES_ALL[c]})", color=colors[ci], alpha=0.85)
        bottom += vals
    ax.set_xticks(x); ax.set_xticklabels([f"t{i}" for i in top15], rotation=45)
    ax.set_ylabel("mean |SHAP| (logit), stacked by class")
    ax.set_title("Top-15 most influential ECG sample indices (deep ensemble)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save_fig(out_dir / "fig_top_features.png")

    # ------------------------------------------------------------------ local explanations
    def find_correct(c):
        mask = (y_explain == c) & (y_pred == c)
        if not mask.any():
            return int(np.argmax(probs[:, c]))
        cand = np.where(mask)[0]
        return int(cand[np.argmax(probs[cand, c])])

    def plot_single_beat(idx, cls_for_shap, title, out_name):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
        ax1.plot(np.arange(187), X_explain_raw[idx], color="tab:orange", marker=".", ms=2.5, lw=1.2, label="ECG beat")
        ax1.set_ylabel("Amplitude")
        ax1.set_title(title)
        ax1.grid(alpha=0.3); ax1.legend(fontsize=8)
        vals = shap_values[idx, :, cls_for_shap]
        cols = ["tab:red" if v > 0 else "tab:blue" for v in vals]
        ax2.bar(np.arange(187), vals, color=cols, width=0.8)
        ax2.axhline(0, color="k", lw=0.7)
        ax2.set_xlabel("ECG sample index")
        ax2.set_ylabel(f"SHAP value (class {cls_for_shap} logit)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.set_xlim(-1, 186)
        plt.tight_layout()
        save_fig(out_dir / out_name)

    rep_indices = {}
    for c in classes:
        idx = find_correct(c)
        rep_indices[str(c)] = int(idx)
        plot_single_beat(
            idx, c,
            f"Representative {CLASS_NAMES_ALL[c]} beat - true C{c}, pred C{y_pred[idx]} (p={probs[idx, c]:.3f}) | test row {int(sel_idx[idx])}",
            f"fig_single_beat_class{c}.png",
        )

    # most confident misclassification
    wrong = np.where(y_pred != y_explain)[0]
    mis_idx = None
    if len(wrong):
        mis_idx = int(wrong[np.argmax(probs[wrong].max(axis=1))])
        plot_single_beat(
            mis_idx, int(y_pred[mis_idx]),
            f"Most confident error: true C{y_explain[mis_idx]} ({CLASS_NAMES_ALL[y_explain[mis_idx]]}), pred C{y_pred[mis_idx]} "
            f"({CLASS_NAMES_ALL[y_pred[mis_idx]]}, p={probs[mis_idx, y_pred[mis_idx]]:.3f}) | test row {int(sel_idx[mis_idx])}",
            "fig_misclassified_example.png",
        )

    # attribution heatmap for a representative Fusion beat
    fus_idx = find_correct(3)
    fig, ax = plt.subplots(figsize=(6, 6.5))
    im = ax.imshow(shap_values[fus_idx].T, aspect="auto", cmap="bwr", interpolation="nearest")
    plt.colorbar(im, ax=ax, label="SHAP value (logit)")
    ax.set_yticks(range(n_classes))
    ax.set_yticklabels([f"Class {c}" for c in classes])
    ax.set_xlabel("ECG sample index")
    ax.set_ylabel("Model output class")
    ax.set_title(f"SHAP values - Fusion beat (test row {int(sel_idx[fus_idx])})")
    plt.tight_layout()
    save_fig(out_dir / "fig_shap_heatmap_class3_example.png")

    # waterfall plots for Normal and Fusion representatives
    for c in [0, 3]:
        idx = rep_indices[str(c)]
        try:
            expl = shap.Explanation(
                values=shap_values[idx, :, c],
                base_values=float(base_values[c]),
                data=X_explain_raw[idx],
                feature_names=FEATURE_NAMES,
            )
            shap.plots.waterfall(expl, max_display=12, show=False)
            plt.title(f"SHAP waterfall - representative {CLASS_NAMES_ALL[c]} beat (output class {c})", fontsize=10)
            save_fig(out_dir / f"fig_waterfall_class{c}.png")
        except Exception as e:
            plt.close("all")
            print(f"[warn] waterfall class {c} failed: {e}")

    # ------------------------------------------------------------------ summary report
    explained_metrics = {
        "n_explained": int(len(y_explain)),
        "sample_class_counts": {str(c): int((y_explain == c).sum()) for c in classes},
        "sample_accuracy": float((y_pred == y_explain).mean()),
        "per_class_recall_on_explained_sample": {
            str(c): float((y_pred[y_explain == c] == c).mean()) for c in classes
        },
        "note": "Explained sample is class-balanced, so accuracy is not comparable to test-set accuracy.",
    }
    top_lists = {
        str(c): [int(x) for x in feat_df[feat_df["class"] == c].nsmallest(15, "rank")["feature_index"].tolist()]
        for c in classes
    }
    report = {
        "tag": args.tag,
        "checkpoints": [str(c) for c in args.checkpoints],
        "explainer": "shap.GradientExplainer (expected gradients on logits)",
        "nsamples": args.nsamples,
        "background_size": len(bg_idx),
        "explained_metrics": explained_metrics,
        "segment_attribution_shares": seg_shares,
        "top15_feature_indices_by_class": top_lists,
        "representative_indices": rep_indices,
        "most_confident_error_local_index": mis_idx,
        "base_values_logits": [float(v) for v in base_values],
        "runtime_sec": float(time.time() - t_start),
    }
    (out_dir / "shap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        f"# SHAP analysis — {args.tag}",
        "",
        f"- Models: {', '.join(c.parent.name for c in args.checkpoints)}",
        "- Explainer: shap.GradientExplainer (expected gradients on model logits)",
        f"- Explained beats: {len(y_explain)} (class-balanced sample from official test: {explained_metrics['sample_class_counts']})",
        f"- Background training beats: {len(bg_idx)}; nsamples: {args.nsamples}",
        f"- Accuracy on the class-balanced explained sample: {explained_metrics['sample_accuracy']:.4f} (not comparable to full test accuracy)",
        "",
        "## Top-15 influential time indices per class (mean |SHAP|)",
    ]
    for c in classes:
        sub = feat_df[feat_df["class"] == c].nsmallest(15, "rank")
        vals = ", ".join(f"t{int(r.feature_index)} ({r.mean_abs_shap:.4f})" for r in sub.itertuples())
        lines.append(f"- Class {c} ({CLASS_NAMES_ALL[c]}): {vals}")
    lines += ["", "## Share of attribution by temporal region", "", "| Class | Early 0–45 | Middle 46–120 | Late 121–186 |", "|---|---:|---:|---:|"]
    for c in classes:
        s = seg_shares[str(c)]
        lines.append(f"| {c} ({CLASS_NAMES_ALL[c]}) | {s['early_0_45']*100:.1f}% | {s['middle_46_120']*100:.1f}% | {s['late_121_186']*100:.1f}% |")
    lines += [
        "", "## Files", "",
        "- `shap_values.npz` — sampled beats, SHAP values (n, 187, 4), probabilities, predicted/true labels, base logits",
        "- `top_features_by_class.csv` — full ranking of 187 time indices per class",
        "- `fig_shap_beeswarm_class{0..3}.png` — per-class beeswarm plots",
        "- `fig_shap_bar_4classes.png` — 2×2 bar summary",
        "- `fig_mean_abs_shap_by_class.png` — temporal attribution profiles",
        "- `fig_top_features.png` — overall top-15 indices",
        "- `fig_single_beat_class{0..3}.png` — representative beat waveforms + SHAP bars",
        "- `fig_misclassified_example.png` — most confident error (if any)",
        "- `fig_shap_heatmap_class3_example.png` — SHAP heatmap for a Fusion beat",
        "- `fig_waterfall_class0.png`, `fig_waterfall_class3.png` — local waterfall explanations",
    ]
    (out_dir / "shap_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[done] SHAP analysis finished in {time.time()-t_start:.1f}s -> {out_dir}")
    print(f"[summary] explained n={len(y_explain)}, balanced-sample acc={explained_metrics['sample_accuracy']:.4f}")
    for c in classes:
        print(f"  class {c} top indices: {top_lists[str(c)][:8]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
