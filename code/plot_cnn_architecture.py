#!/usr/bin/env python
"""
Generate a paper-style architecture diagram of SmallCNN (the deployed ECG model).

Output:
  docs/figures/cnn_architecture_smallcnn.png
  docs/figures/cnn_architecture_smallcnn.pdf

Run: python code/plot_cnn_architecture.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ style setup
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.linewidth": 0.8,
})

COLORS = {
    "input": ("#FDEBD0", "#D68910"),
    "conv": ("#D6EAF8", "#2471A3"),
    "pool": ("#EAECEE", "#707B7C"),
    "global": ("#D5F5E3", "#1E8449"),
    "dense": ("#E8DAEF", "#7D3C98"),
    "output": ("#FADBD8", "#A93226"),
    "text": "#1C2833",
}

# (title, line2, line3, width, kind)
BLOCKS = [
    ("Input", "ECG beat", "1 × 187", 1.85, "input"),
    ("Conv1D", "16 filters, k=7\nBN + ReLU", "16 × 187", 1.78, "conv"),
    ("MaxPool1D", "k=2, s=2", "16 × 93", 1.08, "pool"),
    ("Conv1D", "32 filters, k=5\nBN + ReLU", "32 × 93", 1.78, "conv"),
    ("MaxPool1D", "k=2, s=2", "32 × 46", 1.08, "pool"),
    ("Conv1D", "64 filters, k=3\nBN + ReLU", "64 × 46", 1.78, "conv"),
    ("Conv1D", "64 filters, k=3\nBN + ReLU", "64 × 46", 1.78, "conv"),
    ("MaxPool1D", "k=2, s=2", "64 × 23", 1.08, "pool"),
    ("Conv1D", "64 filters, k=3\nBN + ReLU", "64 × 23", 1.78, "conv"),
    ("Global pooling", "AvgPool 64×1  ⊕\nMaxPool 64×1", "concat 128", 1.78, "global"),
    ("Dense 64", "Dropout 0.25\nReLU + Dropout 0.2", "128 → 64", 1.72, "dense"),
    ("Dense 4", "Softmax", "64 → 4", 1.42, "dense"),
    ("Output", "4 heartbeat classes", "P(class | beat)", 1.82, "output"),
]

GAP = 0.27
X0 = 0.22
Y0, H = 3.55, 3.0
Y_MID = Y0 + H / 2


def draw_block(ax, x, w, title, line2, shape, kind):
    face, edge = COLORS[kind]
    box = FancyBboxPatch(
        (x, Y0), w, H,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        linewidth=1.5, facecolor=face, edgecolor=edge, zorder=2,
    )
    ax.add_patch(box)
    title_fs = 8.4 if kind == "pool" else 10.5
    ax.text(x + w / 2, Y0 + H - 0.52, title, ha="center", va="top",
            fontsize=title_fs, fontweight="bold", color=COLORS["text"], zorder=3)
    ax.text(x + w / 2, Y0 + H - 1.25, line2, ha="center", va="top",
            fontsize=8.6, color=COLORS["text"], linespacing=1.25, zorder=3)
    # tensor-shape strip at the bottom of each block
    strip = FancyBboxPatch(
        (x + 0.08, Y0 + 0.10), w - 0.16, 0.52,
        boxstyle="round,pad=0.01,rounding_size=0.06",
        linewidth=0, facecolor="white", alpha=0.78, zorder=3,
    )
    ax.add_patch(strip)
    ax.text(x + w / 2, Y0 + 0.36, shape, ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=edge, zorder=4)
    return x + w


def draw_arrow(ax, x0, x1):
    ax.annotate(
        "", xy=(x1, Y_MID), xytext=(x0, Y_MID),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.45",
                        color="#34495E", lw=1.7, shrinkA=0, shrinkB=0),
        zorder=1,
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(24, 8.6), dpi=200)
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    # title
    ax.text(12, 8.25, "SmallCNN — lightweight 1D CNN for 4-class ECG heartbeat classification",
            ha="center", va="center", fontsize=17, fontweight="bold", color="#17202A")
    ax.text(12, 7.78,
            "Final solution: probability-averaged ensemble of two SmallCNN models  |  42,388 parameters per model  |  input: single-lead beat (187 samples)",
            ha="center", va="center", fontsize=11, color="#566573")

    # section brackets
    xs = []
    x = X0
    for title, l2, shape, w, kind in BLOCKS:
        xs.append((x, w, kind))
        x += w + GAP
    encoder_end = xs[8][0] + xs[8][1] + 0.18
    ax.plot([xs[0][0], xs[0][0], encoder_end, encoder_end], [7.08, 7.2, 7.2, 7.08], color="#2471A3", lw=1.6)
    ax.text((xs[0][0] + encoder_end) / 2, 7.34, "Feature extractor — 1D convolutional encoder",
            ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#2471A3")
    head_start = xs[9][0] - 0.18
    head_end = xs[-1][0] + xs[-1][1]
    ax.plot([head_start, head_start, head_end, head_end], [7.08, 7.2, 7.2, 7.08], color="#7D3C98", lw=1.6)
    ax.text((head_start + head_end) / 2, 7.34, "Classifier head",
            ha="center", va="bottom", fontsize=11.5, fontweight="bold", color="#7D3C98")

    # draw blocks + arrows
    for i, ((title, l2, shape, w, kind), (x, _, _)) in enumerate(zip(BLOCKS, xs)):
        draw_block(ax, x, w, title, l2, shape, kind)
        if i > 0:
            prev_x, prev_w, _ = xs[i - 1]
            draw_arrow(ax, prev_x + prev_w + 0.02, x - 0.02)

    # mini ECG waveform inside input block (from bundled sample, first row)
    sample_path = ROOT / "deploy" / "sample_beats.csv"
    if sample_path.exists():
        first = sample_path.read_text(encoding="utf-8", errors="ignore").splitlines()[0]
        vals = [float(v) for v in first.split(",")[:187]]
        import numpy as np
        v = np.array(vals, dtype=float)
        w_in = xs[0][1]
        x_in = xs[0][0]
        wx = np.linspace(x_in + 0.12, x_in + w_in - 0.12, 187)
        wy = Y0 + 0.95 + 0.42 * v  # small in-block waveform strip above shape strip
        ax.plot(wx, wy, color="#B9770E", lw=1.1, zorder=3)

    # output class list below Output block
    ox, ow, _ = xs[-1]
    ax.text(ox + ow / 2, Y0 - 0.42,
            "0 Normal\n1 SVEB   2 VEB\n3 Fusion",
            ha="center", va="top", fontsize=8.6, color="#7B241C", fontweight="bold")

    # baseline processing summary under feature extractor
    ax.text(0.3, 2.15,
            "Parameter breakdown:  Conv1D 33,392  •  BatchNorm 480  •  Dense 8,516  =  42,388 parameters\n"
            "Training: 4-class (class 4 excluded)  •  CE with fourth-root class weights  •  random oversampling 0.10 / 0.15  •  AdamW  •  early stopping on val macro-F1\n"
            "Benchmark test (2-model ensemble): accuracy 98.54%  •  macro-F1 0.9059  •  balanced accuracy 0.8964  •  macro OVR AUC 0.9895",
            ha="left", va="top", fontsize=9.3, color="#283747", linespacing=1.45)

    # legend
    legend_items = [
        ("input", "Input / Output"),
        ("conv", "Conv1D + BatchNorm + ReLU"),
        ("pool", "MaxPool1D"),
        ("global", "Global Avg + Max Pool / Concat"),
        ("dense", "Fully connected (Dense)"),
    ]
    lx = 0.3
    ly = 0.62
    for kind, label in legend_items:
        face, edge = COLORS[kind]
        ax.add_patch(FancyBboxPatch((lx, ly - 0.13), 0.38, 0.26,
                                    boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor=face, edgecolor=edge, lw=1.2))
        ax.text(lx + 0.5, ly, label, ha="left", va="center", fontsize=8.8, color="#283747")
        lx += 0.5 + len(label) * 0.086 + 0.55

    ax.text(23.75, 0.62, "Each block label shows: operation / configuration → output tensor shape (C × L)",
            ha="right", va="center", fontsize=8.5, color="#7F8C8D", style="italic")

    fig.savefig(OUT_DIR / "cnn_architecture_smallcnn.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_DIR / "cnn_architecture_smallcnn.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", OUT_DIR / "cnn_architecture_smallcnn.png")
    print("saved", OUT_DIR / "cnn_architecture_smallcnn.pdf")


if __name__ == "__main__":
    main()
