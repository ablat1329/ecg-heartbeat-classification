#!/usr/bin/env python
"""
Convert a 187-sample ECG beat into a compact clinical-style text "case" for LLM classification.

Usage (library):
    from ecg_case_features import format_case, extract_features
    text = format_case("case_0001", waveform_187)

Features are computed only from the raw waveform (no model leakage): amplitude statistics,
QRS-like width around the peak, secondary peaks, segment means/maxima, derivative extremes,
early/middle/late energy shares, and a 20-point condensed waveform profile.
"""

from __future__ import annotations

import numpy as np

try:
    from scipy.signal import find_peaks
except Exception:  # scipy is installed in project env; fallback simple local maxima
    find_peaks = None


def _round_list(values, nd=2):
    return [round(float(v), nd) for v in values]


def extract_features(w: np.ndarray) -> dict:
    w = np.asarray(w, dtype=np.float64).ravel()
    if w.shape[0] != 187:
        raise ValueError(f"Expected 187 samples, got {w.shape}")
    eps = 1e-9
    maxv = float(w.max()); minv = float(w.min())
    argmax = int(w.argmax())
    mean = float(w.mean()); std = float(w.std())
    energy = float(np.sum(w ** 2)); total = float(np.sum(w))

    # QRS-like contiguous width around the global peak above 50% / 80% of max
    th50 = 0.5 * maxv if maxv > 0 else 0.5
    th80 = 0.8 * maxv if maxv > 0 else 0.8
    mask50 = w >= th50
    mask80 = w >= th80
    # contiguous component containing argmax
    def comp_width(mask, idx):
        if not mask[idx]:
            return 0
        a = idx
        while a > 0 and mask[a - 1]:
            a -= 1
        b = idx
        while b < len(mask) - 1 and mask[b + 1]:
            b += 1
        return int(b - a + 1)
    width50 = comp_width(mask50, argmax)
    width80 = comp_width(mask80, argmax)

    # local peaks
    peaks = []
    if find_peaks is not None:
        try:
            p, props = find_peaks(w, prominence=0.08, distance=4)
            order = np.argsort(w[p])[::-1][:4]
            peaks = sorted([(int(p[k]), round(float(w[p[k]]), 2)) for k in order], key=lambda t: t[0])
        except Exception:
            peaks = []
    if not peaks:
        peaks = [(argmax, round(maxv, 2))]

    # secondary distinct peak after main peak (+8 samples) with highest amplitude
    base_idx = min(186, argmax + 8)
    after = w[base_idx:]
    sec_idx = int(base_idx + np.argmax(after)) if len(after) else argmax
    sec_amp = float(w[sec_idx]) if len(after) else 0.0

    # segments
    segs = [(0, 21), (21, 46), (46, 71), (71, 96), (96, 121), (121, 151), (151, 187)]
    seg_mean = [float(w[a:b].mean()) for a, b in segs]
    seg_max = [float(w[a:b].max()) for a, b in segs]

    # derivative
    d = np.diff(w)
    dmax_i = int(np.argmax(d)); dmin_i = int(np.argmin(d))
    dmax = float(d[dmax_i]); dmin = float(d[dmin_i])

    # sign changes around small threshold
    nz = int(np.sum(np.diff(np.sign(w - 0.1)) != 0))

    # energy shares
    e_early = float(np.sum(w[:46] ** 2) / (energy + eps))
    e_mid = float(np.sum(w[46:121] ** 2) / (energy + eps))
    e_late = float(np.sum(w[121:] ** 2) / (energy + eps))

    # 20-point condensed profile (interpolated at evenly spaced sample positions)
    idx20 = np.linspace(0, 186, 20)
    profile20 = np.interp(idx20, np.arange(187), w)

    return {
        "max": maxv, "argmax": argmax, "min": minv, "mean": mean, "std": std,
        "energy": energy, "sum": total, "width50": width50, "width80": width80,
        "peaks": peaks, "secondary_peak": (sec_idx, round(sec_amp, 2)),
        "seg_mean": seg_mean, "seg_max": seg_max,
        "deriv_max": (dmax, dmax_i), "deriv_min": (dmin, dmin_i),
        "zero_cross": nz,
        "energy_share": (e_early, e_mid, e_late),
        "profile20": profile20,
    }


def format_case(case_id: str, w: np.ndarray) -> str:
    f = extract_features(w)
    peaks_txt = ", ".join(f"{i}:{v:.2f}" for i, v in f["peaks"])
    dm, dm_i = f["deriv_max"]; dn, dn_i = f["deriv_min"]
    es = f["energy_share"]
    lines = [
        f"CASE {case_id}",
        f"  amplitude: peak={f['max']:.2f}@sample{f['argmax']}, min={f['min']:.2f}, mean={f['mean']:.2f}, std={f['std']:.2f}, energy={f['energy']:.2f}, area={f['sum']:.2f}",
        f"  qrs_shape: width_at_50%peak={f['width50']} samples, width_at_80%peak={f['width80']} samples, peaks(idx:amp)=[{peaks_txt}], later_peak={f['secondary_peak'][0]}:{f['secondary_peak'][1]:.2f}",
        f"  segments(mean): " + " ".join(f"{m:.2f}" for m in f["seg_mean"]),
        f"  segments(max):  " + " ".join(f"{m:.2f}" for m in f["seg_max"]),
        f"  slopes: max_up={dm:+.2f}@sample{dm_i}, max_down={dn:+.2f}@sample{dn_i}, zero_crossings={f['zero_cross']}",
        f"  energy_share: early(0-45)={es[0]:.2f}, middle(46-120)={es[1]:.2f}, late(121-186)={es[2]:.2f}",
        f"  condensed_profile_20={_round_list(f['profile20'], 2)}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # tiny self-test
    import numpy as np
    w = np.exp(-((np.arange(187) - 10) ** 2) / 18.0)
    print(format_case("demo", w))
