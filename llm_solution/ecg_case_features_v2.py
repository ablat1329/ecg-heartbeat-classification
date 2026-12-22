#!/usr/bin/env python
"""
v2 ECG case features: adds boundary-robust total width above 50%/80% peak, full QRS-region
width summaries, and a 25-point condensed profile while keeping all v1 features.

No previous feature files are modified; v1 remains in ecg_case_features.py.
"""

from __future__ import annotations

import numpy as np

from ecg_case_features import extract_features


def extract_features_v2(w: np.ndarray) -> dict:
    w = np.asarray(w, dtype=np.float64).ravel()
    f = extract_features(w)
    mx = w.max()
    if mx > 0:
        f["above50_total"] = int(np.sum(w >= 0.50 * mx))
        f["above80_total"] = int(np.sum(w >= 0.80 * mx))
    else:
        f["above50_total"] = 0
        f["above80_total"] = 0
    # optional late-to-early peak ratio / peak region
    f["profile25"] = np.interp(np.linspace(0, 186, 25), np.arange(187), w)
    return f


def format_case_v2(case_id: str, w: np.ndarray) -> str:
    f = extract_features_v2(w)
    peaks_txt = ", ".join(f"{i}:{v:.2f}" for i, v in f["peaks"])
    dm, dm_i = f["deriv_max"]
    dn, dn_i = f["deriv_min"]
    es = f["energy_share"]
    p25 = ", ".join(f"{float(v):.2f}" for v in f["profile25"])
    lines = [
        f"CASE {case_id}",
        f"  amplitude: peak={f['max']:.2f}@sample{f['argmax']}, min={f['min']:.2f}, mean={f['mean']:.2f}, std={f['std']:.2f}, energy={f['energy']:.2f}, area={f['sum']:.2f}",
        f"  qrs_shape: samples_above_50%peak={f['above50_total']}, samples_above_80%peak={f['above80_total']}, contiguous_width50={f['width50']}, contiguous_width80={f['width80']}, peaks(idx:amp)=[{peaks_txt}], later_peak={f['secondary_peak'][0]}:{f['secondary_peak'][1]:.2f}",
        f"  segments(mean): " + " ".join(f"{m:.2f}" for m in f["seg_mean"]),
        f"  segments(max):  " + " ".join(f"{m:.2f}" for m in f["seg_max"]),
        f"  slopes: max_up={dm:+.2f}@sample{dm_i}, max_down={dn:+.2f}@sample{dn_i}, zero_crossings={f['zero_cross']}",
        f"  energy_share: early(0-45)={es[0]:.2f}, middle(46-120)={es[1]:.2f}, late(121-186)={es[2]:.2f}",
        f"  condensed_profile_25={p25}",
    ]
    return "\n".join(lines)
