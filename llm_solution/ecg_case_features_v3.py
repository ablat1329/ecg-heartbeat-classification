#!/usr/bin/env python
"""
v3 ECG case text: uses the v2 numeric features but fixes scientifically imprecise labels:
- crosses_of_0.1 (not raw "zero crossings")
- amplitude_sum (not "area")
- max_after_peak_plus8 (not "later peak")
- explicitly names samples_at_or_above_50/80%_of_peak and contiguous widths around global peak
- condensed profile at 25 evenly spaced samples 0..186
"""

from __future__ import annotations

import numpy as np

from ecg_case_features_v2 import extract_features_v2


def format_case_v3(case_id: str, w: np.ndarray) -> str:
    f = extract_features_v2(w)
    peaks_txt = ", ".join(f"{i}:{v:.2f}" for i, v in f["peaks"])
    dm, dm_i = f["deriv_max"]
    dn, dn_i = f["deriv_min"]
    es = f["energy_share"]
    p25 = ", ".join(f"{float(v):.2f}" for v in f["profile25"])
    lines = [
        f"CASE {case_id}",
        f"  amplitude: max={f['max']:.2f}@sample{f['argmax']}, min={f['min']:.2f}, mean={f['mean']:.2f}, std={f['std']:.2f}, sum_of_squares_energy={f['energy']:.2f}, amplitude_sum={f['sum']:.2f}",
        f"  width: samples_at_or_above_50%_of_peak={f['above50_total']}, samples_at_or_above_80%_of_peak={f['above80_total']}, contiguous_width50_around_global_peak={f['width50']}, contiguous_width80_around_global_peak={f['width80']}",
        f"  peaks(idx:amplitude)=[{peaks_txt}], max_sample_after_(global_peak_index+8)={f['secondary_peak'][0]}:{f['secondary_peak'][1]:.2f}",
        f"  segment_means(7 bins 0-20,21-45,46-70,71-95,96-120,121-150,151-186): " + " ".join(f"{m:.2f}" for m in f["seg_mean"]),
        f"  segment_maxima(same bins): " + " ".join(f"{m:.2f}" for m in f["seg_max"]),
        f"  slopes: max_up={dm:+.2f}@sample{dm_i}, max_down={dn:+.2f}@sample{dn_i}, sign_changes_across_0.1_threshold={f['zero_cross']}",
        f"  energy_share: early(0-45)={es[0]:.2f}, middle(46-120)={es[1]:.2f}, late(121-186)={es[2]:.2f}",
        f"  condensed_profile_25(samples evenly spaced 0..186)={p25}",
    ]
    return "\n".join(lines)
