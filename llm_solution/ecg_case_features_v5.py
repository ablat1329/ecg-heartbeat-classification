#!/usr/bin/env python
"""
v5 ECG case text: v3 precise feature text + dual training-only retrieval lines
(waveform cosine kNN and summary-feature kNN), supplied by make_pilot_v5.py.
"""

from __future__ import annotations

import numpy as np

from ecg_case_features_v3 import format_case_v3


def format_case_v5(case_id: str, w: np.ndarray, retrieval_block: str | None = None) -> str:
    text = format_case_v3(case_id, w)
    if retrieval_block:
        lines = [ln.rstrip() for ln in retrieval_block.strip().splitlines() if ln.strip()]
        text = text + "\n" + "\n".join("  " + ln.lstrip() for ln in lines)
    return text
