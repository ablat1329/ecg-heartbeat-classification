#!/usr/bin/env python
"""
v4 ECG case text: v3's scientifically precise feature text plus an optional
training-retrieval line (nearest training neighbors / kNN votes).

The retrieval line comes from training data only and is supplied by make_pilot_v4.py.
"""

from __future__ import annotations

import numpy as np

from ecg_case_features_v3 import format_case_v3


def format_case_v4(case_id: str, w: np.ndarray, retrieval_line: str | None = None) -> str:
    text = format_case_v3(case_id, w)
    if retrieval_line:
        text = text + "\n  " + retrieval_line.strip()
    return text
