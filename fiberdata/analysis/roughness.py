"""Roughness parameters."""

from __future__ import annotations

import numpy as np


def roughness(v: np.ndarray) -> dict | None:
    """Rq (RMS), Ra and PV of a profile about its mean line. NaN is ignored.
    Returns None if there is no valid data."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return None
    d = v - v.mean()
    return {"Rq": float(np.sqrt((d ** 2).mean())), "Ra": float(np.abs(d).mean()),
            "PV": float(v.max() - v.min())}
