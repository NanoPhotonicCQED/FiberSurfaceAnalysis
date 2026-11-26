"""Form removal on 2-D height maps."""

from __future__ import annotations

import numpy as np

LEVEL_MODES = ("plane", "mean", "none")


def level(z: np.ndarray, mode: str = "plane") -> np.ndarray:
    """Remove piston ('mean') or piston + tilt ('plane') from a height map."""
    if mode == "none":
        return z
    ok = np.isfinite(z)
    if not ok.any():
        return z
    if mode == "mean":
        return z - np.nanmean(z)
    if mode == "plane":
        yy, xx = np.nonzero(ok)
        A = np.column_stack([xx, yy, np.ones_like(xx)]).astype(float)
        coef, *_ = np.linalg.lstsq(A, z[ok], rcond=None)
        Y, X = np.indices(z.shape)
        return z - (coef[0] * X + coef[1] * Y + coef[2])
    raise ValueError(f"Unknown level mode {mode!r}")
