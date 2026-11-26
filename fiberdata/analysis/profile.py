"""Sampling a height map along a line."""

from __future__ import annotations

import numpy as np


def line_profile(z: np.ndarray, p1_px, p2_px):
    """Sample z along the segment p1->p2 (pixel coords (col, row)) with bilinear
    interpolation, one sample per pixel of length. Returns (distance_px, values);
    values are NaN where data is missing."""
    (x1, y1), (x2, y2) = p1_px, p2_px
    length = np.hypot(x2 - x1, y2 - y1)
    n = max(int(np.ceil(length - 1e-6)) + 1, 2)  # tolerance: float pixel size rounding
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)

    h, w = z.shape
    xs_c = np.clip(xs, 0, w - 1)
    ys_c = np.clip(ys, 0, h - 1)
    x0 = np.clip(np.floor(xs_c).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(ys_c).astype(int), 0, h - 2)
    fx = xs_c - x0
    fy = ys_c - y0
    v = (z[y0, x0] * (1 - fx) * (1 - fy) + z[y0, x0 + 1] * fx * (1 - fy)
         + z[y0 + 1, x0] * (1 - fx) * fy + z[y0 + 1, x0 + 1] * fx * fy)
    return np.linspace(0, length, n), v
