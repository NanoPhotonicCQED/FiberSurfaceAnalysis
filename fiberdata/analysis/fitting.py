"""Form fitting of line profiles (from line_analysis.ipynb).

Methods:
    "poly"   least-squares polynomial of order poly_order
    "spline" / "pchip" / "makima"
             re-implementations of the MATLAB functions, as piecewise cubic
             Hermite curves through knots placed every knot_spacing along the
             line. Knot height = local quadratic least-squares fit of the profile
             within ±knot_spacing/2 (an interpolant through every point would
             leave no residual).
    "none"   no form removal
"""

from __future__ import annotations

import numpy as np

FIT_METHODS = ("pchip", "makima", "spline", "poly", "none")


def remove_poly(x, v, order):
    """Least-squares fit a polynomial of the given order to the profile (ignoring
    NaN) and subtract it. Returns (fit, residual)."""
    ok = np.isfinite(v)
    if ok.sum() <= order:
        raise ValueError(f"Not enough valid points ({ok.sum()}) for an order {order} fit")
    p = np.polynomial.Polynomial.fit(x[ok], v[ok], order)  # scaled domain = stable
    fit = p(x)
    return fit, v - fit


# --------------------------------------------------------------------------
# MATLAB spline / pchip / makima
# --------------------------------------------------------------------------

def _hermite_eval(x, y, s, xq):
    """Evaluate a piecewise cubic Hermite curve (nodes x, values y, slopes s) at xq.
    Outside [x[0], x[-1]] the end pieces are extended, as MATLAB does."""
    k = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    h = x[k + 1] - x[k]
    t = (xq - x[k]) / h
    return ((1 + 2 * t) * (1 - t) ** 2 * y[k] + t * (1 - t) ** 2 * h * s[k]
            + t ** 2 * (3 - 2 * t) * y[k + 1] + t ** 2 * (t - 1) * h * s[k + 1])


def _spline_slopes(x, y):
    """MATLAB spline: cubic spline with not-a-knot end conditions."""
    n = len(x)
    dx = np.diff(x)
    d = np.diff(y) / dx
    if n == 2:
        return np.array([d[0], d[0]])
    if n == 3:  # not-a-knot with 3 points = the parabola through them
        c2 = (d[1] - d[0]) / (x[2] - x[0])
        return d[0] + c2 * (2 * x - x[0] - x[1])
    A = np.zeros((n, n))
    b = np.zeros(n)
    i = np.arange(1, n - 1)
    A[i, i - 1] = dx[i]
    A[i, i] = 2 * (dx[i - 1] + dx[i])
    A[i, i + 1] = dx[i - 1]
    b[i] = 3 * (dx[i] * d[i - 1] + dx[i - 1] * d[i])
    x31 = x[2] - x[0]
    xn = x[-1] - x[-3]
    A[0, :2] = dx[1], x31
    b[0] = ((dx[0] + 2 * x31) * dx[1] * d[0] + dx[0] ** 2 * d[1]) / x31
    A[-1, -2:] = xn, dx[-2]
    b[-1] = (dx[-1] ** 2 * d[-2] + (2 * xn + dx[-1]) * dx[-2] * d[-1]) / xn
    return np.linalg.solve(A, b)


def _pchip_end(h1, h2, del1, del2):
    """MATLAB pchip end slope: one-sided 3-point estimate, kept shape-preserving."""
    s = ((2 * h1 + h2) * del1 - h1 * del2) / (h1 + h2)
    if np.sign(s) != np.sign(del1):
        s = 0.0
    elif np.sign(del1) != np.sign(del2) and abs(s) > abs(3 * del1):
        s = 3 * del1
    return s


def _pchip_slopes(x, y):
    """MATLAB pchip: shape-preserving piecewise cubic Hermite slopes."""
    h = np.diff(x)
    d = np.diff(y) / h
    n = len(x)
    if n == 2:
        return np.array([d[0], d[0]])
    s = np.zeros(n)
    # interior: weighted harmonic mean where the neighbouring slopes have the same
    # sign, 0 at local maxima / minima / flat parts
    k = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) > 0)[0]
    h1, h2 = h[k], h[k + 1]
    hs = h1 + h2
    w1 = (h1 + hs) / (3 * hs)
    w2 = (hs + h2) / (3 * hs)
    dmax = np.maximum(np.abs(d[k]), np.abs(d[k + 1]))
    dmin = np.minimum(np.abs(d[k]), np.abs(d[k + 1]))
    s[k + 1] = dmin / (w1 * (d[k] / dmax) + w2 * (d[k + 1] / dmax))
    s[0] = _pchip_end(h[0], h[1], d[0], d[1])
    s[-1] = _pchip_end(h[-1], h[-2], d[-1], d[-2])
    return s


def _makima_slopes(x, y):
    """MATLAB makima: modified Akima slopes."""
    d = np.diff(y) / np.diff(x)
    n = len(x)
    if n == 2:
        return np.array([d[0], d[0]])
    # extend the differences by 2 at each end (quadratic extrapolation, Akima 1970)
    d0 = 2 * d[0] - d[1]
    dm1 = 2 * d0 - d[0]
    dn = 2 * d[-1] - d[-2]
    dn1 = 2 * dn - d[-1]
    d = np.concatenate([[dm1, d0], d, [dn, dn1]])
    w = np.abs(np.diff(d)) + np.abs(d[:-1] + d[1:]) / 2
    w1 = w[:n]        # |d(i-1)-d(i-2)| + |d(i-1)+d(i-2)|/2
    w2 = w[2:]        # |d(i+1)-d(i)|   + |d(i+1)+d(i)|/2
    dl = d[1:n + 1]   # d(i-1)
    dr = d[2:n + 2]   # d(i)
    w12 = w1 + w2
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (w2 / w12) * dl + (w1 / w12) * dr
    s[w12 == 0] = 0.0  # flat neighbourhood
    return s


_SLOPES = {"spline": _spline_slopes, "pchip": _pchip_slopes, "makima": _makima_slopes}


def interp_matlab(method, x, y, xq):
    """Same result as MATLAB spline(x,y,xq), pchip(x,y,xq) or makima(x,y,xq)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return _hermite_eval(x, y, _SLOPES[method](x, y), np.asarray(xq, float))


def make_knots(x, v, spacing):
    """Knots every `spacing` along x. Knot height = local least-squares quadratic
    through the valid profile points within ±spacing/2, evaluated at the knot
    (quadratic, so curvature such as a crater bottom does not bias it; a straight
    line is used if only 2 points). Knots with < 2 valid points nearby are skipped."""
    if spacing <= 0:
        raise ValueError("Knot spacing must be > 0")
    ok = np.isfinite(v)
    xv, vv = x[ok], v[ok]
    nk = max(int(round((x[-1] - x[0]) / spacing)) + 1, 2)
    xk_all = np.linspace(x[0], x[-1], nk)
    half = (xk_all[1] - xk_all[0]) / 2
    xk, yk = [], []
    for xc in xk_all:
        m = np.abs(xv - xc) <= half + 1e-9
        if m.sum() >= 2:
            deg = 2 if m.sum() >= 3 else 1
            coef = np.polyfit(xv[m] - xc, vv[m], deg)
            xk.append(xc)
            yk.append(coef[-1])  # value at the knot
    if len(xk) < 2:
        raise ValueError("Not enough valid data for 2 knots - reduce the knot spacing")
    return np.array(xk), np.array(yk)


def fit_form(x, v, method="pchip", poly_order=4, knot_spacing=1.0):
    """Fit the form of a profile. Returns (fit, residual, knots_x, knots_y);
    knots are None for 'poly' and 'none'."""
    if method == "none":
        return np.zeros_like(v), v.copy(), None, None
    if method == "poly":
        fit, resid = remove_poly(x, v, poly_order)
        return fit, resid, None, None
    if method in _SLOPES:
        xk, yk = make_knots(x, v, knot_spacing)
        fit = interp_matlab(method, xk, yk, x)
        return fit, v - fit, xk, yk
    raise ValueError(f"Unknown fit method {method!r}")


def fit_description(method, poly_order, knot_spacing, unit="µm") -> str:
    if method == "none":
        return "no form removal"
    if method == "poly":
        return f"poly order {poly_order}"
    return f"{method}, knots every {knot_spacing:g} {unit}"
