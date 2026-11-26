"""Radius of curvature (ROC) of a depression, from a line profile across it.

Units: distance along the line in µm, height in nm, radius in µm.
A depression (concave up, z'' > 0) gives a positive radius.

Methods (ROC_METHODS):
    gaussian   fit  z = c0 + c1·(x - xm) - A·exp(-(x - x0)² / (2σ²))
               (c1 optional: linear background). The 2nd-order Taylor term at
               the centre is A/(2σ²)·(x - x0)², so z'' = A/σ² and R = σ²/A.
    quadratic  least-squares parabola z = a·x² + b·x + c through the bottom of
               the depression, so z'' = 2a and R = 1/(2a).
               Region: the deepest `quad_fraction` of the depth, or ±halfwidth
               around the deepest point.

Each fit also gives a 1-σ uncertainty of R from the fit covariance.
New methods: write fit_xxx(x, z, settings) -> RocFit and add it to ROC_METHODS.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .profile import line_profile

NM_PER_UM = 1000.0


@dataclass
class RocSettings:
    gauss_tilt: bool = True          # linear background in the Gaussian fit
    quad_mode: str = "depth"         # "depth" or "halfwidth"
    quad_fraction: float = 0.5       # "depth": fit the deepest 50 % of the depth
    quad_halfwidth: float = 5.0      # "halfwidth": ± µm around the deepest point
    map_level: str = "plane"         # form removed from the map before the line is taken
    # method 3, Hunger et al. (2-D, see hunger.py)
    hunger: bool = True
    hunger_quartic: bool = True      # 4th-order window polynomial (removes the window bias)
    hunger_a_mode: str = "sigma"     # "sigma": a = fraction × σ (1/e); "um": fixed a
    hunger_a_frac: float = 0.3
    hunger_a_um: float = 2.0
    hunger_poly_order: int = 10      # order of the polynomial on the principal-axis cuts

    def describe(self, method: str) -> str:
        if method == "gaussian":
            return "with linear background" if self.gauss_tilt else "constant background"
        if method == "quadratic":
            if self.quad_mode == "depth":
                return f"bottom {self.quad_fraction * 100:g} % of depth"
            return f"±{self.quad_halfwidth:g} um around deepest point"
        if method == "hunger":
            order = "quartic" if self.hunger_quartic else "quadratic"
            a = (f"a = {self.hunger_a_frac:g} sigma(1/e)" if self.hunger_a_mode == "sigma"
                 else f"a = {self.hunger_a_um:g} um")
            return f"2-D {order} window, {a}; cuts poly order {self.hunger_poly_order}"
        return ""


@dataclass
class RocFit:
    method: str              # key in ROC_METHODS
    label: str               # for display
    roc_um: float            # radius of curvature (µm), > 0 for a depression
    roc_err_um: float        # 1-σ uncertainty from the fit (NaN if unknown)
    depth_nm: float          # depth of the depression
    center_um: float         # position of the bottom along the line
    width_um: float          # Gaussian σ / width of the quadratic fit region
    rms_nm: float            # RMS of (profile - fit) where it was fitted
    r2: float                # coefficient of determination of the fit
    curve: np.ndarray        # fitted curve on the line's x (NaN outside the fit region)
    region: tuple[float, float]
    settings_txt: str
    params: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def curvature_per_um(self) -> float:
        return 1.0 / self.roc_um if self.roc_um else np.nan


@dataclass
class RocMeasurement:
    source: Path | None
    p1: tuple[float, float]
    p2: tuple[float, float]
    unit: str
    dist: np.ndarray
    raw: np.ndarray
    fits: list[RocFit]
    errors: dict[str, str] = field(default_factory=dict)  # method -> why it failed
    hunger: object = None  # HungerResult of method 3 (2-D details for plots / saving)

    @property
    def length(self) -> float:
        return float(self.dist[-1])


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _r2(z, fit):
    ss_res = float(np.sum((z - fit) ** 2))
    ss_tot = float(np.sum((z - z.mean()) ** 2))
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def _nanmovmean(z, k=5):
    """Moving average ignoring NaN (used only to find the deepest point)."""
    ok = np.isfinite(z)
    w = np.ones(k)
    s = np.convolve(np.where(ok, z, 0.0), w, mode="same")
    n = np.convolve(ok.astype(float), w, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def rim_level(z) -> float:
    """Reference (unpolished surface) level: median of the outer 10 % at both ends."""
    n = len(z)
    k = max(2, n // 10)
    ends = np.concatenate([z[:k], z[-k:]])
    ends = ends[np.isfinite(ends)]
    return float(np.median(ends)) if ends.size else np.nan


def _nelder_mead(f, x0, step, max_iter=500, xtol=1e-8, ftol=1e-12):
    """Small Nelder-Mead minimiser (scipy is not available on every PC)."""
    pts = [np.asarray(x0, float)]
    for i in range(len(x0)):
        p = np.asarray(x0, float).copy()
        p[i] += step[i]
        pts.append(p)
    vals = [f(p) for p in pts]
    for _ in range(max_iter):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        spread = max(np.max(np.abs(p - pts[0])) for p in pts[1:])
        if spread < xtol or abs(vals[-1] - vals[0]) <= ftol * (abs(vals[0]) + 1e-300):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, len(pts)):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    vals[i] = f(pts[i])
    i = int(np.argmin(vals))
    return pts[i], vals[i]


# --------------------------------------------------------------------------
# method 1: Gaussian
# --------------------------------------------------------------------------

def fit_gaussian(x, z, settings: RocSettings) -> RocFit:
    """Gaussian fit over the whole line; R = σ² / A (2nd-order term at the centre)."""
    ok = np.isfinite(z)
    xv, zv = x[ok], z[ok]
    tilt = settings.gauss_tilt
    n_lin = 3 if tilt else 2
    if xv.size < n_lin + 3:
        raise ValueError("Not enough valid points for a Gaussian fit")
    xm = xv.mean()
    span = xv.max() - xv.min()
    dx = span / max(xv.size - 1, 1)

    def linear_part(x0, s):
        """For fixed centre and width the model is linear: solve it exactly."""
        g = np.exp(-0.5 * ((xv - x0) / s) ** 2)
        cols = [np.ones_like(xv)] + ([xv - xm] if tilt else []) + [-g]
        M = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(M, zv, rcond=None)
        r = zv - M @ coef
        return coef, float(r @ r)

    s_min, s_max = dx / 2, 5 * span

    def cost(p):
        x0, log_s = p
        s = np.exp(log_s)
        if not (xv.min() - span <= x0 <= xv.max() + span) or not (s_min <= s <= s_max):
            return np.inf
        return linear_part(x0, s)[1]

    # coarse grid, then refine (variable projection: only x0 and σ are searched)
    best = (np.inf, None)
    for x0 in np.linspace(xv.min(), xv.max(), 41):
        for s in np.geomspace(max(2 * dx, span / 200), span, 30):
            c = cost((x0, np.log(s)))
            if c < best[0]:
                best = (c, (x0, np.log(s)))
    (x0, log_s), _ = _nelder_mead(cost, best[1], [span / 20, 0.3])
    s = float(np.exp(log_s))
    coef, sse = linear_part(x0, s)
    c0 = coef[0]
    c1 = coef[1] if tilt else 0.0
    A = float(coef[-1])

    # covariance of (c0, [c1], A, x0, σ) from the Jacobian of the full model
    g = np.exp(-0.5 * ((xv - x0) / s) ** 2)
    J = [np.ones_like(xv)] + ([xv - xm] if tilt else []) + [
        -g, -A * g * (xv - x0) / s ** 2, -A * g * (xv - x0) ** 2 / s ** 3]
    J = np.column_stack(J)
    dof = max(xv.size - J.shape[1], 1)
    cov = np.linalg.pinv(J.T @ J) * sse / dof
    iA, ix0, is_ = n_lin - 1, n_lin, n_lin + 1

    roc = s ** 2 / A * NM_PER_UM
    grad = np.zeros(J.shape[1])
    grad[iA] = -s ** 2 / A ** 2 * NM_PER_UM
    grad[is_] = 2 * s / A * NM_PER_UM
    roc_err = float(np.sqrt(max(grad @ cov @ grad, 0.0)))

    model = c0 + c1 * (x - xm) - A * np.exp(-0.5 * ((x - x0) / s) ** 2)
    fit_v = model[ok]
    notes = []
    if not (xv.min() <= x0 <= xv.max()):
        notes.append("centre is outside the line")
    if x0 - 3 * s < xv.min() or x0 + 3 * s > xv.max():
        notes.append("the line does not reach ±3σ around the centre: draw a longer "
                     "line across the whole depression for a reliable Gaussian fit")
    if A < 0:
        notes.append("fitted Gaussian is a bump, not a depression (negative radius)")
    return RocFit(
        method="gaussian", label="Gaussian", roc_um=float(roc), roc_err_um=roc_err,
        depth_nm=A, center_um=float(x0), width_um=s,
        rms_nm=float(np.sqrt(sse / xv.size)), r2=_r2(zv, fit_v), curve=model,
        region=(float(xv.min()), float(xv.max())), settings_txt=settings.describe("gaussian"),
        params={"A_nm": A, "x0_um": float(x0), "sigma_um": s, "fwhm_um": 2.3548 * s,
                "c0_nm": float(c0), "c1_nm_per_um": float(c1),
                "x0_err_um": float(np.sqrt(max(cov[ix0, ix0], 0))),
                "sigma_err_um": float(np.sqrt(max(cov[is_, is_], 0))),
                "A_err_nm": float(np.sqrt(max(cov[iA, iA], 0)))},
        notes=notes)


# --------------------------------------------------------------------------
# method 2: quadratic
# --------------------------------------------------------------------------

def quadratic_region(x, z, settings: RocSettings) -> tuple[np.ndarray, float]:
    """Mask of the points used for the quadratic fit, and the rim level."""
    zs = _nanmovmean(z)
    if not np.isfinite(zs).any():
        raise ValueError("No valid data along this line")
    i0 = int(np.nanargmin(zs))
    ref = rim_level(z)
    edge = max(2, len(z) // 10)
    if i0 < edge or i0 >= len(z) - edge:
        raise ValueError("No depression found: the deepest point is at the end of the line. "
                         "Draw the line across the depression, past it on both sides.")
    if settings.quad_mode == "halfwidth":
        m = np.abs(x - x[i0]) <= settings.quad_halfwidth
    else:
        depth = ref - zs[i0]
        if not depth > 0:
            raise ValueError("No depression found: the line ends are not higher than "
                             "the deepest point")
        thr = zs[i0] + settings.quad_fraction * depth
        below = ~(zs > thr)  # NaN counts as 'below' so small data gaps do not cut the region
        lo = hi = i0
        while lo > 0 and below[lo - 1]:
            lo -= 1
        while hi < len(z) - 1 and below[hi + 1]:
            hi += 1
        m = np.zeros(len(z), bool)
        m[lo:hi + 1] = True
    return m & np.isfinite(z), ref


def fit_quadratic(x, z, settings: RocSettings) -> RocFit:
    """Parabola through the bottom of the depression; R = 1 / (2a)."""
    m, ref = quadratic_region(x, z, settings)
    if m.sum() < 5:
        raise ValueError(f"Only {int(m.sum())} points in the quadratic fit region "
                         "(need 5): widen the region or draw a longer line")
    xr, zr = x[m], z[m]
    xc = xr.mean()
    coef, cov = np.polyfit(xr - xc, zr, 2, cov="unscaled")
    resid = zr - np.polyval(coef, xr - xc)
    dof = max(xr.size - 3, 1)
    cov = cov * float(resid @ resid) / dof
    a, b, c = coef
    roc = NM_PER_UM / (2 * a)
    roc_err = float(NM_PER_UM / (2 * a ** 2) * np.sqrt(max(cov[0, 0], 0)))
    xv = xc - b / (2 * a)       # vertex
    zv = c - b ** 2 / (4 * a)

    curve = np.full_like(z, np.nan, dtype=float)
    lo, hi = xr.min(), xr.max()
    inside = (x >= lo) & (x <= hi)
    curve[inside] = np.polyval(coef, x[inside] - xc)
    notes = []
    if not (lo <= xv <= hi):
        notes.append("vertex of the parabola is outside the fit region")
    if a < 0:
        notes.append("parabola opens downward (bump, negative radius)")
    return RocFit(
        method="quadratic", label="Quadratic", roc_um=float(roc), roc_err_um=roc_err,
        depth_nm=float(ref - zv) if np.isfinite(ref) else np.nan, center_um=float(xv),
        width_um=float(hi - lo), rms_nm=float(np.sqrt(np.mean(resid ** 2))),
        r2=_r2(zr, zr - resid), curve=curve, region=(float(lo), float(hi)),
        settings_txt=settings.describe("quadratic"),
        params={"a_nm_per_um2": float(a), "vertex_um": float(xv), "vertex_nm": float(zv),
                "rim_nm": ref, "n_points": int(m.sum())},
        notes=notes)


ROC_METHODS = {"gaussian": fit_gaussian, "quadratic": fit_quadratic}   # on the line
ALL_METHODS = ("gaussian", "quadratic", "hunger")                      # incl. 2-D method 3


# --------------------------------------------------------------------------
# method 3: 4th-order 2D fit after Hunger et al. (2-D, around the line's deepest point)
# --------------------------------------------------------------------------

def _hunger_fit(z_map, pixel_um, p1, p2, dist, v, settings, gauss_fit):
    from .hunger import NM_PER_UM as NMU, hunger_roc

    p1a, p2a = np.asarray(p1, float), np.asarray(p2, float)
    L = float(dist[-1])
    u = (p2a - p1a) / L
    zs = _nanmovmean(v)
    t0 = dist[int(np.nanargmin(zs))]
    center = p1a + t0 * u
    sigma_guess = np.sqrt(2) * gauss_fit.width_um if gauss_fit else None  # std -> 1/e
    h = hunger_roc(z_map, pixel_um, tuple(center), L / 2, sigma_guess=sigma_guess,
                   a_mode=settings.hunger_a_mode, a_frac=settings.hunger_a_frac,
                   a_um=settings.hunger_a_um, quartic=settings.hunger_quartic,
                   poly_order=settings.hunger_poly_order)

    # the window polynomial along the user's line (for the profile plot / residual)
    pts = p1a[None, :] + dist[:, None] * u[None, :]
    curve = h.window_surface(pts[:, 0], pts[:, 1]) * NMU
    tc = float(np.dot(np.array([h.x0, h.y0]) - p1a, u))
    return RocFit(
        method="hunger", label="4th-order 2D fit", roc_um=h.r_mean, roc_err_um=h.r_mean_err,
        depth_nm=h.z_t_um * NMU, center_um=tc, width_um=h.sigma_geo,
        rms_nm=h.rms_um * NMU, r2=h.r2_fit, curve=curve, region=(tc - h.a_um, tc + h.a_um),
        settings_txt=settings.describe("hunger"), params=h.details(), notes=list(h.notes)), h


def measure_roc(z: np.ndarray, pixel_um: float | None, p1, p2, settings: RocSettings,
                source: Path | None = None) -> RocMeasurement:
    """Take the line p1 -> p2 (µm) on map z (levelled) and run every ROC method.
    A method that fails is listed in .errors; raises ValueError only if the line
    itself is unusable."""
    if not pixel_um:
        raise ValueError("Radius of curvature needs a calibrated pixel size (µm)")
    to_px = lambda pt: (pt[0] / pixel_um - 0.5, pt[1] / pixel_um - 0.5)  # noqa: E731
    dist_px, v = line_profile(z, to_px(p1), to_px(p2))
    if not np.isfinite(v).any():
        raise ValueError("No valid data along this line")
    dist = dist_px * pixel_um
    fits, errors = [], {}
    for name, fn in ROC_METHODS.items():
        try:
            fits.append(fn(dist, v, settings))
        except (ValueError, np.linalg.LinAlgError) as e:
            errors[name] = str(e)
    hunger = None
    if settings.hunger:
        gauss = next((f for f in fits if f.method == "gaussian"), None)
        try:
            fit, hunger = _hunger_fit(z, pixel_um, p1, p2, dist, v, settings, gauss)
            fits.append(fit)
        except (ValueError, np.linalg.LinAlgError) as e:
            errors["hunger"] = str(e)
    return RocMeasurement(source=source, p1=tuple(map(float, p1)), p2=tuple(map(float, p2)),
                          unit="µm", dist=dist, raw=v, fits=fits, errors=errors, hunger=hunger)
