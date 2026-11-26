"""Central radius of curvature after Hunger et al. (method 3).

    D. Hunger et al., New J. Phys. 12, 065038 (2010)  [NJP]
    D. Hunger et al., AIP Advances 2, 012119 (2012)   [AIP]

Implements §5 of hunger_roc_method.md. Lengths in µm (heights are converted
from nm to µm so x, y and z share one unit); radii in µm.

Steps
  1. region of interest: disc of radius L/2 (L = length of the user's line)
     around the deepest point of the line; invalid pixels masked.
  2+3. 2-D Gaussian with a plane background, optionally rotated:
       z = b0 + bx·x + by·y − z_t·exp(−(u²/σx² + v²/σy²))      (σ = 1/e half-width)
       -> centre (x0, y0), z_t, σx, σy, θ.  R_gauss = σx·σy / (2·z_t).
       [impl] the tilt is fitted together with the Gaussian instead of on an
       annulus outside the feature (no annulus radii to choose).
  4. Central curvature (primary R): 2-D polynomial (order 2, or 4 = with
     quartic terms) in a disc of radius a around (x0, y0). Hessian
     H = [[2·cxx, cxy], [cxy, 2·cyy]] -> eigenvalues λ1 ≤ λ2,
     R1 = 1/λ1, R2 = 1/λ2 (principal radii), R = (R1 + R2)/2,
     ellipticity (R1 − R2)/(R1 + R2).
  5. Cross-check: cuts through (x0, y0) along both principal axes, 10th-order
     polynomial: local ROC R(x) = (1 + p'²)^(3/2) / p'', R(0), turning-point
     diameter (p'' = 0 either side of the centre) and t = max − min.
  6. Consistency: window scan R(a), and R_window vs R_poly(0) vs R_gauss.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .profile import line_profile

NM_PER_UM = 1000.0
SCAN_FRACTIONS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


@dataclass
class Cut:
    angle_deg: float          # direction of the cut on the map (0 = +x, 90 = +y, image y down)
    x: np.ndarray             # µm from the centre
    z_um: np.ndarray          # measured height (µm)
    poly: np.ndarray          # polynomial fit (µm)
    r_local: np.ndarray       # local ROC along the cut (µm), NaN where convex
    r0: float                 # local ROC at the centre (µm)
    d_turn: float             # distance between the turning points (µm), NaN if not found
    t_um: float               # max − min of the cut (µm)


@dataclass
class HungerResult:
    x0: float
    y0: float
    z_t_um: float
    sigma_x: float            # 1/e half-widths (µm), sigma_x >= sigma_y
    sigma_y: float
    theta_deg: float          # direction of sigma_x
    plane: tuple[float, float, float]
    r_gauss: float            # σx·σy / (2·z_t)
    a_um: float               # window radius used for the primary R
    order: int                # 2 or 4
    cut_order: int            # polynomial order of the principal-axis cuts
    r1: float                 # principal radii (µm), r1 >= r2 for a depression
    r2: float
    r_mean: float
    r_mean_err: float
    r_eff: float              # 2 / (λ1 + λ2)
    ellipticity: float
    axis_deg: float           # direction of the R1 principal axis
    n_points: int
    rms_um: float
    r2_fit: float
    roi_center: tuple[float, float]
    roi_radius: float
    scan: list[tuple[float, float]] = field(default_factory=list)  # (a µm, R_mean µm)
    cuts: list[Cut] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    _coef: np.ndarray | None = None
    _terms: list | None = None

    @property
    def sigma_geo(self) -> float:
        return float(np.sqrt(self.sigma_x * self.sigma_y))

    def window_surface(self, x, y):
        """The fitted window polynomial (µm) at map points x, y (NaN outside the disc)."""
        dx, dy = (np.asarray(x) - self.x0) / self.a_um, (np.asarray(y) - self.y0) / self.a_um
        z = sum(c * dx ** i * dy ** j for c, (i, j) in zip(self._coef, self._terms))
        return np.where(np.hypot(dx, dy) <= 1, z, np.nan)

    def details(self) -> dict:
        d = {"R1_um": self.r1, "R2_um": self.r2, "R_eff_um": self.r_eff,
             "ellipticity": self.ellipticity, "axis_deg": self.axis_deg,
             "x0_um": self.x0, "y0_um": self.y0, "z_t_nm": self.z_t_um * NM_PER_UM,
             "sigma_x_um": self.sigma_x, "sigma_y_um": self.sigma_y,
             "theta_deg": self.theta_deg, "R_gauss2d_um": self.r_gauss,
             "a_um": self.a_um, "poly_order": self.order, "cut_order": self.cut_order,
             "n_points": self.n_points}
        for k, c in enumerate(self.cuts, start=1):
            d[f"R_poly_axis{k}_um"] = c.r0
            d[f"d_turn_axis{k}_um"] = c.d_turn
            d[f"t_axis{k}_nm"] = c.t_um * NM_PER_UM
        d["a_scan"] = "|".join(f"{a:.3f}:{r:.3f}" for a, r in self.scan)
        return d


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _nelder_mead(f, x0, step, max_iter=800, xtol=1e-7, ftol=1e-12):
    from .roc import _nelder_mead as nm
    return nm(f, x0, step, max_iter=max_iter, xtol=xtol, ftol=ftol)


def _terms(order):
    """Exponents (i, j) of x^i·y^j for a full 2-D polynomial of the given order."""
    return [(n - j, j) for n in range(order + 1) for j in range(n + 1)]


def _rot(dx, dy, th):
    c, s = np.cos(th), np.sin(th)
    return dx * c + dy * s, -dx * s + dy * c


# --------------------------------------------------------------------------
# step 2+3: 2-D Gaussian with plane background
# --------------------------------------------------------------------------

def fit_gauss2d(x, y, z, x0, y0, s0):
    """Fit z = b0 + bx·(x−xm) + by·(y−ym) − zt·exp(−(u²/σx² + v²/σy²)).
    x, y, z: 1-D arrays of valid points (µm). Returns a dict."""
    xm, ym = x.mean(), y.mean()

    def solve(p, xs, ys, zs):
        cx, cy, lsx, lsy, th = p
        u, v = _rot(xs - cx, ys - cy, th)
        g = np.exp(-(u / np.exp(lsx)) ** 2 - (v / np.exp(lsy)) ** 2)
        M = np.column_stack([np.ones_like(xs), xs - xm, ys - ym, -g])
        coef, *_ = np.linalg.lstsq(M, zs, rcond=None)
        r = zs - M @ coef
        return coef, float(r @ r)

    span = max(np.ptp(x), np.ptp(y))

    def cost_on(xs, ys, zs):
        def cost(p):
            if np.hypot(p[0] - x0, p[1] - y0) > span or not (-6 < p[2] < 8 and -6 < p[3] < 8):
                return np.inf
            return solve(p, xs, ys, zs)[1]
        return cost

    p0 = np.array([x0, y0, np.log(s0), np.log(s0), 0.0])
    step = [s0 / 4, s0 / 4, 0.25, 0.25, 0.4]
    # search on a subsample (fast), then refine on all points
    if x.size > 5000:
        idx = np.random.default_rng(0).choice(x.size, 5000, replace=False)
        p0, _ = _nelder_mead(cost_on(x[idx], y[idx], z[idx]), p0, step)
        step = [s0 / 20, s0 / 20, 0.05, 0.05, 0.1]
    p, _ = _nelder_mead(cost_on(x, y, z), p0, step)
    coef, sse = solve(p, x, y, z)
    cx, cy, lsx, lsy, th = p
    sx, sy = float(np.exp(lsx)), float(np.exp(lsy))
    if sy > sx:  # report σx as the larger width; θ is its direction
        sx, sy, th = sy, sx, th + np.pi / 2
    th = float(np.mod(th, np.pi))
    return {"x0": float(cx), "y0": float(cy), "zt": float(coef[3]), "sx": sx, "sy": sy,
            "theta": th, "plane": (float(coef[0]), float(coef[1]), float(coef[2])),
            "xm": xm, "ym": ym, "rms": float(np.sqrt(sse / x.size))}


# --------------------------------------------------------------------------
# step 4: central curvature from a local 2-D polynomial
# --------------------------------------------------------------------------

def fit_window(x, y, z, x0, y0, a, order):
    """2-D polynomial in the disc |r| <= a around (x0, y0); Hessian at the centre."""
    dx, dy = (x - x0) / a, (y - y0) / a  # scaled to the unit disc (well conditioned)
    m = np.hypot(dx, dy) <= 1
    terms = _terms(order)
    if m.sum() < 2 * len(terms):
        raise ValueError(f"Only {int(m.sum())} pixels inside the fit window a = {a:.2f} µm "
                         f"(need {2 * len(terms)}): use a larger window")
    M = np.column_stack([dx[m] ** i * dy[m] ** j for i, j in terms])
    coef, *_ = np.linalg.lstsq(M, z[m], rcond=None)
    resid = z[m] - M @ coef
    dof = max(m.sum() - len(terms), 1)
    cov = np.linalg.pinv(M.T @ M) * float(resid @ resid) / dof
    k = {t: n for n, t in enumerate(terms)}
    ixx, ixy, iyy = k[(2, 0)], k[(1, 1)], k[(0, 2)]

    def radii(cxx, cxy, cyy):
        H = np.array([[2 * cxx, cxy], [cxy, 2 * cyy]]) / a ** 2  # back to 1/µm
        lam, vec = np.linalg.eigh(H)  # λ1 <= λ2
        return lam, vec

    lam, vec = radii(coef[ixx], coef[ixy], coef[iyy])
    r1, r2 = 1 / lam[0], 1 / lam[1]
    r_mean = (r1 + r2) / 2

    # uncertainty of R_mean from the covariance of (cxx, cxy, cyy), numerically
    base = np.array([coef[ixx], coef[ixy], coef[iyy]])
    sub = cov[np.ix_([ixx, ixy, iyy], [ixx, ixy, iyy])]
    grad = np.zeros(3)
    for n in range(3):
        h = 1e-6 * max(abs(base[n]), 1e-12)
        b = base.copy()
        b[n] += h
        lp, _ = radii(*b)
        grad[n] = ((1 / lp[0] + 1 / lp[1]) / 2 - r_mean) / h
    err = float(np.sqrt(max(grad @ sub @ grad, 0)))

    ss_tot = float(np.sum((z[m] - z[m].mean()) ** 2))
    axis = float(np.degrees(np.arctan2(vec[1, 0], vec[0, 0])) % 180)
    return {"lam": lam, "vec": vec, "r1": float(r1), "r2": float(r2), "r_mean": float(r_mean),
            "r_eff": float(2 / (lam[0] + lam[1])), "err": err,
            "ell": float((r1 - r2) / (r1 + r2)), "axis_deg": axis, "n": int(m.sum()),
            "rms": float(np.sqrt(np.mean(resid ** 2))),
            "r2_fit": 1 - float(resid @ resid) / ss_tot if ss_tot > 0 else np.nan,
            "coef": coef, "terms": terms}


# --------------------------------------------------------------------------
# step 5: Hunger-style 1-D cross-check
# --------------------------------------------------------------------------

def principal_cut(z_map_um, pixel_um, x0, y0, angle_deg, half_len, order) -> Cut:
    d = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    p1 = np.array([x0, y0]) - half_len * d
    p2 = np.array([x0, y0]) + half_len * d
    to_px = lambda p: (p[0] / pixel_um - 0.5, p[1] / pixel_um - 0.5)  # noqa: E731
    dist_px, zc = line_profile(z_map_um, to_px(p1), to_px(p2))
    x = dist_px * pixel_um - half_len
    ok = np.isfinite(zc)
    if ok.sum() <= order + 2:
        raise ValueError("Not enough valid points on a principal-axis cut")
    p = np.polynomial.Polynomial.fit(x[ok], zc[ok], order)  # domain scaled to [-1, 1]
    d1, d2 = p.deriv(1), p.deriv(2)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_local = (1 + d1(x) ** 2) ** 1.5 / d2(x)
    r_local[r_local <= 0] = np.nan
    r0 = float(1 / d2(0.0))
    # turning points: roots of p'' nearest to the centre on either side
    roots = d2.roots()
    roots = roots[np.abs(roots.imag) < 1e-9].real
    roots = roots[(roots >= x[0]) & (roots <= x[-1])]
    left, right = roots[roots < 0], roots[roots > 0]
    d_turn = float(right.min() - left.max()) if left.size and right.size else np.nan
    return Cut(angle_deg=float(angle_deg), x=x, z_um=zc, poly=p(x), r_local=r_local, r0=r0,
               d_turn=d_turn, t_um=float(np.nanmax(zc) - np.nanmin(zc)))


# --------------------------------------------------------------------------
# all steps
# --------------------------------------------------------------------------

def hunger_roc(z_map_nm, pixel_um, center_guess, roi_radius, sigma_guess=None,
               a_mode="sigma", a_frac=0.3, a_um=2.0, quartic=True, poly_order=10):
    """Run the Hunger et al. analysis around center_guess (x, y in µm)."""
    if not pixel_um:
        raise ValueError("Needs a calibrated pixel size (µm)")
    z_um = z_map_nm / NM_PER_UM
    h, w = z_um.shape
    cx, cy = center_guess
    i0, i1 = max(int((cy - roi_radius) / pixel_um), 0), min(int((cy + roi_radius) / pixel_um) + 2, h)
    j0, j1 = max(int((cx - roi_radius) / pixel_um), 0), min(int((cx + roi_radius) / pixel_um) + 2, w)
    yy, xx = np.mgrid[i0:i1, j0:j1]
    X, Y = (xx + 0.5) * pixel_um, (yy + 0.5) * pixel_um
    Z = z_um[i0:i1, j0:j1]
    m = (np.hypot(X - cx, Y - cy) <= roi_radius) & np.isfinite(Z)
    if m.sum() < 50:
        raise ValueError("Too few valid pixels around the depression")
    x, y, z = X[m], Y[m], Z[m]

    s0 = sigma_guess if sigma_guess and sigma_guess > 0 else roi_radius / 3
    g = fit_gauss2d(x, y, z, cx, cy, s0)
    notes = []
    if g["zt"] <= 0:
        raise ValueError("The 2-D Gaussian fit found a bump, not a depression")
    if np.hypot(g["x0"] - cx, g["y0"] - cy) > roi_radius * 0.8:
        raise ValueError("The 2-D Gaussian centre is far from the line: draw the line "
                         "through the depression")
    if roi_radius < 1.5 * g["sx"]:
        notes.append(f"the area used (radius {roi_radius:.1f} µm = half the line) is less than "
                     f"1.5× the 1/e radius ({g['sx']:.1f} µm): draw a longer line")
    sig = float(np.sqrt(g["sx"] * g["sy"]))
    a = a_frac * sig if a_mode == "sigma" else a_um
    order = 4 if quartic else 2
    win = fit_window(x, y, z, g["x0"], g["y0"], a, order)
    if win["lam"][0] <= 0:
        notes.append("the centre is not concave in every direction (saddle or bump)")

    scan, scan_err = [], []
    for f in SCAN_FRACTIONS:
        try:
            s = fit_window(x, y, z, g["x0"], g["y0"], f * sig, order)
        except ValueError:
            continue
        scan.append((f * sig, s["r_mean"]))
        scan_err.append(s["err"])

    # [impl] each cut spans ±2.5 σ of the Gaussian *along that cut* (1/e width in that
    # direction), so R_poly(0) neither depends on how long the user drew the line nor on
    # the ellipticity; never longer than the ROI.
    def sigma_along(ang_deg):
        d = np.radians(ang_deg) - g["theta"]
        return 1 / np.sqrt(np.cos(d) ** 2 / g["sx"] ** 2 + np.sin(d) ** 2 / g["sy"] ** 2)

    cuts = []
    for ang in (win["axis_deg"], win["axis_deg"] + 90):
        try:
            half_len = min(roi_radius, 2.5 * sigma_along(ang))
            cuts.append(principal_cut(z_um, pixel_um, g["x0"], g["y0"], ang, half_len,
                                      poly_order))
        except ValueError as e:
            notes.append(f"cut at {ang:.0f}°: {e}")

    res = HungerResult(
        x0=g["x0"], y0=g["y0"], z_t_um=g["zt"], sigma_x=g["sx"], sigma_y=g["sy"],
        theta_deg=float(np.degrees(g["theta"])), plane=g["plane"],
        r_gauss=g["sx"] * g["sy"] / (2 * g["zt"]), a_um=float(a), order=order, cut_order=poly_order,
        r1=win["r1"], r2=win["r2"], r_mean=win["r_mean"], r_mean_err=win["err"],
        r_eff=win["r_eff"], ellipticity=win["ell"], axis_deg=win["axis_deg"],
        n_points=win["n"], rms_um=win["rms"], r2_fit=win["r2_fit"],
        roi_center=(float(cx), float(cy)), roi_radius=float(roi_radius),
        scan=scan, cuts=cuts, notes=notes, _coef=win["coef"], _terms=win["terms"])

    # step 6: consistency checks (reported, not enforced)
    r = res.r_mean
    # cut 1 runs along the R1 principal axis, cut 2 along R2: compare like with like
    checks = [("Gaussian σx·σy/(2·z_t)", res.r_gauss, r, "R")]
    for k, (c, rk) in enumerate(zip(cuts, (res.r1, res.r2)), start=1):
        checks.append((f"order-{poly_order} cut {k} R(0)", c.r0, rk, f"R{k}"))
    for name, other, ref, ref_name in checks:
        if np.isfinite(other) and abs(other - ref) / abs(ref) > 0.10:
            notes.append(f"{name} = {other:.1f} µm differs from {ref_name} = {ref:.1f} µm by "
                         f"{(other - ref) / ref * 100:+.0f} % (profile not Gaussian-like "
                         "near the centre?)")
    # window dependence: a smaller window that differs by > 5 % AND by more than its
    # uncertainty means the chosen window is too large (noise-dominated ones are ignored)
    for (a_s, r_s), e_s in zip(scan, scan_err):
        if (a_s < a * 0.99 and abs(r_s - r) / abs(r) > 0.05
                and abs(r_s - r) > 3 * np.hypot(e_s, res.r_mean_err)):
            notes.append(f"R depends on the window: R(a = {a_s:.2f} µm) = {r_s:.1f} µm vs "
                         f"R(a = {a:.2f} µm) = {r:.1f} µm — use a smaller window or quartic terms")
            break
    if abs(res.ellipticity) > 0.05:
        notes.append(f"elliptical: (R1 − R2)/(R1 + R2) = {res.ellipticity * 100:.1f} %")
    return res
