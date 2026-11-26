"""Validation tests from §6 of hunger_roc_method.md."""

import numpy as np
import pytest

from fiberdata.analysis.hunger import fit_window, hunger_roc, principal_cut

PX = 0.2  # µm
H, W = 200, 250
yy, xx = np.mgrid[0:H, 0:W]
X, Y = (xx + 0.5) * PX, (yy + 0.5) * PX
CX, CY = 25.3, 19.6


def gauss_map(zt_um=0.25, sx=5.0, sy=5.0, theta_deg=0.0, tilt_deg=0.0, noise_nm=0.0):
    """Depression z = −z_t·exp(−(u²/σx² + v²/σy²)) in nm (σ = 1/e half-width)."""
    th = np.radians(theta_deg)
    u = (X - CX) * np.cos(th) + (Y - CY) * np.sin(th)
    v = -(X - CX) * np.sin(th) + (Y - CY) * np.cos(th)
    z = -zt_um * np.exp(-(u / sx) ** 2 - (v / sy) ** 2) * 1000
    z = z + np.tan(np.radians(tilt_deg)) * X * 1000
    if noise_nm:
        z = z + np.random.default_rng(1).normal(0, noise_nm, z.shape)
    return z


def run(z, **kw):
    return hunger_roc(z, PX, (25.0, 20.0), 15.0, **kw)


def test_1_njp_example_gaussian():
    """z_t = 0.25 µm, σ = 5 µm  ->  R = σ²/(2·z_t) = 50 µm."""
    r = run(gauss_map())
    assert r.r_mean == pytest.approx(50, rel=2e-3)
    assert r.r1 == pytest.approx(r.r2, rel=1e-3)
    assert r.r_gauss == pytest.approx(50, rel=1e-4)
    assert (r.x0, r.y0) == (pytest.approx(CX, abs=1e-3), pytest.approx(CY, abs=1e-3))
    assert r.z_t_um == pytest.approx(0.25, rel=1e-4)
    for c in r.cuts:
        assert c.r0 == pytest.approx(50, rel=0.05)          # 10th-order cut (smoothing bias)
        assert c.d_turn == pytest.approx(np.sqrt(2) * 5, rel=0.05)  # inflections at ±σ/√2
        assert c.t_um == pytest.approx(0.25, rel=0.01)
    assert not r.notes


def test_2_sphere_any_method_any_window():
    R0 = 80.0
    z = (R0 - np.sqrt(R0 ** 2 - (X - 25) ** 2 - (Y - 20) ** 2)) * 1000
    m = np.isfinite(z)
    for a in (1.0, 3.0, 6.0):
        for order in (2, 4):
            w = fit_window(X[m], Y[m], z[m] / 1000, 25, 20, a, order)
            assert w["r1"] == pytest.approx(R0, rel=2e-3) and w["r2"] == pytest.approx(R0, rel=2e-3)
    c = principal_cut(z / 1000, PX, 25, 20, 0.0, 12, 10)
    assert c.r0 == pytest.approx(R0, rel=1e-3)


@pytest.mark.parametrize("frac", [0.15, 0.3, 0.5])
def test_3_window_bias(frac):
    """Quadratic window: R_fit/R − 1 ≈ (3/7)(a/σ)²; quartic terms remove it."""
    z = gauss_map()
    quad = run(z, quartic=False, a_frac=frac).r_mean / 50 - 1
    quart = run(z, quartic=True, a_frac=frac).r_mean / 50 - 1
    expected = 3 / 7 * frac ** 2
    assert quad == pytest.approx(expected, rel=0.35)  # leading order only
    assert abs(quart) < 0.2 * expected


def test_4_tilt_and_noise():
    """1° tilt + 1 nm RMS noise: R unchanged within its uncertainty."""
    r = run(gauss_map(tilt_deg=1.0, noise_nm=1.0))
    assert abs(r.r_mean - 50) < 3 * r.r_mean_err + 0.01 * 50


def test_5_ellipse():
    """σx ≠ σy: R1 = σx²/(2·z_t), R2 = σy²/(2·z_t) along the right axes."""
    r = run(gauss_map(zt_um=0.3, sx=6.0, sy=4.5, theta_deg=30))
    assert r.r1 == pytest.approx(36 / 0.6, rel=5e-3)
    assert r.r2 == pytest.approx(4.5 ** 2 / 0.6, rel=5e-3)
    assert r.axis_deg == pytest.approx(30, abs=0.5)        # R1 along the wide axis
    assert r.theta_deg == pytest.approx(30, abs=0.5)
    assert r.sigma_x == pytest.approx(6, rel=1e-3) and r.sigma_y == pytest.approx(4.5, rel=1e-3)
    assert r.ellipticity == pytest.approx((60 - 33.75) / (60 + 33.75), rel=1e-2)
    # each cut is compared with its own principal radius: no false warning
    assert not any("cut" in n for n in r.notes)


def test_6_local_roc_rises_away_from_centre():
    """Local ROC grows from R(0) toward the rim (NJP Fig. 3b)."""
    r = run(gauss_map(zt_um=0.25, sx=5.0))
    c = r.cuts[0]
    near = np.nanmean(c.r_local[np.abs(c.x) < 0.5])
    off = np.nanmean(c.r_local[(np.abs(c.x) > 2.5) & (np.abs(c.x) < 3.0)])
    assert off > 1.5 * near


def test_bump_is_rejected():
    with pytest.raises(ValueError, match="bump"):
        run(-gauss_map())
