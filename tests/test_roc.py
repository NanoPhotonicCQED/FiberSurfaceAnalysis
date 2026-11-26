import csv

import numpy as np
import pytest

from fiberdata.analysis.roc import (RocSettings, fit_gaussian, fit_quadratic, measure_roc,
                                    quadratic_region)
from fiberdata.io import save_heightmap_csv
from fiberdata.models import HeightMap
from fiberdata.results import ROC_COLUMNS, save_roc, saved_rocs_for


def gauss_dip(x, A=150.0, s=4.0, x0=0.0, c0=5.0, c1=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return (c0 + c1 * x - A * np.exp(-0.5 * ((x - x0) / s) ** 2)
            + rng.normal(0, noise, x.size) if noise else
            c0 + c1 * x - A * np.exp(-0.5 * ((x - x0) / s) ** 2))


X = np.linspace(-20, 20, 201)  # µm


# ---------------------------------------------------------------- Gaussian


@pytest.mark.parametrize("A,s,x0,c1", [(150, 4, 0, 0), (40, 2.5, 3.3, 0.8), (500, 6, 0.5, -1.5)])
def test_gaussian_recovers_radius(A, s, x0, c1):
    f = fit_gaussian(X, gauss_dip(X, A, s, x0, c1=c1), RocSettings())
    assert f.roc_um == pytest.approx(s ** 2 / A * 1000, rel=1e-4)  # R = σ²/A, A in nm
    assert f.depth_nm == pytest.approx(A, rel=1e-4)
    assert f.center_um == pytest.approx(x0, abs=1e-3)
    assert f.r2 > 0.9999 and not f.notes


def test_gaussian_with_noise_has_sensible_uncertainty():
    true = 16 / 150 * 1000
    rs = [fit_gaussian(X, gauss_dip(X, noise=1.0, seed=k), RocSettings()) for k in range(20)]
    vals = np.array([r.roc_um for r in rs])
    errs = np.array([r.roc_err_um for r in rs])
    assert abs(vals.mean() - true) < 3 * vals.std() / np.sqrt(len(vals)) + 0.5
    assert 0.5 < errs.mean() / vals.std() < 2  # reported σ matches the real scatter


def test_gaussian_tilt_option_matters_on_sloped_surface():
    z = gauss_dip(X, c1=3.0)
    assert fit_gaussian(X, z, RocSettings(gauss_tilt=True)).roc_um == pytest.approx(106.667, rel=1e-3)
    assert fit_gaussian(X, z, RocSettings(gauss_tilt=False)).r2 < 0.999


def test_gaussian_warns_when_line_too_short():
    x = np.linspace(-5, 5, 51)
    f = fit_gaussian(x, gauss_dip(x, s=4.0), RocSettings())
    assert any("±3σ" in n for n in f.notes)


def test_gaussian_ignores_nan():
    z = gauss_dip(X)
    z[[10, 50, 120]] = np.nan
    assert fit_gaussian(X, z, RocSettings()).roc_um == pytest.approx(106.667, rel=1e-4)


# ---------------------------------------------------------------- quadratic


def test_quadratic_exact_on_parabola():
    R = 300.0  # µm
    z = np.minimum((X - 2) ** 2 / (2 * R) * 1000, 400.0)  # parabola cut off at the rim
    for st in (RocSettings(), RocSettings(quad_mode="halfwidth", quad_halfwidth=6)):
        f = fit_quadratic(X, z, st)
        assert f.roc_um == pytest.approx(R, rel=1e-9)
        assert f.center_um == pytest.approx(2.0, abs=1e-9)
        assert f.roc_err_um < 1e-6


def test_quadratic_region_from_depth():
    z = gauss_dip(X, A=100, s=4, c0=0)
    m, ref = quadratic_region(X, z, RocSettings(quad_fraction=0.5))
    assert ref == pytest.approx(0, abs=0.01)
    # bottom half of a Gaussian: |x| <= σ·sqrt(2 ln 2)
    half = 4 * np.sqrt(2 * np.log(2))
    assert X[m].min() == pytest.approx(-half, abs=0.25) and X[m].max() == pytest.approx(half, abs=0.25)


def test_quadratic_on_gaussian_tends_to_gaussian_radius_for_small_region():
    z = gauss_dip(X)
    true = 16 / 150 * 1000
    r50 = fit_quadratic(X, z, RocSettings(quad_fraction=0.5)).roc_um
    r10 = fit_quadratic(X, z, RocSettings(quad_fraction=0.1)).roc_um
    assert true < r10 < r50  # parabola over a wider part of a Gaussian sees less curvature
    assert r10 == pytest.approx(true, rel=0.06)


def test_quadratic_too_few_points():
    with pytest.raises(ValueError, match="points"):
        fit_quadratic(X, gauss_dip(X), RocSettings(quad_mode="halfwidth", quad_halfwidth=0.1))


def test_no_depression():
    with pytest.raises(ValueError, match="No depression"):
        fit_quadratic(X, -gauss_dip(X), RocSettings())


# ---------------------------------------------------------------- on a map + saving


@pytest.fixture
def crater(tmp_path):
    px = 0.2
    yy, xx = np.mgrid[0:200, 0:250] * px + px / 2      # pixel centres in µm
    A, s = 120.0, 5.0
    z = 3 + 0.4 * xx - A * np.exp(-((xx - 25) ** 2 + (yy - 20) ** 2) / (2 * s ** 2))
    hm = HeightMap(z, px, "Zygo", tmp_path / "Crater.dat")
    path = tmp_path / "Crater.csv"
    save_heightmap_csv(hm, path)
    return path, z, px, s ** 2 / A * 1000


def test_measure_roc_on_map_and_save(crater):
    path, z, px, true_R = crater
    meas = measure_roc(z, px, (5.0, 20.0), (45.0, 20.0), RocSettings(gauss_tilt=True))
    assert not meas.errors
    g = {f.method: f for f in meas.fits}
    assert g["gaussian"].roc_um == pytest.approx(true_R, rel=2e-3)
    assert g["gaussian"].center_um == pytest.approx(20.0, abs=0.05)

    saved = save_roc(meas, path)
    assert saved.profile_csv.name == "Crater_roc01.csv" and saved.report_png.exists()
    with open(saved.results_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ROC_COLUMNS
    assert [r["method"] for r in rows] == ["gaussian", "quadratic", "hunger"]
    assert float(rows[0]["roc_um"]) == pytest.approx(true_R, rel=2e-3)
    assert float(rows[2]["roc_um"]) == pytest.approx(true_R, rel=5e-3)  # Hunger, same crater
    assert "R1_um=" in rows[2]["details"] and rows[0]["details"] == ""

    save_roc(meas, path)
    groups = saved_rocs_for(path)
    assert [g["row"]["profile_csv"] for g in groups] == ["Crater_roc01.csv", "Crater_roc02.csv"]
    assert set(groups[0]["roc"]) == {"gaussian", "quadratic", "hunger"}


def test_old_roc_results_file_gets_details_column(crater):
    from fiberdata.results import ROC_COLUMNS_V1
    path, z, px, _ = crater
    old = path.parent / "roc_results.csv"
    old.write_text(",".join(ROC_COLUMNS_V1) + "\n" + ",".join(["x"] * len(ROC_COLUMNS_V1)) + "\n",
                   encoding="utf-8")
    save_roc(measure_roc(z, px, (5.0, 20.0), (45.0, 20.0), RocSettings(hunger=False)), path)
    with open(old, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ROC_COLUMNS and rows[0]["details"] == "" and len(rows) == 3


def test_measure_roc_needs_calibration(crater):
    _, z, _, _ = crater
    with pytest.raises(ValueError, match="calibrated"):
        measure_roc(z, None, (1, 1), (40, 40), RocSettings())


def test_hunger_circle_lies_on_a_spherical_depression():
    """The grey circle (radius R_Hunger at the bottom) must coincide with a
    spherical cap of that radius."""
    from types import SimpleNamespace
    from fiberdata.plotting import hunger_circle
    R, x0, zb = 80.0, 12.0, -300.0                     # µm, µm, nm
    x = np.linspace(0, 24, 241)
    z = zb + (R - np.sqrt(R ** 2 - (x - x0) ** 2)) * 1000
    window = np.where(np.abs(x - x0) < 2, z, np.nan)   # fitted surface only near the centre
    fit = SimpleNamespace(method="hunger", roc_um=R, center_um=x0, curve=window)
    cx, cz = hunger_circle(x, z, fit)
    ok = np.isfinite(cz)
    assert ok.sum() > 100
    np.testing.assert_allclose(cz[ok], zb + (R - np.sqrt(R ** 2 - (cx[ok] - x0) ** 2)) * 1000)
    assert np.nanmin(cz) == pytest.approx(zb, abs=1e-6) and np.nanmax(cz) <= z.max() + 1e-9
    assert hunger_circle(x, z, SimpleNamespace(method="hunger", roc_um=-5.0, center_um=x0,
                                               curve=window)) is None  # bump: no circle
