import csv

import numpy as np
import pytest

from conftest import ROOT
from fiberdata.analysis import (LineSettings, fit_form, interp_matlab, level, line_profile,
                                measure_line, roughness)
from fiberdata.analysis.fitting import _SLOPES
from fiberdata.io import load_heightmap_csv

# ---------------------------------------------------------------- MATLAB interpolants


@pytest.fixture
def knots():
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.uniform(0.5, 2.0, 12))
    y = rng.normal(0, 5, 12)
    xq = np.linspace(x[0], x[-1], 400)
    return x, y, xq


def _derivs(x, y, s):
    """2nd derivative at both ends and 3rd derivative of each Hermite piece."""
    h = np.diff(x)
    dy = np.diff(y)
    d2_left = 6 * dy / h ** 2 - (4 * s[:-1] + 2 * s[1:]) / h
    d2_right = -6 * dy / h ** 2 + (2 * s[:-1] + 4 * s[1:]) / h
    d3 = 6 * (s[:-1] + s[1:]) / h ** 2 - 12 * dy / h ** 3
    return d2_left, d2_right, d3


def test_spline_is_c2_with_not_a_knot_ends(knots):
    """MATLAB spline: 2nd derivative continuous at every knot, and 3rd derivative
    continuous at the 2nd and 2nd-last knot (not-a-knot)."""
    x, y, _ = knots
    d2l, d2r, d3 = _derivs(x, y, _SLOPES["spline"](x, y))
    np.testing.assert_allclose(d2r[:-1], d2l[1:], atol=1e-8)
    assert d3[0] == pytest.approx(d3[1]) and d3[-1] == pytest.approx(d3[-2])


def test_pchip_is_shape_preserving():
    """MATLAB pchip: monotone data -> monotone curve; flat at local extrema."""
    x = np.array([0, 1, 2, 3, 4, 5.5, 7])
    y = np.array([0, 0.1, 0.2, 5, 5.1, 9, 9.05])  # monotone with a sharp step
    xq = np.linspace(0, 7, 2000)
    assert np.all(np.diff(interp_matlab("pchip", x, y, xq)) >= -1e-12)
    s = _SLOPES["pchip"](np.array([0., 1, 2, 3, 4]), np.array([0., 2, 3, 1, 0]))
    assert s[2] == 0  # local maximum at x = 2


def test_pchip_matlab_doc_example():
    """Hand-checked values for x = -3:3, y = [-1 -1 -1 0 1 1 1] (MATLAB pchip doc)."""
    x = np.arange(-3.0, 4.0)
    y = np.array([-1, -1, -1, 0, 1, 1, 1.0])
    # slopes: 0 on the flat parts, 1 at x = 0 (harmonic mean of 1 and 1), 0 where a
    # neighbouring difference is 0 -> curve is the smoothstep between the knots
    np.testing.assert_allclose(_SLOPES["pchip"](x, y), [0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(interp_matlab("pchip", x, y, [-0.5, 0.5]), [-0.625, 0.625])


def test_makima_no_overshoot_on_flat_parts():
    """makima's point: flat runs stay flat (Akima would overshoot less, spline more)."""
    x = np.arange(8.0)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])
    yq = interp_matlab("makima", x, y, np.linspace(0, 7, 701))
    assert yq.min() >= -1e-12 and yq.max() <= 1 + 1e-12
    np.testing.assert_allclose(interp_matlab("makima", x, y, [0.5, 1.5, 5.5, 6.5]),
                               [0, 0, 1, 1], atol=1e-12)


@pytest.mark.parametrize("method", ["spline", "pchip", "makima"])
def test_interpolants_pass_through_knots_and_keep_lines(method, knots):
    x, y, _ = knots
    np.testing.assert_allclose(interp_matlab(method, x, y, x), y, atol=1e-9)
    line = 3 * x - 2
    np.testing.assert_allclose(interp_matlab(method, x, line, x + 0.1), 3 * (x + 0.1) - 2,
                               atol=1e-9)


# ---------------------------------------------------------------- fitting / roughness


def test_poly_fit_removes_polynomial_exactly():
    x = np.linspace(0, 10, 200)
    v = 0.5 * x ** 3 - 2 * x + 7
    fit, resid, xk, _ = fit_form(x, v, "poly", poly_order=3)
    assert xk is None
    assert np.abs(resid).max() < 1e-8


def test_roughness_values():
    st = roughness(np.array([1.0, -1.0, 1.0, -1.0, np.nan]))
    assert st == pytest.approx({"Rq": 1.0, "Ra": 1.0, "PV": 2.0})
    assert roughness(np.array([np.nan])) is None


def test_line_profile_bilinear():
    z = np.arange(20, dtype=float).reshape(4, 5)  # z = 5*row + col
    d, v = line_profile(z, (0, 1), (4, 1))
    np.testing.assert_allclose(d, [0, 1, 2, 3, 4])
    np.testing.assert_allclose(v, [5, 6, 7, 8, 9])


def test_measure_line_units_and_warnings():
    z = np.add.outer(np.zeros(50), np.sin(np.linspace(0, 6, 100)) * 10)  # 50 x 100
    s = LineSettings(fit_method="pchip", knot_spacing=20.0)
    res = measure_line(z, 0.5, (0.25, 10.25), (49.75, 10.25), s)  # µm, along a row
    assert res.unit == "µm"
    assert res.length == pytest.approx(49.5)
    assert any("knots" in w for w in res.warnings)  # 49.5 / 20 -> only 3 knots
    res = measure_line(z, 0.5, (0.25, 10.25), (49.75, 10.25), LineSettings(knot_spacing=2))
    assert not res.warnings and res.Rq < 0.1


def test_measure_line_no_data():
    z = np.full((10, 10), np.nan)
    with pytest.raises(ValueError, match="No valid data"):
        measure_line(z, 1.0, (1, 1), (8, 8), LineSettings())


# ---------------------------------------------------------------- same as the notebook

def _notebook_lines():
    """Every line saved by line_analysis.ipynb in the project's *csv folders."""
    cases = []
    for results in sorted(ROOT.glob("*csv/*/line_results.csv")):
        with open(results, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("fit_method") and (results.parent / row["file"]).exists():
                    cases.append(pytest.param(results.parent / row["file"], row,
                                              id=f"{results.parent.parent.name}-{row['profile_csv']}"))
    return cases or [pytest.param(None, None, marks=pytest.mark.skip("no notebook results"))]


@pytest.mark.parametrize("map_csv,row", _notebook_lines())
def test_reproduces_lines_saved_by_notebook(map_csv, row):
    """Lines measured with line_analysis.ipynb (map level 'plane'): the new code
    must give the same Rq / Ra / PV."""
    hm = load_heightmap_csv(map_csv)
    if row["fit_method"] == "poly":
        pytest.skip("poly lines checked by other tests")
    s = LineSettings(fit_method=row["fit_method"], knot_spacing=float(row["knot_spacing_um"]),
                     map_level="plane")
    p1 = (float(row["p1_x_um"]), float(row["p1_y_um"]))
    p2 = (float(row["p2_x_um"]), float(row["p2_y_um"]))
    res = measure_line(level(hm.height_nm, "plane"), hm.pixel_um, p1, p2, s)
    # P1/P2 were stored rounded to 1 nm, so allow a small difference
    assert res.Rq == pytest.approx(float(row["Rq_nm"]), rel=2e-3)
    assert res.Ra == pytest.approx(float(row["Ra_nm"]), rel=2e-3)
    assert res.PV == pytest.approx(float(row["PV_nm"]), rel=2e-3)
