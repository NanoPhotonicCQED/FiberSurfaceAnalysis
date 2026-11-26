import shutil

import numpy as np
import pytest

from conftest import SAMPLE_DAT
from fiberdata.io import load, load_heightmap_csv, read_vk7, save_heightmap_csv


def test_read_vk7(tmp_path, vk7_factory):
    h = np.array([[0, 1000, 2000], [3000, 2, 5000]])  # 0 and 2 = no data
    f = tmp_path / "fiber.vk7"
    vk7_factory(f, h, x_pm=138_000, z_pm=100, light=np.ones((2, 3)))
    hm = read_vk7(f)
    assert hm.instrument == "Keyence"
    assert hm.pixel_um == pytest.approx(0.138)
    assert hm.size_px == (3, 2)
    expected = np.array([[np.nan, 100, 200], [300, np.nan, 500]])  # 100 pm/digit = 0.1 nm
    np.testing.assert_allclose(hm.height_nm, expected)
    assert hm.info["date"] == "2026-11-04 10:30:15"
    assert hm.info["lens_magnification"] == 50
    assert hm.intensity.shape == (2, 3)
    assert "warning" not in hm.info


def test_vk7_nonsquare_warning(tmp_path, vk7_factory):
    f = tmp_path / "a.vk7"
    vk7_factory(f, np.full((2, 2), 100), x_pm=100_000, y_pm=120_000)
    assert "non-square" in read_vk7(f).info["warning"]


def test_not_a_vk7(tmp_path):
    f = tmp_path / "bad.vk7"
    f.write_bytes(b"hello world" * 10)
    with pytest.raises(ValueError, match="Not a Keyence"):
        read_vk7(f)


@pytest.mark.skipif(not SAMPLE_DAT.exists(), reason="sample .dat not available")
def test_read_zygo_dat(tmp_path):
    hm = load(SAMPLE_DAT)
    assert hm.instrument == "Zygo"
    assert hm.pixel_um == pytest.approx(0.21885, rel=1e-3)
    assert 0 < hm.valid_fraction <= 1


def _line_analysis_loader(path):
    """Copy of load_heightmap_csv() from line_analysis.ipynb - new CSVs must still load."""
    pixel_um = None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            if "pixel_um" in line:
                val = line.split("=", 1)[1].strip()
                pixel_um = None if val == "none" else float(val)
    z = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return z, pixel_um


def test_csv_roundtrip_and_notebook_compat(tmp_path, vk7_factory):
    f = tmp_path / "fiber.vk7"
    vk7_factory(f, np.array([[0, 1234, 5678], [9999, 3, 42]]))
    hm = read_vk7(f)
    out = tmp_path / "fiber.csv"
    save_heightmap_csv(hm, out)
    assert not (tmp_path / "fiber.csv.part").exists()

    back = load_heightmap_csv(out)
    np.testing.assert_allclose(back.height_nm, hm.height_nm, atol=1e-4)
    assert back.pixel_um == pytest.approx(hm.pixel_um)
    assert back.instrument == "Keyence"

    z, px = _line_analysis_loader(out)
    np.testing.assert_allclose(z, hm.height_nm, atol=1e-4)
    assert px == pytest.approx(hm.pixel_um)
