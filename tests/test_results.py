import numpy as np
import pytest

from fiberdata.analysis import LineSettings, measure_line
from fiberdata.io import save_heightmap_csv
from fiberdata.io.csv_map import find_heightmap_csvs, is_heightmap_csv
from fiberdata.models import HeightMap
from fiberdata.results import (results_columns, save_line, saved_line_points,
                               saved_lines_for)

# header written by line_analysis.ipynb (must stay identical so both can append)
NOTEBOOK_COLUMNS = ("time,file,profile_csv,p1_x_um,p1_y_um,p2_x_um,p2_y_um,length_um,"
                    "fit_method,poly_order,knot_spacing_um,Rq_nm,Ra_nm,PV_nm")


@pytest.fixture
def map_csv(tmp_path):
    yy, xx = np.mgrid[0:60, 0:80]
    z = 5 * np.sin(xx / 6) + 0.2 * np.cos(xx * 3.1 + yy)
    hm = HeightMap(z, 0.5, "Zygo", tmp_path / "S1.dat")
    p = tmp_path / "S1.csv"
    save_heightmap_csv(hm, p)
    return p, z


def _measure(z, method="pchip"):
    return measure_line(z, 0.5, (2.0, 10.0), (35.0, 20.0),
                        LineSettings(fit_method=method, knot_spacing=2.0))


def test_columns_match_notebook():
    assert ",".join(results_columns("µm")) == NOTEBOOK_COLUMNS


def test_save_line_files_and_numbering(map_csv):
    path, z = map_csv
    s1 = save_line(_measure(z), path)
    s2 = save_line(_measure(z, "poly"), path)
    assert s1.profile_csv.name == "S1_line01.csv" and s1.number == 1
    assert s2.profile_csv.name == "S1_line02.csv"
    assert s1.report_png.exists() and s2.report_png.exists()
    assert s1.profile_csv.parent == path.parent / "line_profiles"

    text = s1.profile_csv.read_text(encoding="utf-8").splitlines()
    assert text[0] == "# source = S1.csv"
    assert text[2] == "# form removed = pchip, knots every 2 um"
    assert text[4] == "# distance_um,height_nm,fit_nm,residual_nm"

    lines = (path.parent / "line_results.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == NOTEBOOK_COLUMNS
    assert len(lines) == 3
    assert lines[1].split(",")[8:11] == ["pchip", "", "2.0"]
    assert lines[2].split(",")[8:11] == ["poly", "4", ""]

    rows = saved_lines_for(path)
    assert [r["profile_csv"] for r in rows] == ["S1_line01.csv", "S1_line02.csv"]
    assert saved_line_points(rows[0]) == ((2.0, 10.0), (35.0, 20.0))


def test_save_refuses_mismatched_results_file(map_csv):
    path, z = map_csv
    (path.parent / "line_results.csv").write_text("old,format\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different columns"):
        save_line(_measure(z), path)
    assert not (path.parent / "line_profiles").exists()  # nothing written


def test_heightmap_csv_detection(map_csv):
    path, z = map_csv
    save_line(_measure(z), path)
    assert is_heightmap_csv(path)
    assert not is_heightmap_csv(path.parent / "line_results.csv")
    assert find_heightmap_csvs(path.parent) == [path]
