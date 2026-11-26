import numpy as np
import pytest
from matplotlib.figure import Figure

from fiberdata.analysis import LineSettings, level, measure_line
from fiberdata.analysis.roc import RocSettings, measure_roc
from fiberdata.io import save_heightmap_csv
from fiberdata.io.csv_map import find_heightmap_csvs, natural_key
from fiberdata.models import HeightMap
from fiberdata.report import (A4L, Col, ReportOptions, _stats_rows, comparison_pages,
                              curvature_table, free_path, roughness_table, save_pdf,
                              single_fiber_pages)
from fiberdata.report_data import has_saved_results, load_sample
from fiberdata.results import save_line, save_roc


def make_sample(folder, name, A=120.0, s=5.0, n_lines=1):
    px = 0.2
    yy, xx = np.mgrid[0:200, 0:250] * px + px / 2
    rng = np.random.default_rng(len(name))
    z = (3 + 0.4 * xx - A * np.exp(-((xx - 25) ** 2 + (yy - 20) ** 2) / (2 * s ** 2))
         + rng.normal(0, 0.3, xx.shape))
    path = folder / f"{name}.csv"
    save_heightmap_csv(HeightMap(z, px, "Zygo", folder / f"{name}.dat"), path)
    zl = level(z, "plane")
    for k in range(n_lines):
        save_line(measure_line(zl, px, (20.0, 16.0 + k), (30.0, 24.0 + k),
                               LineSettings(knot_spacing=1.0)), path)
    save_roc(measure_roc(zl, px, (5.0, 20.0), (45.0, 20.0), RocSettings()), path)
    return path, s ** 2 / A * 1000


@pytest.fixture
def samples(tmp_path):
    paths = [make_sample(tmp_path, "S1"), make_sample(tmp_path, "S2", A=100, s=6, n_lines=2),
             make_sample(tmp_path, "S10", A=150, s=4)]
    return tmp_path, paths


def test_stats_rows_mean_and_sample_sd():
    cols = [Col("Sample", stats=False), Col("x", "(nm)", "{:.2f}"), Col("t", stats=False)]
    rows = [["a", 1.0, "p"], ["b", 2.0, "q"], ["c", np.nan, "r"], ["d", 4.0, "s"]]
    mean, sd = _stats_rows(cols, rows)
    assert mean == ["Mean", "2.33", ""]
    assert sd == ["SD (1σ)", f"{np.std([1, 2, 4], ddof=1):.2f}", ""]
    assert _stats_rows(cols, rows[:1])[1][1] == "—"  # n = 1: no SD


def test_load_sample_and_tables(samples):
    folder, paths = samples
    assert all(has_saved_results(p) for p, _ in paths)
    s2 = load_sample(paths[1][0])
    assert [ln.label for ln in s2.lines] == ["L01", "L02"]
    assert s2.lines[0].result is not None and s2.lines[0].result.fit_txt.startswith("pchip")
    rc = s2.rocs[0]
    assert rc.label == "C01" and set(rc.rows) == {"gaussian", "quadratic", "hunger"}
    assert rc.hunger is not None  # recomputed 2-D result
    # recomputed Hunger radius equals the saved one
    assert rc.hunger.r_mean == pytest.approx(rc.value("hunger", "roc_um"), rel=1e-3)
    assert rc.value("hunger", "roc_um") == pytest.approx(paths[1][1], rel=0.02)

    only = load_sample(paths[1][0], line_labels={"L02"}, roc_labels=set())
    assert [ln.label for ln in only.lines] == ["L02"] and not only.rocs

    sams = [load_sample(p) for p, _ in paths]
    cols, rows = curvature_table(sams)
    assert len(rows) == 3 and cols[5].name == r"$R_\mathrm{2D}$" and cols[5].unit == "[µm]"
    for row, (_, true_r) in zip(rows, paths):
        assert row[5] == pytest.approx(true_r, rel=0.02)
    cols, rows = roughness_table(sams)
    assert len(rows) == 4


def test_single_and_comparison_pdfs(samples):
    folder, paths = samples
    sams = [load_sample(p) for p, _ in paths]
    pages = single_fiber_pages(sams[1])
    assert len(pages) == 2  # 2 roughness lines -> 2 pages
    assert all(isinstance(p, Figure) and tuple(p.get_size_inches()) == pytest.approx(A4L)
               for p in pages)
    pdf = save_pdf(pages, folder / "reports" / "S2.pdf")
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    assert pdf.read_bytes().count(b"/Type /Page\n") + pdf.read_bytes().count(b"/Type /Page ") >= 2 \
        or b"/Count 2" in pdf.read_bytes()

    comp = comparison_pages(sams, ReportOptions(title="Test"))
    assert getattr(comp[0], "_section", "") == "Tables"
    assert len(comp) >= 4
    out = save_pdf(comp, free_path(folder / "reports" / "S2.pdf"))
    assert out.name == "S2_2.pdf"  # never overwrites


def test_natural_sort_and_report_folders_skipped(samples):
    folder, _ = samples
    (folder / "reports").mkdir(exist_ok=True)
    names = [p.name for p in find_heightmap_csvs(folder)]
    assert names == ["S1.csv", "S2.csv", "S10.csv"]
    assert sorted(["Comp1.csv", "Comp/a.csv", "Ab10", "Ab2"], key=natural_key) == \
        ["Ab2", "Ab10", "Comp/a.csv", "Comp1.csv"]
