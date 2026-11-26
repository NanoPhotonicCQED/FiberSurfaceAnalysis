"""Cross-check the FiberDataAnalysis app against the original code in polishpython/:

    zygo_heightmap.py, keyence_heightmap.py          (imported as they are)
    dat_to_csv.ipynb, line_analysis.ipynb, zygo_heightmap.ipynb
        (only their function-definition cells are executed, unchanged)

Run from the FiberDataAnalysis folder:
    .venv\\Scripts\\python.exe tools\\crosscheck_originals.py

Every check prints the largest difference found; "identical" means bit-for-bit
equal (NaN in the same places). The radius-of-curvature methods (window 3) are
new and have no original code to compare with.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import struct
import sys
import tempfile
import time
import warnings
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

APP = Path(__file__).resolve().parents[1]          # FiberDataAnalysis
ORIG = APP.parent                                   # polishpython
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "tests"))
sys.path.insert(1, str(ORIG))

import keyence_heightmap as orig_keyence  # noqa: E402
import zygo_heightmap as orig_zygo  # noqa: E402

from fiberdata.analysis import LineSettings, level, line_profile, measure_line, roughness  # noqa: E402
from fiberdata.analysis.fitting import fit_form, remove_poly  # noqa: E402
from fiberdata.io import load, load_heightmap_csv, read_vk7, save_heightmap_csv  # noqa: E402

RESULTS = []  # (section, check, n, max difference, verdict)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def notebook_functions(nb_path: Path) -> dict:
    """Execute the cells of a notebook that only define things (functions,
    constants) and return their namespace. Cells that run the interactive parts
    (file dialogs, plots, saving) are skipped automatically."""
    ns = {"np": np, "struct": struct, "Path": Path, "plt": plt, "csv": csv,
          "datetime": datetime, "__name__": "notebook"}
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    used = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        if tree.body and all(isinstance(n, (ast.FunctionDef, ast.Assign)) for n in tree.body) \
                and any(isinstance(n, ast.FunctionDef) for n in tree.body):
            with warnings.catch_warnings():  # e.g. "\A" in a Windows path inside a docstring
                warnings.simplefilter("ignore", SyntaxWarning)
                code = compile(src, f"{nb_path.name}", "exec")
            exec(code, ns)
            used += 1
    ns["_cells_used"] = used
    return ns


def maxdiff(a, b) -> float:
    """Largest |a − b|; inf if the shapes or the NaN positions differ."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return np.inf
    na, nb_ = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb_):
        return np.inf
    if (~na).sum() == 0:
        return 0.0
    return float(np.max(np.abs(a[~na] - b[~na])))


def record(section, check, n, diff, tol=0.0, note=""):
    if diff == 0:
        verdict = "identical"
    elif diff <= tol:
        verdict = f"OK (≤ {tol:g})"
    else:
        verdict = "DIFFERENT"
    RESULTS.append((section, check, n, diff, verdict, note))
    print(f"  {check:<58} n={n:<6} max diff = {diff:<10.3g} {verdict} {note}")


def random_lines(shape, px, n, rng, min_len_um=5.0):
    h, w = shape
    out = []
    while len(out) < n:
        p1 = (rng.uniform(0, w * px), rng.uniform(0, h * px))
        p2 = (rng.uniform(0, w * px), rng.uniform(0, h * px))
        if np.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= min_len_um:
            out.append((p1, p2))
    return out


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------

def check_readers(dat_files, nb_dat, nb_zygo):
    print("\n[1] Zygo .dat reader")
    worst = {"py": 0.0, "dat_to_csv.ipynb": 0.0, "zygo_heightmap.ipynb": 0.0, "pixel": 0.0,
             "intensity": 0.0}
    for f in dat_files:
        app = load(f)
        py = orig_zygo.read_metropro_dat(f)
        worst["py"] = max(worst["py"], maxdiff(app.height_nm, py["height_nm"]))
        worst["dat_to_csv.ipynb"] = max(worst["dat_to_csv.ipynb"],
                                        maxdiff(app.height_nm, nb_dat["read_metropro_dat"](f)["height_nm"]))
        worst["zygo_heightmap.ipynb"] = max(worst["zygo_heightmap.ipynb"], maxdiff(
            app.height_nm, nb_zygo["read_metropro_dat"](f)["height_nm"]))
        worst["pixel"] = max(worst["pixel"], abs(app.pixel_um - py["pixel_um"]))
        if py["intensity"] is not None or app.intensity is not None:
            worst["intensity"] = max(worst["intensity"], maxdiff(app.intensity, py["intensity"]))
    n = len(dat_files)
    record("reader", "height map vs zygo_heightmap.py", n, worst["py"])
    record("reader", "height map vs dat_to_csv.ipynb reader", n, worst["dat_to_csv.ipynb"])
    record("reader", "height map vs zygo_heightmap.ipynb reader", n, worst["zygo_heightmap.ipynb"])
    record("reader", "pixel size vs zygo_heightmap.py", n, worst["pixel"])
    record("reader", "intensity image vs zygo_heightmap.py", n, worst["intensity"])


def check_keyence():
    print("\n[2] Keyence .vk7 reader (synthetic file: no real .vk7 in the project)")
    from conftest import make_vk7
    rng = np.random.default_rng(0)
    worst = [0.0] * 4
    n = 0
    with tempfile.TemporaryDirectory() as d:
        for k, (x_pm, y_pm, z_pm) in enumerate([(138_000, 138_000, 100), (69_000, 69_000, 10),
                                                (276_000, 276_500, 1000)]):
            h = rng.integers(0, 4_000_000, (60, 80)).astype("<u4")
            h[rng.random(h.shape) < 0.05] = rng.integers(0, 3)  # "no data" values
            f = Path(d) / f"k{k}.vk7"
            make_vk7(f, h, x_pm, y_pm, z_pm, light=rng.integers(0, 65535, h.shape))
            app, py = read_vk7(f), orig_keyence.read_vk7(f)
            worst[0] = max(worst[0], maxdiff(app.height_nm, py["height_nm"]))
            worst[1] = max(worst[1], abs(app.pixel_um - py["pixel_um"]))
            worst[2] = max(worst[2], maxdiff(app.intensity, py["intensity"]))
            same = (app.info["date"] == py["info"]["date"]
                    and app.info["lens_magnification"] == py["info"]["lens_magnification"])
            worst[3] = max(worst[3], 0.0 if same else 1.0)
            n += 1
    record("keyence", "height map vs keyence_heightmap.py", n, worst[0])
    record("keyence", "pixel size vs keyence_heightmap.py", n, worst[1])
    record("keyence", "laser intensity vs keyence_heightmap.py", n, worst[2])
    record("keyence", "date and lens magnification", n, worst[3])


def check_csv(pairs, nb_dat, nb_line):
    print("\n[3] Height-map CSV (conversion)")
    worst = {"nb_csv_vs_dat": 0.0, "app_csv_vs_dat": 0.0, "data_text": 0.0, "load_nb": 0.0,
             "load_app": 0.0, "pixel": 0.0}
    n_nb = n_app = 0
    with tempfile.TemporaryDirectory() as d:
        for dat, csv_file in pairs:
            hm = load(dat)
            ref = np.round(hm.height_nm, 4)
            existing = load_heightmap_csv(csv_file)
            made_by_app = "instrument =" in csv_file.read_text(encoding="utf-8")[:300]
            key = "app_csv_vs_dat" if made_by_app else "nb_csv_vs_dat"
            worst[key] = max(worst[key], maxdiff(existing.height_nm, ref))
            n_app += made_by_app
            n_nb += not made_by_app
            # write the same .dat with both writers: the data lines must be identical text
            a, b = Path(d) / "app.csv", Path(d) / "nb.csv"
            save_heightmap_csv(hm, a)
            nb_dat["save_heightmap_csv"](nb_dat["read_metropro_dat"](dat), b, dat.name)
            da = [l for l in a.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
            db = [l for l in b.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
            worst["data_text"] = max(worst["data_text"], 0.0 if da == db else 1.0)
            # loading: notebook loader vs app loader, on files from both writers
            for f in (a, b, csv_file):
                z_nb, px_nb = nb_line["load_heightmap_csv"](f)
                z_app = load_heightmap_csv(f)
                worst["load_nb"] = max(worst["load_nb"], maxdiff(z_nb, z_app.height_nm))
                worst["pixel"] = max(worst["pixel"], abs((px_nb or 0) - (z_app.pixel_um or 0)))
    n = len(pairs)
    record("csv", f"existing CSVs from dat_to_csv.ipynb vs .dat (4 dp)", n_nb,
           worst["nb_csv_vs_dat"], 5e-5, "(rounding to 4 decimals)")
    record("csv", f"existing CSVs from the app vs .dat (4 dp)", n_app,
           worst["app_csv_vs_dat"], 5e-5, "(rounding to 4 decimals)")
    record("csv", "data written by app vs dat_to_csv.ipynb (text)", n, worst["data_text"])
    record("csv", "line_analysis.ipynb loader vs app loader", 3 * n, worst["load_nb"])
    record("csv", "pixel size read by both loaders", 3 * n, worst["pixel"])


def check_line_analysis(maps, nb_line, nb_zygo, rng, lines_per_map=25):
    print("\n[4] Line analysis on random lines (line_analysis.ipynb / zygo_heightmap.ipynb / .py)")
    w = {k: 0.0 for k in ("level_none", "level_mean", "level_plane", "level_py", "profile",
                          "profile_py", "rough", "stats_py", "poly_zygo")}
    fits = {}
    n_lines = 0
    for path in maps:
        hm = load_heightmap_csv(path)
        z, px = hm.height_nm, hm.pixel_um
        for mode in ("none", "mean", "plane"):
            w[f"level_{mode}"] = max(w[f"level_{mode}"],
                                     maxdiff(level(z, mode), nb_line["level"](z, mode)))
        w["level_py"] = max(w["level_py"], maxdiff(level(z, "plane"), orig_zygo.level(z, "plane")))
        zl = level(z, "plane")
        for p1, p2 in random_lines(z.shape, px, lines_per_map, rng):
            to_px = lambda p: (p[0] / px - 0.5, p[1] / px - 0.5)  # noqa: E731  same as the notebook
            d_app, v_app = line_profile(zl, to_px(p1), to_px(p2))
            d_nb, v_nb = nb_line["line_profile"](zl, to_px(p1), to_px(p2))
            d_py, v_py = orig_zygo.line_profile(zl, to_px(p1), to_px(p2))
            w["profile"] = max(w["profile"], maxdiff(v_app, v_nb), maxdiff(d_app, d_nb))
            w["profile_py"] = max(w["profile_py"], maxdiff(v_app, v_py))
            if not np.isfinite(v_app).any():
                continue
            n_lines += 1
            ra, rn = roughness(v_app), nb_line["roughness"](v_nb)
            w["rough"] = max(w["rough"], *(abs(ra[k] - rn[k]) for k in ("Rq", "Ra", "PV")))
            sp = orig_zygo.profile_stats(v_app)
            w["stats_py"] = max(w["stats_py"], *(abs(ra[k] - sp[k]) for k in ("Rq", "Ra", "PV")))
            dist = d_app * px
            for order in (2, 4, 6):
                if np.isfinite(v_app).sum() > order + 1:
                    f_app = remove_poly(dist, v_app, order)
                    f_z = nb_zygo["remove_poly"](dist, v_app, order)
                    w["poly_zygo"] = max(w["poly_zygo"], maxdiff(f_app[1], f_z[1]))
            for method, kw in [("none", {}), ("poly", {"poly_order": 4}), ("poly", {"poly_order": 2}),
                               ("pchip", {"knot_spacing": 1.0}), ("pchip", {"knot_spacing": 2.0}),
                               ("makima", {"knot_spacing": 1.0}), ("spline", {"knot_spacing": 1.0}),
                               ("spline", {"knot_spacing": 0.5})]:
                key = method + (f" order {kw['poly_order']}" if "poly_order" in kw else
                                f" knots {kw['knot_spacing']:g} um" if kw else "")
                args = dict(poly_order=kw.get("poly_order", 4), knot_spacing=kw.get("knot_spacing", 1.0))
                try:
                    fa, ra_, _, _ = fit_form(dist, v_app, method, **args)
                except ValueError as e:
                    fa = str(e)
                try:
                    fn, rn_, _, _ = nb_line["fit_form"](dist, v_nb, method, **args)
                except ValueError as e:
                    fn = str(e)
                cur = fits.setdefault(key, {"diff": 0.0, "n": 0, "stats": 0.0, "refused": 0})
                if isinstance(fa, str) or isinstance(fn, str):
                    # too few points for this fit: both must refuse (the app's error
                    # messages are worded differently, so only the refusal is compared)
                    both = isinstance(fa, str) and isinstance(fn, str)
                    cur["diff"] = max(cur["diff"], 0.0 if both else np.inf)
                    cur["refused"] += 1
                    continue
                cur["diff"] = max(cur["diff"], maxdiff(fa, fn), maxdiff(ra_, rn_))
                sa, sn = roughness(ra_), nb_line["roughness"](rn_)
                cur["stats"] = max(cur["stats"], *(abs(sa[k] - sn[k]) for k in ("Rq", "Ra", "PV")))
                cur["n"] += 1
    nm = len(maps)
    record("line", "level 'none' vs line_analysis.ipynb", nm, w["level_none"])
    record("line", "level 'mean' vs line_analysis.ipynb", nm, w["level_mean"])
    record("line", "level 'plane' vs line_analysis.ipynb", nm, w["level_plane"])
    record("line", "level 'plane' vs zygo_heightmap.py", nm, w["level_py"])
    record("line", "line_profile vs line_analysis.ipynb", n_lines, w["profile"])
    record("line", "line_profile vs zygo_heightmap.py", n_lines, w["profile_py"])
    record("line", "Rq/Ra/PV vs line_analysis.ipynb roughness()", n_lines, w["rough"])
    record("line", "Rq/Ra/PV vs zygo_heightmap.py profile_stats()", n_lines, w["stats_py"], 1e-9)
    record("line", "poly removal vs zygo_heightmap.ipynb remove_poly()", n_lines * 3, w["poly_zygo"])
    for key, c in fits.items():
        record("fit", f"fit + residual: {key}", c["n"], c["diff"],
               note=f"(+{c['refused']} too-short lines refused by both)" if c["refused"] else "")
        record("fit", f"  -> Rq/Ra/PV: {key}", c["n"], c["stats"])


def recover_clicked_points(zl, px, p1, p2, st, data, box=0.0005):
    """Search P1/P2 within ±box µm of the stored (rounded) values for the points
    whose height profile matches the saved one best. Returns (LineResult, offsets)."""
    from fiberdata.analysis.roc import _nelder_mead
    to_px = lambda p: (p[0] / px - 0.5, p[1] / px - 0.5)  # noqa: E731
    target = data[:, 1]
    ok = np.isfinite(target)

    def pts(q):
        return (p1[0] + q[0], p1[1] + q[1]), (p2[0] + q[2], p2[1] + q[3])

    def cost(q):
        if np.any(np.abs(q) > box):
            return np.inf
        a, b = pts(q)
        _, v = line_profile(zl, to_px(a), to_px(b))
        if v.size != target.size:
            return np.inf
        d = v[ok] - target[ok]
        return float(np.sum(d[np.isfinite(d)] ** 2))

    best = None
    for start in ([0, 0, 0, 0], [box / 2] * 4, [-box / 2] * 4):  # a few starts
        q, c = _nelder_mead(cost, np.array(start, float), [box / 3] * 4, max_iter=2000,
                            xtol=1e-12, ftol=1e-20)
        if np.isfinite(c) and (best is None or c < best[1]):
            best = (q, c)
    if best is None:
        return None
    a, b = pts(best[0])
    return measure_line(zl, px, a, b, st), best[0]


def check_saved_notebook_lines(csv_dirs):
    print("\n[5] Lines saved with line_analysis.ipynb, measured again by the app")
    worst_vals, worst_prof, worst_nm, worst_stats, n, n_prof, skipped = 0.0, 0.0, 0.0, 0.0, 0, 0, []
    for d in csv_dirs:
        res_file = d / "line_results.csv"
        if not res_file.exists():
            continue
        with open(res_file, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for row in rows:
            map_csv = d / row["file"]
            prof = d / "line_profiles" / row["profile_csv"]
            if not map_csv.exists():
                skipped.append(row["profile_csv"])
                continue
            # was it saved by the notebook? (the app writes the same format; the
            # notebook was used before the app existed, i.e. before 2026-11-11)
            if row["time"] >= "2026-11-11":
                continue
            hm = load_heightmap_csv(map_csv)
            st = LineSettings(fit_method=row["fit_method"],
                              poly_order=int(row["poly_order"] or 4),
                              knot_spacing=float(row["knot_spacing_um"] or 1.0), map_level="plane")
            p1 = (float(row["p1_x_um"]), float(row["p1_y_um"]))
            p2 = (float(row["p2_x_um"]), float(row["p2_y_um"]))
            res = measure_line(level(hm.height_nm, "plane"), hm.pixel_um, p1, p2, st)
            rel = max(abs(res.Rq - float(row["Rq_nm"])) / float(row["Rq_nm"]),
                      abs(res.Ra - float(row["Ra_nm"])) / float(row["Ra_nm"]),
                      abs(res.PV - float(row["PV_nm"])) / float(row["PV_nm"]))
            worst_vals = max(worst_vals, rel)
            n += 1
            if not prof.exists():
                skipped.append(prof.name + " (profile file missing)")
                continue
            data = np.loadtxt(prof, delimiter=",", comments="#", ndmin=2)
            worst_nm = max(worst_nm, maxdiff(res.raw, data[:, 1])
                           if data.shape[0] == res.dist.size else np.inf)
            # P1/P2 are stored rounded to 0.001 µm. Find the clicked points within
            # ±0.0005 µm that reproduce the saved height column, then compare every
            # column: if the calculation is the same, all agree to the 6 decimals saved.
            got = recover_clicked_points(level(hm.height_nm, "plane"), hm.pixel_um, p1, p2, st,
                                         data)
            if got is None:
                skipped.append(prof.name + " (no points inside the rounding box fit)")
                continue
            r, q = got
            worst_prof = max(worst_prof, maxdiff(r.dist, data[:, 0]), maxdiff(r.raw, data[:, 1]),
                             maxdiff(r.fit, data[:, 2]), maxdiff(r.resid, data[:, 3]))
            worst_stats = max(worst_stats, abs(r.Rq - float(row["Rq_nm"])),
                              abs(r.Ra - float(row["Ra_nm"])), abs(r.PV - float(row["PV_nm"])))
            n_prof += 1
    record("saved", "Rq/Ra/PV with the rounded P1/P2 (relative)", n, worst_vals, 2e-3)
    record("saved", "profile height with the rounded P1/P2 [nm]", n_prof, worst_nm, 0.1,
           "(rounding of P1/P2 to 0.001 µm)")
    record("saved", "all 4 profile columns, recovered P1/P2", n_prof, worst_prof, 2e-6,
           "(CSV keeps 6 decimals)")
    record("saved", "Rq/Ra/PV, recovered P1/P2 [nm]", n_prof, worst_stats, 6e-5,
           "(line_results.csv keeps 4 decimals)")
    if skipped:
        print("     not compared:", ", ".join(skipped))


# --------------------------------------------------------------------------

def main():
    t0 = time.time()
    rng = np.random.default_rng(12345)
    nb_dat = notebook_functions(ORIG / "dat_to_csv.ipynb")
    nb_line = notebook_functions(ORIG / "line_analysis.ipynb")
    nb_zygo = notebook_functions(ORIG / "zygo_heightmap.ipynb")
    print("Cross-check of FiberDataAnalysis against the original code in", ORIG)
    print(f"notebook cells used: dat_to_csv {nb_dat['_cells_used']}, "
          f"line_analysis {nb_line['_cells_used']}, zygo_heightmap {nb_zygo['_cells_used']}")

    dat_files = sorted(p for p in ORIG.rglob("*.dat") if "FiberDataAnalysis" not in p.parts
                       and ".venv" not in p.parts)
    # existing CSV folders and the .dat they were made from (matched by name + data)
    pairs = []
    for csv_dir, dat_dir in [("1002csv", "1001_2"), ("1009csv", "1009"), ("1104csv", "1104"),
                             ("20261111csv", "20261111")]:
        for c in sorted((ORIG / csv_dir).rglob("*.csv")):
            if "line_profiles" in c.parts or c.name.endswith("_results.csv"):
                continue
            rel = c.relative_to(ORIG / csv_dir).with_suffix(".dat")
            dat = ORIG / dat_dir / rel
            if dat.exists():
                pairs.append((dat, c))
    maps = [c for _, c in pairs]

    print(f"{len(dat_files)} .dat files, {len(pairs)} existing CSVs with their .dat")
    check_readers(dat_files, nb_dat, nb_zygo)
    check_keyence()
    check_csv(pairs, nb_dat, nb_line)
    check_line_analysis(maps, nb_line, nb_zygo, rng)
    check_saved_notebook_lines([ORIG / "1002csv" / "Ablation", ORIG / "1009csv" / "Ablation",
                                ORIG / "1009csv" / "Polish", ORIG / "20261111csv"])

    bad = [r for r in RESULTS if r[4] == "DIFFERENT"]
    print(f"\n{len(RESULTS)} checks, {len(bad)} different, {time.time() - t0:.0f} s")
    for r in bad:
        print("  DIFFERENT:", r[0], r[1], r[3])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
