"""Saving line measurements (same files and format as line_analysis.ipynb).

Next to the height-map CSV:
    line_profiles/<name>_lineNN.csv   distance, raw height, fit, residual
    line_profiles/<name>_lineNN.png   report figure
    line_results.csv                  one row per saved line
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .models import LineResult
from .plotting import save_report_png


def _ascii(unit: str) -> str:
    return unit.replace("µ", "u")  # plain ASCII for Excel


def results_columns(unit: str) -> list[str]:
    u = _ascii(unit)
    return ["time", "file", "profile_csv", f"p1_x_{u}", f"p1_y_{u}", f"p2_x_{u}",
            f"p2_y_{u}", f"length_{u}", "fit_method", "poly_order", f"knot_spacing_{u}",
            "Rq_nm", "Ra_nm", "PV_nm"]


def results_csv_for(map_csv: Path) -> Path:
    return Path(map_csv).parent / "line_results.csv"


def profiles_dir_for(map_csv: Path) -> Path:
    return Path(map_csv).parent / "line_profiles"


def next_line_path(map_csv: Path) -> tuple[Path, int]:
    """First free line_profiles/<stem>_lineNN.csv (never overwrites)."""
    d = profiles_dir_for(map_csv)
    k = 1
    while (d / f"{map_csv.stem}_line{k:02d}.csv").exists():
        k += 1
    return d / f"{map_csv.stem}_line{k:02d}.csv", k


@dataclass
class SavedLine:
    profile_csv: Path
    report_png: Path
    results_csv: Path
    number: int


def save_line(res: LineResult, map_csv) -> SavedLine:
    """Save a measured line next to its height-map CSV. Returns the paths written."""
    map_csv = Path(map_csv)
    summary = results_csv_for(map_csv)
    columns = results_columns(res.unit)

    # check the summary file first, so nothing is written if it cannot be appended
    if summary.exists():
        with open(summary, encoding="utf-8") as fh:
            first = fh.readline().strip()
        if first and first != ",".join(columns):
            raise ValueError(f"{summary} has different columns (older version or a "
                             "different unit). Rename or move it, then save again.")

    prof_path, k = next_line_path(map_csv)
    prof_path.parent.mkdir(parents=True, exist_ok=True)
    u = _ascii(res.unit)
    p1, p2 = res.p1, res.p2
    header = (f"source = {map_csv.name}\n"
              f"P1 = ({p1[0]:.3f}, {p1[1]:.3f}) {u}, P2 = ({p2[0]:.3f}, {p2[1]:.3f}) {u}\n"
              f"form removed = {_ascii(res.fit_txt)}\n"
              f"Rq = {res.Rq:.4f} nm, Ra = {res.Ra:.4f} nm, PV = {res.PV:.4f} nm\n"
              f"distance_{u},height_nm,fit_nm,residual_nm")
    np.savetxt(prof_path, np.column_stack([res.dist, res.raw, res.fit, res.resid]),
               delimiter=",", header=header, fmt="%.6f", encoding="utf-8")

    new = not summary.exists() or summary.stat().st_size == 0
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(columns)
        wr.writerow([datetime.now().isoformat(timespec="seconds"), map_csv.name,
                     prof_path.name, f"{p1[0]:.3f}", f"{p1[1]:.3f}", f"{p2[0]:.3f}",
                     f"{p2[1]:.3f}", f"{res.length:.3f}", res.fit_method,
                     "" if res.poly_order is None else res.poly_order,
                     "" if res.knot_spacing is None else res.knot_spacing,
                     f"{res.Rq:.4f}", f"{res.Ra:.4f}", f"{res.PV:.4f}"])

    info = res.info_lines(map_csv.name)
    for w in res.warnings:
        if "knots" in w:
            info += ["", f"WARNING: only {len(res.knots_x)} knots -",
                     "too few to follow the shape"]
    png = prof_path.with_suffix(".png")
    save_report_png(res, info, f"{map_csv.stem} - line {k:02d}", png)
    return SavedLine(prof_path, png, summary, k)


def saved_lines_for(map_csv) -> list[dict]:
    """Rows of line_results.csv that belong to this height-map CSV."""
    map_csv = Path(map_csv)
    summary = results_csv_for(map_csv)
    if not summary.exists():
        return []
    rows = []
    with open(summary, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("file") == map_csv.name:
                rows.append(row)
    return rows


# ==========================================================================
# Radius of curvature
#
#   roc_profiles/<name>_rocNN.csv   distance, height, one fitted curve per method
#   roc_profiles/<name>_rocNN.png   report figure
#   roc_results.csv                 one row per method per saved line ("long"
#                                   format, so new methods need no new columns)
# ==========================================================================

ROC_COLUMNS_V1 = ["time", "file", "profile_csv", "p1_x_um", "p1_y_um", "p2_x_um", "p2_y_um",
                  "length_um", "method", "roc_um", "roc_err_um", "depth_nm", "center_um",
                  "width_um", "fit_rms_nm", "r2", "fit_settings"]
# "details": method-specific extras as "key=value; key=value" (Hunger: R1, R2, axes, cuts...)
ROC_COLUMNS = ROC_COLUMNS_V1 + ["details"]


def _upgrade_roc_file(summary: Path) -> None:
    """Add the 'details' column to a roc_results.csv written before it existed."""
    with open(summary, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows or rows[0] != ROC_COLUMNS_V1:
        return
    tmp = summary.with_name(summary.name + ".part")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(ROC_COLUMNS)
        for r in rows[1:]:
            wr.writerow(r + [""])
    os.replace(tmp, summary)


def _details_text(params: dict) -> str:
    out = []
    for k, v in params.items():
        if isinstance(v, float):
            v = f"{v:.6g}"
        out.append(f"{k}={v}")
    return "; ".join(out)


def roc_results_csv_for(map_csv: Path) -> Path:
    return Path(map_csv).parent / "roc_results.csv"


def save_roc(meas, map_csv) -> SavedLine:
    """Save an ROC measurement (fiberdata.analysis.roc.RocMeasurement)."""
    from .plotting import save_roc_report_png

    map_csv = Path(map_csv)
    if not meas.fits:
        raise ValueError("No successful fit to save")
    summary = roc_results_csv_for(map_csv)
    if summary.exists():
        _upgrade_roc_file(summary)
        with open(summary, encoding="utf-8") as fh:
            first = fh.readline().strip()
        if first and first != ",".join(ROC_COLUMNS):
            raise ValueError(f"{summary} has different columns. Rename or move it, "
                             "then save again.")

    d = map_csv.parent / "roc_profiles"
    k = 1
    while (d / f"{map_csv.stem}_roc{k:02d}.csv").exists():
        k += 1
    prof_path = d / f"{map_csv.stem}_roc{k:02d}.csv"
    d.mkdir(parents=True, exist_ok=True)

    p1, p2 = meas.p1, meas.p2
    head = [f"source = {map_csv.name}",
            f"P1 = ({p1[0]:.3f}, {p1[1]:.3f}) um, P2 = ({p2[0]:.3f}, {p2[1]:.3f}) um"]
    for f in meas.fits:
        head.append(f"{f.method}: R = {f.roc_um:.4f} +- {f.roc_err_um:.4f} um, "
                    f"depth = {f.depth_nm:.3f} nm, centre = {f.center_um:.3f} um "
                    f"({_ascii(f.settings_txt)})")
    head.append("distance_um,height_nm," + ",".join(f"{f.method}_fit_nm" for f in meas.fits))
    np.savetxt(prof_path, np.column_stack([meas.dist, meas.raw] + [f.curve for f in meas.fits]),
               delimiter=",", header="\n".join(head), fmt="%.6f", encoding="utf-8")

    new = not summary.exists() or summary.stat().st_size == 0
    now = datetime.now().isoformat(timespec="seconds")
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(ROC_COLUMNS)
        for f in meas.fits:
            wr.writerow([now, map_csv.name, prof_path.name, f"{p1[0]:.3f}", f"{p1[1]:.3f}",
                         f"{p2[0]:.3f}", f"{p2[1]:.3f}", f"{meas.length:.3f}", f.method,
                         f"{f.roc_um:.4f}", f"{f.roc_err_um:.4f}", f"{f.depth_nm:.4f}",
                         f"{f.center_um:.4f}", f"{f.width_um:.4f}", f"{f.rms_nm:.4f}",
                         f"{f.r2:.5f}", _ascii(f.settings_txt),
                         _details_text(f.params) if f.method == "hunger" else ""])

    png = prof_path.with_suffix(".png")
    save_roc_report_png(meas, roc_info_lines(meas, map_csv.name),
                        f"{map_csv.stem} - curvature {k:02d}", png)
    return SavedLine(prof_path, png, summary, k)


def roc_info_lines(meas, name: str) -> list[str]:
    lines = [f"File      {name}",
             f"P1        ({meas.p1[0]:.2f}, {meas.p1[1]:.2f}) µm",
             f"P2        ({meas.p2[0]:.2f}, {meas.p2[1]:.2f}) µm",
             f"Length    {meas.length:.2f} µm"]
    for f in meas.fits:
        if f.method == "hunger" and meas.hunger is not None:
            lines += [""] + hunger_info_lines(meas.hunger)
            continue
        lines += ["", f"{f.label}  ({f.settings_txt})",
                  f"  R       {f.roc_um:.2f} ± {f.roc_err_um:.2f} µm",
                  f"  depth   {f.depth_nm:.2f} nm",
                  f"  {('σ(std)' if f.method == 'gaussian' else 'width'):<8}{f.width_um:.2f} µm",
                  f"  R²      {f.r2:.4f}"]
    for method, err in meas.errors.items():
        lines += ["", f"{method}: failed - {err}"]
    return lines


def hunger_info_lines(h) -> list[str]:
    order = "4th" if h.order == 4 else "2nd"
    lines = [f"{order}-order 2D fit (a = {h.a_um:.2f} µm, {h.n_points} px)",
             f"  R       {h.r_mean:.2f} ± {h.r_mean_err:.2f} µm  (R1+R2)/2",
             f"  R1, R2  {h.r1:.2f}, {h.r2:.2f} µm",
             f"  ellipt. {h.ellipticity * 100:.1f} %  (R1 axis {h.axis_deg:.0f}°)",
             f"  z_t     {h.z_t_um * 1000:.2f} nm",
             f"  σx, σy  {h.sigma_x:.2f}, {h.sigma_y:.2f} µm (1/e)",
             f"  R_gauss {h.r_gauss:.2f} µm  σx·σy/(2·z_t)"]
    for k, c in enumerate(h.cuts, start=1):
        lines.append(f"  cut {k}   R(0) {c.r0:.2f} µm, d_turn {c.d_turn:.2f} µm, "
                     f"t {c.t_um * 1000:.1f} nm")
    if h.scan:
        lines.append("  R(a)    " + ", ".join(f"{a:.2f}:{r:.1f}" for a, r in h.scan))
    return lines


def saved_rocs_for(map_csv) -> list[dict]:
    """Saved ROC lines of this file: one dict per profile_csv with its points and
    {method: radius} (rows of roc_results.csv grouped)."""
    map_csv = Path(map_csv)
    summary = roc_results_csv_for(map_csv)
    if not summary.exists():
        return []
    groups: dict[str, dict] = {}
    with open(summary, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("file") != map_csv.name:
                continue
            g = groups.setdefault(row["profile_csv"], {"row": row, "roc": {}})
            g["roc"][row["method"]] = row["roc_um"]
    return list(groups.values())


def saved_line_points(row: dict) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """P1, P2 of a line_results.csv row (any unit), or None if unreadable."""
    try:
        vals = {k.rsplit("_", 1)[0]: float(v) for k, v in row.items()
                if k and k[:2] in ("p1", "p2")}
        return (vals["p1_x"], vals["p1_y"]), (vals["p2_x"], vals["p2_y"])
    except (KeyError, ValueError):
        return None
