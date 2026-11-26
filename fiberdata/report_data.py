"""Collect everything saved for a sample (height map + line_results + roc_results)
so the report can draw it.

Values in the report tables come from the saved CSV files exactly as saved.
Only the Hunger et al. 2-D result (local-ROC curves, centre / ellipse overlay)
is recomputed from the map, with the saved points and settings, because those
curves are not stored in the CSV files.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .analysis import level
from .analysis.roc import RocSettings, measure_roc
from .io.csv_map import load_heightmap_csv
from .models import HeightMap, LineResult
from .results import (results_csv_for, roc_results_csv_for, saved_line_points,
                      saved_lines_for)

METHOD_LABELS = {"gaussian": "Gaussian", "quadratic": "Quadratic", "hunger": "4th-order 2D fit"}


@dataclass
class LineRecord:
    """A saved roughness line (window 2)."""
    label: str                 # "L01"
    row: dict                  # its row in line_results.csv
    p1: tuple | None
    p2: tuple | None
    result: LineResult | None  # profile data from line_profiles/<name>_lineNN.csv

    @property
    def length(self):
        return _f(next((v for k, v in self.row.items() if k and k.startswith("length")), ""))


@dataclass
class RocRecord:
    """A saved curvature line (window 3): one row per method in roc_results.csv."""
    label: str                 # "C01"
    rows: dict                 # method -> row
    p1: tuple | None
    p2: tuple | None
    meas: object = None        # namespace for plotting.draw_roc_axes (from the saved CSV)
    hunger: object = None      # recomputed HungerResult (or None)
    hunger_error: str = ""

    def value(self, method, key):
        r = self.rows.get(method)
        return _f(r[key]) if r and r.get(key, "") != "" else np.nan

    def details(self, method="hunger") -> dict:
        r = self.rows.get(method)
        return parse_details(r.get("details", "")) if r else {}

    @property
    def length(self):
        r = next(iter(self.rows.values()))
        return _f(r["length_um"])


@dataclass
class SampleData:
    path: Path
    hm: HeightMap
    z: np.ndarray              # levelled map (for display)
    level_mode: str
    lines: list[LineRecord] = field(default_factory=list)
    rocs: list[RocRecord] = field(default_factory=list)

    @property
    def name(self):
        return self.path.stem


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def parse_details(text: str) -> dict:
    out = {}
    for part in (text or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            k, v = k.strip(), v.strip()
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def _read_profile_csv(path: Path):
    """-> (header lines without '#', column names, data array) or None."""
    if not path.exists():
        return None
    header = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            header.append(line[1:].strip())
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    names = header[-1].split(",") if header else []
    return header, names, data


# --------------------------------------------------------------------------
# saved results per sample
# --------------------------------------------------------------------------

def saved_summary(map_csv) -> tuple[list[dict], dict[str, dict]]:
    """Cheap listing for the file tree: line rows and ROC rows grouped by profile."""
    lines = saved_lines_for(map_csv)
    rocs: dict[str, dict] = {}
    summary = roc_results_csv_for(map_csv)
    if summary.exists():
        with open(summary, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("file") == Path(map_csv).name:
                    rocs.setdefault(row["profile_csv"], {})[row["method"]] = row
    return lines, rocs


def line_label(row) -> str:
    return "L" + row.get("profile_csv", "").rsplit("_line", 1)[-1].replace(".csv", "")


def roc_label(profile_csv: str) -> str:
    return "C" + profile_csv.rsplit("_roc", 1)[-1].replace(".csv", "")


def _line_record(map_csv: Path, row: dict) -> LineRecord:
    pts = saved_line_points(row)
    unit = "µm" if any(k and k.endswith("_um") for k in row) else "px"
    res = None
    prof = _read_profile_csv(map_csv.parent / "line_profiles" / row.get("profile_csv", ""))
    if prof is not None:
        header, _names, data = prof
        fit_txt = next((h.split("=", 1)[1].strip() for h in header
                        if h.startswith("form removed")), row.get("fit_method", ""))
        fit_txt = fit_txt.replace(" um", " µm")
        dist, raw, fit, resid = data[:, 0], data[:, 1], data[:, 2], data[:, 3]
        res = LineResult(
            source=map_csv, p1=pts[0] if pts else (np.nan, np.nan),
            p2=pts[1] if pts else (np.nan, np.nan), unit=unit, dist=dist, raw=raw, fit=fit,
            resid=resid, knots_x=None, knots_y=None, fit_method=row.get("fit_method", ""),
            poly_order=None, knot_spacing=None, fit_txt=fit_txt, Rq=_f(row.get("Rq_nm")),
            Ra=_f(row.get("Ra_nm")), PV=_f(row.get("PV_nm")))
    return LineRecord(label=line_label(row), row=row, p1=pts[0] if pts else None,
                      p2=pts[1] if pts else None, result=res)


def _roc_record(map_csv: Path, profile_csv: str, rows: dict) -> RocRecord:
    first = next(iter(rows.values()))
    pts = saved_line_points(first)
    rec = RocRecord(label=roc_label(profile_csv), rows=rows,
                    p1=pts[0] if pts else None, p2=pts[1] if pts else None)
    prof = _read_profile_csv(map_csv.parent / "roc_profiles" / profile_csv)
    if prof is not None:
        _header, names, data = prof
        dist, raw = data[:, 0], data[:, 1]
        fits = []
        for j, name in enumerate(names[2:], start=2):
            method = name.replace("_fit_nm", "")
            row = rows.get(method)
            if row is None or j >= data.shape[1]:
                continue
            curve = data[:, j]
            ok = np.isfinite(curve)
            region = (float(dist[ok].min()), float(dist[ok].max())) if ok.any() else (0, 0)
            fits.append(SimpleNamespace(method=method, label=METHOD_LABELS.get(method, method),
                                        roc_um=_f(row["roc_um"]), curve=curve, region=region,
                                        center_um=_f(row["center_um"])))
        rec.meas = SimpleNamespace(dist=dist, raw=raw, fits=fits)
    return rec


def _recompute_hunger(rec: RocRecord, z: np.ndarray, pixel_um: float):
    """Rerun method 3 with the saved points and settings (for curves and overlays)."""
    if "hunger" not in rec.rows or rec.p1 is None or not pixel_um:
        return
    d = rec.details()
    g = rec.rows.get("gaussian")
    st = RocSettings(gauss_tilt=not (g and "constant" in g.get("fit_settings", "")),
                     hunger=True, hunger_quartic=int(d.get("poly_order", 4)) == 4,
                     hunger_a_mode="um", hunger_a_um=float(d.get("a_um", 2.0)),
                     hunger_poly_order=int(d.get("cut_order", 10)))
    try:
        meas = measure_roc(z, pixel_um, rec.p1, rec.p2, st)
        rec.hunger = meas.hunger
        rec.hunger_error = meas.errors.get("hunger", "")
    except ValueError as e:
        rec.hunger_error = str(e)


def load_sample(map_csv, level_mode="plane", line_labels=None, roc_labels=None,
                recompute_hunger=True) -> SampleData:
    """Everything saved for one height-map CSV. line_labels / roc_labels: the
    labels to include (None = all)."""
    map_csv = Path(map_csv)
    hm = load_heightmap_csv(map_csv)
    sample = SampleData(path=map_csv, hm=hm, z=level(hm.height_nm, level_mode),
                        level_mode=level_mode)
    lines, rocs = saved_summary(map_csv)
    for row in lines:
        if line_labels is None or line_label(row) in line_labels:
            sample.lines.append(_line_record(map_csv, row))
    for prof, rows in rocs.items():
        if roc_labels is None or roc_label(prof) in roc_labels:
            rec = _roc_record(map_csv, prof, rows)
            if recompute_hunger:
                # method 3 is independent of the map's plane removal (it fits its own plane)
                _recompute_hunger(rec, level(hm.height_nm, "plane"), hm.pixel_um)
            sample.rocs.append(rec)
    return sample


def has_saved_results(map_csv) -> bool:
    map_csv = Path(map_csv)
    for f in (results_csv_for(map_csv), roc_results_csv_for(map_csv)):
        if f.exists():
            with open(f, encoding="utf-8", newline="") as fh:
                if any(r.get("file") == map_csv.name for r in csv.DictReader(fh)):
                    return True
    return False
