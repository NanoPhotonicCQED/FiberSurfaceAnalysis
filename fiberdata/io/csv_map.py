"""Height-map CSV format.

Header lines start with '#'. Data: rows = Y (top to bottom), columns = X
(left to right), height in nm, 'nan' = no data. Raw heights are stored (no
tilt / form removal).

The format is compatible with load_heightmap_csv() in line_analysis.ipynb:
only one header line contains the text 'pixel_um'.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..models import HeightMap


def save_heightmap_csv(hm: HeightMap, path) -> None:
    """Write the height map to CSV. The file is written to a temporary name
    first, so a failed conversion never leaves a half-written CSV behind."""
    path = Path(path)
    px = hm.pixel_um
    lines = [
        f"Height map converted from: {hm.source.name}",
        f"instrument = {hm.instrument}",
        f"pixel_um = {px if px is not None else 'none'}",
        f"size_px = {hm.size_px[0]} x {hm.size_px[1]}",
    ]
    if "date" in hm.info:
        lines.append(f"measured = {hm.info['date']}")
    lines.append("units: height nm; rows = Y (top to bottom), "
                 "columns = X (left to right); nan = no data")

    tmp = path.with_name(path.name + ".part")
    try:
        np.savetxt(tmp, hm.height_nm, delimiter=",", fmt="%.4f",
                   header="\n".join(lines), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def is_heightmap_csv(path) -> bool:
    """True for CSVs written by the converter or dat_to_csv.ipynb (not for
    line_results.csv or saved line profiles)."""
    try:
        with open(path, encoding="utf-8") as fh:
            first = fh.readline()
    except (OSError, UnicodeDecodeError):
        return False
    return first.startswith("#") and "height map converted from" in first.lower()


def find_heightmap_csvs(folder, recursive: bool = True) -> list[Path]:
    folder = Path(folder)
    it = folder.rglob("*.csv") if recursive else folder.glob("*.csv")
    skip = {"line_profiles", "roc_profiles", "reports"}
    files = [p for p in it if not skip & set(p.parts) and is_heightmap_csv(p)]
    files.sort(key=lambda p: natural_key(p.relative_to(folder)))
    return files


def natural_key(path) -> list:
    """Sort key with numbers compared as numbers: Ablation2 < Ablation10."""
    import re
    key = []
    for part in Path(path).parts:  # (0, number) / (1, text): never compares int with str
        key += [(0, int(t), "") if t.isdigit() else (1, 0, t.lower())
                for t in re.split(r"(\d+)", part) if t]
        key.append((-1, 0, ""))  # end of a path part: "Comp/…" sorts before "Comp1…"
    return key


def load_heightmap_csv(path) -> HeightMap:
    """Read a height-map CSV written by save_heightmap_csv (or dat_to_csv.ipynb)."""
    path = Path(path)
    pixel_um, instrument, source = None, "CSV", path.name
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            body = line[1:].strip()
            if body.startswith("pixel_um"):
                val = body.split("=", 1)[1].strip()
                pixel_um = None if val == "none" else float(val)
            elif body.startswith("instrument"):
                instrument = body.split("=", 1)[1].strip()
            elif "converted from:" in body:
                source = body.split(":", 1)[1].strip()
    z = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return HeightMap(height_nm=z, pixel_um=pixel_um, instrument=instrument,
                     source=path, info={"original_file": source})
