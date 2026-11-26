"""One line measurement: sample the map, remove the form, compute roughness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..models import LineResult
from .fitting import fit_description, fit_form
from .profile import line_profile
from .roughness import roughness

MIN_KNOTS = 4  # fewer knots than this cannot follow the shape


@dataclass
class LineSettings:
    fit_method: str = "pchip"   # "poly", "spline", "pchip", "makima", "none"
    poly_order: int = 4         # used by "poly"
    knot_spacing: float = 1.0   # used by spline/pchip/makima, in µm (px if uncalibrated)
    map_level: str = "plane"    # "none", "mean", "plane": form removed from the map
                                # before the line is taken (the fit removes tilt anyway)


def measure_line(z: np.ndarray, pixel_um: float | None, p1, p2,
                 settings: LineSettings, source: Path | None = None) -> LineResult:
    """Measure the line p1 -> p2 on map z (already levelled with settings.map_level).

    p1, p2 are in µm (or px if pixel_um is None), measured from the top-left
    corner of the map; pixel centres are at (i + 0.5) * pixel.
    Raises ValueError if the line has no valid data or the fit is impossible.
    """
    px, unit = (pixel_um, "µm") if pixel_um else (1.0, "px")

    def to_px(pt):  # lateral units -> pixel index coordinates (pixel centres)
        return (pt[0] / px - 0.5, pt[1] / px - 0.5)

    dist_px, v = line_profile(z, to_px(p1), to_px(p2))
    dist = dist_px * px
    if roughness(v) is None:
        raise ValueError("No valid data along this line")

    s = settings
    fit, resid, xk, yk = fit_form(dist, v, s.fit_method, s.poly_order, s.knot_spacing)
    st = roughness(resid)

    warnings = []
    if xk is not None and len(xk) < MIN_KNOTS:
        warnings.append(f"only {len(xk)} knots on this line (knot spacing = "
                        f"{s.knot_spacing:g} {unit}): too few to follow the shape, so the "
                        "shape stays in the roughness. Use a smaller spacing or a longer line.")
    n_bad = int((~np.isfinite(v)).sum())
    if n_bad:
        warnings.append(f"{n_bad} of {v.size} points on the line have no data (ignored)")

    return LineResult(
        source=source, p1=tuple(map(float, p1)), p2=tuple(map(float, p2)), unit=unit,
        dist=dist, raw=v, fit=fit, resid=resid, knots_x=xk, knots_y=yk,
        fit_method=s.fit_method,
        poly_order=s.poly_order if s.fit_method == "poly" else None,
        knot_spacing=s.knot_spacing if xk is not None else None,
        fit_txt=fit_description(s.fit_method, s.poly_order, s.knot_spacing, unit),
        Rq=st["Rq"], Ra=st["Ra"], PV=st["PV"], warnings=warnings)
