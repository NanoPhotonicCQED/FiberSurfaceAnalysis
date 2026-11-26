"""Data classes shared by every part of the application."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class HeightMap:
    """A surface height map, whatever instrument it came from.

    height_nm : 2-D array of height in nm, NaN = no data.
                rows = Y (top to bottom), columns = X (left to right)
    pixel_um  : lateral pixel size in µm, or None if the file has no calibration
    instrument: "Zygo", "Keyence" or "CSV"
    source    : file the data was read from
    intensity : optional 2-D intensity / laser image
    info      : extra header fields (instrument specific)
    """

    height_nm: np.ndarray
    pixel_um: float | None
    instrument: str
    source: Path
    intensity: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    @property
    def size_px(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        return self.height_nm.shape[1], self.height_nm.shape[0]

    @property
    def valid_fraction(self) -> float:
        return float(np.isfinite(self.height_nm).mean())

    def summary(self) -> str:
        w, h = self.size_px
        px = f"{self.pixel_um:.4f} um" if self.pixel_um else "uncalibrated"
        return f"{w} x {h} px, pixel = {px}, valid = {self.valid_fraction * 100:.1f} %"


@dataclass
class LineResult:
    """One measured line: profile, form fit, residual and roughness.

    p1, p2, dist, knots_x are in `unit` ("µm", or "px" for uncalibrated maps);
    heights are in nm. Rq / Ra / PV are calculated on the residual.
    """

    source: Path | None
    p1: tuple[float, float]
    p2: tuple[float, float]
    unit: str
    dist: np.ndarray
    raw: np.ndarray
    fit: np.ndarray
    resid: np.ndarray
    knots_x: np.ndarray | None
    knots_y: np.ndarray | None
    fit_method: str
    poly_order: int | None
    knot_spacing: float | None
    fit_txt: str
    Rq: float
    Ra: float
    PV: float
    warnings: list[str] = field(default_factory=list)

    @property
    def length(self) -> float:
        return float(self.dist[-1])

    def info_lines(self, name: str | None = None) -> list[str]:
        """Text block used in the window and in the report figure."""
        u = self.unit
        lines = [f"File      {name or (self.source.name if self.source else '')}",
                 f"P1        ({self.p1[0]:.2f}, {self.p1[1]:.2f}) {u}",
                 f"P2        ({self.p2[0]:.2f}, {self.p2[1]:.2f}) {u}",
                 f"Length    {self.length:.2f} {u}",
                 f"Form      {self.fit_txt}",
                 "",
                 f"Rq (RMS)  {self.Rq:.3f} nm",
                 f"Ra        {self.Ra:.3f} nm",
                 f"PV        {self.PV:.3f} nm"]
        return lines
