"""Fiber Data Analysis: height-map conversion, line profiles and reports."""

from ._compat import fonttools_fallback, japanese_font_fallback

fonttools_fallback()      # before matplotlib's PDF backend is imported anywhere
japanese_font_fallback()  # Japanese folder / sample names in plots and reports

from .io import load  # noqa: E402
from .models import HeightMap

__version__ = "0.1.0"
__all__ = ["HeightMap", "load"]
