"""Work-arounds for this PC's Windows application control (Smart App Control).

Windows sometimes blocks individual compiled Python modules (.pyd) with
"DLL load failed ... アプリケーション制御ポリシーによってこのファイルがブロックされました".
fontTools (used by matplotlib to embed fonts in PDF reports) ships every
compiled module also as plain Python. If the compiled one is blocked, load the
plain-Python copy instead, so PDF reports keep working. Nothing is changed in
the Python installation; modules that load normally are left alone.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

# fontTools modules that exist both compiled (.pyd) and as plain Python (.py)
_FONTTOOLS_COMPILED = ("fontTools.varLib.iup", "fontTools.pens.momentsPen",
                       "fontTools.qu2cu.qu2cu", "fontTools.cu2qu.cu2qu",
                       "fontTools.misc.bezierTools", "fontTools.feaLib.lexer")

blocked: list[str] = []  # modules that needed the fallback (for diagnostics)


def _load_pure_python(root: Path, name: str) -> bool:
    """Load fontTools/<…>/<leaf>.py directly and register it under `name`, without
    running the parent package first (its __init__ may itself import the module)."""
    rel = name.split(".")[1:]                      # e.g. ["varLib", "iup"]
    src = root.joinpath(*rel[:-1], rel[-1] + ".py")
    if not src.exists():
        return False
    spec = importlib.util.spec_from_file_location(name, src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[name]
        return False
    return True


def _is_blocked(root: Path, name: str) -> bool:
    """Try to load only the compiled file of `name` (no parent package code)."""
    rel = name.split(".")[1:]
    folder = root.joinpath(*rel[:-1])
    for pyd in folder.glob(rel[-1] + ".*.pyd"):
        spec = importlib.util.spec_from_file_location(name, pyd)
        try:
            mod = importlib.util.module_from_spec(spec)  # loads the DLL
            spec.loader.exec_module(mod)
        except ImportError:
            return True
        return False
    return False  # no compiled file: the .py is used anyway


def japanese_font_fallback() -> None:
    """matplotlib's default fonts have no Japanese characters, so folder names like
    ドキュメント\\大学\\研究室 or Japanese sample names would print as boxes. Add a
    Japanese Windows font as a fallback (only fonts that exist on this PC)."""
    try:
        import matplotlib
        from matplotlib import font_manager
    except ImportError:
        return
    have = {f.name for f in font_manager.fontManager.ttflist}
    jp = [n for n in ("Yu Gothic", "Meiryo", "MS Gothic", "BIZ UDGothic", "Noto Sans CJK JP")
          if n in have]
    if not jp:
        return
    matplotlib.rcParams["font.family"] = ["DejaVu Sans"] + jp[:2]  # Latin: DejaVu, rest: Japanese
    # matplotlib only falls back between fonts given by name, not inside the generic
    # "monospace" family, so monospaced text must use MONO_FAMILY instead of "monospace"
    MONO_FAMILY[:] = ["DejaVu Sans Mono"] + jp[:1]


MONO_FAMILY: list[str] = ["DejaVu Sans Mono"]  # use as family=MONO_FAMILY


def fonttools_fallback() -> None:
    spec = importlib.util.find_spec("fontTools")
    if spec is None or not spec.submodule_search_locations:
        return
    root = Path(list(spec.submodule_search_locations)[0])
    for name in _FONTTOOLS_COMPILED:
        if name in sys.modules:
            continue
        if _is_blocked(root, name) and _load_pure_python(root, name):
            blocked.append(name)
