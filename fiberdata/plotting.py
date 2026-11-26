"""Figures that are saved to files. Uses matplotlib's object API (no pyplot),
so it is safe to call from the GUI's background thread."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from ._compat import MONO_FAMILY
from .analysis import level
from .models import HeightMap


def save_heatmap_png(hm: HeightMap, path, level_mode: str = "plane",
                     cmap: str = "jet", dpi: int = 120) -> None:
    """Save a colour height map image. level_mode only affects the image;
    the CSV always keeps the raw heights."""
    path = Path(path)
    z = level(hm.height_nm, level_mode)
    px = hm.pixel_um or 1.0
    unit = "µm" if hm.pixel_um else "px"
    h, w = z.shape

    fig = Figure(figsize=(6.4, 5))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    if np.isfinite(z).any():
        vmin, vmax = np.nanpercentile(z, [0.5, 99.5])
    else:
        vmin, vmax = 0, 1
    im = ax.imshow(z, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper",
                   extent=[0, w * px, h * px, 0], interpolation="nearest")
    fig.colorbar(im, ax=ax, label="Height [nm]")
    ax.set_xlabel(f"X [{unit}]")
    ax.set_ylabel(f"Y [{unit}]")
    removed = {"plane": "tilt removed", "mean": "mean removed", "none": "raw"}[level_mode]
    ax.set_title(f"{hm.source.name}  ({hm.instrument}, {removed})", fontsize=10)
    fig.tight_layout()

    _save(fig, path, dpi)


def _save(fig: Figure, path: Path, dpi: int) -> None:
    """Write to a temporary name first, so a failure never leaves a broken PNG."""
    tmp = path.with_name(path.stem + ".part.png")
    try:
        fig.savefig(tmp, dpi=dpi)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def draw_profile_axes(ax_prof, ax_res, res, compact: bool = False) -> None:
    """Profile + fit + knots on ax_prof, residual on ax_res (used by the window
    and the saved report, so both look the same)."""
    ax_prof.plot(res.dist, res.raw, "-", color="tab:blue", lw=1.2, label="measured profile")
    if res.fit_method != "none":
        ax_prof.plot(res.dist, res.fit, "--", color="tab:red", lw=1.2,
                     label=f"{res.fit_txt} fit")
    if res.knots_x is not None:
        ax_prof.plot(res.knots_x, res.knots_y, "o", ms=4, mfc="none", mec="tab:red",
                     label="knots")
    ax_prof.set_xlabel(f"Distance along line [{res.unit}]")
    ax_prof.set_ylabel("Height [nm]")
    ax_prof.legend(fontsize="small", loc="best")
    ax_prof.grid(True, alpha=0.3)

    ax_res.plot(res.dist, res.resid, "-", color="tab:green", lw=1.0)
    ax_res.axhline(0, color="k", lw=0.6)
    ax_res.set_xlabel(f"Distance along line [{res.unit}]")
    ax_res.set_ylabel("Roughness [nm]")
    ax_res.grid(True, alpha=0.3)
    if compact:  # window: short title, font size from the window's rc settings
        ax_res.set_title(f"Rq = {res.Rq:.3f}   Ra = {res.Ra:.3f}   PV = {res.PV:.3f} nm")
    else:
        ax_prof.set_title("Line profile and form fit", fontsize=10)
        ax_res.set_title("Roughness (profile − form fit)", fontsize=10)
        ax_prof.legend(fontsize=8, loc="best")  # same size as the notebook report


ROC_COLORS = {"gaussian": "tab:red", "quadratic": "tab:purple", "hunger": "tab:orange"}
CUT_COLORS = ("tab:orange", "tab:brown")


def draw_local_roc_axes(ax, h) -> None:
    """Local ROC R(x) = (1 + p'²)^(3/2) / p'' along the principal-axis cuts (NJP Fig. 3b)."""
    top = 0
    for k, (c, col) in enumerate(zip(h.cuts, CUT_COLORS), start=1):
        ax.plot(c.x, c.r_local, "-", color=col, lw=1.2,
                label=f"cut {k} ({c.angle_deg % 180:.0f}°): R(0) = {c.r0:.1f} µm")
        if np.isfinite(c.d_turn):
            ax.axvspan(-c.d_turn / 2, c.d_turn / 2, color=col, alpha=0.05)
        top = max(top, c.r0)
    ax.axhline(h.r_mean, color="k", lw=0.8, ls="--", label=f"R window = {h.r_mean:.1f} µm")
    ax.axvspan(-h.a_um, h.a_um, color="tab:orange", alpha=0.15, label=f"window ±a = {h.a_um:.2f} µm")
    if top > 0:
        ax.set_ylim(0, 8 * top)
    ax.set_xlabel("Distance from centre along cut [µm]")
    ax.set_ylabel("Local ROC [µm]")
    ax.legend(fontsize="small", loc="upper center")
    ax.grid(True, alpha=0.3)


def hunger_circle(dist, raw, fit, n=401):  # odd n: the bottom point itself is drawn
    """Circle of radius R_Hunger touching the bottom of the depression (as in
    Hunger et al., NJP 2010, Fig. 3c), in the profile's units: x [µm], z [nm].

    Bottom = the Hunger fit's centre on the line, at the height of the fitted
    surface there. z(x) = z_b + (R − sqrt(R² − (x − x0)²)) · 1000 (R in µm, z in nm).
    Drawn only up to the highest point of the profile. Returns (x, z) or None."""
    R = fit.roc_um
    curve = np.asarray(fit.curve, float)
    ok = np.isfinite(curve)
    if not (np.isfinite(R) and R > 0) or ok.sum() < 2:
        return None
    x0 = fit.center_um
    z_b = float(np.interp(x0, np.asarray(dist)[ok], curve[ok]))
    top = np.nanmax(raw)
    half = min(R, max(abs(dist[0] - x0), abs(dist[-1] - x0))) * (1 - 1e-9)
    x = np.linspace(x0 - half, x0 + half, n)
    z = z_b + (R - np.sqrt(R ** 2 - (x - x0) ** 2)) * 1000.0
    z[z > top] = np.nan  # stop at the rim height
    return x, z


def draw_hunger_circle(ax, dist, raw, fits):
    """Dashed grey circle with the 4th-order 2D fit radius at the bottom of the depression."""
    for f in fits:
        if f.method == "hunger":
            c = hunger_circle(dist, raw, f)
            if c is not None:
                ax.plot(*c, "--", color="0.45", lw=1.1, zorder=1,
                        label=f"circle R = {f.roc_um:.1f} µm (4th-order 2D fit)")


def draw_roc_axes(ax_prof, ax_res, meas, compact: bool = False) -> None:
    """Profile with every ROC fit (top) and the fit residuals (bottom)."""
    ax_prof.plot(meas.dist, meas.raw, "-", color="tab:blue", lw=1.2, label="measured profile")
    for f in meas.fits:
        col = ROC_COLORS.get(f.method, None)
        ax_prof.plot(meas.dist, f.curve, "--", color=col, lw=1.4,
                     label=f"{f.label}: R = {f.roc_um:.1f} µm")
        if f.method in ("quadratic", "hunger"):
            ax_prof.axvspan(*f.region, color=col, alpha=0.08)
        ax_prof.axvline(f.center_um, color=col, lw=0.7, alpha=0.6)
        ax_res.plot(meas.dist, meas.raw - f.curve, "-", color=col, lw=0.9, label=f.label)
    draw_hunger_circle(ax_prof, meas.dist, meas.raw, meas.fits)
    ax_prof.set_xlabel("Distance along line [µm]")
    ax_prof.set_ylabel("Height [nm]")
    ax_prof.legend(fontsize="small", loc="best")
    ax_prof.grid(True, alpha=0.3)
    ax_res.axhline(0, color="k", lw=0.6)
    ax_res.set_xlabel("Distance along line [µm]")
    ax_res.set_ylabel("Profile − fit [nm]")
    ax_res.grid(True, alpha=0.3)
    if meas.fits:
        ax_res.legend(fontsize="small", loc="best")
    if compact:
        ax_res.set_title("Fit residuals (where fitted)")
    else:
        ax_prof.set_title("Line profile and curvature fits", fontsize=10)
        ax_res.set_title("Fit residuals", fontsize=10)


def save_roc_report_png(meas, info_lines, title, path, dpi: int = 150) -> None:
    h = getattr(meas, "hunger", None)
    fig = Figure(figsize=(12, 9.5 if h is not None else 6.5))
    FigureCanvasAgg(fig)
    if h is not None:
        a1, a2, a3 = fig.subplots(3, 1, gridspec_kw={"hspace": 0.45})
        a2.sharex(a1)
        draw_local_roc_axes(a3, h)
        a3.set_title("Local ROC along the principal axes (polynomial cuts)", fontsize=10)
    else:
        a1, a2 = fig.subplots(2, 1)
        a2.sharex(a1)
    draw_roc_axes(a1, a2, meas)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.6, top=0.93, bottom=0.07,
                        hspace=0.45)
    fig.text(0.62, 0.5, "\n".join(info_lines), va="center", ha="left", family=MONO_FAMILY,
             fontsize=7.5, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    _save(fig, Path(path), dpi)


def save_report_png(res, info_lines, title, path, dpi: int = 150) -> None:
    """Report figure: profile + fit (top), roughness (bottom), parameters (right).
    Same layout as report_figure() in line_analysis.ipynb."""
    fig = Figure(figsize=(11, 6.5))
    FigureCanvasAgg(fig)
    a1, a2 = fig.subplots(2, 1)
    a2.sharex(a1)
    draw_profile_axes(a1, a2, res)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.subplots_adjust(left=0.08, right=0.68, top=0.9, bottom=0.1, hspace=0.4)
    fig.text(0.71, 0.5, "\n".join(info_lines), va="center", ha="left", family=MONO_FAMILY,
             fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    _save(fig, Path(path), dpi)
