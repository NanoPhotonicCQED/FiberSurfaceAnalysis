"""PDF reports, A4 landscape.

single_fiber_pages(sample)  every graph and value for one sample (windows 1-3);
                            one page per roughness/curvature line pair.
comparison_pages(samples)   tables (with mean and 1σ SD) for all samples, then
                            one section per graph type with the samples side by side.
save_pdf(figures, path)

Tables are drawn in the usual scientific style: parameter name with its unit
underneath, and only three horizontal rules (top, below the header, bottom).
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse

from ._compat import MONO_FAMILY
from .analysis import roughness
from .plotting import CUT_COLORS, ROC_COLORS, draw_hunger_circle, draw_local_roc_axes

A4L = (11.69, 8.27)  # inches, landscape
FIG_H_PT = A4L[1] * 72
FIG_W_PT = A4L[0] * 72
REPORT_RC = {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
             "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6,
             "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
             "lines.linewidth": 1.0, "pdf.fonttype": 42}
LINE_COLOR = "white"
ROC_LINE_COLOR = "#ff4fd8"
METHODS = ("gaussian", "quadratic", "hunger")


@dataclass
class ReportOptions:
    cmap: str = "jet"
    shared_scales: bool = True     # comparison: same axis / colour limits within a graph type
    title: str = "Comparison report"


# ==========================================================================
# tables
# ==========================================================================

@dataclass
class Col:
    name: str               # may contain mathtext, e.g. r"$R_\mathrm{q}$"
    unit: str = ""          # shown under the name, e.g. "[nm]"
    fmt: str = "{:.3f}"     # for numbers
    stats: bool = True      # include in mean / SD rows
    align: str = "num"      # "num" (right-aligned on a common edge), "left", "center"


def _plain_len(s: str) -> int:
    """Approximate printed length of a string that may contain mathtext."""
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"[${}_^\\]", "", s)
    return len(s)


def _cell(v, col: Col) -> str:
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return col.fmt.format(v)


def _stats_rows(cols, rows):
    mean, sd = [], []
    for j, c in enumerate(cols):
        vals = [r[j] for r in rows if not isinstance(r[j], str) and r[j] is not None]
        vals = np.array([v for v in vals if np.isfinite(v)], float)
        if j == 0:
            mean.append("Mean")
            sd.append("SD (1σ)")
        elif not c.stats or vals.size == 0:
            mean.append("")
            sd.append("")
        else:
            mean.append(c.fmt.format(vals.mean()))
            sd.append(c.fmt.format(vals.std(ddof=1)) if vals.size > 1 else "—")
    return [mean, sd]


def _col_widths(cols, cells, fs):
    cw = 0.56 * fs  # average character width (pt)
    widths = []
    for j, c in enumerate(cols):
        n = max([_plain_len(c.name), _plain_len(c.unit)] + [len(r[j]) for r in cells])
        widths.append(n * cw + 1.6 * fs)
    return widths


def table_height_pt(n_body, fs, caption=True, note=False) -> float:
    """note: False/True or the number of note lines."""
    lh = fs * 1.5
    n_note = int(note) if not isinstance(note, bool) else (1 if note else 0)
    return lh * ((1.3 if caption else 0) + 2.3 + n_body + 0.6 + 1.1 * n_note + (0.3 if n_note else 0))


def draw_table(fig, x0, top, width, cols, rows, caption="", stats=False, note="", fs=7.0):
    """Draw a table with its top edge at figure fraction `top`, centred in
    [x0, x0 + width] (figure fractions). Returns the height used (figure fraction)."""
    body = [[_cell(v, c) for v, c in zip(r, cols)] for r in rows]
    if stats and len(rows) >= 1:
        body_stats = _stats_rows(cols, rows)
    else:
        body_stats = []
    allcells = body + body_stats
    widths = _col_widths(cols, allcells, fs)
    avail = width * FIG_W_PT
    if sum(widths) > avail:
        widths = [w * avail / sum(widths) for w in widths]
    tw = sum(widths)
    n_note = len(_wrap_note(note, tw, fs * 0.85))
    h_pt = table_height_pt(len(allcells), fs, bool(caption), n_note)
    lh = fs * 1.5

    left_pt = x0 * FIG_W_PT + (avail - tw) / 2
    ax = fig.add_axes([left_pt / FIG_W_PT, top - h_pt / FIG_H_PT, tw / FIG_W_PT, h_pt / FIG_H_PT])
    ax.set_xlim(0, tw)
    ax.set_ylim(0, h_pt)
    ax.axis("off")

    y = h_pt
    if caption:
        ax.text(0, y - 0.9 * lh, caption, fontsize=fs, fontweight="bold", va="baseline")
        y -= 1.3 * lh
    rule = dict(color="k", clip_on=False)
    ax.plot([0, tw], [y, y], lw=0.9, **rule)                      # top rule
    xs = np.cumsum([0] + widths)
    num_edges = []
    for j, c in enumerate(cols):
        w_text = max(len(r[j]) for r in allcells) * 0.56 * fs if allcells else 0
        num_edges.append(xs[j] + (widths[j] + w_text) / 2)
    for j, c in enumerate(cols):
        cx = xs[j] + widths[j] / 2
        ha, hx = ("left", xs[j] + 0.4 * fs) if c.align == "left" else ("center", cx)
        ax.text(hx, y - 1.0 * lh, c.name, fontsize=fs, ha=ha, va="baseline")
        if c.unit:
            ax.text(hx, y - 2.0 * lh, c.unit, fontsize=fs * 0.95, ha=ha, va="baseline")
    y -= 2.3 * lh
    ax.plot([0, tw], [y, y], lw=0.5, **rule)                      # rule below the header
    for i, r in enumerate(allcells):
        is_stat = i >= len(body)
        yy = y - (i + 0.85) * lh
        for j, (txt, c) in enumerate(zip(r, cols)):
            style = "italic" if is_stat and j == 0 else "normal"
            if c.align == "left":
                ax.text(xs[j] + 0.4 * fs, yy, txt, fontsize=fs, ha="left", va="baseline",
                        style=style)
            elif c.align == "center" or j == 0:
                ax.text(xs[j] + widths[j] / 2, yy, txt, fontsize=fs, ha="center",
                        va="baseline", style=style)
            else:
                ax.text(num_edges[j], yy, txt, fontsize=fs, ha="right", va="baseline",
                        style=style)
    y -= (len(allcells) + 0.4) * lh
    ax.plot([0, tw], [y, y], lw=0.9, **rule)                      # bottom rule
    for k, line in enumerate(_wrap_note(note, tw, fs * 0.85)):
        ax.text(0, y - (1.0 + 1.1 * k) * lh, line, fontsize=fs * 0.85, va="baseline",
                color="0.25")
    return h_pt / FIG_H_PT


def _wrap_note(note, width_pt, fs):
    """Split a note into lines that fit the table width; breaks only between
    phrases separated by two spaces (so mathtext is never cut)."""
    if not note:
        return []
    max_chars = max(int(width_pt / (0.5 * fs)), 20)
    lines, cur = [], ""
    for part in [p.strip() for p in note.split("  ") if p.strip()]:
        if cur and _plain_len(cur) + 2 + _plain_len(part) > max_chars:
            lines.append(cur)
            cur = part
        else:
            cur = f"{cur}  {part}" if cur else part
    if cur:
        lines.append(cur)
    return lines


def note_lines(note, width_frac, fs) -> int:
    return len(_wrap_note(note, width_frac * FIG_W_PT, fs * 0.85))


def fit_font(n_body, height_frac, fs=7.0, fs_min=4.8, caption=True, note=False):
    """Largest font size (≤ fs) at which a table fits into height_frac."""
    while fs > fs_min and table_height_pt(n_body, fs, caption, note) > height_frac * FIG_H_PT:
        fs -= 0.2
    return fs


STATS_NOTE = "Mean and SD over the rows above;  SD = sample standard deviation (1σ, n − 1)."


# ==========================================================================
# table contents
# ==========================================================================

def sample_table(samples):
    cols = [Col("Sample", align="left", stats=False), Col("Instrument", align="left", stats=False),
            Col("Pixel", "[µm]", "{:.4f}", stats=False), Col("Size", "[px]", stats=False),
            Col("Valid", "[%]", "{:.1f}"), Col(r"$S_\mathrm{a}$", "[nm]", "{:.2f}"),
            Col(r"$S_\mathrm{q}$", "[nm]", "{:.2f}")]
    rows = []
    for s in samples:
        st = roughness(s.z) or {}
        w, h = s.hm.size_px
        rows.append([s.name, s.hm.instrument, s.hm.pixel_um or np.nan, f"{w} × {h}",
                     s.hm.valid_fraction * 100, st.get("Ra", np.nan), st.get("Rq", np.nan)])
    return cols, rows


def roughness_table(samples, with_sample=True):
    cols = ([Col("Sample", align="left", stats=False)] if with_sample else []) + [
        Col("Line", align="center", stats=False), Col(r"$L$", "[µm]", "{:.2f}"),
        Col("Form removal", align="left", stats=False),
        Col(r"$R_\mathrm{q}$", "[nm]", "{:.3f}"), Col(r"$R_\mathrm{a}$", "[nm]", "{:.3f}"),
        Col("PV", "[nm]", "{:.3f}")]
    rows = []
    for s in samples:
        for ln in s.lines:
            fit = ln.result.fit_txt if ln.result else ln.row.get("fit_method", "")
            rows.append(([s.name] if with_sample else []) + [
                ln.label, ln.length, fit, _num(ln.row.get("Rq_nm")), _num(ln.row.get("Ra_nm")),
                _num(ln.row.get("PV_nm"))])
    return cols, rows


def curvature_table(samples, with_sample=True):
    cols = ([Col("Sample", align="left", stats=False)] if with_sample else []) + [
        Col("Line", align="center", stats=False), Col(r"$L$", "[µm]", "{:.2f}"),
        Col(r"$R_\mathrm{Gauss}$", "[µm]", "{:.1f}"), Col(r"$R_\mathrm{quad}$", "[µm]", "{:.1f}"),
        Col(r"$R_\mathrm{2D}$", "[µm]", "{:.1f}"), Col(r"$R_1$", "[µm]", "{:.1f}"),
        Col(r"$R_2$", "[µm]", "{:.1f}"), Col(r"$\varepsilon$", "[%]", "{:.1f}"),
        Col(r"$z_\mathrm{t}$", "[nm]", "{:.1f}"), Col(r"$w_x$", "[µm]", "{:.2f}"),
        Col(r"$w_y$", "[µm]", "{:.2f}")]
    rows = []
    for s in samples:
        for rc in s.rocs:
            d = rc.details()
            rows.append(([s.name] if with_sample else []) + [
                rc.label, rc.length, rc.value("gaussian", "roc_um"),
                rc.value("quadratic", "roc_um"), rc.value("hunger", "roc_um"),
                d.get("R1_um", np.nan), d.get("R2_um", np.nan),
                d.get("ellipticity", np.nan) * 100 if "ellipticity" in d else np.nan,
                d.get("z_t_nm", np.nan), d.get("sigma_x_um", np.nan), d.get("sigma_y_um", np.nan)])
    return cols, rows


CURV_NOTE = (r"$R_\mathrm{Gauss}$: 1-D Gaussian, 2nd-order term;  $R_\mathrm{quad}$: 1-D parabola;  "
             r"$R_\mathrm{2D} = (R_1+R_2)/2$ from the Hessian of the 4th-order 2D fit;  "
             r"$\varepsilon = (R_1-R_2)/(R_1+R_2)$;  $w$: 1/e half-width of the 2-D Gaussian.")


def roc_detail_table(rc):
    """Parameter | unit | value for one curvature line (single-fiber report)."""
    cols = [Col("Parameter", align="left", stats=False), Col("Unit", align="center", stats=False),
            Col("Value", stats=False, fmt="{:.3f}")]
    rows = []

    def add(name, unit, val, fmt="{:.2f}"):
        rows.append([name, f"[{unit}]" if unit else "", fmt.format(val) if isinstance(val, float) and np.isfinite(val)
                     else ("—" if not isinstance(val, str) else val)])

    for m, sym in (("gaussian", r"$R_\mathrm{Gauss}$"), ("quadratic", r"$R_\mathrm{quad}$"),
                   ("hunger", r"$R_\mathrm{2D}$")):
        if m in rc.rows:
            r, e = rc.value(m, "roc_um"), rc.value(m, "roc_err_um")
            add(sym, "µm", f"{r:.2f} ± {e:.2f}" if np.isfinite(e) else f"{r:.2f}")
    d = rc.details()

    def pair(k1, k2, fmt="{:.2f}"):
        a, b = d.get(k1, np.nan), d.get(k2, np.nan)
        return ", ".join("—" if not isinstance(v, float) or not np.isfinite(v) else fmt.format(v)
                         for v in (a, b))

    if d:
        add(r"$R_1$, $R_2$", "µm", pair("R1_um", "R2_um"))
        add(r"Ellipticity $\varepsilon$; $R_1$ axis", "%; °",
            f"{d.get('ellipticity', np.nan) * 100:.1f}; {d.get('axis_deg', np.nan):.0f}")
        add(r"Depth $z_\mathrm{t}$", "nm", d.get("z_t_nm", np.nan))
        add(r"$w_x$, $w_y$ (1/e)", "µm", pair("sigma_x_um", "sigma_y_um"))
        add(r"$w_x w_y/(2 z_\mathrm{t})$", "µm", d.get("R_gauss2d_um", np.nan))
        add(r"Window $a$", "µm", d.get("a_um", np.nan))
        add(r"Cuts 1, 2: $R(0)$", "µm", pair("R_poly_axis1_um", "R_poly_axis2_um"))
        add(r"Cuts 1, 2: $d_\mathrm{turn}$", "µm", pair("d_turn_axis1_um", "d_turn_axis2_um"))
        add(r"Cuts 1, 2: $t$", "nm", pair("t_axis1_nm", "t_axis2_nm", "{:.1f}"))
    r2 = [rc.value(m, "r2") for m in METHODS if m in rc.rows]
    add(r"Fit $R^2$ (G, Q, H)", "", ", ".join(f"{v:.4f}" for v in r2))
    return cols, rows


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


# ==========================================================================
# graphs
# ==========================================================================

def _outline(lw=2.2):
    return [patheffects.withStroke(linewidth=lw, foreground="black")]


def map_limits(samples):
    vals = [np.nanpercentile(s.z, [0.5, 99.5]) for s in samples if np.isfinite(s.z).any()]
    if not vals:
        return 0, 1
    return min(v[0] for v in vals), max(v[1] for v in vals)


def draw_map(ax, sample, cmap="jet", clim=None, lines=None, rocs=None, colorbar=True,
             title=None, label_lines=True):
    z = sample.z
    px = sample.hm.pixel_um or 1.0
    unit = "µm" if sample.hm.pixel_um else "px"
    h, w = z.shape
    if clim is not None:
        vmin, vmax = clim
    elif np.isfinite(z).any():
        vmin, vmax = np.nanpercentile(z, [0.5, 99.5])
    else:
        vmin, vmax = 0, 1
    im = ax.imshow(z, cmap=cmap, vmin=vmin, vmax=vmax, origin="upper",
                   extent=[0, w * px, h * px, 0], interpolation="nearest")
    for rec in (sample.lines if lines is None else lines):
        if rec.p1 is not None:
            ax.plot([rec.p1[0], rec.p2[0]], [rec.p1[1], rec.p2[1]], "-", color=LINE_COLOR,
                    lw=1.1, path_effects=_outline())
            if label_lines:
                ax.annotate(rec.label, rec.p2, xytext=(3, -3), textcoords="offset points",
                            color="white", fontsize=6, path_effects=_outline(1.8))
    for rec in (sample.rocs if rocs is None else rocs):
        if rec.p1 is not None:
            ax.plot([rec.p1[0], rec.p2[0]], [rec.p1[1], rec.p2[1]], "--", color=ROC_LINE_COLOR,
                    lw=1.0, path_effects=_outline(2.0))
            if label_lines:
                ax.annotate(rec.label, rec.p2, xytext=(3, 3), textcoords="offset points",
                            color=ROC_LINE_COLOR, fontsize=6, path_effects=_outline(1.8))
        if rec.hunger is not None:
            ax.plot(rec.hunger.x0, rec.hunger.y0, "+", color="k", ms=6, mew=1.0)
    if colorbar:
        cax = ax.inset_axes([1.02, 0, 0.035, 1])
        ax.figure.colorbar(im, cax=cax, label="Height [nm]")
    ax.set_xlabel(f"X [{unit}]")
    ax.set_ylabel(f"Y [{unit}]")
    if title:
        ax.set_title(title)
    return im


def draw_depression(ax, sample, rec, cmap="jet", colorbar=True, title=None):
    """Close-up of the depression with the Hunger fit (centre, 1/e ellipse,
    window disc a, principal-axis cuts)."""
    h = rec.hunger
    if h is None:
        _empty(ax, rec.hunger_error or "No 4th-order 2D fit result")
        return
    half = max(2.5 * h.sigma_x, 3 * h.a_um)
    px = sample.hm.pixel_um
    z = sample.z
    i0, i1 = max(int((h.y0 - half) / px), 0), int((h.y0 + half) / px) + 1
    j0, j1 = max(int((h.x0 - half) / px), 0), int((h.x0 + half) / px) + 1
    local = z[i0:i1, j0:j1]
    clim = np.nanpercentile(local, [0.5, 99.5]) if np.isfinite(local).any() else None
    draw_map(ax, sample, cmap, clim=clim, lines=[], rocs=[], colorbar=colorbar)
    ax.set_xlim(h.x0 - half, h.x0 + half)
    ax.set_ylim(h.y0 + half, h.y0 - half)
    ax.plot(h.x0, h.y0, "+", color="k", ms=8, mew=1.2)
    ax.add_patch(Ellipse((h.x0, h.y0), 2 * h.sigma_x, 2 * h.sigma_y, angle=h.theta_deg,
                         fill=False, ec="k", lw=0.8, ls=":"))
    ax.add_patch(Circle((h.x0, h.y0), h.a_um, fill=False, ec="white", lw=1.0,
                        path_effects=_outline(1.8)))
    for cut, col in zip(h.cuts, CUT_COLORS):
        d = np.array([np.cos(np.radians(cut.angle_deg)), np.sin(np.radians(cut.angle_deg))])
        p, q = np.array([h.x0, h.y0]) + cut.x[0] * d, np.array([h.x0, h.y0]) + cut.x[-1] * d
        ax.plot([p[0], q[0]], [p[1], q[1]], "-", color=col, lw=1.0)
    ax.set_title(title or f"{rec.label}: 2-D fit (+ centre, ⋯ 1/e, ○ window a)")


def _empty(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", transform=ax.transAxes, color="0.5",
            wrap=True, fontsize=6.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("0.8")


def plot_line_fit(ax, res, legend=True):
    ax.plot(res.dist, res.raw, "-", color="tab:blue", lw=1.0, label="measured")
    if res.fit_method != "none":
        ax.plot(res.dist, res.fit, "--", color="tab:red", lw=1.0, label=f"{res.fit_txt} fit")
    ax.set_xlabel(f"Distance along line [{res.unit}]")
    ax.set_ylabel("Height [nm]")
    ax.grid(True, alpha=0.3)
    if legend:
        ax.legend(loc="best")


def plot_line_resid(ax, res):
    ax.plot(res.dist, res.resid, "-", color="tab:green", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(f"Distance along line [{res.unit}]")
    ax.set_ylabel("Roughness [nm]")
    ax.grid(True, alpha=0.3)


def plot_roc_fits(ax, meas, legend=True):
    ax.plot(meas.dist, meas.raw, "-", color="tab:blue", lw=1.0, label="measured")
    for f in meas.fits:
        col = ROC_COLORS.get(f.method)
        ax.plot(meas.dist, f.curve, "--", color=col, lw=1.1,
                label=f"{f.label}: R = {f.roc_um:.1f} µm")
        if f.method in ("quadratic", "hunger"):
            ax.axvspan(*f.region, color=col, alpha=0.08)
    draw_hunger_circle(ax, meas.dist, meas.raw, meas.fits)
    ax.set_xlabel("Distance along line [µm]")
    ax.set_ylabel("Height [nm]")
    ax.grid(True, alpha=0.3)
    if legend:
        ax.legend(loc="best")


def plot_roc_resid(ax, meas, legend=True):
    for f in meas.fits:
        ax.plot(meas.dist, meas.raw - f.curve, "-", color=ROC_COLORS.get(f.method), lw=0.8,
                label=f.label)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Distance along line [µm]")
    ax.set_ylabel("Profile − fit [nm]")
    ax.grid(True, alpha=0.3)
    if legend and meas.fits:
        ax.legend(loc="best")


def _header(fig, title, subtitle, page_txt="", directory=""):
    """directory: printed small at the very top left, above the title (easy to crop off)."""
    if directory:
        fig.text(0.04, 0.988, str(Path(directory).resolve()), fontsize=6.5, va="center",
                 color="0.3", family=MONO_FAMILY)
    fig.text(0.04, 0.962, title, fontsize=12, fontweight="bold", va="center")
    fig.text(0.04, 0.937, subtitle, fontsize=7.5, va="center", color="0.25")
    fig.text(0.96, 0.962, page_txt, fontsize=7.5, ha="right", va="center", color="0.35")
    fig.text(0.96, 0.012, f"Fiber Data Analysis — {datetime.now():%Y-%m-%d %H:%M}",
             fontsize=6, ha="right", color="0.5")


def _new_page():
    fig = Figure(figsize=A4L)
    FigureCanvasAgg(fig)
    return fig


# ==========================================================================
# 1. single fiber
# ==========================================================================

def single_fiber_pages(sample, opts: ReportOptions | None = None) -> list[Figure]:
    opts = opts or ReportOptions()
    n_pages = max(len(sample.lines), len(sample.rocs), 1)
    pages = []
    hm = sample.hm
    st = roughness(sample.z) or {}
    w, h = hm.size_px
    info = (f"{hm.instrument}  ·  {w} × {h} px  ·  pixel {hm.pixel_um:.4f} µm  ·  valid "
            f"{hm.valid_fraction * 100:.1f} %  ·  map: {sample.level_mode} removed, "
            f"Sa = {st.get('Ra', np.nan):.2f} nm, Sq = {st.get('Rq', np.nan):.2f} nm"
            if hm.pixel_um else f"{hm.instrument}  ·  {w} × {h} px")
    for k in range(n_pages):
        with matplotlib.rc_context(REPORT_RC):
            fig = _new_page()
            ln = sample.lines[k] if k < len(sample.lines) else None
            rc = sample.rocs[k] if k < len(sample.rocs) else None
            shown = ", ".join(r.label for r in (ln, rc) if r is not None) or "no saved lines"
            _header(fig, f"Fiber report — {sample.name}", info,
                    f"page {k + 1} / {n_pages}   ·   graphs: {shown}", directory=sample.path)

            gs = fig.add_gridspec(3, 3, left=0.05, right=0.985, top=0.885, bottom=0.375,
                                  width_ratios=[1.0, 1.1, 1.1], wspace=0.45, hspace=0.62)
            ax_map = fig.add_subplot(gs[0:2, 0])
            draw_map(ax_map, sample, opts.cmap,
                     title=f"Height map ({sample.level_mode} removed); lines: "
                           "L = roughness, C = curvature")
            ax_dep = fig.add_subplot(gs[2, 0])
            if rc is not None:
                draw_depression(ax_dep, sample, rc, opts.cmap)
            else:
                _empty(ax_dep, "No saved curvature line")

            # roughness column
            ax_p, ax_r = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
            if ln is not None and ln.result is not None:
                plot_line_fit(ax_p, ln.result)
                ax_p.set_title(f"{ln.label}: profile and form fit ({ln.result.fit_txt})")
                plot_line_resid(ax_r, ln.result)
                ax_r.sharex(ax_p)
                ax_r.set_title(f"{ln.label}: roughness   $R_q$ = {ln.result.Rq:.3f} nm, "
                               f"$R_a$ = {ln.result.Ra:.3f} nm, PV = {ln.result.PV:.3f} nm")
            elif ln is not None:
                _empty(ax_p, f"{ln.label}: profile file line_profiles/"
                             f"{ln.row.get('profile_csv', '')}\nnot found (renamed or "
                             "deleted?) — values are in the table")
                _empty(ax_r, "")
            else:
                _empty(ax_p, "No saved roughness line")
                _empty(ax_r, "")

            # curvature column
            ax_c, ax_cr = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 2])
            ax_l = fig.add_subplot(gs[2, 2])
            if rc is not None and rc.meas is not None:
                plot_roc_fits(ax_c, rc.meas)
                ax_c.set_title(f"{rc.label}: curvature fits")
                plot_roc_resid(ax_cr, rc.meas)
                ax_cr.sharex(ax_c)
                ax_cr.set_title(f"{rc.label}: fit residuals")
            elif rc is not None:
                prof = next(iter(rc.rows.values())).get("profile_csv", "")
                _empty(ax_c, f"{rc.label}: profile file roc_profiles/{prof}\nnot found "
                             "(renamed or deleted?) — values are in the table")
                _empty(ax_cr, "")
            else:
                _empty(ax_c, "No saved curvature line")
                _empty(ax_cr, "")
            if rc is not None and rc.hunger is not None:
                draw_local_roc_axes(ax_l, rc.hunger)
                ax_l.set_title(f"{rc.label}: local ROC along principal axes")
                ax_l.legend(loc="upper center", fontsize=5.5)
            else:
                _empty(ax_l, (rc.hunger_error if rc is not None and rc.hunger_error
                              else "No 4th-order 2D fit result"))

            # sample summary in the free cell
            ax_i = fig.add_subplot(gs[2, 1])
            ax_i.axis("off")
            _sample_box(ax_i, sample)

            # tables: 1 and 2 stacked on the left, 3 (details) on the right
            y_top, y_bot = 0.325, 0.03
            avail = y_top - y_bot
            c1, r1 = roughness_table([sample], with_sample=False)
            c2, r2 = curvature_table([sample], with_sample=False)
            n1 = len(r1) + (2 if len(r1) > 1 else 0)
            n2 = len(r2) + (2 if len(r2) > 1 else 0)
            n_notes = (1 if len(r1) > 1 else 0) + note_lines(CURV_NOTE, 0.70, 7) + 1
            fs = 7.0
            while fs > 4.8 and (table_height_pt(n1, fs, True, len(r1) > 1)
                                + table_height_pt(n2, fs, True, n_notes)
                                + 10) > avail * FIG_H_PT:
                fs -= 0.2
            y = y_top
            n_tab = 0
            if r1:  # empty tables are left out
                n_tab += 1
                y -= draw_table(fig, 0.03, y, 0.70, c1, r1,
                                f"Table {n_tab}. Roughness (window 2)", stats=len(r1) > 1,
                                note=STATS_NOTE if len(r1) > 1 else "", fs=fs) + 0.015
            if r2:
                n_tab += 1
                draw_table(fig, 0.03, y, 0.70, c2, r2,
                           f"Table {n_tab}. Radius of curvature (window 3)", stats=len(r2) > 1,
                           note=(STATS_NOTE + "  " if len(r2) > 1 else "") + CURV_NOTE, fs=fs)
            if rc is not None:
                c3, r3 = roc_detail_table(rc)
                draw_table(fig, 0.75, y_top, 0.235, c3, r3,
                           f"Table {n_tab + 1}. {rc.label} details",
                           fs=fit_font(len(r3), avail, fs=6.8))
            pages.append(fig)
    return pages


def _sample_box(ax, sample):
    import textwrap
    lines = [f"{len(sample.lines)} roughness line(s): " + ", ".join(r.label for r in sample.lines),
             f"{len(sample.rocs)} curvature line(s): " + ", ".join(r.label for r in sample.rocs)]
    for rc in sample.rocs:
        if rc.hunger is not None:
            h = rc.hunger
            lines.append(f"{rc.label}: centre ({h.x0:.2f}, {h.y0:.2f}) µm, "
                         f"R1 axis {h.axis_deg:.0f}°")
            for n in h.notes:
                lines += textwrap.wrap("! " + n, 62, subsequent_indent="  ")
        elif rc.hunger_error:
            lines += textwrap.wrap(f"{rc.label}: 2-D fit failed: {rc.hunger_error}", 62)
    ax.text(0, 1, "\n".join(lines[:14]), va="top", ha="left", fontsize=6.0,
            family=MONO_FAMILY, transform=ax.transAxes)
    ax.set_title("Notes", loc="left")


# ==========================================================================
# 2. comparison
# ==========================================================================

PANEL_COLS, PANEL_ROWS = 4, 2


def _range(arrs, pad=0.05, sym=False):
    vals = np.concatenate([np.asarray(a, float).ravel() for a in arrs]) if arrs else np.array([])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    lo, hi = vals.min(), vals.max()
    if sym:
        m = max(abs(lo), abs(hi)) * (1 + pad)
        return -m, m
    d = (hi - lo) * pad or 1
    return lo - d, hi + d


def comparison_pages(samples, opts: ReportOptions | None = None) -> list[Figure]:
    opts = opts or ReportOptions()
    names = ", ".join(s.name for s in samples)
    sub = f"{len(samples)} samples: {names}"
    try:  # folder containing all compared files (shown above the title)
        common_dir = os.path.commonpath([str(s.path.parent) for s in samples])
    except ValueError:  # e.g. files on different drives
        common_dir = "; ".join(sorted({str(s.path.parent) for s in samples}))
    pages: list[Figure] = []

    # ---- tables -----------------------------------------------------------
    tables = [(*sample_table(samples), "Table 1. Samples (height maps)", STATS_NOTE),
              (*roughness_table(samples), "Table 2. Roughness (window 2)", STATS_NOTE),
              (*curvature_table(samples), "Table 3. Radius of curvature (window 3)",
               STATS_NOTE + "   " + CURV_NOTE)]
    with matplotlib.rc_context(REPORT_RC):
        fig, y = None, 0
        fs = 7.0
        tables = [t for t in tables if t[1]]  # leave out empty tables, then renumber
        tables = [(c, r, re.sub(r"^Table \d+\.", f"Table {i}.", cap), n)
                  for i, (c, r, cap, n) in enumerate(tables, start=1)]
        for cols, rows, cap, note in tables:
            remaining = list(rows)
            part = 0
            while True:
                if fig is None or y - table_height_pt(3, fs) / FIG_H_PT < 0.04:
                    fig = _new_page()
                    pages.append(fig)
                    fig._section = "Tables"
                    y = 0.90
                space = y - 0.04
                n_fit = int((space * FIG_H_PT - table_height_pt(0, fs, True, True))
                            / (fs * 1.5)) - 2
                if n_fit < 1:
                    fig = None
                    continue
                chunk, remaining = remaining[:n_fit], remaining[n_fit:]
                last = not remaining
                if not chunk and not last:
                    fig = None
                    continue
                caption = cap + (" (continued)" if part else "")
                used = draw_table(fig, 0.04, y, 0.92, cols, chunk, caption, stats=last,
                                  note=note if last else "", fs=fs)
                y -= used + 0.035
                part += 1
                if last:
                    break
                fig = None

    # ---- graph sections ----------------------------------------------------
    clim = map_limits(samples) if opts.shared_scales else None
    lines = [(s, ln) for s in samples for ln in s.lines if ln.result is not None]
    rocs = [(s, rc) for s in samples for rc in s.rocs if rc.meas is not None]
    hung = [(s, rc) for s in samples for rc in s.rocs if rc.hunger is not None]

    shared = opts.shared_scales
    lp_y = _range([ln.result.raw for _, ln in lines]) if shared else None
    lp_x = _range([ln.result.dist for _, ln in lines], 0.02) if shared else None
    lr_y = _range([ln.result.resid for _, ln in lines], sym=True) if shared else None
    rc_y = _range([rc.meas.raw for _, rc in rocs]) if shared else None
    rc_x = _range([rc.meas.dist for _, rc in rocs], 0.02) if shared else None
    rr_y = _range([rc.meas.raw - f.curve for _, rc in rocs for f in rc.meas.fits],
                  sym=True) if shared else None
    loc_top = (8 * max(c.r0 for _, rc in hung for c in rc.hunger.cuts)
               if shared and hung and any(rc.hunger.cuts for _, rc in hung) else None)
    loc_x = _range([c.x for _, rc in hung for c in rc.hunger.cuts], 0.02) if shared else None

    def lims(ax, x=None, y=None):
        if x:
            ax.set_xlim(*x)
        if y:
            ax.set_ylim(*y)

    sections = [
        ("Height maps", "lines: L = roughness (white), C = curvature (magenta)",
         [(s, None) for s in samples],
         lambda ax, s, _r, first: draw_map(ax, s, opts.cmap, clim=clim, title=s.name,
                                          colorbar=(clim is None) or first)),
        ("Line profile and form fit (interpolation)", "window 2", lines,
         lambda ax, s, ln, first: (plot_line_fit(ax, ln.result, legend=True),
                                   ax.set_title(f"{s.name} · {ln.label}  ({ln.result.fit_txt})"),
                                   lims(ax, lp_x, lp_y))),
        ("Roughness (profile − form fit)", "window 2", lines,
         lambda ax, s, ln, first: (plot_line_resid(ax, ln.result),
                                   ax.set_title(f"{s.name} · {ln.label}   $R_q$ = "
                                                f"{ln.result.Rq:.3f} nm"),
                                   lims(ax, lp_x, lr_y))),
        ("Curvature fits", "window 3: Gaussian, quadratic, 4th-order 2D fit", rocs,
         lambda ax, s, rc, first: (plot_roc_fits(ax, rc.meas, legend=True),
                                   ax.set_title(f"{s.name} · {rc.label}"),
                                   lims(ax, rc_x, rc_y))),
        ("Curvature fit residuals", "window 3", rocs,
         lambda ax, s, rc, first: (plot_roc_resid(ax, rc.meas, legend=first),
                                   ax.set_title(f"{s.name} · {rc.label}"),
                                   lims(ax, rc_x, rr_y))),
        ("Local ROC along the principal axes", "polynomial cuts through the 2D-fit centre", hung,
         lambda ax, s, rc, first: (draw_local_roc_axes(ax, rc.hunger),
                                   ax.legend(loc="upper center", fontsize=5),
                                   ax.set_title(f"{s.name} · {rc.label}   R = "
                                                f"{rc.hunger.r_mean:.1f} µm"),
                                   lims(ax, loc_x, (0, loc_top) if loc_top else None))),
        ("Depression close-up with the 2-D fit", "+ centre, dotted 1/e ellipse, "
         "circle = window a, lines = principal-axis cuts", hung,
         lambda ax, s, rc, first: draw_depression(ax, s, rc, opts.cmap,
                                                  title=f"{s.name} · {rc.label}")),
    ]
    # Each graph type is a row of panels (PANEL_COLS wide; more items -> more rows),
    # two rows per page, so every sample keeps its column from row to row.
    n_cols = min(PANEL_COLS, max([len(items) for _t, _n, items, _d in sections] + [1]))
    rows = []  # (title, note, chunk, draw, continued)
    for title, note, items, draw in sections:
        for start in range(0, len(items), n_cols):
            rows.append((title, note, items[start:start + n_cols], draw, start > 0))
    slots = [(0.885, 0.835, 0.545), (0.455, 0.405, 0.09)]  # (title y, axes top, axes bottom)
    for p in range(0, len(rows), PANEL_ROWS):
        with matplotlib.rc_context(REPORT_RC):
            fig = _new_page()
            fig._section = " / ".join(r[0] for r in rows[p:p + PANEL_ROWS])
            for (title, note, chunk, draw, cont), (ty, top, bottom) in zip(
                    rows[p:p + PANEL_ROWS], slots):
                gs = fig.add_gridspec(1, n_cols, left=0.055, right=0.93, top=top,
                                      bottom=bottom, wspace=0.45)
                for i, (s, item) in enumerate(chunk):
                    ax = fig.add_subplot(gs[0, i])
                    draw(ax, s, item, i == len(chunk) - 1 if title == "Height maps" else i == 0)
                fig.text(0.04, ty, title + (" (continued)" if cont else ""), fontsize=9.5,
                         fontweight="bold", va="baseline")
                fig.text(0.04, ty - 0.02, note + ("   ·   same axis / colour scales in every "
                                                  "panel" if shared else ""),
                         fontsize=6.5, color="0.3", va="baseline")
            pages.append(fig)

    for i, fig in enumerate(pages, start=1):
        with matplotlib.rc_context(REPORT_RC):
            _header(fig, opts.title, sub if len(sub) < 160 else sub[:157] + "…",
                    f"page {i} / {len(pages)}", directory=common_dir)
    return pages


# ==========================================================================
# output
# ==========================================================================

def save_pdf(pages: list[Figure], path, title: str = "") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".part.pdf")
    with matplotlib.rc_context(REPORT_RC):
        with PdfPages(tmp, metadata={"Title": title or path.stem,
                                     "Creator": "Fiber Data Analysis"}) as pdf:
            for fig in pages:
                pdf.savefig(fig)
    tmp.replace(path)
    return path


def free_path(path: Path) -> Path:
    """path, or path with _2, _3 ... if it exists (never overwrites)."""
    path = Path(path)
    if not path.exists():
        return path
    n = 2
    while (p := path.with_name(f"{path.stem}_{n}{path.suffix}")).exists():
        n += 1
    return p
