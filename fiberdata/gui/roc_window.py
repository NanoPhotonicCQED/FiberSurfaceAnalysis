"""Window 3: radius of curvature of the depression, from a line across it."""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, Ellipse
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox,
                               QLabel, QSpinBox)

from ..analysis.roc import ALL_METHODS, RocSettings, measure_roc
from ..plotting import CUT_COLORS, draw_local_roc_axes, draw_roc_axes
from ..results import roc_info_lines, save_roc, saved_line_points, saved_rocs_for
from .line_tool import LineToolWindow, SavedEntry

METHOD_LABELS = {"gaussian": "R Gauss", "quadratic": "R quad", "hunger": "R 2D"}


class RocWindow(LineToolWindow):
    WINDOW_TITLE = "Fiber Data Analysis — 3. Radius of curvature"
    SETTINGS_NAME = "RadiusOfCurvature"
    SAVE_TEXT = "Save curvature  (Ctrl+S)"
    SAVED_TITLE = "Saved curvature lines for this file [µm]"
    SAVED_COLUMNS = ["Line"] + [METHOD_LABELS.get(m, m) for m in ALL_METHODS]
    OUTPUT_DIR = "roc_profiles"
    MAP_LEVEL_TIP = ("Removed from the map before the line is taken. A plane only adds a "
                     "straight line to the profile, which does not change the curvature.")

    # ---------------------------------------------------------------- settings
    def build_analysis_boxes(self):
        help_lbl = QLabel("Draw the line across the whole depression, through its "
                          "deepest point, and well onto the flat surface on both sides. "
                          "Method 3 uses the 2-D area within half the line length.")
        help_lbl.setWordWrap(True)
        help_lbl.setStyleSheet("color: gray;")

        self.gauss_tilt = QCheckBox("Fit linear tilt")
        self.gauss_tilt.setToolTip("z = c0 + c1·x − A·exp(−(x−x0)²/2σ²).  R = σ²/A "
                                   "(2nd-order term at the centre). The tilt does not "
                                   "change R, it only stops a sloping surface from biasing A and σ.")
        g_box = QGroupBox("1. Gaussian fit  (R = σ² / A)")
        g = QFormLayout(g_box)
        g.addRow(self.gauss_tilt)

        self.quad_mode = QComboBox()
        self.quad_mode.addItem("Bottom % of depth", "depth")
        self.quad_mode.addItem("± half-width", "halfwidth")
        self.quad_fraction = QDoubleSpinBox()
        self.quad_fraction.setRange(5, 100)
        self.quad_fraction.setDecimals(0)
        self.quad_fraction.setSingleStep(5)
        self.quad_fraction.setSuffix(" % of depth")
        self.quad_fraction.setKeyboardTracking(False)
        self.quad_fraction.setToolTip("Fit the parabola to the points deeper than this "
                                      "part of the depth (50 % = bottom half). Depth is "
                                      "measured from the line ends (outer 10 %).")
        self.quad_halfwidth = QDoubleSpinBox()
        self.quad_halfwidth.setRange(0.1, 1000)
        self.quad_halfwidth.setDecimals(2)
        self.quad_halfwidth.setSuffix(" µm")
        self.quad_halfwidth.setKeyboardTracking(False)
        q_box = QGroupBox("2. Quadratic fit  (R = 1 / 2a)")
        q = QFormLayout(q_box)
        q.addRow("Fit region", self.quad_mode)
        q.addRow("Bottom", self.quad_fraction)
        q.addRow("Half-width", self.quad_halfwidth)

        # --- method 3: 4th-order 2D fit (after Hunger et al.) ---------------------------
        self.hunger = QCheckBox("Calculate method 3")
        self.hunger.setToolTip(
            "4th-order 2D fit, after Hunger et al., NJP 12, 065038 (2010) / "
            "AIP Adv. 2, 012119 (2012).\n"
            "2-D Gaussian (with tilt) inside a disc of radius = half the line length gives the "
            "centre and σx, σy (1/e).\nA 2-D polynomial in a small disc of radius a around the "
            "centre gives the Hessian -> principal radii R1, R2; R = (R1 + R2)/2.\n"
            "Cross-check: polynomial (order set below) on cuts along both principal axes.")
        self.hunger_quartic = QCheckBox("Quartic window terms")
        self.hunger_a_mode = QComboBox()
        self.hunger_a_mode.addItem("× σ (1/e)", "sigma")
        self.hunger_a_mode.addItem("Fixed radius", "um")
        self.hunger_a_frac = QDoubleSpinBox()
        self.hunger_a_frac.setRange(0.05, 1.0)
        self.hunger_a_frac.setDecimals(2)
        self.hunger_a_frac.setSingleStep(0.05)
        self.hunger_a_frac.setPrefix("a = ")
        self.hunger_a_frac.setSuffix(" σ")
        self.hunger_a_frac.setKeyboardTracking(False)
        self.hunger_a_frac.setToolTip("Quadratic only: a ≤ 0.15 σ for ≤ 1 % bias. "
                                      "With quartic terms 0.3–0.5 σ is fine.")
        self.hunger_a_um = QDoubleSpinBox()
        self.hunger_a_um.setRange(0.1, 100)
        self.hunger_a_um.setDecimals(2)
        self.hunger_a_um.setPrefix("a = ")
        self.hunger_a_um.setSuffix(" µm")
        self.hunger_a_um.setKeyboardTracking(False)
        self.hunger_a_um.setToolTip("E.g. about the cavity mode radius on the mirror.")
        self.hunger_order = QSpinBox()
        self.hunger_order.setRange(4, 16)
        self.hunger_order.setToolTip("Polynomial order on the principal-axis cuts "
                                     "(default 10, as in Hunger et al.).")
        h_box = QGroupBox("3. 4th-order 2D fit  (central ROC)")
        h = QFormLayout(h_box)
        h.addRow(self.hunger)
        h.addRow(self.hunger_quartic)
        h.addRow("Window", self.hunger_a_mode)
        h.addRow("", self.hunger_a_frac)
        h.addRow("", self.hunger_a_um)
        h.addRow("Cut poly order", self.hunger_order)

        for w in (self.gauss_tilt, self.hunger, self.hunger_quartic):
            w.toggled.connect(self.analysis_settings_changed)
        for w in (self.quad_mode, self.hunger_a_mode):
            w.currentIndexChanged.connect(self.analysis_settings_changed)
        for w in (self.quad_fraction, self.quad_halfwidth, self.hunger_a_frac,
                  self.hunger_a_um, self.hunger_order):
            w.valueChanged.connect(self.analysis_settings_changed)
        return [help_lbl, g_box, q_box, h_box]

    def roc_settings(self) -> RocSettings:
        return RocSettings(gauss_tilt=self.gauss_tilt.isChecked(),
                           quad_mode=self.quad_mode.currentData(),
                           quad_fraction=self.quad_fraction.value() / 100,
                           quad_halfwidth=self.quad_halfwidth.value(),
                           map_level=self.map_level.currentText(),
                           hunger=self.hunger.isChecked(),
                           hunger_quartic=self.hunger_quartic.isChecked(),
                           hunger_a_mode=self.hunger_a_mode.currentData(),
                           hunger_a_frac=self.hunger_a_frac.value(),
                           hunger_a_um=self.hunger_a_um.value(),
                           hunger_poly_order=self.hunger_order.value())

    def restore_analysis_settings(self, s):
        self.gauss_tilt.setChecked(s.value("gauss_tilt", True, type=bool))
        self.quad_mode.setCurrentIndex(max(self.quad_mode.findData(s.value("quad_mode", "depth")), 0))
        self.quad_fraction.setValue(float(s.value("quad_fraction", 50)))
        self.quad_halfwidth.setValue(float(s.value("quad_halfwidth", 5.0)))
        self.hunger.setChecked(s.value("hunger", True, type=bool))
        self.hunger_quartic.setChecked(s.value("hunger_quartic", True, type=bool))
        self.hunger_a_mode.setCurrentIndex(
            max(self.hunger_a_mode.findData(s.value("hunger_a_mode", "sigma")), 0))
        self.hunger_a_frac.setValue(float(s.value("hunger_a_frac", 0.3)))
        self.hunger_a_um.setValue(float(s.value("hunger_a_um", 2.0)))
        self.hunger_order.setValue(int(s.value("hunger_order", 10)))

    def store_analysis_settings(self, s):
        s.setValue("gauss_tilt", self.gauss_tilt.isChecked())
        s.setValue("quad_mode", self.quad_mode.currentData())
        s.setValue("quad_fraction", self.quad_fraction.value())
        s.setValue("quad_halfwidth", self.quad_halfwidth.value())
        s.setValue("hunger", self.hunger.isChecked())
        s.setValue("hunger_quartic", self.hunger_quartic.isChecked())
        s.setValue("hunger_a_mode", self.hunger_a_mode.currentData())
        s.setValue("hunger_a_frac", self.hunger_a_frac.value())
        s.setValue("hunger_a_um", self.hunger_a_um.value())
        s.setValue("hunger_order", self.hunger_order.value())

    def update_analysis_widgets(self):
        depth = self.quad_mode.currentData() == "depth"
        self.quad_fraction.setEnabled(depth)
        self.quad_halfwidth.setEnabled(not depth)
        on = self.hunger.isChecked()
        frac = self.hunger_a_mode.currentData() == "sigma"
        for w in (self.hunger_quartic, self.hunger_a_mode, self.hunger_order):
            w.setEnabled(on)
        self.hunger_a_frac.setEnabled(on and frac)
        self.hunger_a_um.setEnabled(on and not frac)

    # ---------------------------------------------------------------- graphs
    def lower_heights(self, width):
        return [max(240, int(width * 0.48)), max(200, int(width * 0.36)),
                max(220, int(width * 0.42))]

    def make_lower_axes(self, fig, slots):
        self.ax_prof = fig.add_subplot(slots[0])
        self.ax_res = fig.add_subplot(slots[1], sharex=self.ax_prof)
        self.ax_local = fig.add_subplot(slots[2])

    def draw_lower(self, error=""):
        self.ax_prof.cla()
        self.ax_res.cla()
        self.ax_local.cla()
        meas = self.result
        self.ax_local.set_title("Local ROC along the principal axes (method 3)")
        if meas is None:
            self.ax_prof.set_title(error or "Click P1 and P2 across the depression", wrap=True)
            self.ax_prof.set_ylabel("Height [nm]")
            self.ax_res.set_ylabel("Profile − fit [nm]")
            self.ax_local.set_ylabel("Local ROC [µm]")
            for ax in (self.ax_prof, self.ax_res, self.ax_local):
                ax.grid(True, alpha=0.3)
            return
        draw_roc_axes(self.ax_prof, self.ax_res, meas, compact=True)
        self.ax_prof.set_title(f"Profile   L = {meas.length:.1f} µm   (radii in the legend)")
        if meas.hunger is not None:
            draw_local_roc_axes(self.ax_local, meas.hunger)
            self.ax_local.set_title("Local ROC along the principal axes (method 3)")
        else:
            msg = meas.errors.get("hunger", "Method 3 is switched off")
            self.ax_local.text(0.5, 0.5, msg, ha="center", va="center", wrap=True,
                               transform=self.ax_local.transAxes, color="gray")
            self.ax_local.set_xticks([])
            self.ax_local.set_yticks([])

    def map_extras(self, ax):
        h = getattr(self.result, "hunger", None)
        if h is None:
            return []
        arts = [ax.plot(h.x0, h.y0, "+", color="k", ms=10, mew=1.5)[0]]
        e = Ellipse((h.x0, h.y0), 2 * h.sigma_x, 2 * h.sigma_y, angle=h.theta_deg,
                    fill=False, ec="k", lw=0.8, ls=":")
        c = Circle((h.x0, h.y0), h.a_um, fill=False, ec="tab:orange", lw=1.2)
        arts += [ax.add_patch(e), ax.add_patch(c)]
        for cut, col in zip(h.cuts, CUT_COLORS):
            d = np.array([np.cos(np.radians(cut.angle_deg)), np.sin(np.radians(cut.angle_deg))])
            p, q = np.array([h.x0, h.y0]) + cut.x[0] * d, np.array([h.x0, h.y0]) + cut.x[-1] * d
            arts.append(ax.plot([p[0], q[0]], [p[1], q[1]], "-", color=col, lw=0.9)[0])
        return arts

    # ---------------------------------------------------------------- measuring / saving
    def compute(self):
        meas = measure_roc(self.z, self.hm.pixel_um, self.pts[0], self.pts[1],
                           self.roc_settings(), self.path)
        if not meas.fits:
            raise ValueError("\n".join(f"{m}: {e}" for m, e in meas.errors.items()))
        return meas

    def result_text(self):
        meas = self.result
        lines = roc_info_lines(meas, self.path.name)[1:]
        for f in meas.fits:
            for n in f.notes:
                lines += ["", f"WARNING ({f.label}): {n}"]
        return "\n".join(lines)

    def save_result(self):
        saved = save_roc(self.result, self.path)
        return (f"Saved as curvature line {saved.number:02d}:\n  {saved.profile_csv.name}\n"
                f"  {saved.report_png.name}\n  + {len(self.result.fits)} row(s) in "
                f"{saved.results_csv.name}")

    def load_saved_entries(self):
        entries = []
        for g in saved_rocs_for(self.path):
            row = g["row"]
            num = row["profile_csv"].rsplit("_roc", 1)[-1].replace(".csv", "")
            pts = saved_line_points(row)
            cells = []
            for m in ALL_METHODS:
                v = g["roc"].get(m, "")
                try:
                    cells.append(f"{float(v):.1f}")
                except ValueError:
                    cells.append(v)
            entries.append(SavedEntry(label=f"C{num}", p1=pts[0] if pts else None,
                                      p2=pts[1] if pts else None, cells=cells,
                                      tooltip=f"saved {row.get('time', '')}"))
        return entries
