"""Window 2: line profile and roughness on height-map CSVs."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QSpinBox

from ..analysis import FIT_METHODS, LineSettings, measure_line
from ..plotting import draw_profile_axes
from ..results import save_line, saved_line_points, saved_lines_for
from .line_tool import LineToolWindow, SavedEntry

FIT_LABELS = {"pchip": "pchip (MATLAB)", "makima": "makima (MATLAB)",
              "spline": "spline (MATLAB)", "poly": "polynomial", "none": "none"}


class ProfileWindow(LineToolWindow):
    WINDOW_TITLE = "Fiber Data Analysis — 2. Line profile"
    SETTINGS_NAME = "LineProfile"
    SAVE_TEXT = "Save line  (Ctrl+S)"
    SAVED_TITLE = "Saved lines for this file"
    SAVED_COLUMNS = ["Line", "Length", "Rq", "Ra", "PV"]
    OUTPUT_DIR = "line_profiles"
    MAP_LEVEL_TIP = ("Removed from the map before the line is taken.\n"
                     "Polynomial / spline fits: no effect on Rq/Ra/PV.\n"
                     "pchip / makima: CHANGES Rq/Ra/PV (median ~9 % / ~3 %).\n"
                     "Keep 'plane' (default, as in line_analysis.ipynb) for every sample.")

    # ---------------------------------------------------------------- settings
    def build_analysis_boxes(self):
        self.method = QComboBox()
        for m in FIT_METHODS:
            self.method.addItem(FIT_LABELS[m], m)
        self.poly_order = QSpinBox()
        self.poly_order.setRange(1, 12)
        self.knot_spacing = QDoubleSpinBox()
        self.knot_spacing.setRange(0.01, 10000)
        self.knot_spacing.setDecimals(2)
        self.knot_spacing.setSingleStep(0.5)
        self.knot_spacing.setKeyboardTracking(False)
        self.knot_spacing.setToolTip(
            "Distance between knots along the line. Must be much shorter than the line "
            "and the shapes to remove (a 15 µm crater needs ~2 µm). Too small and the fit "
            "eats the roughness. Keep the same value for samples you compare.")
        box = QGroupBox("Form removal (fitted to the line)")
        f = QFormLayout(box)
        f.addRow("Method", self.method)
        f.addRow("Poly order", self.poly_order)
        f.addRow("Knot spacing", self.knot_spacing)
        self.method.currentIndexChanged.connect(self.analysis_settings_changed)
        self.poly_order.valueChanged.connect(self.analysis_settings_changed)
        self.knot_spacing.valueChanged.connect(self.analysis_settings_changed)
        return [box]

    def line_settings(self) -> LineSettings:
        return LineSettings(fit_method=self.method.currentData(),
                            poly_order=self.poly_order.value(),
                            knot_spacing=self.knot_spacing.value(),
                            map_level=self.map_level.currentText())

    def restore_analysis_settings(self, s):
        self.method.setCurrentIndex(max(self.method.findData(s.value("method", "pchip")), 0))
        self.poly_order.setValue(int(s.value("poly_order", 4)))
        self.knot_spacing.setValue(float(s.value("knot_spacing", 1.0)))

    def store_analysis_settings(self, s):
        s.setValue("method", self.method.currentData())
        s.setValue("poly_order", self.poly_order.value())
        s.setValue("knot_spacing", self.knot_spacing.value())

    def update_analysis_widgets(self):
        m = self.method.currentData()
        self.poly_order.setEnabled(m == "poly")
        self.knot_spacing.setEnabled(m in ("pchip", "makima", "spline"))
        unit = "µm" if (self.hm is None or self.hm.pixel_um) else "px"
        self.knot_spacing.setSuffix(f" {unit}")

    # ---------------------------------------------------------------- graphs
    def lower_heights(self, width):
        h = max(220, int(width * 0.42))
        return [h, h]

    def make_lower_axes(self, fig, slots):
        self.ax_prof = fig.add_subplot(slots[0])
        self.ax_res = fig.add_subplot(slots[1], sharex=self.ax_prof)

    def draw_lower(self, error=""):
        self.ax_prof.cla()
        self.ax_res.cla()
        res = self.result
        if res is None:
            self.ax_prof.set_title(error or "Click P1 and P2 on the map", wrap=True)
            self.ax_prof.set_ylabel("Height [nm]")
            self.ax_res.set_ylabel("Roughness [nm]")
            for ax in (self.ax_prof, self.ax_res):
                ax.grid(True, alpha=0.3)
            return
        draw_profile_axes(self.ax_prof, self.ax_res, res, compact=True)
        self.ax_prof.set_title(f"Profile   L = {res.length:.1f} {res.unit}   ({res.fit_txt})")

    # ---------------------------------------------------------------- measuring / saving
    def compute(self):
        return measure_line(self.z, self.hm.pixel_um, self.pts[0], self.pts[1],
                            self.line_settings(), self.path)

    def result_text(self):
        text = self.result.info_lines(self.path.name)[1:]  # file name is in the title
        for w in self.result.warnings:
            text += ["", "WARNING: " + w]
        return "\n".join(text)

    def save_result(self):
        saved = save_line(self.result, self.path)
        return (f"Saved as line {saved.number:02d}:\n  {saved.profile_csv.name}\n"
                f"  {saved.report_png.name}\n  + row in {saved.results_csv.name}")

    def load_saved_entries(self):
        entries = []
        for row in saved_lines_for(self.path):
            num = row.get("profile_csv", "").rsplit("_line", 1)[-1].replace(".csv", "")
            pts = saved_line_points(row)
            length = next((v for k, v in row.items() if k and k.startswith("length")), "")
            entries.append(SavedEntry(
                label=f"L{num}", p1=pts[0] if pts else None, p2=pts[1] if pts else None,
                cells=[length, row.get("Rq_nm", ""), row.get("Ra_nm", ""), row.get("PV_nm", "")],
                tooltip=f"{row.get('fit_method', '')} — saved {row.get('time', '')}"))
        return entries
