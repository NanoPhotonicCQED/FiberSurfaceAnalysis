"""Shared base for windows that measure along a line on a height map
(2. line profile / roughness, 3. radius of curvature).

The base class provides: file list, scrollable figure (map on top + the
subclass's graphs below), clicking P1/P2, exact coordinates, map display
settings, result box, save button, table + map overlay of saved lines and
remembered settings. A subclass fills in the analysis through the hooks
marked "subclass hooks" below.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QEvent, QObject, QSettings, Qt
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QCheckBox,
                               QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
                               QGridLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
                               QPlainTextEdit, QPushButton, QScrollArea, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..analysis import LEVEL_MODES, level, roughness
from ..io.csv_map import find_heightmap_csvs, load_heightmap_csv
from ..models import HeightMap

COLORMAPS = ["jet", "viridis", "turbo", "inferno", "gray"]

# Smaller text for the plot inside the window: with Windows display scaling the
# default 10 pt text takes too much room. Saved report PNGs are not affected.
FIG_RC = {"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
          "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7}


def small_text():
    return matplotlib.rc_context(FIG_RC)


@dataclass
class SavedEntry:
    """One previously saved line, for the table and the map overlay."""
    label: str                    # e.g. "L01"
    p1: tuple[float, float] | None
    p2: tuple[float, float] | None
    cells: list[str]              # table cells after the label
    tooltip: str = ""


class _ScrollableCanvas(FigureCanvasQTAgg):
    """Canvas whose mouse wheel scrolls the page (matplotlib would otherwise
    swallow the wheel and the scroll area would not move)."""

    scroll_bar = None  # set to the scroll area's vertical scroll bar

    def wheelEvent(self, event):
        sb = self.scroll_bar
        if sb is None:
            event.ignore()
            return
        steps = event.angleDelta().y() / 120  # one notch = 120
        pixels = event.pixelDelta().y()       # touchpads report pixels
        sb.setValue(sb.value() - (pixels if pixels else int(steps * 3 * sb.singleStep())))
        event.accept()


class _WheelGuard(QObject):
    """Spin boxes and combo boxes ignore the mouse wheel unless they have focus,
    so scrolling the settings panel does not change values by accident."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            # scroll the panel around the widget instead
            p = obj.parentWidget()
            while p is not None and not isinstance(p, QScrollArea):
                p = p.parentWidget()
            if p is not None:
                sb = p.verticalScrollBar()
                pixels = event.pixelDelta().y()
                steps = event.angleDelta().y() / 120
                sb.setValue(sb.value() - (pixels if pixels else int(steps * 3 * sb.singleStep())))
            return True  # the widget itself never sees it
        return False


class _FitWidthScrollArea(QScrollArea):
    """Scroll area that calls on_resize() when its size changes."""

    def __init__(self, on_resize):
        super().__init__()
        self._on_resize = on_resize

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._on_resize()


class LineToolWindow(QMainWindow):
    # ---- set by subclasses -------------------------------------------------
    WINDOW_TITLE = "Fiber Data Analysis"
    SETTINGS_NAME = "LineTool"           # QSettings key
    SAVE_TEXT = "Save  (Ctrl+S)"
    SAVED_TITLE = "Saved for this file"
    SAVED_COLUMNS = ["Line"]             # first column = label
    OUTPUT_DIR = "line_profiles"         # opened by the "Open … folder" button
    MAP_LEVEL_TIP = ""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.WINDOW_TITLE)
        # open at a size that fits the screen (Windows scaling makes it smaller)
        avail = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, int(avail.width() * 0.95)), min(860, int(avail.height() * 0.9)))
        self.settings_store = QSettings("FiberDataAnalysis", self.SETTINGS_NAME)

        self.folder: Path | None = None
        self.files: list[Path] = []
        self.path: Path | None = None       # current height-map CSV
        self.hm: HeightMap | None = None
        self.z: np.ndarray | None = None    # levelled map
        self.pts: list[tuple[float, float]] = []
        self.result = None                  # subclass result object
        self.saved_current = False          # current result already saved
        self.overlay = []                   # matplotlib artists of points / line
        self.saved_overlay = []             # artists of previously saved lines
        self.saved_entries: list[SavedEntry] = []
        self._gs = None
        self.ax_map = None

        self._build_file_panel()
        self._build_plot()
        self._build_side_panel()

        # The settings panel scrolls when the window is too short for it, instead
        # of Qt squeezing its widgets on top of each other.
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.verticalScrollBar().setSingleStep(20)
        side_scroll.setWidget(self.side_panel)
        side_scroll.setMinimumWidth(self.side_panel.minimumSizeHint().width()
                                    + side_scroll.verticalScrollBar().sizeHint().width() + 4)
        self._wheel_guard = _WheelGuard(self)
        for w in self.side_panel.findChildren(QAbstractSpinBox) + \
                self.side_panel.findChildren(QComboBox):
            w.setFocusPolicy(Qt.StrongFocus)
            w.installEventFilter(self._wheel_guard)

        splitter = QSplitter()
        splitter.addWidget(self.file_panel)
        splitter.addWidget(self.plot_panel)
        splitter.addWidget(side_scroll)
        splitter.setSizes([230, 800, 330])
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)

        QShortcut(QKeySequence(QKeySequence.StandardKey.Save), self, activated=self.save)
        QShortcut(QKeySequence(Qt.Key.Key_PageDown), self, activated=lambda: self._step(1))
        QShortcut(QKeySequence(Qt.Key.Key_PageUp), self, activated=lambda: self._step(-1))

        self._draw_empty()
        self._restore_settings()  # may reopen the last file

    # ================================================================== subclass hooks
    def build_analysis_boxes(self) -> list[QWidget]:
        """Group boxes with the analysis settings (top of the right panel).
        Connect their signals to self.analysis_settings_changed."""
        return []

    def lower_heights(self, width: int) -> list[int]:
        """Pixel heights of the graphs under the map."""
        return []

    def make_lower_axes(self, fig, slots) -> None:
        """Create the graphs under the map in the gridspec slots."""

    def draw_lower(self, error: str = "") -> None:
        """Draw self.result (or an empty state / error) in the lower graphs."""

    def compute(self):
        """Measure the current line (self.pts on self.z). Raise ValueError if impossible."""
        raise NotImplementedError

    def result_text(self) -> str:
        return ""

    def save_result(self) -> str:
        """Save self.result; return a short message. Raise ValueError/OSError on failure."""
        raise NotImplementedError

    def load_saved_entries(self) -> list[SavedEntry]:
        return []

    def restore_analysis_settings(self, s: QSettings) -> None:
        pass

    def store_analysis_settings(self, s: QSettings) -> None:
        pass

    def update_analysis_widgets(self) -> None:
        """Enable / disable analysis widgets for the current settings and file."""

    def map_extras(self, ax) -> list:
        """Extra artists on the map for the current result (removed on redraw)."""
        return []

    # ================================================================== layout
    def _build_file_panel(self):
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Folder with height-map CSVs")
        self.folder_edit.editingFinished.connect(
            lambda: self.set_folder(self.folder_edit.text().strip()))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_folder)
        self.recursive = QCheckBox("Include sub-folders")
        self.recursive.toggled.connect(lambda _c: self.set_folder(self.folder_edit.text().strip()))

        self.file_list = QListWidget()
        self.file_list.currentRowChanged.connect(self._file_selected)
        prev_b = QPushButton("◀ Prev")
        prev_b.setToolTip("Previous file (Page Up)")
        prev_b.clicked.connect(lambda: self._step(-1))
        next_b = QPushButton("Next ▶")
        next_b.setToolTip("Next file (Page Down)")
        next_b.clicked.connect(lambda: self._step(1))
        self.file_info = QLabel("")
        self.file_info.setWordWrap(True)

        row = QHBoxLayout()
        row.addWidget(self.folder_edit)
        row.addWidget(browse)
        nav = QHBoxLayout()
        nav.addWidget(prev_b)
        nav.addWidget(next_b)

        self.file_panel = QWidget()
        lay = QVBoxLayout(self.file_panel)
        lay.addWidget(QLabel("<b>Height-map files</b>"))
        lay.addLayout(row)
        lay.addWidget(self.recursive)
        lay.addWidget(self.file_list, 1)
        lay.addLayout(nav)
        lay.addWidget(self.file_info)

    def _build_plot(self):
        """Map on top and the subclass's graphs below, stacked in one tall figure
        inside a scroll area. The figure is as wide as the visible area."""
        self.fig = Figure(figsize=(8, 12), layout="constrained")
        self.fig.get_layout_engine().set(w_pad=0.15, h_pad=0.12, hspace=0.06)
        self.canvas = _ScrollableCanvas(self.fig)
        self.canvas.setFocusPolicy(Qt.ClickFocus)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.map_aspect = 0.8  # height / width of the current map

        self.scroll = _FitWidthScrollArea(self._fit_canvas)
        self.scroll.setWidget(self.canvas)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.verticalScrollBar().setSingleStep(40)
        self.canvas.scroll_bar = self.scroll.verticalScrollBar()

        hint = QLabel("Left click on the map: P1, then P2 → measured (scroll down for the "
                      "graphs).   Right click: clear.   Clicks are ignored while zoom / pan is on.")
        hint.setStyleSheet("color: gray;")
        hint.setWordWrap(True)

        self.plot_panel = QWidget()
        lay = QVBoxLayout(self.plot_panel)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.toolbar)
        lay.addWidget(self.scroll, 1)
        lay.addWidget(hint)

    def _plot_heights(self, width: int) -> list[int]:
        map_h = int(width * 0.82 * self.map_aspect) + 70  # image + title / axis labels
        return [map_h] + self.lower_heights(width)

    def _fit_canvas(self):
        """Make the canvas as wide as the scroll area and tall enough for all graphs."""
        width = self.scroll.viewport().width()
        if width < 50:
            return
        heights = self._plot_heights(width)
        self.canvas.setFixedSize(width, sum(heights))
        if self._gs is not None:
            self._gs.set_height_ratios(heights)
            self.canvas.draw_idle()

    def _build_side_panel(self):
        # --- map ------------------------------------------------------------------
        self.map_level = QComboBox()
        self.map_level.addItems(LEVEL_MODES)
        self.map_level.setToolTip(self.MAP_LEVEL_TIP)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        self.show_saved = QCheckBox("Show saved lines on the map")
        map_box = QGroupBox("Map display")
        m = QFormLayout(map_box)
        m.addRow("Remove", self.map_level)
        m.addRow("Colormap", self.cmap)
        m.addRow(self.show_saved)

        # --- exact coordinates ---------------------------------------------------
        self.coord = {}
        grid = QGridLayout()
        self.unit_label = QLabel("µm")
        grid.addWidget(QLabel("X"), 0, 1, alignment=Qt.AlignCenter)
        grid.addWidget(QLabel("Y"), 0, 2, alignment=Qt.AlignCenter)
        for r, p in enumerate(("P1", "P2"), start=1):
            grid.addWidget(QLabel(p), r, 0)
            for c, axis in enumerate(("x", "y"), start=1):
                sb = QDoubleSpinBox()
                sb.setDecimals(3)
                sb.setRange(0, 1e6)
                sb.setKeyboardTracking(False)
                grid.addWidget(sb, r, c)
                self.coord[p + axis] = sb
        grid.addWidget(self.unit_label, 1, 3)
        measure_b = QPushButton("Measure these points")
        measure_b.clicked.connect(self._measure_from_coords)
        line_box = QGroupBox("Line (click on the map or type)")
        lv = QVBoxLayout(line_box)
        lv.addLayout(grid)
        lv.addWidget(measure_b)

        # --- result + save -------------------------------------------------------
        self.result_box = QPlainTextEdit()
        self.result_box.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.result_box.setFont(mono)
        self.result_box.setMinimumHeight(190)
        self.save_btn = QPushButton(self.SAVE_TEXT)
        self.save_btn.setEnabled(False)
        self.save_btn.setMinimumHeight(34)
        self.save_btn.clicked.connect(self.save)

        # --- lines already saved for this file -----------------------------------
        self.saved_table = QTableWidget(0, len(self.SAVED_COLUMNS))
        self.saved_table.setHorizontalHeaderLabels(self.SAVED_COLUMNS)
        self.saved_table.verticalHeader().setVisible(False)
        self.saved_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.saved_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.saved_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.saved_table.setToolTip("Double-click a line to measure it again with the "
                                    "current settings")
        self.saved_table.cellDoubleClicked.connect(self._reload_saved_line)
        self.saved_table.setMinimumHeight(120)
        open_folder = QPushButton(f"Open {self.OUTPUT_DIR} folder")
        open_folder.clicked.connect(self._open_output_folder)

        self.side_panel = QWidget()
        lay = QVBoxLayout(self.side_panel)
        for box in self.build_analysis_boxes():
            lay.addWidget(box)
        lay.addWidget(map_box)
        lay.addWidget(line_box)
        lay.addWidget(QLabel("<b>Result</b>"))
        lay.addWidget(self.result_box, 1)
        lay.addWidget(self.save_btn)
        lay.addWidget(QLabel(f"<b>{self.SAVED_TITLE}</b>"))
        lay.addWidget(self.saved_table, 1)
        lay.addWidget(open_folder)

        self.map_level.currentIndexChanged.connect(self._map_settings_changed)
        self.cmap.currentIndexChanged.connect(self._map_settings_changed)
        self.show_saved.toggled.connect(self._map_settings_changed)

    # ================================================================== settings
    def _restore_settings(self):
        s = self.settings_store
        self.restore_analysis_settings(s)
        self.map_level.setCurrentText(s.value("map_level", "plane"))
        self.cmap.setCurrentText(s.value("cmap", "jet"))
        self.show_saved.setChecked(s.value("show_saved", True, type=bool))
        self.recursive.blockSignals(True)
        self.recursive.setChecked(s.value("recursive", True, type=bool))
        self.recursive.blockSignals(False)
        self.update_analysis_widgets()
        folder = s.value("folder", "")
        if folder and Path(folder).is_dir():
            self.set_folder(folder, select=s.value("file", ""))

    def _save_settings(self):
        s = self.settings_store
        self.store_analysis_settings(s)
        s.setValue("map_level", self.map_level.currentText())
        s.setValue("cmap", self.cmap.currentText())
        s.setValue("show_saved", self.show_saved.isChecked())
        s.setValue("recursive", self.recursive.isChecked())
        s.setValue("folder", str(self.folder) if self.folder else "")
        s.setValue("file", str(self.path) if self.path else "")

    def analysis_settings_changed(self, *_):
        self.update_analysis_widgets()
        if len(self.pts) == 2:
            self.measure()

    def _map_settings_changed(self, *_):
        if self.hm is None:
            return
        self.z = level(self.hm.height_nm, self.map_level.currentText())
        self._draw_map()
        if len(self.pts) == 2:
            self.measure()

    # ================================================================== files
    def _browse_folder(self):
        start = self.folder_edit.text() or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Folder with height-map CSVs", start)
        if folder:
            self.set_folder(folder)

    def set_folder(self, folder, select: str = ""):
        if not folder or not Path(folder).is_dir():
            return
        self.folder = Path(folder)
        self.folder_edit.setText(str(self.folder))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.files = find_heightmap_csvs(self.folder, self.recursive.isChecked())
        finally:
            QApplication.restoreOverrideCursor()
        self.file_list.blockSignals(True)
        self.file_list.clear()
        for p in self.files:
            item = QListWidgetItem(str(p.relative_to(self.folder)))
            item.setToolTip(str(p))
            self.file_list.addItem(item)
        self.file_list.blockSignals(False)
        if not self.files:
            self.file_info.setText("No height-map CSVs here. Convert .dat / .vk7 files "
                                   "with window 1 first.")
            return
        self.file_info.setText(f"{len(self.files)} height-map file(s)")
        row = 0
        if select:
            keys = [str(p) for p in self.files]
            row = keys.index(select) if select in keys else 0
        self.file_list.setCurrentRow(row)

    def _step(self, d):
        if self.files:
            row = min(max(self.file_list.currentRow() + d, 0), len(self.files) - 1)
            self.file_list.setCurrentRow(row)

    def _file_selected(self, row):
        if 0 <= row < len(self.files):
            self.open_file(self.files[row])

    def open_file(self, path: Path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            hm = load_heightmap_csv(path)
        except Exception as e:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Open file", f"Could not read {path.name}:\n{e}")
            return
        QApplication.restoreOverrideCursor()
        self.path, self.hm = path, hm
        self.z = level(hm.height_nm, self.map_level.currentText())
        self.pts, self.result = [], None
        self.unit_label.setText("µm" if hm.pixel_um else "px")
        h, w = hm.height_nm.shape
        px = hm.pixel_um or 1.0
        for k, sb in self.coord.items():
            sb.setRange(0, (w if k.endswith("x") else h) * px)
        self.update_analysis_widgets()
        self.file_info.setText(f"{path.name}\n{hm.instrument}, {hm.summary()}")
        self.setWindowTitle(f"{self.WINDOW_TITLE} — {path.name}")
        self._draw_map()
        self.result_box.setPlainText("Click two points on the height map.")
        self.save_btn.setEnabled(False)
        self._refresh_saved()

    # ================================================================== drawing
    def _draw_empty(self):
        self._gs = None
        self.ax_map = None
        self.fig.clear()
        ax = self.fig.add_subplot()
        ax.axis("off")
        ax.text(0.5, 0.5, "Choose a folder with height-map CSVs (left)", ha="center",
                va="center", fontsize=12, color="gray")
        self.canvas.draw_idle()

    def _draw_map(self):
        """Rebuild the whole figure for the current file and settings."""
        h, w = self.hm.height_nm.shape
        self.map_aspect = h / w
        self._gs = None
        self._fit_canvas()
        with small_text():
            self.fig.clear()
            heights = self._plot_heights(max(self.canvas.width(), 300))
            gs = self._gs = self.fig.add_gridspec(len(heights), 1, height_ratios=heights)
            self.ax_map = self.fig.add_subplot(gs[0])
            self.make_lower_axes(self.fig, [gs[i] for i in range(1, len(heights))])
            self.overlay, self.saved_overlay = [], []

            z = self.z
            px = self.hm.pixel_um or 1.0
            unit = "µm" if self.hm.pixel_um else "px"
            if np.isfinite(z).any():
                vmin, vmax = np.nanpercentile(z, [0.5, 99.5])
            else:
                vmin, vmax = 0, 1
            im = self.ax_map.imshow(z, cmap=self.cmap.currentText(), vmin=vmin, vmax=vmax,
                                    origin="upper", extent=[0, w * px, h * px, 0],
                                    interpolation="nearest")
            # colorbar in an inset: it follows the map's real (aspect-corrected) height
            cax = self.ax_map.inset_axes([1.02, 0, 0.03, 1])
            self.fig.colorbar(im, cax=cax, label="Height [nm]")
            self.ax_map.set_xlabel(f"X [{unit}]")
            self.ax_map.set_ylabel(f"Y [{unit}]")
            s = roughness(z)
            area = f"\nSa = {s['Ra']:.2f} nm, Sq = {s['Rq']:.2f} nm" if s else ""
            self.ax_map.set_title(f"{self.path.name}  ({self.map_level.currentText()} removed)"
                                  + area)
            self._draw_saved_lines()
            self._draw_overlay()
            self.draw_lower()
        self.canvas.draw_idle()

    def _draw_saved_lines(self):
        for a in self.saved_overlay:
            a.remove()
        self.saved_overlay = []
        if not self.show_saved.isChecked() or self.ax_map is None:
            return
        with small_text():
            for e in self.saved_entries:
                if e.p1 is None:
                    continue
                (x1, y1), (x2, y2) = e.p1, e.p2
                ln, = self.ax_map.plot([x1, x2], [y1, y2], "--", color="0.15", lw=1.0)
                t = self.ax_map.annotate(e.label, (x2, y2), xytext=(4, -4),
                                         textcoords="offset points", color="0.15", fontsize=8)
                self.saved_overlay += [ln, t]

    def _draw_overlay(self):
        for a in self.overlay:
            a.remove()
        self.overlay = []
        if self.ax_map is None:
            return
        with small_text():
            for i, pt in enumerate(self.pts, start=1):
                m, = self.ax_map.plot(*pt, "o", ms=7, mfc="white", mec="black")
                t = self.ax_map.annotate(f"P{i}", pt, xytext=(6, 6), textcoords="offset points",
                                         color="white", fontweight="bold")
                self.overlay += [m, t]
            if len(self.pts) == 2:
                (x1, y1), (x2, y2) = self.pts
                ln, = self.ax_map.plot([x1, x2], [y1, y2], "w-", lw=1.5)
                self.overlay.append(ln)
            if self.result is not None:
                self.overlay += self.map_extras(self.ax_map)

    def _redraw_lower(self, error: str = ""):
        with small_text():
            self.draw_lower(error)

    # ================================================================== measuring
    def _on_click(self, event):
        if self.hm is None or event.inaxes is not self.ax_map:
            return
        if self.toolbar.mode:
            return  # zoom / pan active
        if event.button == 3:
            self.clear_line()
        elif event.button == 1:
            if len(self.pts) == 2:
                self.pts = []
                self.result = None
            self.pts.append((float(event.xdata), float(event.ydata)))
            self._sync_coords()
            if len(self.pts) == 2:
                self.measure()
            else:
                self._draw_overlay()
                self._redraw_lower()
                self.result_box.setPlainText("P1 set — click P2.")
                self.save_btn.setEnabled(False)
                self.canvas.draw_idle()

    def clear_line(self):
        self.pts, self.result = [], None
        self._draw_overlay()
        self._redraw_lower()
        self.result_box.setPlainText("Click two points on the height map.")
        self.save_btn.setEnabled(False)
        self.canvas.draw_idle()

    def _sync_coords(self):
        for i, pt in enumerate(self.pts, start=1):
            for axis, val in zip("xy", pt):
                sb = self.coord[f"P{i}{axis}"]
                sb.blockSignals(True)
                sb.setValue(val)
                sb.blockSignals(False)

    def _measure_from_coords(self):
        if self.hm is None:
            return
        c = self.coord
        self.pts = [(c["P1x"].value(), c["P1y"].value()), (c["P2x"].value(), c["P2y"].value())]
        if self.pts[0] == self.pts[1]:
            self.result_box.setPlainText("P1 and P2 are the same point.")
            return
        self.measure()

    def measure(self):
        """Measure the line between the two current points and update everything."""
        error = ""
        try:
            self.result = self.compute()
        except ValueError as e:
            self.result, error = None, str(e)
        self.saved_current = False
        self._draw_overlay()
        self._redraw_lower(error)
        self.canvas.draw_idle()
        if self.result is None:
            self.result_box.setPlainText(f"Cannot measure this line:\n{error}")
            self.save_btn.setEnabled(False)
            return
        self.result_box.setPlainText(self.result_text())
        self.save_btn.setEnabled(True)

    # ================================================================== saving
    def save(self):
        if self.result is None or self.path is None:
            return
        if self.saved_current:
            QMessageBox.information(self, "Save", "This line is already saved.")
            return
        try:
            msg = self.save_result()
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Save", str(e))
            return
        self.saved_current = True
        self.save_btn.setEnabled(False)
        self.result_box.appendPlainText("\n" + msg)
        self.statusBar().showMessage(msg.splitlines()[0], 8000)
        self._refresh_saved()

    def _refresh_saved(self):
        self.saved_entries = self.load_saved_entries() if self.path else []
        self.saved_table.setRowCount(len(self.saved_entries))
        for r, e in enumerate(self.saved_entries):
            for c, v in enumerate([e.label] + e.cells):
                item = QTableWidgetItem(v)
                item.setToolTip(e.tooltip)
                self.saved_table.setItem(r, c, item)
        if self.ax_map is not None:
            self._draw_saved_lines()
            self.canvas.draw_idle()

    def _reload_saved_line(self, row, _col):
        e = self.saved_entries[row]
        if e.p1 is None or self.hm is None:
            return
        self.pts = [e.p1, e.p2]
        self._sync_coords()
        self.measure()

    def _open_output_folder(self):
        if self.path is None:
            return
        d = self.path.parent / self.OUTPUT_DIR
        if d.is_dir():
            os.startfile(d)
        else:
            QMessageBox.information(self, self.OUTPUT_DIR, "Nothing saved for this folder yet.")

    def closeEvent(self, event):
        self._save_settings()
        super().closeEvent(event)
