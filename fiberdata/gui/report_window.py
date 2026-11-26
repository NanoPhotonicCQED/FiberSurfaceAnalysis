"""Window 4: PDF reports (A4 landscape) from the saved results of windows 2 and 3."""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressDialog,
                               QPushButton, QRadioButton, QScrollArea, QSplitter, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout, QWidget)

from ..analysis import LEVEL_MODES
from ..io.csv_map import find_heightmap_csvs
from ..report import ReportOptions, comparison_pages, free_path, save_pdf, single_fiber_pages
from ..report_data import line_label, load_sample, roc_label, saved_summary
from .line_tool import COLORMAPS

KIND_ROLE = Qt.UserRole          # "file" / "line" / "roc"
DATA_ROLE = Qt.UserRole + 1      # path (file) or label (line / roc)


class ReportWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fiber Data Analysis — 4. Reports")
        avail = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, int(avail.width() * 0.95)), min(860, int(avail.height() * 0.9)))
        self.settings = QSettings("FiberDataAnalysis", "Report")
        self.folder: Path | None = None
        self.last_pdfs: list[Path] = []

        # ---- files and lines ---------------------------------------------------
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Folder with height-map CSVs and saved results")
        self.folder_edit.editingFinished.connect(lambda: self.set_folder(self.folder_edit.text()))
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse)
        self.recursive = QCheckBox("Include sub-folders")
        self.recursive.toggled.connect(
            lambda _c: self.set_folder(self.folder_edit.text(), force=True))
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["File / saved line", "Values"])
        self.tree.setColumnWidth(0, 230)
        self.tree.itemChanged.connect(lambda *_: self._update_count())
        all_b, none_b = QPushButton("Tick all"), QPushButton("Untick all")
        all_b.clicked.connect(lambda: self._tick_all(True))
        none_b.clicked.connect(lambda: self._tick_all(False))
        self.count_lbl = QLabel("")
        self.count_lbl.setWordWrap(True)

        frow = QHBoxLayout()
        frow.addWidget(self.folder_edit)
        frow.addWidget(browse)
        refresh_b = QPushButton("Refresh")
        refresh_b.setToolTip("Reload the saved lines (e.g. after saving more in window 2 or 3)")
        refresh_b.clicked.connect(lambda: self.set_folder(self.folder_edit.text(), force=True))
        brow = QHBoxLayout()
        brow.addWidget(all_b)
        brow.addWidget(none_b)
        brow.addWidget(refresh_b)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addWidget(QLabel("<b>Samples and saved lines</b>  (only files with saved results)"))
        ll.addLayout(frow)
        ll.addWidget(self.recursive)
        ll.addWidget(self.tree, 1)
        ll.addLayout(brow)
        ll.addWidget(self.count_lbl)

        # ---- options -------------------------------------------------------------
        self.single = QRadioButton("Single fiber — one PDF per ticked file:\n"
                                   "every graph and value of windows 1–3")
        self.compare = QRadioButton("Comparison — one PDF for all ticked files:\n"
                                    "graphs side by side per type + tables with mean ± SD")
        grp = QButtonGroup(self)
        grp.addButton(self.single)
        grp.addButton(self.compare)
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Comparison report")
        self.level = QComboBox()
        self.level.addItems(LEVEL_MODES)
        self.cmap = QComboBox()
        self.cmap.addItems(COLORMAPS)
        self.shared = QCheckBox("Same axis / colour scales in every panel")
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("default: <folder>\\reports")
        out_b = QPushButton("…")
        out_b.setMaximumWidth(30)
        out_b.clicked.connect(self._browse_out)
        orow = QHBoxLayout()
        orow.addWidget(self.out_edit)
        orow.addWidget(out_b)

        type_box = QGroupBox("Report type (A4 landscape PDF)")
        tl = QVBoxLayout(type_box)
        tl.addWidget(self.single)
        tl.addWidget(self.compare)
        opt_box = QGroupBox("Options")
        of = QFormLayout(opt_box)
        of.addRow("Title", self.title_edit)
        of.addRow("Map: remove", self.level)
        of.addRow("Colormap", self.cmap)
        of.addRow(self.shared)
        of.addRow("Save to", orow)

        self.create_btn = QPushButton("Create PDF report")
        self.create_btn.setMinimumHeight(36)
        self.create_btn.clicked.connect(self.create)
        self.open_btn = QPushButton("Open PDF")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open_pdf)
        open_dir = QPushButton("Open folder")
        open_dir.clicked.connect(self._open_dir)
        b2 = QHBoxLayout()
        b2.addWidget(self.open_btn)
        b2.addWidget(open_dir)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

        mid = QWidget()
        ml = QVBoxLayout(mid)
        ml.addWidget(type_box)
        ml.addWidget(opt_box)
        ml.addWidget(self.create_btn)
        ml.addLayout(b2)
        ml.addWidget(QLabel("<b>Log</b>"))
        ml.addWidget(self.log, 1)

        # ---- preview ---------------------------------------------------------------
        self.preview_box = QWidget()
        self.preview_lay = QVBoxLayout(self.preview_box)
        self.preview_lay.addWidget(QLabel("The pages of the last report are shown here."))
        self.preview_lay.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.preview_box)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QLabel("<b>Preview</b>"))
        rl.addWidget(scroll, 1)
        self.preview_scroll = scroll

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(mid)
        split.addWidget(right)
        split.setSizes([330, 300, 750])
        split.setStretchFactor(2, 1)
        self.setCentralWidget(split)

        self.single.toggled.connect(self._update_options)
        self._restore()

    # ------------------------------------------------------------------ settings
    def _restore(self):
        s = self.settings
        (self.compare if s.value("type", "single") == "compare" else self.single).setChecked(True)
        self.title_edit.setText(s.value("title", ""))
        self.level.setCurrentText(s.value("level", "plane"))
        self.cmap.setCurrentText(s.value("cmap", "jet"))
        self.shared.setChecked(s.value("shared", True, type=bool))
        self.out_edit.setText(s.value("out", ""))
        self.recursive.blockSignals(True)
        self.recursive.setChecked(s.value("recursive", True, type=bool))
        self.recursive.blockSignals(False)
        self._update_options()
        folder = s.value("folder", "")
        if folder and Path(folder).is_dir():
            self.set_folder(folder)

    def _store(self):
        s = self.settings
        s.setValue("type", "compare" if self.compare.isChecked() else "single")
        s.setValue("title", self.title_edit.text())
        s.setValue("level", self.level.currentText())
        s.setValue("cmap", self.cmap.currentText())
        s.setValue("shared", self.shared.isChecked())
        s.setValue("out", self.out_edit.text())
        s.setValue("recursive", self.recursive.isChecked())
        s.setValue("folder", str(self.folder) if self.folder else "")

    def _update_options(self, *_):
        comp = self.compare.isChecked()
        self.title_edit.setEnabled(comp)
        self.shared.setEnabled(comp)
        self._update_count()

    def closeEvent(self, e):
        self._store()
        super().closeEvent(e)

    # ------------------------------------------------------------------ files
    def _browse(self):
        f = QFileDialog.getExistingDirectory(self, "Folder with height-map CSVs",
                                             self.folder_edit.text() or str(Path.home()))
        if f:
            self.set_folder(f, force=True)

    def _browse_out(self):
        f = QFileDialog.getExistingDirectory(self, "Save reports to",
                                             self.out_edit.text() or self.folder_edit.text())
        if f:
            self.out_edit.setText(str(Path(f)))

    def set_folder(self, folder, force=False):
        """Fill the tree. Unless force=True, does nothing when the folder is unchanged:
        the folder box emits editingFinished whenever it loses focus (e.g. when the
        progress dialog opens), and reloading would reset the user's ticks."""
        folder = (folder or "").strip()
        if not folder or not Path(folder).is_dir():
            return
        if not force and self.folder is not None and Path(folder) == self.folder                 and self.tree.topLevelItemCount():
            return
        self.folder = Path(folder)
        self.folder_edit.setText(str(self.folder))
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.tree.blockSignals(True)
        self.tree.clear()
        try:
            for path in find_heightmap_csvs(self.folder, self.recursive.isChecked()):
                lines, rocs = saved_summary(path)
                if not lines and not rocs:
                    continue
                top = QTreeWidgetItem([str(path.relative_to(self.folder)),
                                       f"{len(lines)} roughness, {len(rocs)} curvature"])
                top.setData(0, KIND_ROLE, "file")
                top.setData(0, DATA_ROLE, str(path))
                top.setFlags(top.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
                top.setCheckState(0, Qt.Checked)
                for row in lines:
                    it = QTreeWidgetItem([line_label(row),
                                          f"Rq {row.get('Rq_nm', '')} nm · {row.get('fit_method', '')}"])
                    it.setData(0, KIND_ROLE, "line")
                    it.setData(0, DATA_ROLE, line_label(row))
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(0, Qt.Checked)
                    top.addChild(it)
                for prof, rows in rocs.items():
                    vals = " · ".join(f"{m[:1].upper()} {float(r['roc_um']):.1f}"
                                      for m, r in rows.items())
                    it = QTreeWidgetItem([roc_label(prof), f"R {vals} µm"])
                    it.setData(0, KIND_ROLE, "roc")
                    it.setData(0, DATA_ROLE, roc_label(prof))
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(0, Qt.Checked)
                    top.addChild(it)
                self.tree.addTopLevelItem(top)
                top.setExpanded(True)
        finally:
            self.tree.blockSignals(False)
            QApplication.restoreOverrideCursor()
        if self.tree.topLevelItemCount() == 0:
            self.count_lbl.setText("No saved lines in this folder. Save lines in window 2 "
                                   "(roughness) or 3 (curvature) first.")
        else:
            self._update_count()

    def _tick_all(self, on):
        for i in range(self.tree.topLevelItemCount()):
            self.tree.topLevelItem(i).setCheckState(0, Qt.Checked if on else Qt.Unchecked)

    def selection(self) -> list[tuple[Path, set, set]]:
        """[(map csv, ticked line labels, ticked curvature labels)] for ticked files."""
        out = []
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top.checkState(0) == Qt.Unchecked:
                continue
            lines, rocs = set(), set()
            for j in range(top.childCount()):
                ch = top.child(j)
                if ch.checkState(0) == Qt.Checked:
                    (lines if ch.data(0, KIND_ROLE) == "line" else rocs).add(ch.data(0, DATA_ROLE))
            out.append((Path(top.data(0, DATA_ROLE)), lines, rocs))
        return out

    def _update_count(self):
        sel = self.selection() if hasattr(self, "tree") else []
        n_l = sum(len(l) for _, l, _ in sel)
        n_c = sum(len(c) for _, _, c in sel)
        what = (f"{len(sel)} PDF(s), one per file" if self.single.isChecked()
                else "1 PDF comparing them")
        self.count_lbl.setText(f"Ticked: {len(sel)} file(s), {n_l} roughness and {n_c} "
                               f"curvature line(s) → {what}")

    # ------------------------------------------------------------------ create
    def _out_dir(self) -> Path:
        t = self.out_edit.text().strip()
        return Path(t) if t else (self.folder or Path.home()) / "reports"

    def create(self):
        sel = self.selection()
        if not sel:
            QMessageBox.information(self, "Report", "Tick at least one file.")
            return
        self._store()
        opts = ReportOptions(cmap=self.cmap.currentText(), shared_scales=self.shared.isChecked(),
                             title=self.title_edit.text().strip() or "Comparison report")
        out_dir = self._out_dir()
        steps = len(sel) + 2
        prog = QProgressDialog("Loading saved results…", "Cancel", 0, steps, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        prog.setValue(0)
        samples = []
        try:
            for k, (path, lines, rocs) in enumerate(sel):
                prog.setLabelText(f"Loading {path.name} (refitting the 2-D curvature)…")
                QApplication.processEvents()
                if prog.wasCanceled():
                    return
                samples.append(load_sample(path, self.level.currentText(), lines, rocs))
                prog.setValue(k + 1)
            prog.setLabelText("Drawing pages…")
            QApplication.processEvents()
            stamp = datetime.now().strftime("%Y%m%d-%H%M")
            made = []  # (pdf path, pages)
            if self.single.isChecked():
                for s in samples:
                    pages = single_fiber_pages(s, opts)
                    pdf = save_pdf(pages, free_path(out_dir / f"{s.name}_report_{stamp}.pdf"),
                                   f"Fiber report {s.name}")
                    made.append((pdf, pages))
            else:
                pages = comparison_pages(samples, opts)
                name = "".join(c if c.isalnum() or c in "-_" else "_" for c in opts.title)
                pdf = save_pdf(pages, free_path(out_dir / f"{name}_{stamp}.pdf"), opts.title)
                made.append((pdf, pages))
            prog.setValue(steps - 1)
            prog.setLabelText("Preview…")
            QApplication.processEvents()
            self._show_preview(made)
        except Exception as e:  # report every problem instead of crashing the app
            QMessageBox.warning(self, "Report", f"Could not create the report:\n{e}")
            self.log.appendPlainText(f"FAILED: {e}")
            return
        finally:
            prog.setValue(steps)
        self.last_pdfs = [p for p, _ in made]
        self.open_btn.setEnabled(True)
        for p, pages in made:
            self.log.appendPlainText(f"Saved {p}  ({len(pages)} page(s))")
        self.statusBar().showMessage(f"Saved {len(made)} PDF(s) to {out_dir}", 10000)

    def _show_preview(self, made):
        while self.preview_lay.count():
            w = self.preview_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        width = max(self.preview_scroll.viewport().width() - 30, 400)
        for pdf, pages in made:
            hdr = QLabel(f"<b>{pdf.name}</b>")
            self.preview_lay.addWidget(hdr)
            for fig in pages:
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=80)
                pix = QPixmap()
                pix.loadFromData(buf.getvalue())
                lbl = QLabel()
                lbl.setPixmap(pix.scaledToWidth(width, Qt.SmoothTransformation))
                lbl.setStyleSheet("border: 1px solid #999; background: white;")
                self.preview_lay.addWidget(lbl)
        self.preview_lay.addStretch()

    def _open_pdf(self):
        for p in self.last_pdfs[:5]:
            if p.exists():
                os.startfile(p)

    def _open_dir(self):
        d = self._out_dir()
        if d.is_dir():
            os.startfile(d)
        else:
            QMessageBox.information(self, "Reports", "No reports saved yet.")
