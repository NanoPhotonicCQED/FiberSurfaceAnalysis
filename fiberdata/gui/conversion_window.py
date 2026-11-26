"""Window 1: convert a folder of .dat / .vk7 files to height-map CSV + PNG."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..analysis import LEVEL_MODES
from ..conversion import (DUPLICATE, EXISTS, SKIP, Job, convert_job, default_output_folder,
                          find_sources, plan_jobs, resolve_outputs)
from .conflict_dialog import ConflictDialog

COLORMAPS = ["jet", "viridis", "turbo", "inferno", "gray"]
COL_SOURCE, COL_TYPE, COL_OUTPUT, COL_STATUS = range(4)


class ConvertWorker(QObject):
    """Runs the conversions in a background thread so the window stays responsive."""
    progress = Signal(int, str, str)        # row, status, detail
    finished = Signal(int, int, int, bool)  # converted, skipped, failed, cancelled

    def __init__(self, jobs: list[Job], level_mode: str, cmap: str):
        super().__init__()
        self.jobs = jobs
        self.level_mode = level_mode
        self.cmap = cmap
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        ok = skipped = failed = 0
        for row, job in enumerate(self.jobs):
            if self._cancel:
                break
            if job.action == SKIP:
                skipped += 1
                self.progress.emit(row, "Skipped", "")
                continue
            self.progress.emit(row, "Converting…", "")
            try:
                hm = convert_job(job, self.level_mode, self.cmap)
                detail = hm.summary()
                if "warning" in hm.info:
                    detail += f"  WARNING: {hm.info['warning']}"
                self.progress.emit(row, "Done", detail)
                ok += 1
            except Exception as e:  # keep going with the other files
                self.progress.emit(row, "Failed", str(e))
                failed += 1
        self.finished.emit(ok, skipped, failed, self._cancel)


class ConversionWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Fiber Data Analysis — 1. Convert files to height-map CSV")
        self.resize(1200, 720)
        self.settings = QSettings("FiberDataAnalysis", "Conversion")
        self.jobs: list[Job] = []
        self.thread: QThread | None = None
        self.worker: ConvertWorker | None = None
        self._output_auto = True  # output folder follows the input folder until edited
        self._scan_locked = False  # True while the conflict dialog is open

        # --- folders and options ------------------------------------------------
        self.in_edit = QLineEdit()
        self.in_edit.setPlaceholderText("Folder containing .dat / .vk7 files")
        in_btn = QPushButton("Browse…")
        in_btn.clicked.connect(self._browse_input)
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Where the CSV / PNG files are saved")
        out_btn = QPushButton("Browse…")
        out_btn.clicked.connect(self._browse_output)
        open_out_btn = QPushButton("Open")
        open_out_btn.setToolTip("Open the output folder in Explorer")
        open_out_btn.clicked.connect(self._open_output)

        self.recursive = QCheckBox("Include sub-folders (folder structure is kept in the output)")
        self.save_png = QCheckBox("Save heat-map image (.png) next to each CSV")
        self.level_combo = QComboBox()
        self.level_combo.addItems(LEVEL_MODES)
        self.level_combo.setToolTip("Only affects the PNG image. The CSV always stores raw heights.")
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(COLORMAPS)

        in_row = QHBoxLayout()
        in_row.addWidget(self.in_edit)
        in_row.addWidget(in_btn)
        out_row = QHBoxLayout()
        out_row.addWidget(self.out_edit)
        out_row.addWidget(out_btn)
        out_row.addWidget(open_out_btn)
        img_row = QHBoxLayout()
        img_row.addWidget(self.save_png)
        img_row.addSpacing(20)
        img_row.addWidget(QLabel("Image: remove"))
        img_row.addWidget(self.level_combo)
        img_row.addWidget(QLabel("Colormap"))
        img_row.addWidget(self.cmap_combo)
        img_row.addStretch()

        form = QFormLayout()
        form.addRow("Input folder", in_row)
        form.addRow("Output folder", out_row)
        form.addRow("", self.recursive)
        form.addRow("", img_row)

        # --- file table + preview -------------------------------------------------
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Source file", "Instrument", "Output", "Status"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(COL_SOURCE, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_TYPE, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_OUTPUT, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(COL_STATUS, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._show_preview)

        self.preview = QLabel("Select a file to see its heat map")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumWidth(360)
        self.preview.setStyleSheet("border: 1px solid #999;")

        splitter = QSplitter()
        splitter.addWidget(self.table)
        splitter.addWidget(self.preview)
        splitter.setSizes([750, 450])

        # --- bottom: summary, progress, log, buttons -----------------------------
        self.summary = QLabel("")
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(130)

        self.scan_btn = QPushButton("Rescan")
        self.scan_btn.clicked.connect(self.scan)
        self.convert_btn = QPushButton("Convert")
        self.convert_btn.setDefault(True)
        self.convert_btn.clicked.connect(self.convert)
        self.cancel_btn = QPushButton("Stop")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel)
        btn_row = QHBoxLayout()
        btn_row.addWidget(self.summary, 1)
        btn_row.addWidget(self.scan_btn)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.convert_btn)

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addLayout(form)
        lay.addWidget(splitter, 1)
        lay.addLayout(btn_row)
        lay.addWidget(self.progress)
        lay.addWidget(self.log)
        self.setCentralWidget(central)

        # --- restore last settings -------------------------------------------------
        s = self.settings
        self.recursive.setChecked(s.value("recursive", True, type=bool))
        self.save_png.setChecked(s.value("save_png", True, type=bool))
        self.level_combo.setCurrentText(s.value("level", "plane"))
        self.cmap_combo.setCurrentText(s.value("cmap", "jet"))
        last_in, last_out = s.value("input", ""), s.value("output", "")
        if last_in and Path(last_in).is_dir():
            self.in_edit.setText(last_in)
            if last_out and last_out != str(default_output_folder(last_in)):
                self._output_auto = False
            self.out_edit.setText(last_out or str(default_output_folder(last_in)))

        self.in_edit.editingFinished.connect(self._input_changed)
        self.out_edit.textEdited.connect(self._output_edited)
        self.out_edit.editingFinished.connect(self.scan)
        self.recursive.toggled.connect(self.scan)
        self.save_png.toggled.connect(self.scan)
        self.scan()

    # ------------------------------------------------------------------ folders
    def _browse_input(self):
        start = self.in_edit.text() or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Folder with .dat / .vk7 files", start)
        if folder:
            self.in_edit.setText(str(Path(folder)))
            self._input_changed()

    def _browse_output(self):
        start = self.out_edit.text() or self.in_edit.text() or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Output folder", start)
        if folder:
            self.out_edit.setText(str(Path(folder)))
            self._output_auto = False
            self.scan()

    def _output_edited(self, _text):
        self._output_auto = False

    def _input_changed(self):
        text = self.in_edit.text().strip()
        if text and (self._output_auto or not self.out_edit.text().strip()):
            self.out_edit.setText(str(default_output_folder(text)))
            self._output_auto = True
        self.scan()

    def _open_output(self):
        out = Path(self.out_edit.text().strip())
        if out.is_dir():
            os.startfile(out)
        else:
            QMessageBox.information(self, "Output folder", "The output folder does not exist yet.")

    def _folders(self, quiet=False):
        in_dir = Path(self.in_edit.text().strip())
        out_text = self.out_edit.text().strip()
        if not self.in_edit.text().strip() or not in_dir.is_dir():
            if not quiet:
                QMessageBox.warning(self, "Input folder", "Choose an existing input folder.")
            return None
        if not out_text:
            if not quiet:
                QMessageBox.warning(self, "Output folder", "Choose an output folder.")
            return None
        return in_dir, Path(out_text)

    # ------------------------------------------------------------------ table
    def scan(self):
        """Look at the input folder and show what would be converted."""
        if self.thread is not None or self._scan_locked:
            return
        folders = self._folders(quiet=True)
        self.table.setRowCount(0)
        self.jobs = []
        if folders is None:
            self.summary.setText("Choose an input folder.")
            return
        in_dir, out_dir = folders
        self.jobs = plan_jobs(in_dir, out_dir, self.recursive.isChecked(),
                              self.save_png.isChecked())
        _, ignored = find_sources(in_dir, self.recursive.isChecked())
        self._fill_table(out_dir)
        for row, job in enumerate(self.jobs):
            status = []
            if EXISTS in job.problems:
                status.append("output already exists")
            if DUPLICATE in job.problems:
                status.append("same name as " + ", ".join(p.name for p in job.duplicates_of))
            self._set_status(row, ("Conflict: " + "; ".join(status)) if status else "Ready",
                             conflict=bool(status))

        n_z = sum(j.instrument == "Zygo" for j in self.jobs)
        n_k = len(self.jobs) - n_z
        n_c = sum(bool(j.problems) for j in self.jobs)
        text = f"{len(self.jobs)} file(s): {n_z} Zygo .dat, {n_k} Keyence .vk7/.vk6/.vk4"
        if n_c:
            text += f" — {n_c} with name conflicts (you will be asked)"
        if ignored:
            text += f" — {ignored} other file(s) ignored"
        self.summary.setText(text)

    def _fill_table(self, out_dir: Path, decided: bool = False):
        """decided=False: after a scan (conflicts not answered yet), show the
        original output name for every file. decided=True: show the final names."""
        self.table.setRowCount(len(self.jobs))
        for row, job in enumerate(self.jobs):
            out = "—" if decided and job.action == SKIP else str(
                job.csv_path.relative_to(out_dir))
            for col, text in ((COL_SOURCE, str(job.rel_source)), (COL_TYPE, job.instrument),
                              (COL_OUTPUT, out), (COL_STATUS, "")):
                self.table.setItem(row, col, QTableWidgetItem(text))

    def _set_status(self, row, text, conflict=False):
        item = self.table.item(row, COL_STATUS)
        item.setText(text)
        color = QBrush()  # default text colour of the current theme
        if text.startswith("Failed"):
            color = Qt.red
        elif conflict:
            color = Qt.darkYellow
        elif text.startswith("Done"):
            color = Qt.darkGreen
        elif text.startswith("Skipped"):
            color = Qt.gray
        item.setForeground(color)

    def _show_preview(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self.jobs):
            return
        job = self.jobs[rows[0].row()]
        png = job.out_dir / f"{job.out_stem or job.stem}.png"
        if png.exists():
            pix = QPixmap(str(png))
            self.preview.setPixmap(pix.scaled(self.preview.size(), Qt.KeepAspectRatio,
                                              Qt.SmoothTransformation))
        else:
            self.preview.setPixmap(QPixmap())
            self.preview.setText(f"{job.source.name}\n\nNo heat-map image yet")

    # ------------------------------------------------------------------ convert
    def convert(self):
        folders = self._folders()
        if folders is None:
            return
        in_dir, out_dir = folders
        self.scan()  # re-check the disk right before converting
        jobs = self.jobs
        if not jobs:
            QMessageBox.information(self, "Convert", "No .dat or .vk7 files found.")
            return

        # While the dialog is open, focus leaves the folder boxes and their
        # editingFinished signal would rescan and throw away the user's choices.
        self._scan_locked = True
        try:
            if any(j.problems for j in jobs):
                dlg = ConflictDialog(jobs, out_dir, self)
                if not dlg.exec():  # 0 = Cancel
                    self.log.appendPlainText("Conversion cancelled — nothing was written.")
                    return
        finally:
            self._scan_locked = False
        self.jobs = jobs
        if resolve_outputs(jobs):  # cannot happen after the dialog, but never force
            QMessageBox.critical(self, "Convert", "Output name conflict — nothing was written.")
            return

        self._save_settings()
        self._fill_table(out_dir, decided=True)
        for row, job in enumerate(self.jobs):
            self._set_status(row, "Skipped (your choice)" if job.action == SKIP else "Waiting")

        self.log.appendPlainText(f"Converting {sum(j.action != SKIP for j in self.jobs)} "
                                 f"file(s) from {in_dir} to {out_dir}")
        self.progress.setRange(0, len(self.jobs))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self._set_busy(True)

        self.thread = QThread(self)
        self.worker = ConvertWorker(self.jobs, self.level_combo.currentText(),
                                    self.cmap_combo.currentText())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_finished)
        self.worker.finished.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_done)
        self.thread.start()

    def _on_progress(self, row, status, detail):
        job = self.jobs[row]
        self._set_status(row, f"{status}  {detail}".strip())
        if status in ("Done", "Failed", "Skipped"):
            self.progress.setValue(row + 1)
            if status == "Failed":
                self.log.appendPlainText(f"FAILED  {job.rel_source}: {detail}")
            elif status == "Done":
                self.log.appendPlainText(f"OK      {job.rel_source} -> {job.csv_path}")
            if self.table.currentRow() == row:
                self._show_preview()

    def _on_finished(self, ok, skipped, failed, cancelled):
        msg = f"Finished: {ok} converted, {skipped} skipped, {failed} failed"
        if cancelled:
            msg += " (stopped by user)"
        self.log.appendPlainText(msg)
        self.summary.setText(msg)

    def _thread_done(self):
        self.thread.deleteLater()
        self.worker.deleteLater()
        self.thread = self.worker = None
        self._set_busy(False)
        self.progress.setVisible(False)

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.log.appendPlainText("Stopping after the current file…")

    def _set_busy(self, busy):
        for w in (self.convert_btn, self.scan_btn, self.in_edit, self.out_edit,
                  self.recursive, self.save_png, self.level_combo, self.cmap_combo):
            w.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _save_settings(self):
        s = self.settings
        s.setValue("input", self.in_edit.text().strip())
        s.setValue("output", self.out_edit.text().strip())
        s.setValue("recursive", self.recursive.isChecked())
        s.setValue("save_png", self.save_png.isChecked())
        s.setValue("level", self.level_combo.currentText())
        s.setValue("cmap", self.cmap_combo.currentText())

    def closeEvent(self, event):
        if self.thread is not None:
            QMessageBox.information(self, "Converting",
                                    "Conversion is running. Press Stop and wait for it to finish.")
            event.ignore()
            return
        self._save_settings()
        super().closeEvent(event)
