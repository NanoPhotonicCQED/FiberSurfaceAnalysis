"""Dialog that asks what to do with file-name conflicts before converting."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
                               QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..conversion import DUPLICATE, EXISTS, OVERWRITE, RENAME, SKIP, Job, resolve_outputs


def _problem_text(job: Job) -> str:
    parts = []
    if EXISTS in job.problems:
        parts.append("output already exists")
    if DUPLICATE in job.problems:
        names = ", ".join(p.name for p in job.duplicates_of)
        parts.append(f"same name as {names}")
    return "; ".join(parts)


def _choices(job: Job) -> list[tuple[str, str]]:
    keep = "Overwrite existing" if EXISTS in job.problems else "Keep original name"
    return [(keep, OVERWRITE), ("Skip", SKIP), ("Rename", RENAME)]


class ConflictDialog(QDialog):
    """Lists every conflicting file with a choice: overwrite / keep name, skip,
    or rename. Default is the safe choice: Skip for files that already exist,
    Rename for files sharing a name with another source. Nothing is changed on
    disk until the user presses Convert."""

    def __init__(self, jobs: list[Job], output_root, parent=None):
        super().__init__(parent)
        self.setWindowTitle("File name conflicts")
        self.resize(900, 420)
        self.jobs = jobs
        self.output_root = output_root
        self.conflicted = [j for j in jobs if j.problems]
        for j in self.conflicted:
            j.action = RENAME if DUPLICATE in j.problems else SKIP

        n = len(self.conflicted)
        intro = QLabel(
            f"{n} file{'s' if n != 1 else ''} cannot be written under the original name. "
            "Choose what to do with each one.\n"
            "• Overwrite existing: replace the CSV/PNG already in the output folder\n"
            "• Rename: write as <name>_2.csv, or <name>_<ext>.csv (e.g. Ab1_vk7.csv) when "
            "a .dat and a .vk7 share a name\n"
            "• Skip: do not convert this file")
        intro.setWordWrap(True)

        self.table = QTableWidget(n, 4)
        self.table.setHorizontalHeaderLabels(["Source file", "Problem", "Action", "Will write"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)

        self.combos = []
        for row, job in enumerate(self.conflicted):
            self.table.setItem(row, 0, QTableWidgetItem(str(job.rel_source)))
            self.table.setItem(row, 1, QTableWidgetItem(_problem_text(job)))
            combo = QComboBox()
            for label, action in _choices(job):
                combo.addItem(label, action)
            combo.setCurrentIndex(combo.findData(job.action))
            combo.currentIndexChanged.connect(lambda _i, r=row: self._on_choice(r))
            self.table.setCellWidget(row, 2, combo)
            self.table.setItem(row, 3, QTableWidgetItem(""))
            self.combos.append(combo)

        all_row = QHBoxLayout()
        all_row.addWidget(QLabel("Set all to:"))
        for text, action in (("Overwrite / keep name", OVERWRITE), ("Skip", SKIP),
                             ("Rename", RENAME)):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, a=action: self._set_all(a))
            all_row.addWidget(b)
        all_row.addStretch()

        self.warning = QLabel()
        self.warning.setStyleSheet("color: #b00020;")
        self.warning.setWordWrap(True)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Convert")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addWidget(self.table)
        lay.addLayout(all_row)
        lay.addWidget(self.warning)
        lay.addWidget(self.buttons)
        self._refresh()

    def _on_choice(self, row):
        self.conflicted[row].action = self.combos[row].currentData()
        self._refresh()

    def _set_all(self, action):
        for combo in self.combos:
            combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData(action))
            combo.blockSignals(False)
        for job in self.conflicted:
            job.action = action
        self._refresh()

    def _refresh(self):
        collisions = resolve_outputs(self.jobs)
        bad = {id(j) for owners in collisions.values() for j in owners}
        for row, job in enumerate(self.conflicted):
            if job.action == SKIP:
                text = "—"
            else:
                text = str(job.csv_path.relative_to(self.output_root))
                if job.save_png:
                    text += " (+ .png)"
            item = self.table.item(row, 3)
            item.setText(text)
            item.setForeground(QBrush(Qt.red) if id(job) in bad else QBrush())

        ok = self.buttons.button(QDialogButtonBox.Ok)
        if collisions:
            msgs = [" and ".join(j.source.name for j in owners) + " would both write "
                    + owners[0].csv_path.name for owners in collisions.values()]
            self.warning.setText("Two files cannot keep the same name: " + "; ".join(msgs)
                                 + ". Choose Rename or Skip for one of them.")
            ok.setEnabled(False)
        else:
            self.warning.setText("")
            ok.setEnabled(True)
