"""Start window: opens the three tool windows."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget

from .conversion_window import ConversionWindow
from .profile_window import ProfileWindow
from .report_window import ReportWindow
from .roc_window import RocWindow


class Launcher(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fiber Data Analysis")
        self.windows = {}

        title = QLabel("Fiber Data Analysis")
        title.setStyleSheet("font-size: 18px; font-weight: bold;")
        title.setAlignment(Qt.AlignCenter)

        lay = QVBoxLayout(self)
        lay.addWidget(title)
        for key, text, tip, factory in (
            ("convert", "1.  Convert files → height-map CSV",
             "Convert a folder of Zygo .dat and Keyence .vk7 files", ConversionWindow),
            ("profile", "2.  Line profile",
             "Measure line profiles and roughness on height-map CSVs", ProfileWindow),
            ("roc", "3.  Radius of curvature",
             "Radius of curvature of the depression (Gaussian and quadratic fits)", RocWindow),
            ("report", "4.  Reports",
             "A4 PDF reports: single fiber, or a comparison of several", ReportWindow),
        ):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.setMinimumHeight(48)
            b.setStyleSheet("text-align: left; padding-left: 14px; font-size: 13px;")
            if factory is None:
                b.setEnabled(False)
            else:
                b.clicked.connect(lambda _c=False, k=key, f=factory: self._open(k, f))
            lay.addWidget(b)
        self.resize(400, 280)

    def _open(self, key, factory):
        win = self.windows.get(key)
        if win is None or not win.isVisible():
            win = factory()
            win.setAttribute(Qt.WA_DeleteOnClose)
            win.destroyed.connect(lambda _o=None, k=key: self.windows.pop(k, None))
            self.windows[key] = win
        win.show()
        win.raise_()
        win.activateWindow()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    w = Launcher()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
