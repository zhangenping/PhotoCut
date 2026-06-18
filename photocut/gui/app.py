from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from photocut.gui.main_window import MainWindow


def run_gui(project_dir: Path | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("PhotoCut")
    app.setOrganizationName("PhotoCut")

    window = MainWindow(project_dir)
    window.show()
    return app.exec()
