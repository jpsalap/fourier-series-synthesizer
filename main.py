"""Application entry point for the Fourier Series Synthesizer."""

import sys
from pathlib import Path

from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

from fourier_synth.theme import DARK_STYLESHEET, UI_FONT
from fourier_synth.ui.window import FourierSynthWindow


def _resolve_icon_path() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / "assets" / "icon.png"


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont(UI_FONT, 10))
    app.setStyleSheet(DARK_STYLESHEET)

    icon_path = _resolve_icon_path()
    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = FourierSynthWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
