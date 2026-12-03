"""Application entry point for the Fourier Series Synthesizer."""

import sys

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from fourier_synth.theme import DARK_STYLESHEET, UI_FONT
from fourier_synth.ui.window import FourierSynthWindow


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont(UI_FONT, 10))
    app.setStyleSheet(DARK_STYLESHEET)

    window = FourierSynthWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
