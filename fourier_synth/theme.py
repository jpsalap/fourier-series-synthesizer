"""Shared dark-studio color palette, platform fonts, and Qt stylesheet."""

import sys


BG_WINDOW = "#0d1117"
BG_CARD = "#161b22"
BG_PLOT = "#0d1117"
GRID_COLOR = "#21262d"
SPINE_COLOR = "#30363d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"
ACCENT_CYAN = "#38bdf8"
ACCENT_VIOLET = "#a78bfa"
ACCENT_EMERALD = "#34d399"
ACCENT_AMBER = "#fbbf24"
ZERO_LINE = "#484f58"

UI_FONT = (
    "Helvetica Neue" if sys.platform == "darwin"
    else "Segoe UI" if sys.platform == "win32"
    else "DejaVu Sans"
)
MONO_FONT = (
    "Menlo" if sys.platform == "darwin"
    else "Consolas" if sys.platform == "win32"
    else "DejaVu Sans Mono"
)


DARK_STYLESHEET = f"""
QMainWindow, QWidget#root {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    font-family: "{UI_FONT}";
    font-size: 12px;
}}

QFrame.card {{
    background-color: {BG_CARD};
    border: 1px solid #262c36;
    border-radius: 12px;
}}

QLabel {{
    color: {TEXT_PRIMARY};
    background: transparent;
}}

QLabel#appTitle {{
    font-size: 16px;
    font-weight: 700;
    color: #f0f6fc;
}}

QLabel#appSubtitle {{
    font-size: 11px;
    color: {TEXT_MUTED};
    font-family: "{MONO_FONT}";
}}

QLabel.sectionTitle {{
    font-size: 13px;
    font-weight: 700;
    color: #f0f6fc;
}}

QLabel.muted {{
    color: {TEXT_MUTED};
    font-size: 11px;
}}

QLabel.noteBadge {{
    background-color: #1f2937;
    color: {ACCENT_CYAN};
    border: 1px solid #2a3a4d;
    border-radius: 6px;
    padding: 2px 7px;
    font-family: "{MONO_FONT}";
    font-size: 11px;
    font-weight: 600;
}}

QLabel.faderValue {{
    color: #c9d1d9;
    font-family: "{MONO_FONT}";
    font-size: 10px;
}}

QLabel.faderIndex {{
    color: {TEXT_MUTED};
    font-family: "{MONO_FONT}";
    font-size: 10px;
    font-weight: 600;
}}

QPushButton {{
    background-color: {GRID_COLOR};
    color: {TEXT_PRIMARY};
    border: 1px solid {SPINE_COLOR};
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #2c333e;
    border-color: {ZERO_LINE};
}}

QPushButton:pressed {{
    background-color: #1b2028;
}}

QPushButton.presetBtn {{
    padding: 6px 14px;
    border-radius: 8px;
}}

QPushButton.presetBtn:checked {{
    background-color: #132a3a;
    color: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
}}

QPushButton.toggleBtn {{
    padding: 5px 11px;
    border-radius: 7px;
    font-size: 11px;
}}

QPushButton.toggleBtn:checked {{
    background-color: #132a3a;
    color: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
}}

QPushButton.segBtn {{
    background-color: {BG_WINDOW};
    color: {TEXT_MUTED};
    border: 1px solid #262c36;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QPushButton.segBtn:hover {{
    color: {TEXT_PRIMARY};
    border-color: {ZERO_LINE};
}}

QPushButton.segBtn:checked {{
    background-color: #132a3a;
    color: {ACCENT_CYAN};
    border: 1px solid {ACCENT_CYAN};
}}

QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {ZERO_LINE};
    background-color: #12161d;
    border-color: {GRID_COLOR};
}}

QPushButton#playBtn {{
    background-color: #10b981;
    color: #062118;
    border: none;
    border-radius: 8px;
    padding: 7px 18px;
    font-weight: 700;
    min-width: 96px;
}}

QPushButton#playBtn:hover {{
    background-color: {ACCENT_EMERALD};
}}

QPushButton#playBtn[playing="true"] {{
    background-color: #ef4444;
    color: #ffffff;
}}

QPushButton#playBtn[playing="true"]:hover {{
    background-color: #f87171;
}}

QPushButton.subtleBtn {{
    background-color: transparent;
    color: {TEXT_MUTED};
    border: 1px solid {SPINE_COLOR};
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11px;
}}

QPushButton.subtleBtn:hover {{
    background-color: {GRID_COLOR};
    color: #f0f6fc;
    border-color: {ZERO_LINE};
}}

QPushButton.navBtn {{
    background-color: {GRID_COLOR};
    color: #c9d1d9;
    border: 1px solid {SPINE_COLOR};
    border-radius: 6px;
    padding: 3px 8px;
    min-width: 26px;
    font-weight: 700;
}}

QPushButton.navBtn:hover {{
    background-color: #2c333e;
    border-color: {ZERO_LINE};
}}

QPushButton.navBtn:disabled {{
    color: {ZERO_LINE};
    background-color: {BG_CARD};
    border-color: {GRID_COLOR};
}}

QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {BG_WINDOW};
    color: {TEXT_PRIMARY};
    border: 1px solid {SPINE_COLOR};
    border-radius: 6px;
    padding: 4px 8px;
    font-family: "{MONO_FONT}";
    font-size: 11px;
}}

QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {ACCENT_CYAN};
}}

QComboBox {{
    padding-right: 24px;
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 22px;
    border-left: 1px solid #262c36;
}}

QComboBox::down-arrow {{
    image: none;
    width: 0px;
    height: 0px;
}}

QComboBox QAbstractItemView {{
    background-color: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {SPINE_COLOR};
    selection-background-color: #1f3547;
    selection-color: {ACCENT_CYAN};
    outline: 0;
}}

QSlider#volumeSlider::groove:horizontal {{
    height: 5px;
    background: {GRID_COLOR};
    border-radius: 2px;
}}

QSlider#volumeSlider::sub-page:horizontal {{
    background: {ACCENT_CYAN};
    border-radius: 2px;
}}

QSlider#volumeSlider::handle:horizontal {{
    background: {TEXT_PRIMARY};
    border: 2px solid {ACCENT_CYAN};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}}

QSlider.sineFader::groove:vertical {{
    width: 6px;
    background: {BG_WINDOW};
    border: 1px solid #262c36;
    border-radius: 3px;
}}

QSlider.sineFader::handle:vertical {{
    background: {ACCENT_CYAN};
    border: 1px solid #7dd3fc;
    height: 12px;
    width: 20px;
    margin: 0 -8px;
    border-radius: 4px;
}}

QSlider.sineFader::handle:vertical:hover {{
    background: #7dd3fc;
}}

QSlider.cosFader::groove:vertical {{
    width: 6px;
    background: {BG_WINDOW};
    border: 1px solid #262c36;
    border-radius: 3px;
}}

QSlider.cosFader::handle:vertical {{
    background: {ACCENT_VIOLET};
    border: 1px solid #c4b5fd;
    height: 12px;
    width: 20px;
    margin: 0 -8px;
    border-radius: 4px;
}}

QSlider.cosFader::handle:vertical:hover {{
    background: #c4b5fd;
}}

QSplitter::handle {{
    background-color: {GRID_COLOR};
    height: 4px;
    margin: 2px 40px;
    border-radius: 2px;
}}

QSplitter::handle:hover {{
    background-color: {ACCENT_CYAN};
}}

QStatusBar {{
    background-color: {BG_WINDOW};
    color: {TEXT_MUTED};
    border-top: 1px solid {GRID_COLOR};
    font-size: 11px;
}}
"""
