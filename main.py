import sys
import numpy as np
import sounddevice as sd

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from mplwidget import MplWidget


NUM_HARMONICS = 100
BANK_SIZE = 10
PLOT_SAMPLES = 1000
AUDIO_SAMPLE_RATE = 44100

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def freq_to_note(freq_hz: float) -> str:
    if freq_hz <= 0:
        return ""
    midi = int(round(69 + 12 * np.log2(freq_hz / 440.0)))
    note = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{note}{octave}"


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
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "{UI_FONT}";
    font-size: 12px;
}}

QFrame.card {{
    background-color: #161b22;
    border: 1px solid #262c36;
    border-radius: 12px;
}}

QLabel {{
    color: #e6edf3;
    background: transparent;
}}

QLabel#appTitle {{
    font-size: 16px;
    font-weight: 700;
    color: #f0f6fc;
}}

QLabel#appSubtitle {{
    font-size: 11px;
    color: #8b949e;
    font-family: "{MONO_FONT}";
}}

QLabel.sectionTitle {{
    font-size: 13px;
    font-weight: 700;
    color: #f0f6fc;
}}

QLabel.muted {{
    color: #8b949e;
    font-size: 11px;
}}

QLabel.noteBadge {{
    background-color: #1f2937;
    color: #38bdf8;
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
    color: #8b949e;
    font-family: "{MONO_FONT}";
    font-size: 10px;
    font-weight: 600;
}}

QPushButton {{
    background-color: #21262d;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 7px;
    padding: 6px 13px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: #2c333e;
    border-color: #484f58;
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
    color: #38bdf8;
    border: 1px solid #38bdf8;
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
    background-color: #34d399;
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
    color: #8b949e;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11px;
}}

QPushButton.subtleBtn:hover {{
    background-color: #21262d;
    color: #f0f6fc;
    border-color: #484f58;
}}

QPushButton.navBtn {{
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 3px 8px;
    min-width: 26px;
    font-weight: 700;
}}

QPushButton.navBtn:hover {{
    background-color: #2c333e;
    border-color: #484f58;
}}

QPushButton.navBtn:disabled {{
    color: #484f58;
    background-color: #161b22;
    border-color: #21262d;
}}

QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 8px;
    font-family: "{MONO_FONT}";
    font-size: 11px;
}}

QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: #38bdf8;
}}

QComboBox {{
    padding-right: 22px;
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid #262c36;
}}

QComboBox::down-arrow {{
    width: 0px;
    height: 0px;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #8b949e;
}}

QComboBox QAbstractItemView {{
    background-color: #161b22;
    color: #e6edf3;
    border: 1px solid #30363d;
    selection-background-color: #1f3547;
    selection-color: #38bdf8;
    outline: 0;
}}

QSlider#volumeSlider::groove:horizontal {{
    height: 5px;
    background: #21262d;
    border-radius: 2px;
}}

QSlider#volumeSlider::sub-page:horizontal {{
    background: #38bdf8;
    border-radius: 2px;
}}

QSlider#volumeSlider::handle:horizontal {{
    background: #e6edf3;
    border: 2px solid #38bdf8;
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}}

QSlider.sineFader::groove:vertical {{
    width: 6px;
    background: #0d1117;
    border: 1px solid #262c36;
    border-radius: 3px;
}}

QSlider.sineFader::handle:vertical {{
    background: #38bdf8;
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
    background: #0d1117;
    border: 1px solid #262c36;
    border-radius: 3px;
}}

QSlider.cosFader::handle:vertical {{
    background: #a78bfa;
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
    background-color: #21262d;
    height: 4px;
    margin: 2px 40px;
    border-radius: 2px;
}}

QSplitter::handle:hover {{
    background-color: #38bdf8;
}}

QStatusBar {{
    background-color: #0d1117;
    color: #8b949e;
    border-top: 1px solid #21262d;
    font-size: 11px;
}}
"""


class ResettableSlider(QSlider):
    """Vertical fader slider that resets to 0 on double-click."""

    def __init__(self, orientation=Qt.Orientation.Vertical, parent=None):
        super().__init__(orientation, parent)
        self.setRange(-100, 100)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setTickPosition(QSlider.TickPosition.NoTicks)

    def mouseDoubleClickEvent(self, event):
        self.setValue(0)
        event.accept()


class HarmonicBankWidget(QFrame):
    """Reusable harmonic mixer panel with bank selector and 10 channel fader strips."""

    coefficientChanged = Signal(int, float)
    bankChanged = Signal(int)
    zeroBankRequested = Signal(int)

    def __init__(self, title: str, symbol: str, accent_color: str, slider_class: str, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        self.symbol = symbol
        self.bank_start = 0  # 0, 10, 20, ..., 90
        self._freq_hz = 440.0

        self.sliders = []
        self.value_labels = []
        self.index_labels = []

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header row
        header = QHBoxLayout()
        header.setSpacing(8)

        dot = QLabel("●")
        dot.setStyleSheet(f"color: {accent_color}; font-size: 11px;")
        header.addWidget(dot)

        title_lbl = QLabel(title)
        title_lbl.setProperty("class", "sectionTitle")
        header.addWidget(title_lbl)

        header.addStretch(1)

        self.prev_btn = QPushButton("◀")
        self.prev_btn.setProperty("class", "navBtn")
        self.prev_btn.setToolTip("Previous 10 harmonics")
        self.prev_btn.clicked.connect(self._prev_bank)
        header.addWidget(self.prev_btn)

        self.bank_combo = QComboBox()
        for start in range(0, NUM_HARMONICS, BANK_SIZE):
            self.bank_combo.addItem(f"n = {start + 1} – {start + BANK_SIZE}", start)
        self.bank_combo.currentIndexChanged.connect(self._on_combo_changed)
        header.addWidget(self.bank_combo)

        self.next_btn = QPushButton("▶")
        self.next_btn.setProperty("class", "navBtn")
        self.next_btn.setToolTip("Next 10 harmonics")
        self.next_btn.clicked.connect(self._next_bank)
        header.addWidget(self.next_btn)

        zero_btn = QPushButton("Zero")
        zero_btn.setProperty("class", "subtleBtn")
        zero_btn.setToolTip("Reset the 10 harmonics in this bank to 0")
        zero_btn.clicked.connect(lambda: self.zeroBankRequested.emit(self.bank_start))
        header.addWidget(zero_btn)

        root.addLayout(header)

        # Fader strips row
        strips_row = QHBoxLayout()
        strips_row.setSpacing(6)

        for slot in range(BANK_SIZE):
            col = QVBoxLayout()
            col.setSpacing(5)
            col.setAlignment(Qt.AlignmentFlag.AlignHCenter)

            val_lbl = QLabel("0.00")
            val_lbl.setProperty("class", "faderValue")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            val_lbl.setMinimumWidth(38)

            slider = ResettableSlider(Qt.Orientation.Vertical)
            slider.setProperty("class", slider_class)
            slider.setMinimumHeight(130)
            slider.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            slider.valueChanged.connect(
                lambda val, s=slot: self._on_slider_moved(s, val)
            )

            idx_lbl = QLabel(str(slot + 1))
            idx_lbl.setProperty("class", "faderIndex")
            idx_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

            col.addWidget(val_lbl, 0, Qt.AlignmentFlag.AlignHCenter)
            col.addWidget(slider, 1, Qt.AlignmentFlag.AlignHCenter)
            col.addWidget(idx_lbl, 0, Qt.AlignmentFlag.AlignHCenter)
            strips_row.addLayout(col, 1)

            self.value_labels.append(val_lbl)
            self.sliders.append(slider)
            self.index_labels.append(idx_lbl)

        root.addLayout(strips_row, 1)
        self._update_nav_buttons()
        self._refresh_tooltips()

    def _prev_bank(self):
        idx = self.bank_combo.currentIndex()
        if idx > 0:
            self.bank_combo.setCurrentIndex(idx - 1)

    def _next_bank(self):
        idx = self.bank_combo.currentIndex()
        if idx < self.bank_combo.count() - 1:
            self.bank_combo.setCurrentIndex(idx + 1)

    def _on_combo_changed(self, combo_index: int):
        self.bank_start = int(self.bank_combo.itemData(combo_index))
        for slot, lbl in enumerate(self.index_labels):
            lbl.setText(str(self.bank_start + slot + 1))
        self._update_nav_buttons()
        self._refresh_tooltips()
        self.bankChanged.emit(self.bank_start)

    def _update_nav_buttons(self):
        self.prev_btn.setEnabled(self.bank_combo.currentIndex() > 0)
        self.next_btn.setEnabled(self.bank_combo.currentIndex() < self.bank_combo.count() - 1)

    def _on_slider_moved(self, slot: int, raw_value: int):
        coef = raw_value / 100.0
        self.value_labels[slot].setText(self._fmt_value(coef))
        harmonic_idx = self.bank_start + slot
        self.coefficientChanged.emit(harmonic_idx, coef)

    def _refresh_tooltips(self):
        for slot, slider in enumerate(self.sliders):
            n = self.bank_start + slot + 1
            harm_freq = n * self._freq_hz
            slider.setToolTip(
                f"{self.symbol}{n} · {harm_freq:,.1f} Hz\nDouble-click to reset to 0"
            )

    def set_frequency(self, freq_hz: float):
        self._freq_hz = freq_hz
        self._refresh_tooltips()

    def sync_from_array(self, coef_array: np.ndarray):
        for slot in range(BANK_SIZE):
            val = float(coef_array[self.bank_start + slot])
            slider_int = int(round(np.clip(val, -1.0, 1.0) * 100))
            slider = self.sliders[slot]
            slider.blockSignals(True)
            slider.setValue(slider_int)
            slider.blockSignals(False)
            self.value_labels[slot].setText(self._fmt_value(val))

    @staticmethod
    def _fmt_value(val: float) -> str:
        if abs(val) < 0.005:
            return "0.00"
        return f"{val:+.2f}"


class FourierSynthWindow(QMainWindow):
    """Modern Fourier Series visualizer and audio synthesizer."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fourier Series Synthesizer")
        self.resize(1240, 780)
        self.setMinimumSize(980, 640)

        # DSP state
        self.freq = 440.0
        self.cycles = 2
        self.duration = 2.0
        self.volume = 0.50
        self.dc_offset = 0.0
        self.preset_harmonics = NUM_HARMONICS
        self.active_preset = None

        self.sine_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self.cos_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self.t = np.zeros(PLOT_SAMPLES, dtype=np.float64)
        self.signal = np.zeros(PLOT_SAMPLES, dtype=np.float64)
        self._sin_basis = np.zeros((NUM_HARMONICS, PLOT_SAMPLES), dtype=np.float64)
        self._cos_basis = np.zeros((NUM_HARMONICS, PLOT_SAMPLES), dtype=np.float64)

        self._is_playing = False
        self._play_timer = QTimer(self)
        self._play_timer.setSingleShot(True)
        self._play_timer.timeout.connect(self._on_playback_finished)

        self._build_ui()
        self._rebuild_time_basis()
        self.apply_preset("sine")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(16, 14, 16, 10)
        main_layout.setSpacing(12)

        main_layout.addWidget(self._build_header_card())
        main_layout.addWidget(self._build_controls_bar())

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        # Plot card
        plot_card = QFrame()
        plot_card.setProperty("class", "card")
        plot_layout = QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(12, 10, 12, 10)
        self.mpl_widget = MplWidget()
        plot_layout.addWidget(self.mpl_widget)
        splitter.addWidget(plot_card)

        # Harmonic mixer panels
        mixer_container = QWidget()
        mixer_layout = QHBoxLayout(mixer_container)
        mixer_layout.setContentsMargins(0, 0, 0, 0)
        mixer_layout.setSpacing(12)

        self.sine_bank = HarmonicBankWidget(
            title="Sine Harmonics (b<sub>n</sub>)",
            symbol="b",
            accent_color="#38bdf8",
            slider_class="sineFader",
        )
        self.cos_bank = HarmonicBankWidget(
            title="Cosine Harmonics (a<sub>n</sub>)",
            symbol="a",
            accent_color="#a78bfa",
            slider_class="cosFader",
        )

        self.sine_bank.coefficientChanged.connect(self._on_sine_coef_changed)
        self.cos_bank.coefficientChanged.connect(self._on_cos_coef_changed)
        self.sine_bank.bankChanged.connect(self._on_bank_changed)
        self.cos_bank.bankChanged.connect(self._on_bank_changed)
        self.sine_bank.zeroBankRequested.connect(self._zero_sine_bank)
        self.cos_bank.zeroBankRequested.connect(self._zero_cos_bank)

        mixer_layout.addWidget(self.sine_bank, 1)
        mixer_layout.addWidget(self.cos_bank, 1)
        splitter.addWidget(mixer_container)

        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([380, 270])

        main_layout.addWidget(splitter, 1)

        self.status_bar = self.statusBar()
        self._update_status_bar()

    def _build_header_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        row = QHBoxLayout(card)
        row.setContentsMargins(16, 12, 16, 12)
        row.setSpacing(14)

        # Left: Title & formula
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Fourier Series Synthesizer")
        title.setObjectName("appTitle")
        subtitle = QLabel("f(t) = a<sub>0</sub> + Σ [ a<sub>n</sub> cos(nωt) + b<sub>n</sub> sin(nωt) ]")
        subtitle.setObjectName("appSubtitle")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        row.addLayout(title_col)

        row.addStretch(1)

        # Audio controls: Frequency + Note badge + Duration + Volume + Play/Stop
        freq_lbl = QLabel("Freq")
        freq_lbl.setProperty("class", "muted")
        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(55.0, 2000.0)
        self.freq_spin.setDecimals(1)
        self.freq_spin.setSingleStep(10.0)
        self.freq_spin.setSuffix(" Hz")
        self.freq_spin.setValue(self.freq)
        self.freq_spin.setFixedWidth(96)
        self.freq_spin.valueChanged.connect(self._on_freq_changed)

        self.note_badge = QLabel(freq_to_note(self.freq))
        self.note_badge.setProperty("class", "noteBadge")
        self.note_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note_badge.setFixedWidth(42)

        dur_lbl = QLabel("Dur")
        dur_lbl.setProperty("class", "muted")
        self.dur_spin = QDoubleSpinBox()
        self.dur_spin.setRange(0.2, 10.0)
        self.dur_spin.setDecimals(1)
        self.dur_spin.setSingleStep(0.5)
        self.dur_spin.setSuffix(" s")
        self.dur_spin.setValue(self.duration)
        self.dur_spin.setFixedWidth(72)
        self.dur_spin.valueChanged.connect(self._on_duration_changed)

        vol_lbl = QLabel("Vol")
        vol_lbl.setProperty("class", "muted")
        self.vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.vol_slider.setObjectName("volumeSlider")
        self.vol_slider.setRange(0, 100)
        self.vol_slider.setValue(int(self.volume * 100))
        self.vol_slider.setFixedWidth(84)
        self.vol_slider.valueChanged.connect(self._on_volume_changed)

        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setObjectName("playBtn")
        self.play_btn.setProperty("playing", False)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.clicked.connect(self.toggle_playback)

        for widget in (
            freq_lbl,
            self.freq_spin,
            self.note_badge,
            dur_lbl,
            self.dur_spin,
            vol_lbl,
            self.vol_slider,
            self.play_btn,
        ):
            row.addWidget(widget)

        return card

    def _build_controls_bar(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        row = QHBoxLayout(card)
        row.setContentsMargins(14, 9, 14, 9)
        row.setSpacing(8)

        preset_lbl = QLabel("Presets")
        preset_lbl.setProperty("class", "muted")
        row.addWidget(preset_lbl)

        self.preset_buttons = {}
        presets = [
            ("sine", "Sine"),
            ("cosine", "Cosine"),
            ("triangle", "Triangle"),
            ("sawtooth", "Sawtooth"),
            ("square", "Square"),
        ]
        for key, label in presets:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setProperty("class", "presetBtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, k=key: self.apply_preset(k))
            row.addWidget(btn)
            self.preset_buttons[key] = btn

        row.addStretch(1)

        # Preset harmonic truncation (great for visualizing Gibbs phenomenon)
        n_lbl = QLabel("Terms (N)")
        n_lbl.setProperty("class", "muted")
        self.terms_spin = QSpinBox()
        self.terms_spin.setRange(1, NUM_HARMONICS)
        self.terms_spin.setValue(self.preset_harmonics)
        self.terms_spin.setFixedWidth(64)
        self.terms_spin.setToolTip("Number of harmonics used when applying a preset waveform")
        self.terms_spin.valueChanged.connect(self._on_terms_changed)

        # DC offset
        dc_lbl = QLabel("DC (a<sub>0</sub>)")
        dc_lbl.setProperty("class", "muted")
        self.dc_spin = QDoubleSpinBox()
        self.dc_spin.setRange(-1.0, 1.0)
        self.dc_spin.setDecimals(2)
        self.dc_spin.setSingleStep(0.1)
        self.dc_spin.setValue(0.0)
        self.dc_spin.setFixedWidth(68)
        self.dc_spin.valueChanged.connect(self._on_dc_changed)

        # Display cycles
        cyc_lbl = QLabel("Cycles")
        cyc_lbl.setProperty("class", "muted")
        self.cycles_spin = QSpinBox()
        self.cycles_spin.setRange(1, 6)
        self.cycles_spin.setValue(self.cycles)
        self.cycles_spin.setFixedWidth(54)
        self.cycles_spin.valueChanged.connect(self._on_cycles_changed)

        clear_btn = QPushButton("Clear All")
        clear_btn.setProperty("class", "subtleBtn")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clear_all)

        for widget in (
            n_lbl,
            self.terms_spin,
            dc_lbl,
            self.dc_spin,
            cyc_lbl,
            self.cycles_spin,
            clear_btn,
        ):
            row.addWidget(widget)

        return card

    # ------------------------------------------------------------------
    # DSP & Signal Synthesis
    # ------------------------------------------------------------------
    def _rebuild_time_basis(self):
        period = 1.0 / self.freq
        self.t = np.linspace(0.0, self.cycles * period, num=PLOT_SAMPLES)
        w = 2.0 * np.pi * self.freq
        n = np.arange(1, NUM_HARMONICS + 1, dtype=np.float64)[:, None]
        phase = n * w * self.t[None, :]
        self._sin_basis = np.sin(phase)
        self._cos_basis = np.cos(phase)

    def _synthesize_and_render(self):
        self.signal = (
            self.dc_offset
            + self.sine_coef @ self._sin_basis
            + self.cos_coef @ self._cos_basis
        )
        self.mpl_widget.update_plots(
            t_seconds=self.t,
            signal=self.signal,
            sine_coef=self.sine_coef,
            cos_coef=self.cos_coef,
            freq_hz=self.freq,
            sine_bank_start=self.sine_bank.bank_start,
            cos_bank_start=self.cos_bank.bank_start,
        )
        self._update_status_bar()

    def _set_active_preset_ui(self, preset_key):
        self.active_preset = preset_key
        for key, btn in self.preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == preset_key)
            btn.blockSignals(False)

    def apply_preset(self, preset_key: str):
        self.sine_coef.fill(0.0)
        self.cos_coef.fill(0.0)
        self.dc_offset = 0.0
        self.dc_spin.blockSignals(True)
        self.dc_spin.setValue(0.0)
        self.dc_spin.blockSignals(False)

        limit = self.preset_harmonics
        n = np.arange(1, limit + 1, dtype=np.float64)

        if preset_key == "sine":
            self.sine_coef[0] = 1.0
        elif preset_key == "cosine":
            self.cos_coef[0] = 1.0
        elif preset_key == "triangle":
            odd_mask = (n % 2) == 1
            self.cos_coef[:limit][odd_mask] = (8.0 / (np.pi ** 2)) / (n[odd_mask] ** 2)
        elif preset_key == "sawtooth":
            signs = np.where((n % 2) == 1, 1.0, -1.0)
            self.sine_coef[:limit] = (2.0 / np.pi) * signs / n
        elif preset_key == "square":
            odd_mask = (n % 2) == 1
            # Scaled by pi/4 so b_1 = 1.00 fits cleanly inside the [-1, 1] fader range
            self.sine_coef[:limit][odd_mask] = 1.0 / n[odd_mask]

        self._set_active_preset_ui(preset_key)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    def clear_all(self):
        self.sine_coef.fill(0.0)
        self.cos_coef.fill(0.0)
        self.dc_offset = 0.0
        self.dc_spin.blockSignals(True)
        self.dc_spin.setValue(0.0)
        self.dc_spin.blockSignals(False)
        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    # ------------------------------------------------------------------
    # Event Handlers
    # ------------------------------------------------------------------
    def _on_sine_coef_changed(self, harmonic_idx: int, value: float):
        self.sine_coef[harmonic_idx] = value
        self._set_active_preset_ui(None)
        self._synthesize_and_render()

    def _on_cos_coef_changed(self, harmonic_idx: int, value: float):
        self.cos_coef[harmonic_idx] = value
        self._set_active_preset_ui(None)
        self._synthesize_and_render()

    def _on_bank_changed(self, _bank_start: int):
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    def _zero_sine_bank(self, bank_start: int):
        self.sine_coef[bank_start : bank_start + BANK_SIZE] = 0.0
        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self._synthesize_and_render()

    def _zero_cos_bank(self, bank_start: int):
        self.cos_coef[bank_start : bank_start + BANK_SIZE] = 0.0
        self._set_active_preset_ui(None)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    def _on_freq_changed(self, value: float):
        self.freq = float(value)
        self.note_badge.setText(freq_to_note(self.freq))
        self.sine_bank.set_frequency(self.freq)
        self.cos_bank.set_frequency(self.freq)
        self._rebuild_time_basis()
        self._synthesize_and_render()

    def _on_duration_changed(self, value: float):
        self.duration = float(value)

    def _on_volume_changed(self, raw_value: int):
        self.volume = raw_value / 100.0
        self._update_status_bar()

    def _on_dc_changed(self, value: float):
        self.dc_offset = float(value)
        self._synthesize_and_render()

    def _on_cycles_changed(self, value: int):
        self.cycles = int(value)
        self._rebuild_time_basis()
        self._synthesize_and_render()

    def _on_terms_changed(self, value: int):
        self.preset_harmonics = int(value)
        if self.active_preset is not None:
            self.apply_preset(self.active_preset)

    # ------------------------------------------------------------------
    # Audio Engine (Non-blocking, Nyquist band-limited)
    # ------------------------------------------------------------------
    def _synthesize_audio(self) -> np.ndarray:
        num_samples = int(round(self.duration * AUDIO_SAMPLE_RATE))
        t_audio = np.arange(num_samples, dtype=np.float64) / AUDIO_SAMPLE_RATE
        w = 2.0 * np.pi * self.freq
        nyquist = AUDIO_SAMPLE_RATE * 0.5

        audio = np.zeros(num_samples, dtype=np.float64)

        active_sin = np.flatnonzero(np.abs(self.sine_coef) > 1e-6)
        for idx in active_sin:
            n = idx + 1
            if n * self.freq < nyquist:
                audio += self.sine_coef[idx] * np.sin(n * w * t_audio)

        active_cos = np.flatnonzero(np.abs(self.cos_coef) > 1e-6)
        for idx in active_cos:
            n = idx + 1
            if n * self.freq < nyquist:
                audio += self.cos_coef[idx] * np.cos(n * w * t_audio)

        peak = float(np.max(np.abs(audio)))
        if peak > 1.0:
            audio /= peak

        # Smooth 15 ms cosine fade-in / fade-out to avoid clicks
        fade_len = min(int(0.015 * AUDIO_SAMPLE_RATE), num_samples // 4)
        if fade_len > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len)))
            audio[:fade_len] *= ramp
            audio[-fade_len:] *= ramp[::-1]

        return (audio * self.volume * 0.85).astype(np.float32)

    def toggle_playback(self):
        if self._is_playing:
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self):
        try:
            audio = self._synthesize_audio()
            if not np.any(audio):
                self.status_bar.showMessage("Signal is silent — raise a fader or select a preset.", 3000)
                return
            sd.stop()
            sd.play(audio, samplerate=AUDIO_SAMPLE_RATE, blocking=False)
            self._set_playing_state(True)
            self._play_timer.start(int(self.duration * 1000) + 80)
        except Exception as exc:
            self._set_playing_state(False)
            self.status_bar.showMessage(f"Audio playback error: {exc}", 5000)

    def stop_playback(self):
        self._play_timer.stop()
        try:
            sd.stop()
        except Exception:
            pass
        self._set_playing_state(False)

    def _on_playback_finished(self):
        self._set_playing_state(False)

    def _set_playing_state(self, playing: bool):
        self._is_playing = playing
        self.play_btn.setProperty("playing", playing)
        self.play_btn.setText("■  Stop" if playing else "▶  Play")
        self.play_btn.style().unpolish(self.play_btn)
        self.play_btn.style().polish(self.play_btn)
        self._update_status_bar()

    def _update_status_bar(self):
        active_sin = int(np.count_nonzero(np.abs(self.sine_coef) > 1e-4))
        active_cos = int(np.count_nonzero(np.abs(self.cos_coef) > 1e-4))
        peak = float(np.max(np.abs(self.signal))) if len(self.signal) else 0.0
        state = "Playing..." if self._is_playing else "Ready"
        note = freq_to_note(self.freq)
        self.status_bar.showMessage(
            f"{state}   |   f₀ = {self.freq:g} Hz ({note})   |   "
            f"Active harmonics: {active_sin} sin, {active_cos} cos   |   "
            f"Peak: {peak:.2f}   |   Vol: {int(round(self.volume * 100))}%   "
            f"(Double-click any fader to reset)"
        )

    def closeEvent(self, event):
        self.stop_playback()
        super().closeEvent(event)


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
