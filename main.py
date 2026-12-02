import json
import math
import sys
import wave
from pathlib import Path
import numpy as np
import sounddevice as sd

from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from epicycles import EpicycleWidget
from mplwidget import ACTIVE_EPS, MplWidget
from piano import PianoStripWidget


NUM_HARMONICS = 100
BANK_SIZE = 10
DEFAULT_AUDIO_SAMPLE_RATE = 44100
WAVETABLE_SIZE = 8192
AUDIO_BLOCKSIZE = 1024
AUDIO_LATENCY_SEC = 0.06
MIN_FREQ_HZ = 55.0
MAX_FREQ_HZ = 2200.0  # Covers full piano range up to C7 (2093.0 Hz)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def freq_to_note(freq_hz: float) -> str:
    if freq_hz <= 0:
        return ""
    midi = int(round(69 + 12 * np.log2(freq_hz / 440.0)))
    note = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{note}{octave}"


def compute_ideal_waveform(
    preset_key: str | None, t_seconds: np.ndarray, freq_hz: float
) -> np.ndarray | None:
    """Return the exact analytical target waveform for a preset, or None."""
    if preset_key is None or len(t_seconds) == 0:
        return None
    w = 2.0 * np.pi * freq_hz
    if preset_key == "sine":
        return np.sin(w * t_seconds)
    if preset_key == "cosine":
        return np.cos(w * t_seconds)
    if preset_key == "triangle":
        return (2.0 / np.pi) * np.arcsin(np.clip(np.cos(w * t_seconds), -1.0, 1.0))
    if preset_key == "sawtooth":
        return 2.0 * (((t_seconds * freq_hz + 0.5) % 1.0) - 0.5)
    if preset_key == "square":
        return (np.pi / 4.0) * np.where(np.sin(w * t_seconds) >= 0.0, 1.0, -1.0)
    return None


def render_harmonics_block(
    phases_1: np.ndarray,
    freq_hz: float,
    sine_coef: np.ndarray,
    cos_coef: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """Synthesize band-limited Fourier series samples using Chebyshev recurrence."""
    out = np.zeros(len(phases_1), dtype=np.float64)
    if freq_hz <= 0 or len(phases_1) == 0:
        return out

    nyquist = sample_rate * 0.5
    max_audible = min(NUM_HARMONICS, int(np.floor((nyquist - 1e-6) / freq_hz)))
    if max_audible < 1:
        return out

    audible_active = np.flatnonzero(
        (np.abs(sine_coef[:max_audible]) > ACTIVE_EPS)
        | (np.abs(cos_coef[:max_audible]) > ACTIVE_EPS)
    )
    if len(audible_active) == 0:
        return out

    top_n = int(audible_active[-1]) + 1
    c1 = np.cos(phases_1)
    s1 = np.sin(phases_1)
    two_c1 = 2.0 * c1

    c_prev = np.ones_like(c1)
    s_prev = np.zeros_like(s1)
    c_curr = c1
    s_curr = s1

    for n in range(1, top_n + 1):
        idx = n - 1
        b_n = sine_coef[idx]
        a_n = cos_coef[idx]
        if abs(b_n) > ACTIVE_EPS:
            out += b_n * s_curr
        if abs(a_n) > ACTIVE_EPS:
            out += a_n * c_curr
        if n < top_n:
            c_next = two_c1 * c_curr - c_prev
            s_next = two_c1 * s_curr - s_prev
            c_prev, c_curr = c_curr, c_next
            s_prev, s_curr = s_curr, s_next

    return out


def build_bandlimited_wavetable(
    sine_coef: np.ndarray,
    cos_coef: np.ndarray,
    freq_hz: float,
    sample_rate: float,
) -> np.ndarray:
    """Build a peak-safe single-period band-limited wavetable (+1 guard sample) via irfft."""
    table_ext = np.zeros(WAVETABLE_SIZE + 1, dtype=np.float64)
    if freq_hz <= 0 or sample_rate <= 0:
        return table_ext

    nyquist = sample_rate * 0.5
    max_audible = min(NUM_HARMONICS, int(np.floor((nyquist - 1e-6) / freq_hz)))
    if max_audible < 1:
        return table_ext

    a = cos_coef[:max_audible]
    b = sine_coef[:max_audible]
    if not (np.any(np.abs(a) > ACTIVE_EPS) or np.any(np.abs(b) > ACTIVE_EPS)):
        return table_ext

    spec = np.zeros(WAVETABLE_SIZE // 2 + 1, dtype=np.complex128)
    # irfft(X, n=L)[k] = (2/L) * Re(sum X[n] e^{i n theta_k})
    # X[n] = (L/2) * (a_n - 1j * b_n) reproduces a_n*cos(n*theta) + b_n*sin(n*theta) exactly
    spec[1 : max_audible + 1] = (WAVETABLE_SIZE * 0.5) * (a - 1j * b)
    table = np.fft.irfft(spec, n=WAVETABLE_SIZE)

    peak = float(np.max(np.abs(table)))
    if peak > 1.0:
        table = table / peak

    table_ext[:WAVETABLE_SIZE] = table
    table_ext[WAVETABLE_SIZE] = table[0]
    return table_ext


def sample_wavetable(table_ext: np.ndarray, phases_1: np.ndarray) -> np.ndarray:
    """Fast vectorized linear interpolation from a periodic wavetable."""
    pos = (phases_1 * (WAVETABLE_SIZE / (2.0 * np.pi))) % WAVETABLE_SIZE
    idx = pos.astype(np.intp)
    frac = pos - idx
    return table_ext[idx] + frac * (table_ext[idx + 1] - table_ext[idx])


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

QPushButton.toggleBtn {{
    padding: 5px 11px;
    border-radius: 7px;
    font-size: 11px;
}}

QPushButton.toggleBtn:checked {{
    background-color: #132a3a;
    color: #38bdf8;
    border: 1px solid #38bdf8;
}}

QPushButton.segBtn {{
    background-color: #0d1117;
    color: #8b949e;
    border: 1px solid #262c36;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 11px;
    font-weight: 600;
}}

QPushButton.segBtn:hover {{
    color: #e6edf3;
    border-color: #484f58;
}}

QPushButton.segBtn:checked {{
    background-color: #132a3a;
    color: #38bdf8;
    border: 1px solid #38bdf8;
}}

QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: #484f58;
    background-color: #12161d;
    border-color: #21262d;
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


class ChevronComboBox(QComboBox):
    """QComboBox with a crisp anti-aliased chevron painted via QPainter."""

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor("#8b949e"), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)

        cx = self.width() - 11.0
        cy = self.height() / 2.0 + 1.0
        painter.drawPolyline(
            [
                QPointF(cx - 3.5, cy - 2.0),
                QPointF(cx, cy + 1.5),
                QPointF(cx + 3.5, cy - 2.0),
            ]
        )
        painter.end()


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

        self.bank_combo = ChevronComboBox()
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
            val_lbl.setMinimumWidth(42)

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
        aval = abs(val)
        if aval <= ACTIVE_EPS:
            return "0.00"
        if aval < 0.0005:
            return "+<.001" if val > 0 else "-<.001"
        if aval < 0.005:
            sign = "+" if val > 0 else "-"
            return f"{sign}{aval:.3f}".replace(f"{sign}0", sign, 1)
        return f"{val:+.2f}"


class FourierSynthWindow(QMainWindow):
    """Modern Fourier Series visualizer and real-time audio synthesizer."""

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
        self.show_ideal = True
        self._last_rms_error = None
        self._last_energy_pct = None

        self.sine_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self.cos_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self.t = np.array([], dtype=np.float64)
        self.signal = np.array([], dtype=np.float64)
        self._sin_basis = np.empty((NUM_HARMONICS, 0), dtype=np.float64)
        self._cos_basis = np.empty((NUM_HARMONICS, 0), dtype=np.float64)

        # Streaming audio state
        self.loop_audio = False
        self._is_playing = False
        self._piano_playing = False
        self._playback_gen = 0
        self._finished_gen = -1
        self._audio_underflows = 0
        self._audio_stream = None
        self._audio_sample_rate = self._detect_sample_rate()
        self._audio_phase = 0.0
        self._audio_cursor = 0
        self._audio_total_samples = 0
        self._audio_fade_len = 0
        self._audio_looping = False
        self._audio_fadeout_pos = -1

        empty_table = np.zeros(WAVETABLE_SIZE + 1, dtype=np.float64)
        self._audio_params = (self.freq, self.volume, empty_table)
        self._cb_prev_freq = self.freq
        self._cb_prev_vol = self.volume
        self._cb_prev_table = empty_table

        # Lightweight main-thread watcher so PortAudio threads never call Qt directly
        self._stream_watch_timer = QTimer(self)
        self._stream_watch_timer.setInterval(40)
        self._stream_watch_timer.timeout.connect(self._poll_audio_stream)

        # Leading + trailing throttle (~30 FPS) so rapid slider drags don't starve the GIL
        self._render_pending = False
        self._render_cooldown_timer = QTimer(self)
        self._render_cooldown_timer.setSingleShot(True)
        self._render_cooldown_timer.setInterval(33)
        self._render_cooldown_timer.timeout.connect(self._flush_deferred_render)

        self._build_ui()
        self._space_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._space_shortcut.activated.connect(self.toggle_playback)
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

        # Plot card (Waveform + Spectrum  |  Animated Epicycles)
        plot_card = QFrame()
        plot_card.setProperty("class", "card")
        plot_layout = QVBoxLayout(plot_card)
        plot_layout.setContentsMargins(12, 8, 12, 8)
        plot_layout.setSpacing(6)

        plot_header = QHBoxLayout()
        plot_header.setSpacing(6)

        view_lbl = QLabel("View")
        view_lbl.setProperty("class", "muted")
        plot_header.addWidget(view_lbl)

        self.view_mode_buttons = {}
        for view_key, label in (
            ("plots", "Waveform + Spectrum"),
            ("epicycles", "Epicycles"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(view_key == "plots")
            btn.setProperty("class", "segBtn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, v=view_key: self._on_view_mode_changed(v))
            plot_header.addWidget(btn)
            self.view_mode_buttons[view_key] = btn

        plot_header.addStretch(1)

        # Right-side controls for Waveform + Spectrum
        self.spec_controls_widget = QWidget()
        spec_row = QHBoxLayout(self.spec_controls_widget)
        spec_row.setContentsMargins(0, 0, 0, 0)
        spec_row.setSpacing(6)

        spec_lbl = QLabel("Spectrum")
        spec_lbl.setProperty("class", "muted")
        spec_row.addWidget(spec_lbl)

        self.spec_mode_buttons = {}
        for mode_key, label in (
            ("signed", "Signed"),
            ("mag_phase", "Mag && Phase"),
            ("db", "Log (dB)"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(mode_key == "signed")
            btn.setProperty("class", "segBtn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, m=mode_key: self._on_spectrum_mode_changed(m))
            spec_row.addWidget(btn)
            self.spec_mode_buttons[mode_key] = btn

        # Right-side controls for Epicycles
        self.epi_controls_widget = QWidget()
        epi_row = QHBoxLayout(self.epi_controls_widget)
        epi_row.setContentsMargins(0, 0, 0, 0)
        epi_row.setSpacing(6)

        self.epi_pause_btn = QPushButton("Pause")
        self.epi_pause_btn.setCheckable(True)
        self.epi_pause_btn.setProperty("class", "segBtn")
        self.epi_pause_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.epi_pause_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.epi_pause_btn.toggled.connect(self._on_epi_pause_toggled)
        epi_row.addWidget(self.epi_pause_btn)

        spd_lbl = QLabel("Speed")
        spd_lbl.setProperty("class", "muted")
        self.epi_speed_spin = QDoubleSpinBox()
        self.epi_speed_spin.setRange(0.1, 4.0)
        self.epi_speed_spin.setDecimals(1)
        self.epi_speed_spin.setSingleStep(0.2)
        self.epi_speed_spin.setSuffix("x")
        self.epi_speed_spin.setValue(1.0)
        self.epi_speed_spin.setFixedWidth(64)
        self.epi_speed_spin.valueChanged.connect(self._on_epi_speed_changed)

        circ_lbl = QLabel("Circles")
        circ_lbl.setProperty("class", "muted")
        self.epi_circles_spin = QSpinBox()
        self.epi_circles_spin.setRange(1, 50)
        self.epi_circles_spin.setValue(20)
        self.epi_circles_spin.setFixedWidth(56)
        self.epi_circles_spin.valueChanged.connect(self._on_epi_circles_changed)

        for w_item in (spd_lbl, self.epi_speed_spin, circ_lbl, self.epi_circles_spin):
            epi_row.addWidget(w_item)

        self.epi_controls_widget.setVisible(False)
        plot_header.addWidget(self.spec_controls_widget)
        plot_header.addWidget(self.epi_controls_widget)
        plot_layout.addLayout(plot_header)

        self.viz_stack = QStackedWidget()
        self.mpl_widget = MplWidget()
        self.epicycle_widget = EpicycleWidget()
        self.viz_stack.addWidget(self.mpl_widget)
        self.viz_stack.addWidget(self.epicycle_widget)
        plot_layout.addWidget(self.viz_stack, 1)
        splitter.addWidget(plot_card)

        # Harmonic mixer area (slim tools row + Sine/Cosine cards)
        mixer_wrapper = QWidget()
        mixer_outer = QVBoxLayout(mixer_wrapper)
        mixer_outer.setContentsMargins(0, 0, 0, 0)
        mixer_outer.setSpacing(8)

        self.tools_bar = QHBoxLayout()
        self.tools_bar.setContentsMargins(2, 0, 2, 0)
        self.tools_bar.setSpacing(6)

        sculpt_lbl = QLabel("Sculpt")
        sculpt_lbl.setProperty("class", "muted")
        self.tools_bar.addWidget(sculpt_lbl)

        for label, tooltip, handler in (
            ("Odd Only", "Keep only odd harmonics (n = 1, 3, 5, ...)", self.keep_odd_harmonics),
            ("Even Only", "Keep only even harmonics (n = 2, 4, 6, ...)", self.keep_even_harmonics),
            ("Randomize", "Generate a musical 1/n-weighted random harmonic timbre", self.randomize_harmonics),
            ("Normalize", "Scale harmonics proportionally for unit peak amplitude", self.normalize_harmonics),
        ):
            btn = QPushButton(label)
            btn.setProperty("class", "subtleBtn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tooltip)
            btn.clicked.connect(handler)
            self.tools_bar.addWidget(btn)

        self.tools_bar.addStretch(1)

        file_lbl = QLabel("File")
        file_lbl.setProperty("class", "muted")
        self.tools_bar.addWidget(file_lbl)

        for label, tooltip, handler in (
            ("Load Patch", "Load harmonic coefficients and settings from a JSON patch", self.load_patch_dialog),
            ("Save Patch", "Save current harmonic coefficients and settings to a JSON patch", self.save_patch_dialog),
            ("Export WAV", "Render and save the current waveform as a 16-bit PCM WAV file", self.export_wav_dialog),
        ):
            btn = QPushButton(label)
            btn.setProperty("class", "subtleBtn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tooltip)
            btn.clicked.connect(handler)
            self.tools_bar.addWidget(btn)

        mixer_outer.addLayout(self.tools_bar)

        mixer_layout = QHBoxLayout()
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
        mixer_outer.addLayout(mixer_layout, 1)
        splitter.addWidget(mixer_wrapper)

        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([380, 270])

        main_layout.addWidget(splitter, 1)

        self.piano_strip = PianoStripWidget()
        self.piano_strip.setVisible(False)
        self.piano_strip.notePressed.connect(self._on_piano_note_pressed)
        self.piano_strip.noteReleased.connect(self._on_piano_note_released)
        main_layout.addWidget(self.piano_strip)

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
        self.freq_spin.setRange(MIN_FREQ_HZ, MAX_FREQ_HZ)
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

        self.loop_btn = QPushButton("∞ Loop")
        self.loop_btn.setCheckable(True)
        self.loop_btn.setProperty("class", "toggleBtn")
        self.loop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.loop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.loop_btn.setToolTip("Play continuously while shaping harmonics")
        self.loop_btn.toggled.connect(self._on_loop_toggled)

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
        self.play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.play_btn.setToolTip("Play or stop audio (Space)")
        self.play_btn.clicked.connect(self.toggle_playback)

        for widget in (
            freq_lbl,
            self.freq_spin,
            self.note_badge,
            dur_lbl,
            self.dur_spin,
            self.loop_btn,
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

        # Piano strip toggle
        self.piano_btn = QPushButton("♪ Piano")
        self.piano_btn.setCheckable(True)
        self.piano_btn.setProperty("class", "toggleBtn")
        self.piano_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.piano_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.piano_btn.setToolTip("Show playable 2-octave piano strip (also plays via keys A-K)")
        self.piano_btn.toggled.connect(self._on_piano_toggled)

        # Ideal target overlay toggle
        self.ideal_btn = QPushButton("Ideal")
        self.ideal_btn.setCheckable(True)
        self.ideal_btn.setChecked(self.show_ideal)
        self.ideal_btn.setProperty("class", "toggleBtn")
        self.ideal_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.ideal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ideal_btn.setToolTip("Overlay exact analytical preset curve and RMS error")
        self.ideal_btn.toggled.connect(self._on_ideal_toggled)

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
        clear_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clear_all)

        for widget in (
            self.piano_btn,
            self.ideal_btn,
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
        # Scale sample count with cycles so even harmonic n=100 has >=12 samples/period (zero visual aliasing)
        num_samples = max(2000, self.cycles * 1200)
        period = 1.0 / self.freq
        self.t = np.linspace(0.0, self.cycles * period, num=num_samples)
        w = 2.0 * np.pi * self.freq
        n = np.arange(1, NUM_HARMONICS + 1, dtype=np.float64)[:, None]
        phase = n * w * self.t[None, :]
        self._sin_basis = np.sin(phase)
        self._cos_basis = np.cos(phase)

    def _publish_audio_params(self, rebuild_table: bool = True):
        if rebuild_table:
            table = build_bandlimited_wavetable(
                self.sine_coef, self.cos_coef, self.freq, self._audio_sample_rate
            )
        else:
            table = self._audio_params[2]
        self._audio_params = (self.freq, self.volume, table)

    def _schedule_render(self):
        """Publish audio immediately, and throttle heavy Matplotlib redraws to ~30 FPS."""
        self._publish_audio_params(rebuild_table=True)
        if not self._render_cooldown_timer.isActive():
            self._render_pending = False
            self._render_visuals()
            self._render_cooldown_timer.start()
        else:
            self._render_pending = True

    def _flush_deferred_render(self):
        if self._render_pending:
            self._render_pending = False
            self._render_visuals()
            self._render_cooldown_timer.start()

    def _synthesize_and_render(self):
        self._render_pending = False
        self._render_cooldown_timer.stop()
        self._publish_audio_params(rebuild_table=True)
        self._render_visuals()

    def _render_visuals(self):
        self.signal = (
            self.dc_offset
            + self.sine_coef @ self._sin_basis
            + self.cos_coef @ self._cos_basis
        )

        ideal_sig = None
        rms_err = None
        energy_pct = None
        if self.show_ideal and self.active_preset is not None:
            ideal_sig = compute_ideal_waveform(self.active_preset, self.t, self.freq)
            if ideal_sig is not None and len(ideal_sig) == len(self.signal):
                diff = self.signal - ideal_sig
                mse = float(np.mean(diff ** 2))
                ideal_power = float(np.mean(ideal_sig ** 2))
                rms_err = float(np.sqrt(mse))
                energy_pct = (
                    float(np.clip(100.0 * (1.0 - mse / ideal_power), 0.0, 100.0))
                    if ideal_power > 1e-12
                    else 100.0
                )

        self._last_rms_error = rms_err
        self._last_energy_pct = energy_pct

        self.mpl_widget.update_plots(
            t_seconds=self.t,
            signal=self.signal,
            sine_coef=self.sine_coef,
            cos_coef=self.cos_coef,
            freq_hz=self.freq,
            ideal_signal=ideal_sig,
            rms_error=rms_err,
            energy_pct=energy_pct,
        )
        self.epicycle_widget.set_coefficients(
            self.sine_coef, self.cos_coef, self.dc_offset, self.cycles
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

    def keep_odd_harmonics(self):
        self.sine_coef[1::2] = 0.0
        self.cos_coef[1::2] = 0.0
        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    def keep_even_harmonics(self):
        self.sine_coef[0::2] = 0.0
        self.cos_coef[0::2] = 0.0
        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    def randomize_harmonics(self):
        rng = np.random.default_rng()
        self.sine_coef.fill(0.0)
        self.cos_coef.fill(0.0)
        self.dc_offset = 0.0
        self.dc_spin.blockSignals(True)
        self.dc_spin.setValue(0.0)
        self.dc_spin.blockSignals(False)

        limit = min(20, max(6, self.preset_harmonics))
        n = np.arange(1, limit + 1, dtype=np.float64)
        rolloff = 1.0 / (n ** 1.15)

        sin_vals = rng.uniform(-1.0, 1.0, size=limit) * rolloff
        cos_vals = rng.uniform(-1.0, 1.0, size=limit) * rolloff

        # Keep upper harmonics moderately sparse for cleaner musical timbres
        if limit > 1:
            sin_vals[1:] *= rng.random(limit - 1) < 0.55
            cos_vals[1:] *= rng.random(limit - 1) < 0.45

        # Ensure a clear audible fundamental
        sin_vals[0] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 0.90))

        self.sine_coef[:limit] = np.round(np.clip(sin_vals, -1.0, 1.0), 2)
        self.cos_coef[:limit] = np.round(np.clip(cos_vals, -1.0, 1.0), 2)

        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    def normalize_harmonics(self):
        if self._render_pending:
            self._render_pending = False
            self._render_cooldown_timer.stop()
            self.signal = (
                self.dc_offset
                + self.sine_coef @ self._sin_basis
                + self.cos_coef @ self._cos_basis
            )
        max_coef = float(
            max(np.max(np.abs(self.sine_coef)), np.max(np.abs(self.cos_coef)))
        )
        if max_coef <= ACTIVE_EPS:
            self.status_bar.showMessage("Nothing to normalize — all harmonics are 0.", 3000)
            return

        ac_signal = self.signal - self.dc_offset if len(self.signal) else self.signal
        ac_peak = float(np.max(np.abs(ac_signal))) if len(ac_signal) else max_coef
        if ac_peak <= ACTIVE_EPS:
            return

        # Scale toward unit waveform peak while preserving ratios within [-1, 1] faders
        scale = min(1.0 / ac_peak, 1.0 / max_coef)
        self.sine_coef *= scale
        self.cos_coef *= scale
        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    # ------------------------------------------------------------------
    # WAV Export & JSON Patch Save / Load
    # ------------------------------------------------------------------
    def export_wav_to_path(self, path: str | Path) -> Path:
        reason = self._preflight_audio_check()
        if reason is not None:
            raise ValueError(reason)

        out_path = Path(path)
        audio = self._synthesize_audio()
        pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(self._audio_sample_rate))
            wf.writeframes(pcm16.tobytes())

        return out_path

    def export_wav_dialog(self):
        reason = self._preflight_audio_check()
        if reason is not None:
            self.status_bar.showMessage(reason, 4000)
            return

        default_name = f"fourier_{int(round(self.freq))}Hz.wav"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Synthesized Audio", default_name, "WAV Audio (*.wav)"
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".wav"):
            file_path += ".wav"

        try:
            saved = self.export_wav_to_path(file_path)
            self.status_bar.showMessage(
                f"Exported {saved.name} ({self.duration:g} s @ {self._audio_sample_rate} Hz, 16-bit PCM)",
                5000,
            )
        except Exception as exc:
            self.status_bar.showMessage(f"WAV export failed: {exc}", 5000)

    def save_patch_to_path(self, path: str | Path) -> Path:
        out_path = Path(path)
        payload = {
            "version": 1,
            "freq": float(self.freq),
            "duration": float(self.duration),
            "cycles": int(self.cycles),
            "dc_offset": round(float(self.dc_offset), 6),
            "sine_coef": {
                str(i + 1): round(float(v), 6)
                for i, v in enumerate(self.sine_coef)
                if abs(v) > ACTIVE_EPS
            },
            "cos_coef": {
                str(i + 1): round(float(v), 6)
                for i, v in enumerate(self.cos_coef)
                if abs(v) > ACTIVE_EPS
            },
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path

    def save_patch_dialog(self):
        default_name = f"fourier_patch_{int(round(self.freq))}Hz.json"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Harmonic Patch", default_name, "JSON Patch (*.json)"
        )
        if not file_path:
            return
        if not file_path.lower().endswith(".json"):
            file_path += ".json"

        try:
            saved = self.save_patch_to_path(file_path)
            self.status_bar.showMessage(f"Saved patch to {saved.name}", 4000)
        except Exception as exc:
            self.status_bar.showMessage(f"Failed to save patch: {exc}", 5000)

    def load_patch_from_path(self, path: str | Path) -> Path:
        in_path = Path(path)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid patch format: expected a JSON object.")

        new_sin = np.zeros(NUM_HARMONICS, dtype=np.float64)
        new_cos = np.zeros(NUM_HARMONICS, dtype=np.float64)

        def _finite_float(raw_val, name: str) -> float:
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite numeric value for '{name}'.")
            return val

        def _fill(target: np.ndarray, raw, field_name: str):
            if isinstance(raw, dict):
                for k, v in raw.items():
                    n = int(k)
                    if 1 <= n <= NUM_HARMONICS:
                        target[n - 1] = float(np.clip(_finite_float(v, f"{field_name}[{k}]"), -1.0, 1.0))
            elif isinstance(raw, list):
                for idx, v in enumerate(raw[:NUM_HARMONICS]):
                    target[idx] = float(np.clip(_finite_float(v, f"{field_name}[{idx}]"), -1.0, 1.0))

        _fill(new_sin, data.get("sine_coef", {}), "sine_coef")
        _fill(new_cos, data.get("cos_coef", {}), "cos_coef")

        self.sine_coef = new_sin
        self.cos_coef = new_cos

        if "freq" in data:
            self.freq = float(np.clip(_finite_float(data["freq"], "freq"), MIN_FREQ_HZ, MAX_FREQ_HZ))
            self.freq_spin.blockSignals(True)
            self.freq_spin.setValue(self.freq)
            self.freq_spin.blockSignals(False)
            self.note_badge.setText(freq_to_note(self.freq))
            self.sine_bank.set_frequency(self.freq)
            self.cos_bank.set_frequency(self.freq)

        if "duration" in data:
            self.duration = float(np.clip(_finite_float(data["duration"], "duration"), 0.2, 10.0))
            self.dur_spin.blockSignals(True)
            self.dur_spin.setValue(self.duration)
            self.dur_spin.blockSignals(False)

        if "cycles" in data:
            cyc_val = int(round(_finite_float(data["cycles"], "cycles")))
            self.cycles = int(np.clip(cyc_val, 1, 6))
            self.cycles_spin.blockSignals(True)
            self.cycles_spin.setValue(self.cycles)
            self.cycles_spin.blockSignals(False)

        self.dc_offset = float(np.clip(_finite_float(data.get("dc_offset", 0.0), "dc_offset"), -1.0, 1.0))
        self.dc_spin.blockSignals(True)
        self.dc_spin.setValue(self.dc_offset)
        self.dc_spin.blockSignals(False)

        self._set_active_preset_ui(None)
        self._rebuild_time_basis()
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()
        return in_path

    def load_patch_dialog(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Harmonic Patch", "", "JSON Patch (*.json)"
        )
        if not file_path:
            return

        try:
            loaded = self.load_patch_from_path(file_path)
            self.status_bar.showMessage(f"Loaded patch from {loaded.name}", 4000)
        except Exception as exc:
            self.status_bar.showMessage(f"Failed to load patch: {exc}", 5000)

    # ------------------------------------------------------------------
    # Event Handlers
    # ------------------------------------------------------------------
    def _on_sine_coef_changed(self, harmonic_idx: int, value: float):
        self.sine_coef[harmonic_idx] = value
        self._set_active_preset_ui(None)
        self._schedule_render()

    def _on_cos_coef_changed(self, harmonic_idx: int, value: float):
        self.cos_coef[harmonic_idx] = value
        self._set_active_preset_ui(None)
        self._schedule_render()

    def _on_bank_changed(self, _bank_start: int):
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)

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
        self._schedule_render()

    def _on_duration_changed(self, value: float):
        self.duration = float(value)

    def _on_loop_toggled(self, checked: bool):
        self.loop_audio = bool(checked)
        self.dur_spin.setEnabled(not self.loop_audio)
        self._audio_looping = self.loop_audio
        if not self.loop_audio and self._is_playing:
            # Switch cleanly to finite remaining duration from current cursor
            sr = self._audio_sample_rate
            self._audio_total_samples = self._audio_cursor + max(1, int(round(self.duration * sr)))
        self._update_status_bar()

    def _on_volume_changed(self, raw_value: int):
        self.volume = raw_value / 100.0
        self._publish_audio_params(rebuild_table=False)
        self._update_status_bar()

    def _on_dc_changed(self, value: float):
        self.dc_offset = float(value)
        self._set_active_preset_ui(None)
        self._synthesize_and_render()

    def _on_cycles_changed(self, value: int):
        self.cycles = int(value)
        self._rebuild_time_basis()
        self._synthesize_and_render()

    def _on_terms_changed(self, value: int):
        self.preset_harmonics = int(value)
        if self.active_preset is not None:
            self.apply_preset(self.active_preset)

    def _on_ideal_toggled(self, checked: bool):
        self.show_ideal = bool(checked)
        self._synthesize_and_render()

    def _on_piano_toggled(self, checked: bool):
        self.piano_strip.setVisible(bool(checked))
        if not checked:
            self.piano_strip.release_all()

    def _on_piano_note_pressed(self, _midi: int, freq_hz: float):
        clamped = float(np.clip(freq_hz, MIN_FREQ_HZ, MAX_FREQ_HZ))
        self.freq_spin.setValue(clamped)
        self._piano_playing = True
        if not self._is_playing or self._audio_fadeout_pos >= 0:
            self.start_playback(force_loop=True)
        else:
            # Ensure a held piano note does not cut off if a finite Play clip was already running
            self._audio_looping = True

    def _on_piano_note_released(self, _midi: int):
        if self._piano_playing:
            self._piano_playing = False
            if not self.loop_audio:
                self.stop_playback(smooth=True)

    def _on_spectrum_mode_changed(self, mode: str):
        for key, btn in self.spec_mode_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == mode)
            btn.blockSignals(False)
        self.mpl_widget.set_spectrum_mode(mode)
        self._synthesize_and_render()

    def _on_view_mode_changed(self, view_key: str):
        for key, btn in self.view_mode_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == view_key)
            btn.blockSignals(False)
        is_epi = view_key == "epicycles"
        self.viz_stack.setCurrentIndex(1 if is_epi else 0)
        self.spec_controls_widget.setVisible(not is_epi)
        self.epi_controls_widget.setVisible(is_epi)
        self.epicycle_widget.set_active(is_epi)

    def _on_epi_pause_toggled(self, paused: bool):
        self.epi_pause_btn.setText("Resume" if paused else "Pause")
        self.epicycle_widget.set_paused(paused)

    def _on_epi_speed_changed(self, value: float):
        self.epicycle_widget.set_speed(value)

    def _on_epi_circles_changed(self, value: int):
        self.epicycle_widget.set_max_circles(value)

    # ------------------------------------------------------------------
    # Audio Engine (Live phase-continuous streaming, Nyquist band-limited)
    # ------------------------------------------------------------------
    @staticmethod
    def _detect_sample_rate() -> int:
        try:
            dev = sd.query_devices(kind="output")
            sr = int(round(dev.get("default_samplerate", DEFAULT_AUDIO_SAMPLE_RATE)))
            if 8000 <= sr <= 192000:
                return sr
        except Exception:
            pass
        return DEFAULT_AUDIO_SAMPLE_RATE

    def _preflight_audio_check(self) -> str | None:
        """Return a user-facing reason if playback would be silent, else None."""
        if self.volume <= 0.0:
            return "Volume is muted (0%) — turn up Vol to hear audio."

        has_active = bool(
            np.any(np.abs(self.sine_coef) > ACTIVE_EPS)
            or np.any(np.abs(self.cos_coef) > ACTIVE_EPS)
        )
        if not has_active:
            return "Signal is silent — raise a fader or select a preset."

        nyquist = self._audio_sample_rate * 0.5
        max_audible = min(NUM_HARMONICS, int(np.floor((nyquist - 1e-6) / self.freq)))
        has_audible = max_audible >= 1 and bool(
            np.any(np.abs(self.sine_coef[:max_audible]) > ACTIVE_EPS)
            or np.any(np.abs(self.cos_coef[:max_audible]) > ACTIVE_EPS)
        )
        if not has_audible:
            return (
                f"All active harmonics exceed Nyquist ({nyquist / 1000.0:.2f} kHz) "
                "— lower frequency or use lower harmonics."
            )
        return None

    def _synthesize_audio(self) -> np.ndarray:
        """Offline full-buffer render using Chebyshev recurrence (used by tests & export)."""
        sr = self._audio_sample_rate
        num_samples = int(round(self.duration * sr))
        phases_1 = (2.0 * np.pi * self.freq / sr) * np.arange(num_samples, dtype=np.float64)
        audio = render_harmonics_block(phases_1, self.freq, self.sine_coef, self.cos_coef, sr)

        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 1.0:
            audio /= peak

        fade_len = min(int(0.015 * sr), num_samples // 4)
        if fade_len > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len)))
            audio[:fade_len] *= ramp
            audio[-fade_len:] *= ramp[::-1]

        return np.clip(audio * self.volume * 0.85, -1.0, 1.0).astype(np.float32)

    def _audio_callback(self, outdata, frames, _time_info, status):
        if status and getattr(status, "output_underflow", False):
            self._audio_underflows += 1

        fade_len = self._audio_fade_len
        looping = self._audio_looping
        fadeout_pos = self._audio_fadeout_pos

        if fadeout_pos >= 0:
            remaining = max(0, fade_len - fadeout_pos)
            if remaining <= 0:
                outdata.fill(0.0)
                raise sd.CallbackStop()
            n_render = min(frames, remaining)
        elif not looping:
            remaining = self._audio_total_samples - self._audio_cursor
            if remaining <= 0:
                outdata.fill(0.0)
                raise sd.CallbackStop()
            n_render = min(frames, remaining)
        else:
            n_render = frames

        target_freq, target_vol, target_table = self._audio_params
        prev_freq = self._cb_prev_freq
        prev_vol = self._cb_prev_vol
        prev_table = self._cb_prev_table
        sr = self._audio_sample_rate

        # Smooth phase-continuous frequency ramp when pitch changes mid-stream
        if abs(target_freq - prev_freq) > 1e-6 and n_render > 1:
            alpha_f = np.linspace(0.0, 1.0, n_render, endpoint=False, dtype=np.float64)
            inst_steps = (2.0 * np.pi / sr) * (prev_freq + alpha_f * (target_freq - prev_freq))
            cum = np.empty(n_render, dtype=np.float64)
            cum[0] = 0.0
            np.cumsum(inst_steps[:-1], out=cum[1:])
            phases_1 = self._audio_phase + cum
            self._audio_phase = float((self._audio_phase + cum[-1] + inst_steps[-1]) % (2.0 * np.pi))
        else:
            step = 2.0 * np.pi * target_freq / sr
            phases_1 = self._audio_phase + step * np.arange(n_render, dtype=np.float64)
            self._audio_phase = float((self._audio_phase + step * n_render) % (2.0 * np.pi))

        # Smooth per-block crossfade when wavetable or volume changed (eliminates zipper noise)
        table_changed = target_table is not prev_table
        vol_changed = abs(target_vol - prev_vol) > 1e-6

        if table_changed and n_render > 1:
            alpha = np.linspace(0.0, 1.0, n_render, endpoint=False, dtype=np.float64)
            old_sig = sample_wavetable(prev_table, phases_1) * prev_vol
            new_sig = sample_wavetable(target_table, phases_1) * target_vol
            block = (old_sig + alpha * (new_sig - old_sig)) * 0.85
        elif vol_changed and n_render > 1:
            alpha = np.linspace(0.0, 1.0, n_render, endpoint=False, dtype=np.float64)
            gain = (prev_vol + alpha * (target_vol - prev_vol)) * 0.85
            block = sample_wavetable(target_table, phases_1) * gain
        else:
            block = sample_wavetable(target_table, phases_1) * (target_vol * 0.85)

        self._cb_prev_freq = target_freq
        self._cb_prev_vol = target_vol
        self._cb_prev_table = target_table

        # Apply smooth 15 ms cosine fade-in / fade-out across block boundaries
        if fade_len > 1:
            idx = self._audio_cursor + np.arange(n_render, dtype=np.int64)
            in_mask = idx < fade_len
            if np.any(in_mask):
                block[in_mask] *= 0.5 * (1.0 - np.cos(np.pi * idx[in_mask] / fade_len))

            if fadeout_pos >= 0:
                f_idx = fadeout_pos + np.arange(n_render, dtype=np.int64)
                dist = np.maximum(0, (fade_len - 1) - f_idx)
                block *= 0.5 * (1.0 - np.cos(np.pi * dist / fade_len))
            elif not looping:
                out_start = self._audio_total_samples - fade_len
                out_mask = idx >= out_start
                if np.any(out_mask):
                    dist = (self._audio_total_samples - 1) - idx[out_mask]
                    block[out_mask] *= 0.5 * (1.0 - np.cos(np.pi * dist / fade_len))

        outdata[:n_render, 0] = np.clip(block, -1.0, 1.0).astype(np.float32)
        if n_render < frames:
            outdata[n_render:, 0] = 0.0

        self._audio_cursor += n_render
        if fadeout_pos >= 0:
            self._audio_fadeout_pos += n_render
            if self._audio_fadeout_pos >= fade_len:
                raise sd.CallbackStop()
        elif not looping and self._audio_cursor >= self._audio_total_samples:
            raise sd.CallbackStop()

    def toggle_playback(self):
        if self._is_playing:
            self.stop_playback(smooth=True)
        else:
            self.start_playback()

    def start_playback(self, force_loop: bool = False):
        reason = self._preflight_audio_check()
        if reason is not None:
            self.status_bar.showMessage(reason, 4000)
            return

        self._close_audio_stream()
        try:
            sr = self._audio_sample_rate
            total = max(1, int(round(self.duration * sr)))
            self._playback_gen += 1
            gen = self._playback_gen
            self._audio_underflows = 0
            self._audio_phase = 0.0
            self._audio_cursor = 0
            self._audio_total_samples = total
            self._audio_fade_len = min(int(0.015 * sr), max(2, total // 4))
            self._audio_looping = bool(self.loop_audio or force_loop)
            self._audio_fadeout_pos = -1
            self._publish_audio_params(rebuild_table=True)
            self._cb_prev_freq, self._cb_prev_vol, self._cb_prev_table = self._audio_params

            def _mark_finished(g=gen):
                self._finished_gen = g

            self._audio_stream = sd.OutputStream(
                samplerate=sr,
                blocksize=AUDIO_BLOCKSIZE,
                latency=AUDIO_LATENCY_SEC,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
                finished_callback=_mark_finished,
            )
            self._audio_stream.start()
            self._stream_watch_timer.start()
            self._set_playing_state(True)
        except Exception as exc:
            self._close_audio_stream()
            self._set_playing_state(False)
            self.status_bar.showMessage(f"Audio playback error: {exc}", 5000)

    def _close_audio_stream(self):
        self._stream_watch_timer.stop()
        stream = self._audio_stream
        self._audio_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def stop_playback(self, smooth: bool = False):
        if (
            smooth
            and self._audio_stream is not None
            and getattr(self._audio_stream, "active", False)
            and self._audio_fade_len > 1
        ):
            self._audio_fadeout_pos = 0
            self._set_playing_state(False)
            return
        self._playback_gen += 1
        self._close_audio_stream()
        self._set_playing_state(False)

    def _poll_audio_stream(self):
        stream = self._audio_stream
        if stream is None:
            self._stream_watch_timer.stop()
            return
        if self._finished_gen == self._playback_gen or not getattr(stream, "active", False):
            self._close_audio_stream()
            self._set_playing_state(False)

    def _set_playing_state(self, playing: bool):
        self._is_playing = playing
        self.play_btn.setProperty("playing", playing)
        self.play_btn.setText("■  Stop" if playing else "▶  Play")
        self.play_btn.style().unpolish(self.play_btn)
        self.play_btn.style().polish(self.play_btn)
        self._update_status_bar()

    def _update_status_bar(self):
        active_sin = int(np.count_nonzero(np.abs(self.sine_coef) > ACTIVE_EPS))
        active_cos = int(np.count_nonzero(np.abs(self.cos_coef) > ACTIVE_EPS))
        peak = float(np.max(np.abs(self.signal))) if len(self.signal) else 0.0
        if self._is_playing:
            state = "Looping (live)..." if self.loop_audio else "Playing (live)..."
        else:
            state = "Ready"
        note = freq_to_note(self.freq)
        err_part = (
            f"   |   RMS err: {self._last_rms_error:.4f} ({self._last_energy_pct:.1f}%)"
            if self._last_rms_error is not None and self._last_energy_pct is not None
            else ""
        )
        self.status_bar.showMessage(
            f"{state}   |   f0 = {self.freq:g} Hz ({note})   |   "
            f"Active harmonics: {active_sin} sin, {active_cos} cos   |   "
            f"Peak: {peak:.2f}{err_part}   |   Vol: {int(round(self.volume * 100))}%   "
            f"(Space: Play/Stop · Double-click fader: reset)"
        )

    def _is_text_input_focused(self) -> bool:
        fw = self.focusWidget()
        return isinstance(fw, (QAbstractSpinBox, QLineEdit))

    def keyPressEvent(self, event):
        if (
            self.piano_strip.isVisible()
            and not event.isAutoRepeat()
            and not self._is_text_input_focused()
        ):
            if self.piano_strip.handle_key_press(event.key()):
                event.accept()
                return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if (
            self.piano_strip.isVisible()
            and not event.isAutoRepeat()
            and not self._is_text_input_focused()
        ):
            if self.piano_strip.handle_key_release(event.key()):
                event.accept()
                return
        super().keyReleaseEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.WindowDeactivate:
            self.piano_strip.release_all()
        super().changeEvent(event)

    def closeEvent(self, event):
        self.piano_strip.release_all()
        self.epicycle_widget.set_active(False)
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
