"""Main application window coordinating DSP state, audio playback, and UI panels."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from fourier_synth.audio import AudioEngine
from fourier_synth.dsp import (
    ACTIVE_EPS,
    BANK_SIZE,
    MAX_FREQ_HZ,
    MIN_FREQ_HZ,
    NUM_HARMONICS,
    build_time_basis,
    compute_approximation_metrics,
    compute_ideal_waveform,
    compute_preset_coefficients,
    freq_to_note,
    generate_random_coefficients,
)
from fourier_synth.storage import load_patch, save_patch, write_wav_pcm16
from fourier_synth.ui.epicycles import EpicycleWidget
from fourier_synth.ui.mixer import HarmonicBankWidget
from fourier_synth.ui.piano import PianoStripWidget
from fourier_synth.ui.plots import SignalPlotsWidget


class FourierSynthWindow(QMainWindow):
    """Modern Fourier Series visualizer and real-time audio synthesizer."""

    def __init__(self, render_throttle_ms: int = 16):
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
        self.active_preset: str | None = None
        self.show_ideal = True
        self._last_rms_error: float | None = None
        self._last_energy_pct: float | None = None

        self.sine_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self.cos_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self.t = np.array([], dtype=np.float64)
        self.signal = np.array([], dtype=np.float64)
        self._sin_basis = np.empty((NUM_HARMONICS, 0), dtype=np.float64)
        self._cos_basis = np.empty((NUM_HARMONICS, 0), dtype=np.float64)

        # Audio engine & main-thread watcher
        self.audio = AudioEngine()
        self.loop_audio = False
        self._is_playing = False
        self._piano_playing = False

        self._stream_watch_timer = QTimer(self)
        self._stream_watch_timer.setInterval(40)
        self._stream_watch_timer.timeout.connect(self._poll_audio_stream)

        # Leading + trailing throttle so rapid slider drags stay smooth
        self._render_pending = False
        self._render_cooldown_timer = QTimer(self)
        self._render_cooldown_timer.setSingleShot(True)
        self._render_cooldown_timer.setInterval(max(1, int(render_throttle_ms)))
        self._render_cooldown_timer.timeout.connect(self._flush_deferred_render)

        self._build_ui()
        self._space_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self._space_shortcut.activated.connect(self._on_space_shortcut)
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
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

        splitter.addWidget(self._build_plot_card())
        splitter.addWidget(self._build_mixer_area())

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

        self.preset_buttons: dict[str, QPushButton] = {}
        for key, label in (
            ("sine", "Sine"),
            ("cosine", "Cosine"),
            ("triangle", "Triangle"),
            ("sawtooth", "Sawtooth"),
            ("square", "Square"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setProperty("class", "presetBtn")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked, k=key: self.apply_preset(k))
            row.addWidget(btn)
            self.preset_buttons[key] = btn

        row.addStretch(1)

        self.piano_btn = QPushButton("♪ Piano")
        self.piano_btn.setCheckable(True)
        self.piano_btn.setProperty("class", "toggleBtn")
        self.piano_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.piano_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.piano_btn.setToolTip("Show playable 2-octave piano strip (also plays via keys A-K)")
        self.piano_btn.toggled.connect(self._on_piano_toggled)

        self.ideal_btn = QPushButton("Ideal")
        self.ideal_btn.setCheckable(True)
        self.ideal_btn.setChecked(self.show_ideal)
        self.ideal_btn.setProperty("class", "toggleBtn")
        self.ideal_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.ideal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ideal_btn.setToolTip("Overlay exact analytical preset curve and RMS error")
        self.ideal_btn.toggled.connect(self._on_ideal_toggled)

        n_lbl = QLabel("Terms (N)")
        n_lbl.setProperty("class", "muted")
        self.terms_spin = QSpinBox()
        self.terms_spin.setRange(1, NUM_HARMONICS)
        self.terms_spin.setValue(self.preset_harmonics)
        self.terms_spin.setFixedWidth(64)
        self.terms_spin.setToolTip("Number of harmonics used when applying a preset waveform")
        self.terms_spin.valueChanged.connect(self._on_terms_changed)

        dc_lbl = QLabel("DC (a<sub>0</sub>)")
        dc_lbl.setProperty("class", "muted")
        self.dc_spin = QDoubleSpinBox()
        self.dc_spin.setRange(-1.0, 1.0)
        self.dc_spin.setDecimals(2)
        self.dc_spin.setSingleStep(0.1)
        self.dc_spin.setValue(0.0)
        self.dc_spin.setFixedWidth(68)
        self.dc_spin.valueChanged.connect(self._on_dc_changed)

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

    def _build_plot_card(self) -> QFrame:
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

        self.view_mode_buttons: dict[str, QPushButton] = {}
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

        self.spec_controls_widget = QWidget()
        spec_row = QHBoxLayout(self.spec_controls_widget)
        spec_row.setContentsMargins(0, 0, 0, 0)
        spec_row.setSpacing(6)

        spec_lbl = QLabel("Spectrum")
        spec_lbl.setProperty("class", "muted")
        spec_row.addWidget(spec_lbl)

        self.spec_mode_buttons: dict[str, QPushButton] = {}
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

        for item in (spd_lbl, self.epi_speed_spin, circ_lbl, self.epi_circles_spin):
            epi_row.addWidget(item)

        self.epi_controls_widget.setVisible(False)
        plot_header.addWidget(self.spec_controls_widget)
        plot_header.addWidget(self.epi_controls_widget)
        plot_layout.addLayout(plot_header)

        self.viz_stack = QStackedWidget()
        self.plots_widget = SignalPlotsWidget()
        self.epicycle_widget = EpicycleWidget()
        self.viz_stack.addWidget(self.plots_widget)
        self.viz_stack.addWidget(self.epicycle_widget)
        plot_layout.addWidget(self.viz_stack, 1)

        return plot_card

    def _build_mixer_area(self) -> QWidget:
        mixer_wrapper = QWidget()
        mixer_outer = QVBoxLayout(mixer_wrapper)
        mixer_outer.setContentsMargins(0, 0, 0, 0)
        mixer_outer.setSpacing(8)

        tools_bar = QHBoxLayout()
        tools_bar.setContentsMargins(2, 0, 2, 0)
        tools_bar.setSpacing(6)

        sculpt_lbl = QLabel("Sculpt")
        sculpt_lbl.setProperty("class", "muted")
        tools_bar.addWidget(sculpt_lbl)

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
            tools_bar.addWidget(btn)

        tools_bar.addStretch(1)

        file_lbl = QLabel("File")
        file_lbl.setProperty("class", "muted")
        tools_bar.addWidget(file_lbl)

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
            tools_bar.addWidget(btn)

        mixer_outer.addLayout(tools_bar)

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

        return mixer_wrapper

    # ------------------------------------------------------------------
    # DSP & Rendering
    # ------------------------------------------------------------------
    def _rebuild_time_basis(self):
        self.t, self._sin_basis, self._cos_basis = build_time_basis(self.freq, self.cycles)

    def _publish_audio_params(self, rebuild_table: bool = True):
        self.audio.update_params(
            freq_hz=self.freq,
            volume=self.volume,
            sine_coef=self.sine_coef,
            cos_coef=self.cos_coef,
            rebuild_table=rebuild_table,
        )

    def _schedule_render(self):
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
                rms_err, energy_pct = compute_approximation_metrics(self.signal, ideal_sig)

        self._last_rms_error = rms_err
        self._last_energy_pct = energy_pct

        self.plots_widget.update_plots(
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

    def _set_active_preset_ui(self, preset_key: str | None):
        self.active_preset = preset_key
        for key, btn in self.preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == preset_key)
            btn.blockSignals(False)

    def apply_preset(self, preset_key: str):
        self.sine_coef, self.cos_coef = compute_preset_coefficients(
            preset_key, limit=self.preset_harmonics
        )
        self.dc_offset = 0.0
        self.dc_spin.blockSignals(True)
        self.dc_spin.setValue(0.0)
        self.dc_spin.blockSignals(False)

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
        self.sine_coef, self.cos_coef = generate_random_coefficients(limit=self.preset_harmonics)
        self.dc_offset = 0.0
        self.dc_spin.blockSignals(True)
        self.dc_spin.setValue(0.0)
        self.dc_spin.blockSignals(False)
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

        scale = min(1.0 / ac_peak, 1.0 / max_coef)
        self.sine_coef *= scale
        self.cos_coef *= scale
        self._set_active_preset_ui(None)
        self.sine_bank.sync_from_array(self.sine_coef)
        self.cos_bank.sync_from_array(self.cos_coef)
        self._synthesize_and_render()

    # ------------------------------------------------------------------
    # WAV Export & JSON Patch I/O
    # ------------------------------------------------------------------
    def export_wav_to_path(self, path: str | Path) -> Path:
        reason = self.audio.preflight_check(
            self.freq, self.volume, self.sine_coef, self.cos_coef
        )
        if reason is not None:
            raise ValueError(reason)
        buf = self.audio.synthesize_offline(
            self.freq, self.duration, self.volume, self.sine_coef, self.cos_coef
        )
        return write_wav_pcm16(path, buf, self.audio.sample_rate)

    def export_wav_dialog(self):
        reason = self.audio.preflight_check(
            self.freq, self.volume, self.sine_coef, self.cos_coef
        )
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
                f"Exported {saved.name} ({self.duration:g} s @ {self.audio.sample_rate} Hz, 16-bit PCM)",
                5000,
            )
        except Exception as exc:
            self.status_bar.showMessage(f"WAV export failed: {exc}", 5000)

    def save_patch_to_path(self, path: str | Path) -> Path:
        return save_patch(
            path=path,
            freq=self.freq,
            duration=self.duration,
            cycles=self.cycles,
            dc_offset=self.dc_offset,
            sine_coef=self.sine_coef,
            cos_coef=self.cos_coef,
        )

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
        patch = load_patch(in_path)

        self.sine_coef = patch.sine_coef
        self.cos_coef = patch.cos_coef

        if patch.freq is not None:
            self.freq = patch.freq
            self.freq_spin.blockSignals(True)
            self.freq_spin.setValue(self.freq)
            self.freq_spin.blockSignals(False)
            self.note_badge.setText(freq_to_note(self.freq))
            self.sine_bank.set_frequency(self.freq)
            self.cos_bank.set_frequency(self.freq)

        if patch.duration is not None:
            self.duration = patch.duration
            self.dur_spin.blockSignals(True)
            self.dur_spin.setValue(self.duration)
            self.dur_spin.blockSignals(False)

        if patch.cycles is not None:
            self.cycles = patch.cycles
            self.cycles_spin.blockSignals(True)
            self.cycles_spin.setValue(self.cycles)
            self.cycles_spin.blockSignals(False)

        self.dc_offset = patch.dc_offset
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
        self.audio.set_looping(
            self.loop_audio,
            remaining_duration=self.duration if self._is_playing else None,
        )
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
        if not self._is_playing or self.audio.is_fading_out:
            self.start_playback(force_loop=True)
        else:
            self.audio.set_looping(True)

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
        self.plots_widget.set_spectrum_mode(mode)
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
    # Audio Transport Controls
    # ------------------------------------------------------------------
    def _on_space_shortcut(self):
        if not self._is_text_input_focused():
            self.toggle_playback()

    def toggle_playback(self):
        if self._is_playing:
            self.stop_playback(smooth=True)
        else:
            self.start_playback()

    def start_playback(self, force_loop: bool = False):
        reason = self.audio.preflight_check(
            self.freq, self.volume, self.sine_coef, self.cos_coef
        )
        if reason is not None:
            self.status_bar.showMessage(reason, 4000)
            return

        self._stream_watch_timer.stop()
        try:
            self.audio.start(
                freq_hz=self.freq,
                duration=self.duration,
                volume=self.volume,
                sine_coef=self.sine_coef,
                cos_coef=self.cos_coef,
                looping=bool(self.loop_audio or force_loop),
            )
            self._stream_watch_timer.start()
            self._set_playing_state(True)
        except Exception as exc:
            self.audio.close()
            self._set_playing_state(False)
            self.status_bar.showMessage(f"Audio playback error: {exc}", 5000)

    def stop_playback(self, smooth: bool = False):
        if smooth:
            self.audio.stop(smooth=True)
            if not self.audio.is_stream_open:
                self._stream_watch_timer.stop()
            self._set_playing_state(False)
            return
        self._stream_watch_timer.stop()
        self.audio.stop(smooth=False)
        self._set_playing_state(False)

    def _poll_audio_stream(self):
        if not self.audio.is_stream_open:
            self._stream_watch_timer.stop()
            return
        if self.audio.poll_finished():
            self._stream_watch_timer.stop()
            err = self.audio.consume_last_error()
            self._set_playing_state(False)
            if err:
                self.status_bar.showMessage(f"Audio playback error: {err}", 5000)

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

    # ------------------------------------------------------------------
    # Keyboard & Window Lifecycle
    # ------------------------------------------------------------------
    def _is_text_input_focused(self) -> bool:
        fw = self.focusWidget()
        return isinstance(fw, (QAbstractSpinBox, QLineEdit))

    def eventFilter(self, obj, event):
        if (
            event.type() == QEvent.Type.KeyRelease
            and not event.isAutoRepeat()
            and self.piano_strip.has_held_keys()
            and obj is not self
            and isinstance(obj, QWidget)
            and obj.window() is self
        ):
            if self.piano_strip.handle_key_release(event.key()):
                return True
        return super().eventFilter(obj, event)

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
        if not event.isAutoRepeat():
            if self.piano_strip.handle_key_release(event.key()):
                event.accept()
                return
        super().keyReleaseEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.WindowDeactivate:
            self.piano_strip.release_all()
        super().changeEvent(event)

    def closeEvent(self, event):
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self.piano_strip.release_all()
        self.epicycle_widget.set_active(False)
        self.stop_playback(smooth=False)
        super().closeEvent(event)
