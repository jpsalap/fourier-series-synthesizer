# ------------------------------------------------------
# -------------------- mplwidget.py --------------------
# ------------------------------------------------------
import numpy as np
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


BG_CARD = "#161b22"
BG_PLOT = "#0d1117"
GRID_COLOR = "#21262d"
SPINE_COLOR = "#30363d"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED = "#8b949e"
ACCENT_CYAN = "#38bdf8"
ACCENT_VIOLET = "#a78bfa"
ACCENT_AMBER = "#fbbf24"
ZERO_LINE = "#484f58"

MAX_HARMONICS = 100
ACTIVE_EPS = 1e-4


class MplWidget(QWidget):
    """Dark-themed dual Matplotlib canvas showing time-domain waveform and harmonic spectrum."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.figure = Figure(facecolor=BG_CARD, dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.canvas.setStyleSheet("background-color: transparent;")

        gs = self.figure.add_gridspec(1, 2, width_ratios=[1.65, 1.0], wspace=0.22)
        self.ax_wave = self.figure.add_subplot(gs[0, 0])
        self.ax_spec = self.figure.add_subplot(gs[0, 1])
        self.figure.subplots_adjust(left=0.065, right=0.975, top=0.86, bottom=0.17)

        # Backwards-compatible alias
        self.canvas.axes = self.ax_wave

        self._wave_fill = None
        self._wave_glow = None
        self._wave_line = None
        self._ideal_line = None
        self._error_badge = None
        self._sin_bars = None
        self._cos_bars = None
        self._init_axes()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def _style_axis(self, ax, title, xlabel, ylabel):
        ax.set_facecolor(BG_PLOT)
        ax.set_title(
            title, color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10, loc="left"
        )
        ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=8.5, labelpad=6)
        ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=8.5, labelpad=6)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8, length=3, width=0.8)
        ax.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.7, alpha=0.9)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color(SPINE_COLOR)
            spine.set_linewidth(0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    def _init_axes(self):
        # Time-domain axis
        self._style_axis(self.ax_wave, "Time-Domain Waveform", "Time (ms)", "Amplitude")
        self.ax_wave.axhline(0.0, color=ZERO_LINE, linewidth=0.9, linestyle="--", zorder=1)
        (self._ideal_line,) = self.ax_wave.plot(
            [], [], color=ACCENT_AMBER, linewidth=1.35, linestyle="--", alpha=0.72, zorder=2
        )
        self._ideal_line.set_visible(False)
        (self._wave_glow,) = self.ax_wave.plot(
            [], [], color=ACCENT_CYAN, linewidth=5.0, alpha=0.16, zorder=2
        )
        (self._wave_line,) = self.ax_wave.plot(
            [], [], color=ACCENT_CYAN, linewidth=2.0, zorder=3
        )
        self._error_badge = self.ax_wave.text(
            0.985,
            0.955,
            "",
            transform=self.ax_wave.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=ACCENT_AMBER,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor=BG_CARD,
                edgecolor=SPINE_COLOR,
                alpha=0.90,
            ),
            zorder=5,
        )
        self._error_badge.set_visible(False)

        # Harmonic spectrum axis — pre-allocate bar patches once for fast updates
        self._style_axis(self.ax_spec, "Harmonic Coefficients", "Harmonic (n)", "Coefficient")
        self.ax_spec.axhline(0.0, color=ZERO_LINE, linewidth=0.9, linestyle="--", zorder=1)

        n_idx = np.arange(1, MAX_HARMONICS + 1, dtype=np.float64)
        bar_width = 0.40
        zeros = np.zeros(MAX_HARMONICS, dtype=np.float64)

        self._sin_bars = self.ax_spec.bar(
            n_idx - bar_width / 2,
            zeros,
            width=bar_width,
            color=ACCENT_CYAN,
            alpha=0.9,
            label=r"Sine ($b_n$)",
            zorder=3,
        )
        self._cos_bars = self.ax_spec.bar(
            n_idx + bar_width / 2,
            zeros,
            width=bar_width,
            color=ACCENT_VIOLET,
            alpha=0.9,
            label=r"Cosine ($a_n$)",
            zorder=3,
        )

        legend = self.ax_spec.legend(
            loc="upper right",
            frameon=True,
            facecolor=BG_CARD,
            edgecolor=SPINE_COLOR,
            fontsize=8,
            labelcolor=TEXT_PRIMARY,
            borderpad=0.4,
            handlelength=1.2,
        )
        legend.get_frame().set_alpha(0.92)

    def update_plots(
        self,
        t_seconds,
        signal,
        sine_coef,
        cos_coef,
        freq_hz,
        ideal_signal=None,
        rms_error=None,
        energy_pct=None,
    ):
        t_ms = t_seconds * 1000.0

        # --- Update Time-Domain Waveform ---
        self._wave_glow.set_data(t_ms, signal)
        self._wave_line.set_data(t_ms, signal)

        if ideal_signal is not None:
            plot_ideal = ideal_signal.copy()
            # Mask jump discontinuities so dashed line breaks cleanly at vertical edges
            if len(plot_ideal) > 1:
                jumps = np.abs(np.diff(plot_ideal)) > 0.75
                plot_ideal[1:][jumps] = np.nan
            self._ideal_line.set_data(t_ms, plot_ideal)
            self._ideal_line.set_visible(True)
            if rms_error is not None and energy_pct is not None:
                self._error_badge.set_text(
                    f"--- Ideal  |  RMS err: {rms_error:.4f}  ·  Energy: {energy_pct:.1f}%"
                )
                self._error_badge.set_visible(True)
            else:
                self._error_badge.set_visible(False)
        else:
            self._ideal_line.set_visible(False)
            self._error_badge.set_visible(False)

        if self._wave_fill is not None:
            self._wave_fill.remove()
            self._wave_fill = None

        self._wave_fill = self.ax_wave.fill_between(
            t_ms, signal, 0.0, color=ACCENT_CYAN, alpha=0.10, zorder=1
        )

        if len(t_ms) > 0:
            self.ax_wave.set_xlim(float(t_ms[0]), float(t_ms[-1]))

        peak = float(np.max(np.abs(signal))) if len(signal) > 0 else 0.0
        y_bound = max(1.15, peak * 1.18)
        self.ax_wave.set_ylim(-y_bound, y_bound)
        self.ax_wave.set_title(
            rf"Time-Domain Waveform  ·  $f_0$ = {freq_hz:g} Hz",
            color=TEXT_PRIMARY,
            fontsize=10.5,
            fontweight="bold",
            pad=10,
            loc="left",
        )

        # --- Update Harmonic Spectrum in-place (no clear / re-allocation) ---
        nz_sin = np.flatnonzero(np.abs(sine_coef) > ACTIVE_EPS)
        nz_cos = np.flatnonzero(np.abs(cos_coef) > ACTIVE_EPS)
        max_nz = 0
        if len(nz_sin) > 0:
            max_nz = max(max_nz, int(nz_sin[-1]) + 1)
        if len(nz_cos) > 0:
            max_nz = max(max_nz, int(nz_cos[-1]) + 1)

        # Keep view focused on active harmonics (at least 1..10); never squish when paging empty banks
        visible_end = max(10, min(MAX_HARMONICS, max_nz))

        for i in range(MAX_HARMONICS):
            is_visible = i < visible_end
            s_bar = self._sin_bars[i]
            c_bar = self._cos_bars[i]
            s_bar.set_visible(is_visible)
            c_bar.set_visible(is_visible)
            if is_visible:
                s_bar.set_height(float(sine_coef[i]))
                c_bar.set_height(float(cos_coef[i]))

        s_vis = sine_coef[:visible_end]
        c_vis = cos_coef[:visible_end]
        spec_peak = max(
            1.05,
            float(np.max(np.abs(s_vis))) * 1.15 if len(s_vis) else 1.05,
            float(np.max(np.abs(c_vis))) * 1.15 if len(c_vis) else 1.05,
        )
        self.ax_spec.set_xlim(0.2, visible_end + 0.8)
        self.ax_spec.set_ylim(-spec_peak, spec_peak)

        self.canvas.draw_idle()
