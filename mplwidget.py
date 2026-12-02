# ------------------------------------------------------
# -------------------- mplwidget.py --------------------
# ------------------------------------------------------
import numpy as np
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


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

MAX_HARMONICS = 100
ACTIVE_EPS = 1e-4
DB_FLOOR = -60.0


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

        gs = self.figure.add_gridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.24)
        self.ax_wave = self.figure.add_subplot(gs[0, 0])
        self.ax_spec = self.figure.add_subplot(gs[0, 1])
        self.ax_phase = self.ax_spec.twinx()
        self.figure.subplots_adjust(left=0.065, right=0.975, top=0.85, bottom=0.22)

        # Backwards-compatible alias
        self.canvas.axes = self.ax_wave

        self._spectrum_mode = "signed"
        self._wave_fill = None
        self._wave_glow = None
        self._wave_line = None
        self._ideal_line = None
        self._error_badge = None
        self._spec_zero_line = None
        self._sin_bars = None
        self._cos_bars = None
        self._mag_bars = None
        self._db_bars = None
        self._phase_line = None
        self._spec_legend = None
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

        # Harmonic spectrum axis — pre-allocate bar patches for all 3 modes
        self._style_axis(self.ax_spec, "Harmonic Coefficients", "Harmonic (n)", "Coefficient")
        self._spec_zero_line = self.ax_spec.axhline(
            0.0, color=ZERO_LINE, linewidth=0.9, linestyle="--", zorder=1
        )

        n_idx = np.arange(1, MAX_HARMONICS + 1, dtype=np.float64)
        zeros = np.zeros(MAX_HARMONICS, dtype=np.float64)

        # Mode 1: Signed (a_n, b_n)
        bar_w = 0.40
        self._sin_bars = self.ax_spec.bar(
            n_idx - bar_w / 2,
            zeros,
            width=bar_w,
            color=ACCENT_CYAN,
            alpha=0.9,
            label=r"Sine ($b_n$)",
            zorder=3,
        )
        self._cos_bars = self.ax_spec.bar(
            n_idx + bar_w / 2,
            zeros,
            width=bar_w,
            color=ACCENT_VIOLET,
            alpha=0.9,
            label=r"Cosine ($a_n$)",
            zorder=3,
        )

        # Mode 2: Magnitude & Phase
        self._mag_bars = self.ax_spec.bar(
            n_idx,
            zeros,
            width=0.58,
            color=ACCENT_EMERALD,
            alpha=0.88,
            label=r"Mag ($|c_n|$)",
            zorder=3,
        )
        for b in self._mag_bars:
            b.set_visible(False)

        # Mode 3: Log dB spectrum (rising from DB_FLOOR)
        self._db_bars = self.ax_spec.bar(
            n_idx,
            zeros,
            bottom=DB_FLOOR,
            width=0.58,
            color=ACCENT_CYAN,
            alpha=0.88,
            label="Level (dB)",
            zorder=3,
        )
        for b in self._db_bars:
            b.set_visible(False)

        # Secondary axis for Phase (radians)
        self.ax_phase.set_ylabel("Phase (rad)", color=ACCENT_AMBER, fontsize=8.5, labelpad=6)
        self.ax_phase.set_ylim(-np.pi * 1.12, np.pi * 1.12)
        self.ax_phase.set_yticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
        self.ax_phase.set_yticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        self.ax_phase.tick_params(colors=ACCENT_AMBER, labelsize=8, length=3, width=0.8)
        for spine in self.ax_phase.spines.values():
            spine.set_visible(False)
        self.ax_phase.spines["right"].set_visible(True)
        self.ax_phase.spines["right"].set_color(SPINE_COLOR)
        self.ax_phase.spines["right"].set_linewidth(0.9)
        (self._phase_line,) = self.ax_phase.plot(
            [],
            [],
            color=ACCENT_AMBER,
            marker="o",
            markersize=4.5,
            linestyle="none",
            alpha=0.95,
            label=r"Phase ($\phi_n$)",
            zorder=5,
        )
        self.ax_phase.set_visible(False)

        self._rebuild_legend("signed")

    def _rebuild_legend(self, mode: str):
        if self._spec_legend is not None:
            self._spec_legend.remove()
            self._spec_legend = None

        if mode == "signed":
            handles = [
                Patch(facecolor=ACCENT_CYAN, edgecolor="none", label=r"Sine ($b_n$)"),
                Patch(facecolor=ACCENT_VIOLET, edgecolor="none", label=r"Cosine ($a_n$)"),
            ]
        elif mode == "mag_phase":
            handles = [
                Patch(facecolor=ACCENT_EMERALD, edgecolor="none", label=r"Mag ($|c_n|$)"),
                Line2D(
                    [], [], color=ACCENT_AMBER, marker="o", markersize=4.5,
                    linestyle="none", label=r"Phase ($\phi_n$)",
                ),
            ]
        else:
            handles = [
                Patch(facecolor=ACCENT_CYAN, edgecolor="none", label="Level (dB)"),
            ]

        self._spec_legend = self.ax_spec.legend(
            handles=handles,
            loc="lower right",
            bbox_to_anchor=(1.0, 1.02),
            ncol=len(handles),
            frameon=False,
            fontsize=8,
            labelcolor=TEXT_PRIMARY,
            borderpad=0.2,
            handlelength=1.0,
            columnspacing=1.0,
        )

    def set_spectrum_mode(self, mode: str):
        if mode not in ("signed", "mag_phase", "db") or mode == self._spectrum_mode:
            return
        self._spectrum_mode = mode
        if mode == "mag_phase":
            self.figure.subplots_adjust(left=0.065, right=0.92, top=0.85, bottom=0.22)
        else:
            self.figure.subplots_adjust(left=0.065, right=0.975, top=0.85, bottom=0.22)
        self._rebuild_legend(mode)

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

        # --- Update Harmonic Spectrum in-place ---
        mag = np.hypot(cos_coef, sine_coef)
        nz = np.flatnonzero(
            (np.abs(sine_coef) > ACTIVE_EPS) | (np.abs(cos_coef) > ACTIVE_EPS)
        )
        max_nz = int(nz[-1]) + 1 if len(nz) > 0 else 0
        visible_end = max(10, min(MAX_HARMONICS, max_nz))

        mode = self._spectrum_mode
        show_signed = mode == "signed"
        show_mag = mode == "mag_phase"
        show_db = mode == "db"

        self.ax_phase.set_visible(show_mag)
        self._spec_zero_line.set_visible(show_signed)

        if show_signed:
            self.ax_spec.set_title(
                "Harmonic Coefficients", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10, loc="left"
            )
            self.ax_spec.set_ylabel("Coefficient", color=TEXT_MUTED, fontsize=8.5, labelpad=6)
            for i in range(MAX_HARMONICS):
                vis = i < visible_end
                self._sin_bars[i].set_visible(vis)
                self._cos_bars[i].set_visible(vis)
                self._mag_bars[i].set_visible(False)
                self._db_bars[i].set_visible(False)
                if vis:
                    self._sin_bars[i].set_height(float(sine_coef[i]))
                    self._cos_bars[i].set_height(float(cos_coef[i]))

            s_vis = sine_coef[:visible_end]
            c_vis = cos_coef[:visible_end]
            spec_peak = max(
                1.05,
                float(np.max(np.abs(s_vis))) * 1.15 if len(s_vis) else 1.05,
                float(np.max(np.abs(c_vis))) * 1.15 if len(c_vis) else 1.05,
            )
            self.ax_spec.set_ylim(-spec_peak, spec_peak)

        elif show_mag:
            self.ax_spec.set_title(
                "Magnitude & Phase", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10, loc="left"
            )
            self.ax_spec.set_ylabel(r"Magnitude ($|c_n|$)", color=TEXT_MUTED, fontsize=8.5, labelpad=6)
            for i in range(MAX_HARMONICS):
                vis = i < visible_end
                self._sin_bars[i].set_visible(False)
                self._cos_bars[i].set_visible(False)
                self._mag_bars[i].set_visible(vis)
                self._db_bars[i].set_visible(False)
                if vis:
                    self._mag_bars[i].set_height(float(mag[i]))

            active_vis = nz[nz < visible_end]
            if len(active_vis) > 0:
                phases = np.arctan2(-sine_coef[active_vis], cos_coef[active_vis])
                self._phase_line.set_data(active_vis + 1, phases)
            else:
                self._phase_line.set_data([], [])

            mag_peak = max(1.05, float(np.max(mag[:visible_end])) * 1.18)
            self.ax_spec.set_ylim(0.0, mag_peak)

        else:  # show_db
            self.ax_spec.set_title(
                "Log Magnitude Spectrum", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=10, loc="left"
            )
            self.ax_spec.set_ylabel("Level (dB)", color=TEXT_MUTED, fontsize=8.5, labelpad=6)
            db_vals = 20.0 * np.log10(np.maximum(mag[:visible_end], 10.0 ** (DB_FLOOR / 20.0)))
            db_vals = np.clip(db_vals, DB_FLOOR, 12.0)

            for i in range(MAX_HARMONICS):
                vis = i < visible_end
                self._sin_bars[i].set_visible(False)
                self._cos_bars[i].set_visible(False)
                self._mag_bars[i].set_visible(False)
                self._db_bars[i].set_visible(vis)
                if vis:
                    self._db_bars[i].set_height(float(db_vals[i] - DB_FLOOR))

            top_db = max(3.0, float(np.max(db_vals)) + 3.0) if len(db_vals) else 3.0
            self.ax_spec.set_ylim(DB_FLOOR, top_db)

        self.ax_spec.set_xlim(0.2, visible_end + 0.8)
        self.canvas.draw_idle()
