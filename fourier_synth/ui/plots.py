"""Native 60 FPS QPainter dual canvas for time-domain waveform and 3-mode harmonic spectrum."""

from __future__ import annotations

import math
import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QSizePolicy, QWidget

from fourier_synth.dsp import ACTIVE_EPS, NUM_HARMONICS
from fourier_synth.theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_VIOLET,
    BG_CARD,
    BG_PLOT,
    GRID_COLOR,
    MONO_FONT,
    SPINE_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    UI_FONT,
    ZERO_LINE,
)


DB_FLOOR = -60.0


def _nice_step(span: float, target_ticks: int = 5) -> float:
    """Return a clean human-readable tick step (1, 2, 2.5, 5 × 10^k)."""
    if span <= 0 or target_ticks <= 0:
        return 1.0
    raw = span / target_ticks
    exp = math.floor(math.log10(raw))
    mag = 10.0 ** exp
    frac = raw / mag
    if frac <= 1.2:
        step = 1.0
    elif frac <= 2.2:
        step = 2.0
    elif frac <= 3.0:
        step = 2.5
    elif frac <= 6.0:
        step = 5.0
    else:
        step = 10.0
    return step * mag


def _draw_subscript_text(
    painter: QPainter,
    x: float,
    baseline_y: float,
    base_font: QFont,
    parts: list[tuple[str, bool]],
) -> float:
    """Draw mixed normal/subscript text segments and return final x coordinate."""
    sub_font = QFont(base_font)
    sub_font.setPointSizeF(max(6.0, base_font.pointSizeF() * 0.74))
    cx = x
    for text, is_sub in parts:
        f = sub_font if is_sub else base_font
        painter.setFont(f)
        dy = 2.5 if is_sub else 0.0
        painter.drawText(QPointF(cx, baseline_y + dy), text)
        cx += QFontMetricsF(f).horizontalAdvance(text)
    painter.setFont(base_font)
    return cx


class WaveformCanvas(QWidget):
    """Native QPainter time-domain waveform oscilloscope with ideal overlay & RMS badge."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(200)

        self._t_ms = np.array([], dtype=np.float64)
        self._signal = np.array([], dtype=np.float64)
        self._ideal: np.ndarray | None = None
        self._freq_hz = 440.0
        self._rms_error: float | None = None
        self._energy_pct: float | None = None
        self._data_version = 0
        self._cached_geom_key: tuple[int, float, float] | None = None
        self._cached_poly: QPolygonF | None = None
        self._cached_fill: QPainterPath | None = None
        self._cached_ideal: QPainterPath | None = None

        self._title_font = QFont(UI_FONT, 10, QFont.Weight.Bold)
        self._label_font = QFont(UI_FONT, 8)
        self._tick_font = QFont(MONO_FONT, 8)

    def set_data(
        self,
        t_seconds: np.ndarray,
        signal: np.ndarray,
        freq_hz: float,
        ideal_signal: np.ndarray | None = None,
        rms_error: float | None = None,
        energy_pct: float | None = None,
    ):
        self._t_ms = t_seconds * 1000.0
        self._signal = signal
        self._ideal = ideal_signal
        self._freq_hz = float(freq_hz)
        self._rms_error = rms_error
        self._energy_pct = energy_pct
        self._data_version += 1
        self._cached_geom_key = None
        self.update()

    def paintEvent(self, _event):
        w = float(self.width())
        h = float(self.height())
        if w < 80 or h < 80:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Rounded dark well
        well = QPainterPath()
        well.addRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)
        painter.fillPath(well, QBrush(QColor(BG_PLOT)))
        painter.setPen(QPen(QColor("#262c36"), 1.0))
        painter.drawPath(well)

        # Header title
        painter.setPen(QColor(TEXT_PRIMARY))
        _draw_subscript_text(
            painter,
            14.0,
            21.0,
            self._title_font,
            [
                ("Time-Domain Waveform  ·  f", False),
                ("0", True),
                (f" = {self._freq_hz:g} Hz", False),
            ],
        )

        # Plot area bounds
        left, right, top, bottom = 52.0, 14.0, 32.0, 34.0
        px0, py0 = left, top
        pw = max(20.0, w - left - right)
        ph = max(20.0, h - top - bottom)
        plot_rect = QRectF(px0, py0, pw, ph)

        t_max = float(self._t_ms[-1]) if len(self._t_ms) > 0 else 1.0
        t_max = max(t_max, 1e-6)
        peak = float(np.max(np.abs(self._signal))) if len(self._signal) > 0 else 0.0
        if self._ideal is not None and len(self._ideal) > 0:
            peak = max(peak, float(np.max(np.abs(self._ideal))))
        y_bound = max(1.15, peak * 1.18)

        def map_x(t_val: float) -> float:
            return px0 + (t_val / t_max) * pw

        def map_y(y_val: float) -> float:
            return py0 + (1.0 - (y_val + y_bound) / (2.0 * y_bound)) * ph

        # Horizontal gridlines & Y ticks
        y_step = _nice_step(2.0 * y_bound, target_ticks=4)
        max_k = int(math.floor(y_bound / y_step))
        grid_pen = QPen(QColor(GRID_COLOR), 0.85)
        painter.setFont(self._tick_font)

        for k in range(-max_k, max_k + 1):
            yv = k * y_step
            sy = map_y(yv)
            if py0 + 2.0 <= sy <= py0 + ph - 2.0:
                if k == 0:
                    painter.setPen(QPen(QColor(ZERO_LINE), 0.95, Qt.PenStyle.DashLine))
                else:
                    painter.setPen(grid_pen)
                painter.drawLine(QPointF(px0, sy), QPointF(px0 + pw, sy))

                painter.setPen(QColor(TEXT_MUTED))
                tick_str = f"{yv:.2f}" if y_step < 0.5 else f"{yv:.1f}"
                painter.drawText(
                    QRectF(4.0, sy - 8.0, px0 - 10.0, 16.0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    tick_str,
                )

        # Vertical gridlines & X ticks
        x_step = _nice_step(t_max, target_ticks=5)
        x_val = 0.0
        while x_val <= t_max + x_step * 0.01:
            sx = map_x(x_val)
            if px0 <= sx <= px0 + pw + 0.5:
                if x_val > 0:
                    painter.setPen(grid_pen)
                    painter.drawLine(QPointF(sx, py0), QPointF(sx, py0 + ph))
                painter.setPen(QColor(TEXT_MUTED))
                t_str = f"{x_val:g}" if abs(x_val - round(x_val)) < 1e-6 else f"{x_val:.2f}".rstrip("0").rstrip(".")
                painter.drawText(
                    QRectF(sx - 22.0, py0 + ph + 3.0, 44.0, 14.0),
                    Qt.AlignmentFlag.AlignCenter,
                    t_str,
                )
            x_val += x_step

        # Axis spines (left + bottom)
        painter.setPen(QPen(QColor(SPINE_COLOR), 1.0))
        painter.drawLine(QPointF(px0, py0), QPointF(px0, py0 + ph))
        painter.drawLine(QPointF(px0, py0 + ph), QPointF(px0 + pw, py0 + ph))

        # Axis labels
        painter.setFont(self._label_font)
        painter.setPen(QColor(TEXT_MUTED))
        painter.drawText(
            QRectF(px0, h - 16.0, pw, 14.0),
            Qt.AlignmentFlag.AlignCenter,
            "Time (ms)",
        )
        painter.save()
        painter.translate(13.0, py0 + ph / 2.0)
        painter.rotate(-90.0)
        painter.drawText(QRectF(-40.0, -7.0, 80.0, 14.0), Qt.AlignmentFlag.AlignCenter, "Amplitude")
        painter.restore()

        # Draw waveforms clipped strictly inside plot_rect
        painter.save()
        painter.setClipRect(plot_rect)

        n_pts = len(self._t_ms)
        if n_pts > 1:
            geom_key = (self._data_version, w, h)
            if self._cached_geom_key != geom_key:
                xs = px0 + (self._t_ms / t_max) * pw
                ys = py0 + (1.0 - (self._signal + y_bound) / (2.0 * y_bound)) * ph
                zero_y = map_y(0.0)

                # Decimate lightly only if far denser than 2x pixel width to keep QPainter <0.5 ms
                stride = max(1, n_pts // max(400, int(pw * 2)))
                xs_d = xs[::stride]
                ys_d = ys[::stride]
                if xs_d[-1] != xs[-1]:
                    xs_d = np.append(xs_d, xs[-1])
                    ys_d = np.append(ys_d, ys[-1])

                poly = QPolygonF([QPointF(float(x), float(y)) for x, y in zip(xs_d, ys_d, strict=True)])

                fill_path = QPainterPath()
                fill_path.addPolygon(poly)
                fill_path.lineTo(float(xs_d[-1]), zero_y)
                fill_path.lineTo(float(xs_d[0]), zero_y)
                fill_path.closeSubpath()

                ideal_path = None
                if self._ideal is not None and len(self._ideal) == n_pts:
                    id_vals = self._ideal[::stride]
                    id_xs = xs[::stride]
                    id_ys = py0 + (1.0 - (id_vals + y_bound) / (2.0 * y_bound)) * ph
                    ideal_path = QPainterPath()
                    started = False
                    for i in range(len(id_vals)):
                        if i > 0 and abs(float(id_vals[i] - id_vals[i - 1])) > 0.75:
                            started = False
                        if not started:
                            ideal_path.moveTo(float(id_xs[i]), float(id_ys[i]))
                            started = True
                        else:
                            ideal_path.lineTo(float(id_xs[i]), float(id_ys[i]))

                self._cached_poly = poly
                self._cached_fill = fill_path
                self._cached_ideal = ideal_path
                self._cached_geom_key = geom_key

            # Translucent area fill under curve
            fill_col = QColor(ACCENT_CYAN)
            fill_col.setAlpha(24)
            painter.fillPath(self._cached_fill, QBrush(fill_col))

            # Ideal analytical target overlay (broken cleanly at discontinuities)
            if self._cached_ideal is not None:
                ideal_col = QColor(ACCENT_AMBER)
                ideal_col.setAlpha(185)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(ideal_col, 1.35, Qt.PenStyle.DashLine))
                painter.drawPath(self._cached_ideal)

            # Soft cyan glow + crisp primary curve
            glow_col = QColor(ACCENT_CYAN)
            glow_col.setAlpha(44)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(glow_col, 5.0))
            painter.drawPolyline(self._cached_poly)

            painter.setPen(QPen(QColor(ACCENT_CYAN), 2.0))
            painter.drawPolyline(self._cached_poly)

        painter.restore()

        # Ideal / RMS Error HUD pill (top-right inside plot)
        if self._ideal is not None and self._rms_error is not None and self._energy_pct is not None:
            badge_text = f"--- Ideal  |  RMS err: {self._rms_error:.4f}  ·  Energy: {self._energy_pct:.1f}%"
            painter.setFont(self._tick_font)
            fm = QFontMetricsF(self._tick_font)
            bw = fm.horizontalAdvance(badge_text) + 16.0
            bh = 20.0
            bx = px0 + pw - bw - 8.0
            by = py0 + 8.0
            badge_rect = QRectF(bx, by, bw, bh)
            b_path = QPainterPath()
            b_path.addRoundedRect(badge_rect, 5.0, 5.0)
            bg = QColor(BG_CARD)
            bg.setAlpha(232)
            painter.fillPath(b_path, QBrush(bg))
            painter.setPen(QPen(QColor(SPINE_COLOR), 1.0))
            painter.drawPath(b_path)
            painter.setPen(QColor(ACCENT_AMBER))
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, badge_text)

        painter.end()


class SpectrumCanvas(QWidget):
    """Native QPainter 3-mode harmonic spectrum analyzer (Signed / Mag & Phase / Log dB)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(200)

        self._mode = "signed"
        self._sine_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)
        self._cos_coef = np.zeros(NUM_HARMONICS, dtype=np.float64)

        self._title_font = QFont(UI_FONT, 10, QFont.Weight.Bold)
        self._label_font = QFont(UI_FONT, 8)
        self._legend_font = QFont(UI_FONT, 8)
        self._tick_font = QFont(MONO_FONT, 8)

    def set_mode(self, mode: str):
        if mode in ("signed", "mag_phase", "db") and mode != self._mode:
            self._mode = mode
            self.update()

    def set_coefficients(self, sine_coef: np.ndarray, cos_coef: np.ndarray):
        self._sine_coef = sine_coef
        self._cos_coef = cos_coef
        self.update()

    def _draw_header_and_legend(self, painter: QPainter, w: float):
        mode = self._mode
        title = (
            "Harmonic Coefficients" if mode == "signed"
            else "Magnitude & Phase" if mode == "mag_phase"
            else "Log Magnitude Spectrum"
        )
        painter.setFont(self._title_font)
        painter.setPen(QColor(TEXT_PRIMARY))
        painter.drawText(QPointF(14.0, 21.0), title)

        # Right-aligned inline legend in the header strip (zero overlap with plot data)
        painter.setFont(self._legend_font)
        fm = QFontMetricsF(self._legend_font)

        if mode == "signed":
            items = [
                ("rect", ACCENT_CYAN, [("Sine (b", False), ("n", True), (")", False)]),
                ("rect", ACCENT_VIOLET, [("Cosine (a", False), ("n", True), (")", False)]),
            ]
        elif mode == "mag_phase":
            items = [
                ("rect", ACCENT_EMERALD, [("Mag (|c", False), ("n", True), ("|)", False)]),
                ("dot", ACCENT_AMBER, [("Phase (φ", False), ("n", True), (")", False)]),
            ]
        else:
            items = [
                ("rect", ACCENT_CYAN, [("Level (dB)", False)]),
            ]

        # Estimate total width to right-align cleanly
        total_w = 0.0
        for idx, (_kind, _col, parts) in enumerate(items):
            seg_w = 14.0 + sum(fm.horizontalAdvance(t) * (0.76 if sub else 1.0) for t, sub in parts)
            total_w += seg_w + (10.0 if idx > 0 else 0.0)

        x = max(w * 0.48, w - total_w - 14.0)
        for kind, col_hex, parts in items:
            if kind == "rect":
                painter.fillRect(QRectF(x, 12.5, 9.0, 7.0), QColor(col_hex))
            else:
                painter.setBrush(QBrush(QColor(col_hex)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(x + 4.5, 16.0), 3.4, 3.4)
            painter.setPen(QColor(TEXT_PRIMARY))
            x = _draw_subscript_text(painter, x + 13.0, 20.0, self._legend_font, parts) + 10.0

    def paintEvent(self, _event):
        w = float(self.width())
        h = float(self.height())
        if w < 80 or h < 80:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        well = QPainterPath()
        well.addRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 8.0, 8.0)
        painter.fillPath(well, QBrush(QColor(BG_PLOT)))
        painter.setPen(QPen(QColor("#262c36"), 1.0))
        painter.drawPath(well)

        self._draw_header_and_legend(painter, w)

        mode = self._mode
        left = 52.0
        right = 48.0 if mode == "mag_phase" else 14.0
        top = 32.0
        bottom = 34.0
        px0, py0 = left, top
        pw = max(20.0, w - left - right)
        ph = max(20.0, h - top - bottom)
        plot_rect = QRectF(px0, py0, pw, ph)

        s_coef = self._sine_coef
        c_coef = self._cos_coef
        mag = np.hypot(c_coef, s_coef)
        nz = np.flatnonzero((np.abs(s_coef) > ACTIVE_EPS) | (np.abs(c_coef) > ACTIVE_EPS))
        max_nz = int(nz[-1]) + 1 if len(nz) > 0 else 0
        visible_end = max(10, min(NUM_HARMONICS, max_nz))

        x_min, x_max = 0.2, visible_end + 0.8

        def map_x(n_val: float) -> float:
            return px0 + ((n_val - x_min) / (x_max - x_min)) * pw

        if mode == "signed":
            s_vis = s_coef[:visible_end]
            c_vis = c_coef[:visible_end]
            y_bound = max(
                1.05,
                float(np.max(np.abs(s_vis))) * 1.15 if len(s_vis) else 1.05,
                float(np.max(np.abs(c_vis))) * 1.15 if len(c_vis) else 1.05,
            )
            y_min, y_max = -y_bound, y_bound
            y_ticks = [k * _nice_step(2.0 * y_bound, 4) for k in range(-4, 5)]
            y_ticks = [v for v in y_ticks if y_min <= v <= y_max]
            y_label = "Coefficient"
        elif mode == "mag_phase":
            y_min = 0.0
            y_max = max(1.05, float(np.max(mag[:visible_end])) * 1.18)
            step = _nice_step(y_max, 4)
            y_ticks = [k * step for k in range(0, int(math.floor(y_max / step)) + 1)]
            y_label = "Magnitude"
        else:
            db_vals = 20.0 * np.log10(np.maximum(mag[:visible_end], 10.0 ** (DB_FLOOR / 20.0)))
            db_vals = np.clip(db_vals, DB_FLOOR, 12.0)
            y_min = DB_FLOOR
            y_max = max(3.0, float(np.max(db_vals)) + 3.0) if len(db_vals) else 3.0
            y_ticks = [-60.0, -45.0, -30.0, -15.0, 0.0]
            y_label = "Level (dB)"

        def map_y(y_val: float) -> float:
            return py0 + (1.0 - (y_val - y_min) / max(1e-9, y_max - y_min)) * ph

        # Horizontal gridlines & left Y ticks
        grid_pen = QPen(QColor(GRID_COLOR), 0.85)
        painter.setFont(self._tick_font)
        for yv in y_ticks:
            sy = map_y(yv)
            if py0 + 1.0 <= sy <= py0 + ph - 1.0:
                if mode == "signed" and abs(yv) < 1e-9:
                    painter.setPen(QPen(QColor(ZERO_LINE), 0.95, Qt.PenStyle.DashLine))
                else:
                    painter.setPen(grid_pen)
                painter.drawLine(QPointF(px0, sy), QPointF(px0 + pw, sy))

                painter.setPen(QColor(TEXT_MUTED))
                t_str = f"{yv:.0f}" if mode == "db" else f"{yv:.2f}"
                painter.drawText(
                    QRectF(4.0, sy - 8.0, px0 - 10.0, 16.0),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    t_str,
                )

        # Vertical gridlines & integer harmonic X ticks
        n_step = 1 if visible_end <= 10 else 2 if visible_end <= 20 else 5 if visible_end <= 50 else 10
        first_tick = n_step if n_step > 1 else 1
        ticks = list(range(first_tick, visible_end + 1, n_step))
        if 1 not in ticks and visible_end <= 12:
            ticks.insert(0, 1)

        for n_tick in ticks:
            sx = map_x(float(n_tick))
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(sx, py0), QPointF(sx, py0 + ph))
            painter.setPen(QColor(TEXT_MUTED))
            painter.drawText(
                QRectF(sx - 16.0, py0 + ph + 3.0, 32.0, 14.0),
                Qt.AlignmentFlag.AlignCenter,
                str(n_tick),
            )

        # Spines
        painter.setPen(QPen(QColor(SPINE_COLOR), 1.0))
        painter.drawLine(QPointF(px0, py0), QPointF(px0, py0 + ph))
        painter.drawLine(QPointF(px0, py0 + ph), QPointF(px0 + pw, py0 + ph))

        # Right phase axis for Mag & Phase mode
        if mode == "mag_phase":
            painter.drawLine(QPointF(px0 + pw, py0), QPointF(px0 + pw, py0 + ph))
            p_min, p_max = -math.pi * 1.12, math.pi * 1.12

            def map_phase_y(phi: float) -> float:
                return py0 + (1.0 - (phi - p_min) / (p_max - p_min)) * ph

            painter.setFont(self._tick_font)
            painter.setPen(QColor(ACCENT_AMBER))
            for pv, plbl in (
                (-math.pi, "-π"),
                (-math.pi / 2, "-π/2"),
                (0.0, "0"),
                (math.pi / 2, "π/2"),
                (math.pi, "π"),
            ):
                sy = map_phase_y(pv)
                painter.drawLine(QPointF(px0 + pw, sy), QPointF(px0 + pw + 3.0, sy))
                painter.drawText(
                    QRectF(px0 + pw + 5.0, sy - 8.0, right - 8.0, 16.0),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    plbl,
                )

        # Axis labels
        painter.setFont(self._label_font)
        painter.setPen(QColor(TEXT_MUTED))
        painter.drawText(
            QRectF(px0, h - 16.0, pw, 14.0),
            Qt.AlignmentFlag.AlignCenter,
            "Harmonic (n)",
        )
        painter.save()
        painter.translate(13.0, py0 + ph / 2.0)
        painter.rotate(-90.0)
        painter.drawText(QRectF(-44.0, -7.0, 88.0, 14.0), Qt.AlignmentFlag.AlignCenter, y_label)
        painter.restore()

        # Draw bars & markers clipped inside plot_rect
        painter.save()
        painter.setClipRect(plot_rect)

        unit_w = pw / (x_max - x_min)
        if mode == "signed":
            zero_y = map_y(0.0)
            bar_w = max(2.0, unit_w * 0.38)
            cyan_brush = QBrush(QColor(ACCENT_CYAN))
            violet_brush = QBrush(QColor(ACCENT_VIOLET))

            for i in range(visible_end):
                cx = map_x(float(i + 1))
                sv = float(s_coef[i])
                if abs(sv) > ACTIVE_EPS:
                    sy = map_y(sv)
                    top_y, bot_y = (sy, zero_y) if sy < zero_y else (zero_y, sy)
                    rect = QRectF(cx - bar_w, top_y, bar_w, max(1.0, bot_y - top_y))
                    painter.fillRect(rect, cyan_brush)

                cv = float(c_coef[i])
                if abs(cv) > ACTIVE_EPS:
                    cy_bar = map_y(cv)
                    top_y, bot_y = (cy_bar, zero_y) if cy_bar < zero_y else (zero_y, cy_bar)
                    rect = QRectF(cx, top_y, bar_w, max(1.0, bot_y - top_y))
                    painter.fillRect(rect, violet_brush)

        elif mode == "mag_phase":
            base_y = map_y(0.0)
            bar_w = max(2.5, unit_w * 0.56)
            em_brush = QBrush(QColor(ACCENT_EMERALD))
            for i in range(visible_end):
                mv = float(mag[i])
                if mv > ACTIVE_EPS:
                    cx = map_x(float(i + 1))
                    sy = map_y(mv)
                    painter.fillRect(QRectF(cx - bar_w / 2.0, sy, bar_w, max(1.0, base_y - sy)), em_brush)

            # Phase dots for active harmonics
            p_min, p_max = -math.pi * 1.12, math.pi * 1.12
            amber_brush = QBrush(QColor(ACCENT_AMBER))
            dot_pen = QPen(QColor(BG_PLOT), 1.0)
            painter.setBrush(amber_brush)
            painter.setPen(dot_pen)
            dot_r = 3.6 if visible_end <= 30 else 2.6
            for i in nz[nz < visible_end]:
                phi = math.atan2(-float(s_coef[i]), float(c_coef[i]))
                cx = map_x(float(i + 1))
                py = py0 + (1.0 - (phi - p_min) / (p_max - p_min)) * ph
                painter.drawEllipse(QPointF(cx, py), dot_r, dot_r)

        else:
            base_y = map_y(DB_FLOOR)
            bar_w = max(2.5, unit_w * 0.56)
            cyan_brush = QBrush(QColor(ACCENT_CYAN))
            for i in range(visible_end):
                db_v = float(db_vals[i])
                if db_v > DB_FLOOR + 0.1:
                    cx = map_x(float(i + 1))
                    sy = map_y(db_v)
                    painter.fillRect(QRectF(cx - bar_w / 2.0, sy, bar_w, max(1.0, base_y - sy)), cyan_brush)

        painter.restore()
        painter.end()


class SignalPlotsWidget(QWidget):
    """Side-by-side native QPainter time-domain waveform and harmonic spectrum canvases."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.wave_canvas = WaveformCanvas()
        self.spec_canvas = SpectrumCanvas()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.wave_canvas, 16)
        layout.addWidget(self.spec_canvas, 10)

    def set_spectrum_mode(self, mode: str):
        self.spec_canvas.set_mode(mode)

    def update_plots(
        self,
        t_seconds: np.ndarray,
        signal: np.ndarray,
        sine_coef: np.ndarray,
        cos_coef: np.ndarray,
        freq_hz: float,
        ideal_signal: np.ndarray | None = None,
        rms_error: float | None = None,
        energy_pct: float | None = None,
    ):
        self.wave_canvas.set_data(
            t_seconds=t_seconds,
            signal=signal,
            freq_hz=freq_hz,
            ideal_signal=ideal_signal,
            rms_error=rms_error,
            energy_pct=energy_pct,
        )
        self.spec_canvas.set_coefficients(sine_coef, cos_coef)
