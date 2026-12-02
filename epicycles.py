import math
import sys
import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget


ACTIVE_EPS = 1e-4
MONO_FONT = (
    "Menlo" if sys.platform == "darwin"
    else "Consolas" if sys.platform == "win32"
    else "DejaVu Sans Mono"
)


class EpicycleWidget(QWidget):
    """60 FPS native QPainter visualization of Fourier series rotating phasors (epicycles)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumHeight(240)

        self._sine_coef = np.zeros(100, dtype=np.float64)
        self._cos_coef = np.zeros(100, dtype=np.float64)
        self._dc_offset = 0.0
        self._cycles = 2

        self._phasors: list[tuple[int, float, float, bool]] = []
        self._max_circles = 20
        self._speed = 1.0
        self._theta = 0.0
        self._running = False
        self._paused = False
        self._hud_font = QFont(MONO_FONT, 8)

        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 FPS
        self._timer.timeout.connect(self._step)

    def set_coefficients(
        self,
        sine_coef: np.ndarray,
        cos_coef: np.ndarray,
        dc_offset: float = 0.0,
        cycles: int = 2,
    ):
        self._sine_coef = sine_coef.copy()
        self._cos_coef = cos_coef.copy()
        self._dc_offset = float(dc_offset)
        self._cycles = max(1, int(cycles))
        self._rebuild_phasors()
        if self.isVisible():
            self.update()

    def set_max_circles(self, count: int):
        self._max_circles = max(1, min(100, int(count)))
        self._rebuild_phasors()
        if self.isVisible():
            self.update()

    def set_speed(self, speed: float):
        self._speed = max(0.1, min(4.0, float(speed)))

    def set_paused(self, paused: bool):
        self._paused = bool(paused)
        self._sync_timer()
        if self.isVisible():
            self.update()

    def set_active(self, active: bool):
        self._running = bool(active)
        self._sync_timer()
        if active:
            self.update()

    def set_theta(self, theta_rad: float):
        self._theta = float(theta_rad) % (2.0 * math.pi)
        if self.isVisible():
            self.update()

    def _sync_timer(self):
        if self._running and not self._paused:
            if not self._timer.isActive():
                self._timer.start()
        else:
            if self._timer.isActive():
                self._timer.stop()

    def _rebuild_phasors(self):
        # a_n cos(n*theta) + b_n sin(n*theta) = r_n * sin(n*theta + phi_n)
        # where r_n = hypot(a_n, b_n), phi_n = atan2(a_n, b_n)
        phasors = []
        for idx in range(len(self._sine_coef)):
            b_n = float(self._sine_coef[idx])
            a_n = float(self._cos_coef[idx])
            r = math.hypot(a_n, b_n)
            if r > ACTIVE_EPS:
                phi = math.atan2(a_n, b_n)
                is_cos_dom = abs(a_n) > abs(b_n)
                phasors.append((idx + 1, r, phi, is_cos_dom))
        # Sort by radius descending for clean nested circles
        phasors.sort(key=lambda item: item[1], reverse=True)
        self._phasors = phasors[: self._max_circles]

    def _step(self):
        # Advance theta smoothly (~1.25 rad/s at 1.0x speed)
        self._theta = (self._theta + 0.020 * self._speed) % (2.0 * math.pi)
        self.update()

    def _evaluate_trace(self, num_points: int) -> np.ndarray:
        """Evaluate the Fourier series backward from current theta for the waveform trail."""
        span = 2.0 * math.pi * self._cycles
        thetas = self._theta - np.linspace(0.0, span, num_points)
        y = np.full(num_points, self._dc_offset, dtype=np.float64)
        for n, r, phi, _ in self._phasors:
            y += r * np.sin(n * thetas + phi)
        return y

    def paintEvent(self, _event):
        w = float(self.width())
        h = float(self.height())
        if w < 40 or h < 40:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Rounded dark plot background
        bg_rect = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        bg_path = QPainterPath()
        bg_path.addRoundedRect(bg_rect, 8.0, 8.0)
        painter.fillPath(bg_path, QBrush(QColor("#0d1117")))
        painter.setPen(QPen(QColor("#262c36"), 1.0))
        painter.drawPath(bg_path)

        # Region geometry: left ~36% circles, right ~64% waveform trail
        cx = w * 0.21
        cy = h * 0.52
        wave_x0 = w * 0.42
        wave_x1 = w - 24.0
        wave_w = max(40.0, wave_x1 - wave_x0)

        # Compute vertical & horizontal scale safely so circles never clip or cross wave_x0
        total_radius = sum(p[1] for p in self._phasors)
        max_harmonic = max((p[0] for p in self._phasors), default=1)
        trace_pts = min(3000, max(240, int(wave_w * 0.85), self._cycles * max_harmonic * 8))
        trace_y = self._evaluate_trace(trace_pts)
        max_wave = float(np.max(np.abs(trace_y))) if len(trace_y) else 1.0
        bound_y = max(1.15, max_wave * 1.15, total_radius + abs(self._dc_offset))
        usable_half_h = max(20.0, min(cy - 30.0, h - cy - 16.0))
        scale_y = usable_half_h / bound_y
        max_circle_half_w = max(20.0, min(cx - 14.0, wave_x0 - cx - 14.0))
        scale_r = max_circle_half_w / total_radius if total_radius > 0 else scale_y
        # Keep circles and waveform on identical scale so horizontal tether stays exact
        scale = min(scale_y, scale_r)

        # Subtle background grid in waveform area
        grid_pen = QPen(QColor("#21262d"), 0.8)
        painter.setPen(grid_pen)
        for frac in (-1.0, -0.5, 0.5, 1.0):
            gy = cy - frac * scale
            if 18.0 < gy < h - 18.0:
                painter.drawLine(QPointF(wave_x0, gy), QPointF(wave_x1, gy))
        for k in range(1, self._cycles * 2):
            gx = wave_x0 + (k / (self._cycles * 2)) * wave_w
            painter.drawLine(QPointF(gx, 22.0), QPointF(gx, h - 22.0))

        # Subtle zero axis and vertical separator
        zero_pen = QPen(QColor("#30363d"), 1.0, Qt.PenStyle.DashLine)
        painter.setPen(zero_pen)
        painter.drawLine(QPointF(20.0, cy), QPointF(wave_x1, cy))
        painter.drawLine(QPointF(wave_x0, 22.0), QPointF(wave_x0, h - 22.0))

        # Draw rotating phasor chain (tip-to-tail)
        cur_x = cx
        cur_y = cy - self._dc_offset * scale

        # Origin marker
        painter.setBrush(QBrush(QColor("#8b949e")))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cur_x, cur_y), 3.0, 3.0)

        for n, r, phi, is_cos_dom in self._phasors:
            rad_px = r * scale
            angle = n * self._theta + phi
            next_x = cur_x + rad_px * math.cos(angle)
            next_y = cur_y - rad_px * math.sin(angle)

            # Circle outline
            circle_color = QColor("#a78bfa") if is_cos_dom else QColor("#38bdf8")
            circle_color.setAlpha(68)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(circle_color, 1.0))
            if rad_px >= 1.2:
                painter.drawEllipse(QPointF(cur_x, cur_y), rad_px, rad_px)

            # Radius arm
            arm_color = QColor("#c4b5fd") if is_cos_dom else QColor("#7dd3fc")
            arm_color.setAlpha(205)
            painter.setPen(QPen(arm_color, 1.4))
            painter.drawLine(QPointF(cur_x, cur_y), QPointF(next_x, next_y))

            # Joint dot
            if rad_px >= 4.0:
                painter.setBrush(QBrush(arm_color))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(next_x, next_y), 2.2, 2.2)

            cur_x, cur_y = next_x, next_y

        # Draw waveform trail + translucent area fill
        if len(trace_y) > 1:
            xs = np.linspace(wave_x0, wave_x1, len(trace_y))
            ys = cy - trace_y * scale

            wave_path = QPainterPath()
            wave_path.moveTo(float(xs[0]), float(ys[0]))
            for x_pt, y_pt in zip(xs[1:], ys[1:]):
                wave_path.lineTo(float(x_pt), float(y_pt))

            # Subtle area fill under curve
            fill_path = QPainterPath(wave_path)
            fill_path.lineTo(float(xs[-1]), cy)
            fill_path.lineTo(float(xs[0]), cy)
            fill_path.closeSubpath()
            fill_color = QColor("#38bdf8")
            fill_color.setAlpha(22)
            painter.fillPath(fill_path, QBrush(fill_color))

            # Glow stroke
            glow_color = QColor("#38bdf8")
            glow_color.setAlpha(45)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(glow_color, 5.0))
            painter.drawPath(wave_path)

            # Primary crisp waveform line
            painter.setPen(QPen(QColor("#38bdf8"), 2.0))
            painter.drawPath(wave_path)

        # Glowing amber projection tether from final phasor tip to live waveform pen
        pen_pt = QPointF(wave_x0, cur_y)
        tether_pen = QPen(QColor("#fbbf24"), 1.3, Qt.PenStyle.DashLine)
        painter.setPen(tether_pen)
        painter.drawLine(QPointF(cur_x, cur_y), pen_pt)

        # Highlight dots at tip and pen point
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#fbbf24")))
        painter.drawEllipse(QPointF(cur_x, cur_y), 3.6, 3.6)
        painter.drawEllipse(pen_pt, 4.2, 4.2)

        # Subtle HUD caption (top-left)
        deg = math.degrees(self._theta) % 360.0
        painter.setFont(self._hud_font)
        painter.setPen(QColor("#8b949e"))
        state_str = "PAUSED" if self._paused else f"{self._speed:.1f}x"
        painter.drawText(
            QRectF(14.0, 10.0, 340.0, 18.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Epicycles  ·  {len(self._phasors)} circles  ·  θ = {deg:5.1f}°  ·  {state_str}",
        )

        painter.end()
