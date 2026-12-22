"""Harmonic fader bank widgets and custom dark-theme controls."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
)

from fourier_synth.dsp import ACTIVE_EPS, BANK_SIZE, NUM_HARMONICS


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

    resetRequested = Signal()

    def __init__(self, orientation=Qt.Orientation.Vertical, parent=None):
        super().__init__(orientation, parent)
        self.setRange(-100, 100)
        self.setSingleStep(1)
        self.setPageStep(10)
        self.setTickPosition(QSlider.TickPosition.NoTicks)

    def mouseDoubleClickEvent(self, event):
        self.blockSignals(True)
        self.setValue(0)
        self.blockSignals(False)
        self.resetRequested.emit()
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

        self.sliders: list[ResettableSlider] = []
        self.value_labels: list[QLabel] = []
        self.index_labels: list[QLabel] = []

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
            slider.resetRequested.connect(
                lambda s=slot: self._on_slider_reset(s)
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

    def _on_slider_reset(self, slot: int):
        self.value_labels[slot].setText(self._fmt_value(0.0))
        harmonic_idx = self.bank_start + slot
        self.coefficientChanged.emit(harmonic_idx, 0.0)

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
