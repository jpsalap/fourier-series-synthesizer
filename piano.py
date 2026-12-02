import sys

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget


MONO_FONT = (
    "Menlo" if sys.platform == "darwin"
    else "Consolas" if sys.platform == "win32"
    else "DejaVu Sans Mono"
)


NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
BLACK_OFFSETS = {1, 3, 6, 8, 10}

# QWERTY key -> semitone offset from base octave C
KEY_SEMITONE_MAP = {
    Qt.Key.Key_A: 0,   # C
    Qt.Key.Key_W: 1,   # C#
    Qt.Key.Key_S: 2,   # D
    Qt.Key.Key_E: 3,   # D#
    Qt.Key.Key_D: 4,   # E
    Qt.Key.Key_F: 5,   # F
    Qt.Key.Key_T: 6,   # F#
    Qt.Key.Key_G: 7,   # G
    Qt.Key.Key_Y: 8,   # G#
    Qt.Key.Key_H: 9,   # A
    Qt.Key.Key_U: 10,  # A#
    Qt.Key.Key_J: 11,  # B
    Qt.Key.Key_K: 12,  # C (next octave)
}

SEMITONE_KEY_LABELS = {
    0: "A", 1: "W", 2: "S", 3: "E", 4: "D", 5: "F",
    6: "T", 7: "G", 8: "Y", 9: "H", 10: "U", 11: "J", 12: "K",
}


def midi_to_freq(midi: int) -> float:
    return float(440.0 * (2.0 ** ((midi - 69) / 12.0)))


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{(midi // 12) - 1}"


class PianoKeysCanvas(QWidget):
    """Custom-painted 2-octave interactive piano canvas with click-drag glissando."""

    notePressed = Signal(int, float)
    noteReleased = Signal(int)

    def __init__(self, base_octave: int = 4, num_octaves: int = 2, parent=None):
        super().__init__(parent)
        self.base_octave = base_octave
        self.num_octaves = num_octaves
        self._active_midi: int | None = None
        self._mouse_down = False
        self._white_rects: list[tuple[int, QRectF]] = []
        self._black_rects: list[tuple[int, QRectF]] = []
        self._label_font = QFont(MONO_FONT, 8)

        self.setMinimumHeight(64)
        self.setMaximumHeight(76)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def start_midi(self) -> int:
        return (self.base_octave + 1) * 12

    @property
    def end_midi(self) -> int:
        return self.start_midi + self.num_octaves * 12  # inclusive top C

    def set_base_octave(self, octave: int):
        octave = max(2, min(5, octave))
        if octave != self.base_octave:
            if self._active_midi is not None:
                prev = self._active_midi
                self._active_midi = None
                self.noteReleased.emit(prev)
            self.base_octave = octave
            self.update()

    def press_midi(self, midi: int):
        if midi == self._active_midi:
            return
        self._active_midi = midi
        self.update()
        self.notePressed.emit(midi, midi_to_freq(midi))

    def release_midi(self, midi: int):
        if self._active_midi == midi:
            self._active_midi = None
            self.update()
            self.noteReleased.emit(midi)

    def _compute_key_rects(self):
        self._white_rects.clear()
        self._black_rects.clear()

        midis = list(range(self.start_midi, self.end_midi + 1))
        white_midis = [m for m in midis if (m % 12) not in BLACK_OFFSETS]
        n_white = len(white_midis)
        if n_white == 0:
            return

        w = float(self.width())
        h = float(self.height())
        key_w = w / n_white
        black_w = key_w * 0.60
        black_h = h * 0.62

        white_x_map: dict[int, float] = {}
        for idx, m in enumerate(white_midis):
            x = idx * key_w
            rect = QRectF(x + 0.5, 0.5, key_w - 1.0, h - 1.0)
            self._white_rects.append((m, rect))
            white_x_map[m] = x

        for m in midis:
            if (m % 12) in BLACK_OFFSETS:
                left_white_x = white_x_map.get(m - 1)
                if left_white_x is not None:
                    bx = left_white_x + key_w - (black_w * 0.5)
                    self._black_rects.append((m, QRectF(bx, 0.5, black_w, black_h)))

    def _hit_test(self, pos) -> int | None:
        # Check black keys first because they sit on top of white keys
        for midi, rect in self._black_rects:
            if rect.contains(pos):
                return midi
        for midi, rect in self._white_rects:
            if rect.contains(pos):
                return midi
        return None

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._mouse_down = True
            midi = self._hit_test(event.position())
            if midi is not None:
                self.press_midi(midi)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mouse_down:
            midi = self._hit_test(event.position())
            if midi is not None and midi != self._active_midi:
                self.press_midi(midi)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._mouse_down:
            self._mouse_down = False
            if self._active_midi is not None:
                self.release_midi(self._active_midi)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event):
        self._compute_key_rects()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.setFont(self._label_font)

        # Draw white keys
        for midi, rect in self._white_rects:
            is_active = midi == self._active_midi
            path = QPainterPath()
            path.addRoundedRect(rect, 3.0, 3.0)

            fill = QColor("#38bdf8") if is_active else QColor("#d0d7de")
            border = QColor("#0d1117")
            painter.fillPath(path, QBrush(fill))
            painter.setPen(QPen(border, 1.0))
            painter.drawPath(path)

            semitone = midi - self.start_midi
            key_hint = SEMITONE_KEY_LABELS.get(semitone)
            if midi % 12 == 0:
                text = midi_to_name(midi)
                painter.setPen(QColor("#062118") if is_active else QColor("#30363d"))
                painter.drawText(
                    QRectF(rect.x(), rect.bottom() - 18, rect.width(), 16),
                    Qt.AlignmentFlag.AlignCenter,
                    text,
                )
            elif key_hint:
                painter.setPen(QColor("#062118") if is_active else QColor("#6e7681"))
                painter.drawText(
                    QRectF(rect.x(), rect.bottom() - 18, rect.width(), 16),
                    Qt.AlignmentFlag.AlignCenter,
                    key_hint,
                )

        # Draw black keys on top
        for midi, rect in self._black_rects:
            is_active = midi == self._active_midi
            path = QPainterPath()
            path.addRoundedRect(rect, 2.5, 2.5)

            fill = QColor("#38bdf8") if is_active else QColor("#161b22")
            border = QColor("#7dd3fc") if is_active else QColor("#30363d")
            painter.fillPath(path, QBrush(fill))
            painter.setPen(QPen(border, 1.0))
            painter.drawPath(path)

            semitone = midi - self.start_midi
            key_hint = SEMITONE_KEY_LABELS.get(semitone)
            if key_hint:
                painter.setPen(QColor("#062118") if is_active else QColor("#8b949e"))
                painter.drawText(
                    QRectF(rect.x(), rect.bottom() - 16, rect.width(), 14),
                    Qt.AlignmentFlag.AlignCenter,
                    key_hint,
                )

        painter.end()


class PianoStripWidget(QFrame):
    """Card container pairing octave controls with the 2-octave playable piano."""

    notePressed = Signal(int, float)
    noteReleased = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")

        row = QHBoxLayout(self)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(10)

        # Compact octave stepper on the left
        self.oct_down_btn = QPushButton("◀")
        self.oct_down_btn.setProperty("class", "navBtn")
        self.oct_down_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.oct_down_btn.setToolTip("Shift keyboard down one octave")
        self.oct_down_btn.clicked.connect(lambda: self._shift_octave(-1))

        self.oct_lbl = QLabel("C4 – C6")
        self.oct_lbl.setProperty("class", "noteBadge")
        self.oct_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.oct_lbl.setFixedWidth(68)

        self.oct_up_btn = QPushButton("▶")
        self.oct_up_btn.setProperty("class", "navBtn")
        self.oct_up_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.oct_up_btn.setToolTip("Shift keyboard up one octave")
        self.oct_up_btn.clicked.connect(lambda: self._shift_octave(1))

        self.keys = PianoKeysCanvas(base_octave=4, num_octaves=2)
        self.keys.notePressed.connect(self.notePressed.emit)
        self.keys.noteReleased.connect(self.noteReleased.emit)
        self._held_key_midis: list[int] = []

        row.addWidget(self.oct_down_btn)
        row.addWidget(self.oct_lbl)
        row.addWidget(self.oct_up_btn)
        row.addWidget(self.keys, 1)

        self._update_octave_ui()

    def _shift_octave(self, delta: int):
        self._held_key_midis.clear()
        self.keys.set_base_octave(self.keys.base_octave + delta)
        self._update_octave_ui()

    def _update_octave_ui(self):
        b = self.keys.base_octave
        self.oct_lbl.setText(f"C{b} – C{b + self.keys.num_octaves}")
        self.oct_down_btn.setEnabled(b > 2)
        self.oct_up_btn.setEnabled(b < 5)

    def release_all(self):
        self._held_key_midis.clear()
        self.keys._mouse_down = False
        if self.keys._active_midi is not None:
            self.keys.release_midi(self.keys._active_midi)

    def handle_key_press(self, qt_key: int) -> bool:
        semitone = KEY_SEMITONE_MAP.get(qt_key)
        if semitone is None:
            return False
        midi = self.keys.start_midi + semitone
        if midi in self._held_key_midis:
            self._held_key_midis.remove(midi)
        self._held_key_midis.append(midi)
        self.keys.press_midi(midi)
        return True

    def handle_key_release(self, qt_key: int) -> bool:
        semitone = KEY_SEMITONE_MAP.get(qt_key)
        if semitone is None:
            return False
        midi = self.keys.start_midi + semitone
        if midi in self._held_key_midis:
            self._held_key_midis.remove(midi)
        if self._held_key_midis:
            # Last-note priority: smoothly return to the previously held key
            self.keys.press_midi(self._held_key_midis[-1])
        else:
            self.keys.release_midi(midi)
        return True
