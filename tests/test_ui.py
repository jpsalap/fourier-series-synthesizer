"""Offscreen PySide6 UI integration tests for FourierSynthWindow."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from fourier_synth.theme import DARK_STYLESHEET, MONO_FONT, UI_FONT
from fourier_synth.ui.piano import midi_to_freq
from fourier_synth.ui.window import FourierSynthWindow


class TestUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")
        cls.app.setFont(QFont(UI_FONT, 10))
        cls.app.setStyleSheet(DARK_STYLESHEET)

    def setUp(self):
        self.win = FourierSynthWindow()
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        self.win.close()
        self.app.processEvents()

    def test_presets_modes_and_sculpt(self):
        for preset in ("sine", "cosine", "triangle", "sawtooth", "square"):
            self.win.apply_preset(preset)
            self.app.processEvents()

        for mode in ("signed", "mag_phase", "db"):
            self.win._on_spectrum_mode_changed(mode)
            self.app.processEvents()

        self.win.terms_spin.setValue(20)
        self.win.apply_preset("sawtooth")
        self.win.keep_odd_harmonics()
        self.assertTrue(np.all(self.win.sine_coef[1::2] == 0.0))

        self.win.apply_preset("sawtooth")
        self.win.keep_even_harmonics()
        self.assertTrue(np.all(self.win.sine_coef[0::2] == 0.0))

        self.win.randomize_harmonics()
        self.win.normalize_harmonics()
        self.assertLessEqual(float(np.max(np.abs(self.win.sine_coef))), 1.0 + 1e-9)

    def test_piano_tuning_legato_and_focus_release(self):
        c7 = midi_to_freq(96)
        self.win.freq_spin.setValue(c7)
        self.assertAlmostEqual(self.win.freq, 2093.0, delta=0.1)
        self.assertEqual(self.win.note_badge.text(), "C7")

        self.win.piano_btn.setChecked(True)
        self.win.vol_slider.setValue(1)
        self.app.processEvents()

        self.win.piano_strip.handle_key_press(Qt.Key.Key_A)
        self.assertEqual(self.win.piano_strip.keys._active_midi, 60)
        self.win.piano_strip.handle_key_press(Qt.Key.Key_S)
        self.assertEqual(self.win.piano_strip.keys._active_midi, 62)
        self.win.piano_strip.handle_key_release(Qt.Key.Key_S)
        self.assertEqual(self.win.piano_strip.keys._active_midi, 60)

        self.win.changeEvent(QEvent(QEvent.Type.WindowDeactivate))
        self.assertIsNone(self.win.piano_strip.keys._active_midi)
        self.win.stop_playback(smooth=False)

        # Space shortcut must be ignored while a spinbox has focus
        self.win.freq_spin.setFocus()
        self.app.processEvents()
        self.win._on_space_shortcut()
        self.assertFalse(self.win._is_playing)

    def test_epicycles_and_font_caching(self):
        self.assertEqual(self.win.piano_strip.keys._label_font.family(), MONO_FONT)
        self.assertEqual(self.win.epicycle_widget._hud_font.family(), MONO_FONT)

        self.win.terms_spin.setValue(15)
        self.win.apply_preset("square")
        self.win._on_view_mode_changed("epicycles")
        self.win.epicycle_widget.set_theta(0.8)
        self.app.processEvents()
        pix = self.win.epicycle_widget.grab()
        self.assertFalse(pix.isNull())
        self.win.epicycle_widget.set_active(False)

    def test_wav_patch_and_live_drag_underflows(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "out.wav"
            patch_path = Path(tmp) / "patch.json"
            self.win.apply_preset("triangle")
            self.win.export_wav_to_path(wav_path)
            self.assertTrue(wav_path.exists())
            self.win.save_patch_to_path(patch_path)
            self.win.clear_all()
            self.win.load_patch_from_path(patch_path)
            self.assertGreater(float(np.max(np.abs(self.win.cos_coef))), 0.5)

        self.win.loop_btn.setChecked(True)
        self.win.vol_slider.setValue(1)
        self.win.terms_spin.setValue(100)
        self.win.apply_preset("sawtooth")
        self.win.start_playback()
        self.assertTrue(self.win._is_playing)
        for k in range(50):
            self.win.sine_bank.sliders[k % 10].setValue(((k * 17) % 200) - 100)
            self.app.processEvents()
            time.sleep(0.008)
        underflows = self.win.audio.underflows
        self.win.stop_playback(smooth=False)
        self.assertEqual(underflows, 0)


if __name__ == "__main__":
    unittest.main()
