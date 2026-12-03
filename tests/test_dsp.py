"""Pure unit tests for DSP math, audio engine crossfading, and WAV/JSON storage (no Qt)."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from fourier_synth.audio import AudioEngine
from fourier_synth.dsp import (
    build_bandlimited_wavetable,
    build_time_basis,
    compute_approximation_metrics,
    compute_ideal_waveform,
    compute_preset_coefficients,
    freq_to_note,
    generate_random_coefficients,
    render_harmonics_block,
    sample_wavetable,
)
from fourier_synth.storage import load_patch, save_patch, write_wav_pcm16


class TestDSP(unittest.TestCase):
    def test_freq_to_note(self):
        self.assertEqual(freq_to_note(440.0), "A4")
        self.assertEqual(freq_to_note(261.63), "C4")
        self.assertEqual(freq_to_note(2093.0), "C7")
        self.assertEqual(freq_to_note(0.0), "")

    def test_time_basis_scales_with_cycles(self):
        t6, sin_b, cos_b = build_time_basis(440.0, cycles=6)
        self.assertGreaterEqual(len(t6), 7200)
        self.assertEqual(sin_b.shape, (100, len(t6)))
        self.assertEqual(cos_b.shape, (100, len(t6)))

    def test_preset_convergence_rms_decreases(self):
        t, sin_b, cos_b = build_time_basis(440.0, cycles=2)
        ideal = compute_ideal_waveform("square", t, 440.0)
        self.assertIsNotNone(ideal)

        s5, c5 = compute_preset_coefficients("square", limit=5)
        s50, c50 = compute_preset_coefficients("square", limit=50)

        err5, pct5 = compute_approximation_metrics(s5 @ sin_b + c5 @ cos_b, ideal)
        err50, pct50 = compute_approximation_metrics(s50 @ sin_b + c50 @ cos_b, ideal)
        self.assertLess(err50, err5)
        self.assertGreater(pct50, pct5)

    def test_chebyshev_and_irfft_wavetable_accuracy(self):
        sr = 44100
        s, c = compute_preset_coefficients("sawtooth", limit=50)
        c[2] = 0.35
        c[6] = -0.22

        phases = (2.0 * np.pi * 440.0 / sr) * np.arange(4096, dtype=np.float64)
        cheb = render_harmonics_block(phases, 440.0, s, c, sr)

        # Direct naive reference sum
        ref = np.zeros_like(phases)
        for idx in range(50):
            n = idx + 1
            if n * 440.0 < sr * 0.5:
                ref += s[idx] * np.sin(n * phases) + c[idx] * np.cos(n * phases)
        self.assertLess(float(np.max(np.abs(cheb - ref))), 1e-10)

        # Wavetable lookup matches peak-normalized direct sum
        table = build_bandlimited_wavetable(s, c, 440.0, sr)
        wt = sample_wavetable(table, phases)
        full_p = np.linspace(0.0, 2.0 * np.pi, 16384, endpoint=False)
        full_ref = render_harmonics_block(full_p, 440.0, s, c, sr)
        peak = float(np.max(np.abs(full_ref)))
        norm_ref = ref / peak if peak > 1.0 else ref
        self.assertLess(float(np.max(np.abs(wt - norm_ref))), 1e-3)

    def test_random_coefficients_valid(self):
        s, c = generate_random_coefficients(limit=20, rng=np.random.default_rng(42))
        self.assertTrue(np.all(np.abs(s) <= 1.0))
        self.assertTrue(np.all(np.abs(c) <= 1.0))
        self.assertGreaterEqual(abs(s[0]), 0.54)


class TestAudioEngineAndStorage(unittest.TestCase):
    def test_preflight_messages(self):
        eng = AudioEngine()
        s, c = compute_preset_coefficients("sine")
        self.assertIn("muted", eng.preflight_check(440.0, 0.0, s, c).lower())

        zeros = np.zeros(100)
        self.assertIn("silent", eng.preflight_check(440.0, 0.5, zeros, zeros).lower())

        hi = np.zeros(100)
        hi[19] = 1.0  # n=20 * 2000 Hz = 40 kHz > Nyquist
        self.assertIn("nyquist", eng.preflight_check(2000.0, 0.5, hi, zeros).lower())

    def test_crossfade_continuity_on_abrupt_change(self):
        eng = AudioEngine()
        eng.sample_rate = 44100
        s1, c1 = compute_preset_coefficients("sine")
        eng._phase = 0.7
        eng._cursor = 5000
        eng._total_samples = 100000
        eng._fade_len = 661
        eng._looping = True
        eng._fadeout_pos = -1
        eng.update_params(440.0, 0.5, s1, c1, rebuild_table=True)
        eng._cb_prev_freq, eng._cb_prev_vol, eng._cb_prev_table = eng._params

        b1 = np.zeros((1024, 1), dtype=np.float32)
        eng.callback(b1, 1024, None, None)

        s2, c2 = compute_preset_coefficients("square", limit=50)
        eng.update_params(880.0, 0.9, s2, c2, rebuild_table=True)
        b2 = np.zeros((1024, 1), dtype=np.float32)
        eng.callback(b2, 1024, None, None)

        jump = abs(float(b2[0, 0]) - float(b1[-1, 0]))
        step = abs(float(b1[-1, 0]) - float(b1[-2, 0]))
        self.assertLess(jump, step * 2.5 + 0.02)

    def test_wav_and_json_round_trip_and_nan_rejection(self):
        eng = AudioEngine()
        s, c = compute_preset_coefficients("sawtooth", limit=15)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "tone.wav"
            buf = eng.synthesize_offline(440.0, 0.5, 0.5, s, c)
            write_wav_pcm16(wav_path, buf, eng.sample_rate)
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getnframes(), len(buf))

            patch_path = Path(tmp) / "patch.json"
            save_patch(patch_path, 330.0, 1.5, 3, 0.2, s, c)
            loaded = load_patch(patch_path)
            self.assertAlmostEqual(loaded.freq, 330.0)
            self.assertAlmostEqual(loaded.duration, 1.5)
            self.assertEqual(loaded.cycles, 3)
            self.assertAlmostEqual(loaded.dc_offset, 0.2)
            self.assertTrue(np.allclose(loaded.sine_coef, s, atol=1e-5))

            bad_nan = Path(tmp) / "nan.json"
            bad_nan.write_text('{"freq": NaN, "sine_coef": {"1": 1.0}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_patch(bad_nan)

            bad_inf = Path(tmp) / "inf.json"
            bad_inf.write_text('{"freq": 440, "sine_coef": {"1": Infinity}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_patch(bad_inf)

            null_fields = Path(tmp) / "nulls.json"
            null_fields.write_text(
                '{"freq": null, "duration": null, "cycles": null, "dc_offset": null, "sine_coef": {"1": 0.5, "2": null}}',
                encoding="utf-8",
            )
            loaded_null = load_patch(null_fields)
            self.assertIsNone(loaded_null.freq)
            self.assertIsNone(loaded_null.duration)
            self.assertIsNone(loaded_null.cycles)
            self.assertEqual(loaded_null.dc_offset, 0.0)
            self.assertAlmostEqual(loaded_null.sine_coef[0], 0.5)

            bad_bool = Path(tmp) / "bool.json"
            bad_bool.write_text('{"freq": true, "sine_coef": {"1": 1.0}}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_patch(bad_bool)


if __name__ == "__main__":
    unittest.main()
