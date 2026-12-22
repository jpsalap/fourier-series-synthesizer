"""Pure unit tests for DSP math, audio engine crossfading, and WAV/JSON storage (no Qt)."""

import json
import tempfile
import threading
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

    def test_shared_parity_fixtures(self):
        fixture_path = Path(__file__).parent / "fixtures" / "dsp_parity.json"
        fixtures = json.loads(fixture_path.read_text(encoding="utf-8"))

        for case in fixtures["note_cases"]:
            self.assertEqual(freq_to_note(case["freq"]), case["note"])

        for case in fixtures["preset_cases"]:
            s, c = compute_preset_coefficients(case["preset"], limit=case["limit"])
            for n in range(1, 101):
                exp_s = case["sine"].get(str(n), 0.0)
                exp_c = case["cos"].get(str(n), 0.0)
                self.assertAlmostEqual(float(s[n - 1]), exp_s, places=12)
                self.assertAlmostEqual(float(c[n - 1]), exp_c, places=12)

        eng = AudioEngine()
        for case in fixtures["offline_parity_cases"]:
            eng.sample_rate = case["sample_rate"]
            s, c = compute_preset_coefficients(case["preset"], limit=case["limit"])
            buf = eng.synthesize_offline(
                case["freq"], case["duration"], case["volume"], s, c
            )
            self.assertEqual(len(buf), int(round(case["duration"] * case["sample_rate"])))
            self.assertLessEqual(float(np.max(np.abs(buf))), 1.0)
            self.assertEqual(float(buf[0]), 0.0)
            for idx in case["check_indices"]:
                self.assertLessEqual(abs(float(buf[idx])), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            p_path = Path(tmp) / "shared.json"
            p_path.write_text(json.dumps(fixtures["shared_patch"]), encoding="utf-8")
            loaded = load_patch(p_path)
            self.assertAlmostEqual(loaded.freq, fixtures["shared_patch"]["freq"])
            self.assertAlmostEqual(loaded.duration, fixtures["shared_patch"]["duration"])
            self.assertEqual(loaded.cycles, fixtures["shared_patch"]["cycles"])
            self.assertAlmostEqual(loaded.dc_offset, fixtures["shared_patch"]["dc_offset"])
            out_path = Path(tmp) / "resaved.json"
            save_patch(
                out_path,
                loaded.freq,
                loaded.duration,
                loaded.cycles,
                loaded.dc_offset,
                loaded.sine_coef,
                loaded.cos_coef,
            )
            self.assertEqual(
                json.loads(out_path.read_text(encoding="utf-8")),
                fixtures["shared_patch"],
            )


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

        # Explicit sample-rate override (e.g. 44.1 kHz export on a 48 kHz device)
        eng.sample_rate = 48000
        h23 = np.zeros(100)
        h23[22] = 1.0  # 23 * 1000 Hz = 23 kHz: audible at 48 kHz, above Nyquist at 44.1 kHz
        self.assertIsNone(eng.preflight_check(1000.0, 0.5, h23, zeros))
        self.assertIn(
            "nyquist",
            eng.preflight_check(1000.0, 0.5, h23, zeros, sample_rate=44100).lower(),
        )

    def test_pitch_transition_anti_aliasing_up_and_down(self):
        sr = 44100
        eng = AudioEngine()
        eng.sample_rate = sr
        s = np.zeros(100, dtype=np.float64)
        c = np.zeros(100, dtype=np.float64)
        s[39] = 1.0  # 40th harmonic: 17.6 kHz at 440 Hz, 35.2 kHz (> Nyquist) at 880 Hz

        eng._phase = 0.25
        eng._cursor = 4096
        eng._total_samples = 100000
        eng._fade_len = 661
        eng._looping = True
        eng._fadeout_pos = -1
        eng.update_params(440.0, 1.0, s, c, rebuild_table=True)
        eng._cb_prev_freq, eng._cb_prev_vol, eng._cb_prev_table = eng._params
        eng._cb_prev_max_h = eng._target_max_h

        b1 = np.zeros((512, 1), dtype=np.float32)
        eng.callback(b1, 512, None, None)

        # Upward jump 440 Hz -> 880 Hz (harmonic 40 crosses Nyquist)
        eng.update_params(880.0, 1.0, s, c, rebuild_table=True)
        b_up = np.zeros((512, 1), dtype=np.float32)
        eng.callback(b_up, 512, None, None)

        # Verify spectrum has no aliased energy below 15 kHz (where 35.2 kHz would fold to 8.9 kHz)
        freqs = np.fft.rfftfreq(len(b_up), d=1.0 / sr)
        spec_up = np.abs(np.fft.rfft(b_up[:, 0]))
        peak_17k = float(np.max(spec_up[(freqs >= 16500.0) & (freqs <= 18700.0)]))
        aliased_low = float(np.max(spec_up[freqs < 15000.0]))
        self.assertGreater(peak_17k, 10.0)
        self.assertLess(aliased_low / peak_17k, 0.02)

        # Block after upward jump must be silent (harmonic 40 above Nyquist at 880 Hz)
        b_after_up = np.zeros((512, 1), dtype=np.float32)
        eng.callback(b_after_up, 512, None, None)
        self.assertLess(float(np.max(np.abs(b_after_up))), 1e-6)

        # Downward jump 880 Hz -> 440 Hz must also introduce no aliased energy below 15 kHz
        eng.update_params(440.0, 1.0, s, c, rebuild_table=True)
        b_down = np.zeros((512, 1), dtype=np.float32)
        eng.callback(b_down, 512, None, None)
        spec_down = np.abs(np.fft.rfft(b_down[:, 0]))
        peak_down_17k = float(np.max(spec_down[(freqs >= 16500.0) & (freqs <= 18700.0)]))
        aliased_down = float(np.max(spec_down[freqs < 15000.0]))
        self.assertGreater(peak_down_17k, 10.0)
        self.assertLess(aliased_down / peak_down_17k, 0.02)

    def test_producer_loop_records_and_consumes_error(self):
        class FailingStream:
            def __init__(self, fail_msg: str):
                self.fail_msg = fail_msg
                self.stopped = False

            def write(self, _buf):
                raise RuntimeError(self.fail_msg)

            def stop(self):
                self.stopped = True

        eng = AudioEngine(blocksize=128)
        s, c = compute_preset_coefficients("sine")
        eng.update_params(440.0, 0.5, s, c, rebuild_table=True)
        eng._cb_prev_freq, eng._cb_prev_vol, eng._cb_prev_table = eng._params
        eng._cb_prev_max_h = eng._target_max_h
        eng._total_samples = 44100
        eng._fade_len = 64
        eng._looping = False
        eng._fadeout_pos = -1

        stream = FailingStream("Audio device disconnected")
        abort = threading.Event()
        with self.assertLogs("fourier_synth.audio", level="ERROR"):
            eng._producer_loop(stream, gen=7, abort_event=abort)

        self.assertTrue(stream.stopped)
        self.assertEqual(eng._finished_gen, 7)
        self.assertEqual(eng.last_error, "Audio device disconnected")
        self.assertEqual(eng.consume_last_error(), "Audio device disconnected")
        self.assertIsNone(eng.last_error)

        # Errors triggered during intentional abort/close must not be reported as playback failures
        class AbortInterruptStream:
            def __init__(self, abort_ev: threading.Event):
                self.abort_ev = abort_ev

            def write(self, _buf):
                self.abort_ev.set()
                raise RuntimeError("Aborted")

            def stop(self):
                pass

        abort2 = threading.Event()
        eng._producer_loop(AbortInterruptStream(abort2), gen=8, abort_event=abort2)
        self.assertIsNone(eng.last_error)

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
