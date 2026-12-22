"""Glitch-free real-time streaming and offline audio engine built on sounddevice.

Uses PortAudio's blocking RawOutputStream with a dedicated Python producer thread
so macOS CoreAudio / OS real-time audio callbacks run 100% in C via PortAudio's
lock-free ring buffer and NEVER contend for Python's GIL against Qt UI events.
"""

from __future__ import annotations

import logging
import threading
import numpy as np
import sounddevice as sd

from fourier_synth.dsp import (
    ACTIVE_EPS,
    DEFAULT_SAMPLE_RATE,
    NUM_HARMONICS,
    WAVETABLE_SIZE,
    build_bandlimited_wavetable,
    render_harmonics_block,
    sample_wavetable,
)


logger = logging.getLogger(__name__)

AUDIO_BLOCKSIZE = 512
AUDIO_LATENCY = "low"  # ~60 ms pure-C PortAudio ring buffer on macOS CoreAudio


class AudioEngine:
    """Phase-continuous wavetable audio streamer with smooth per-block crossfading."""

    def __init__(self, blocksize: int = AUDIO_BLOCKSIZE, latency: str | float = AUDIO_LATENCY):
        self.sample_rate = self._detect_sample_rate()
        self.blocksize = int(blocksize)
        self.latency = latency

        self._stream: sd.RawOutputStream | None = None
        self._thread: threading.Thread | None = None
        self._abort_event = threading.Event()
        self._playback_gen = 0
        self._finished_gen = -1
        self._underflows = 0
        self._last_error: str | None = None

        self._phase = 0.0
        self._cursor = 0
        self._total_samples = 0
        self._fade_len = 0
        self._looping = False
        self._fadeout_pos = -1

        empty_table = np.zeros(WAVETABLE_SIZE + 1, dtype=np.float64)
        self._params = (440.0, 0.5, empty_table)
        self._target_max_h = 0
        self._cb_prev_freq = 440.0
        self._cb_prev_vol = 0.5
        self._cb_prev_table = empty_table
        self._cb_prev_max_h = 0

    @staticmethod
    def _detect_sample_rate() -> int:
        try:
            dev = sd.query_devices(kind="output")
            sr = int(round(dev.get("default_samplerate", DEFAULT_SAMPLE_RATE)))
            if 8000 <= sr <= 192000:
                return sr
        except Exception:
            pass
        return DEFAULT_SAMPLE_RATE

    @property
    def is_stream_open(self) -> bool:
        return self._stream is not None

    @property
    def is_fading_out(self) -> bool:
        return self._fadeout_pos >= 0

    @property
    def underflows(self) -> int:
        return self._underflows

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def consume_last_error(self) -> str | None:
        err = self._last_error
        self._last_error = None
        return err

    @staticmethod
    def _highest_audible_harmonic(
        sine_coef: np.ndarray,
        cos_coef: np.ndarray,
        freq_hz: float,
        sample_rate: float,
    ) -> int:
        if freq_hz <= 0.0 or sample_rate <= 0.0:
            return 0
        nyquist = sample_rate * 0.5
        max_audible = min(len(sine_coef), int(np.floor((nyquist - 1e-6) / freq_hz)))
        if max_audible < 1:
            return 0
        active = np.flatnonzero(
            (np.abs(sine_coef[:max_audible]) > ACTIVE_EPS)
            | (np.abs(cos_coef[:max_audible]) > ACTIVE_EPS)
        )
        return int(active[-1]) + 1 if len(active) else 0

    def preflight_check(
        self,
        freq_hz: float,
        volume: float,
        sine_coef: np.ndarray,
        cos_coef: np.ndarray,
        sample_rate: float | None = None,
    ) -> str | None:
        """Return a user-facing reason if playback would be silent, else None."""
        if volume <= 0.0:
            return "Volume is muted (0%) — turn up Vol to hear audio."

        has_active = bool(
            np.any(np.abs(sine_coef) > ACTIVE_EPS)
            or np.any(np.abs(cos_coef) > ACTIVE_EPS)
        )
        if not has_active:
            return "Signal is silent — raise a fader or select a preset."

        sr = float(sample_rate) if sample_rate is not None and sample_rate > 0 else float(self.sample_rate)
        nyquist = sr * 0.5
        max_audible = min(NUM_HARMONICS, int(np.floor((nyquist - 1e-6) / freq_hz)))
        has_audible = max_audible >= 1 and bool(
            np.any(np.abs(sine_coef[:max_audible]) > ACTIVE_EPS)
            or np.any(np.abs(cos_coef[:max_audible]) > ACTIVE_EPS)
        )
        if not has_audible:
            return (
                f"All active harmonics exceed Nyquist ({nyquist / 1000.0:.2f} kHz) "
                "— lower frequency or use lower harmonics."
            )
        return None

    def update_params(
        self,
        freq_hz: float,
        volume: float,
        sine_coef: np.ndarray | None = None,
        cos_coef: np.ndarray | None = None,
        rebuild_table: bool = True,
    ):
        if rebuild_table and sine_coef is not None and cos_coef is not None:
            table = build_bandlimited_wavetable(sine_coef, cos_coef, freq_hz, self.sample_rate)
            self._target_max_h = self._highest_audible_harmonic(
                sine_coef, cos_coef, freq_hz, self.sample_rate
            )
        else:
            table = self._params[2]
        self._params = (float(freq_hz), float(volume), table)

    def set_looping(self, looping: bool, remaining_duration: float | None = None):
        self._looping = bool(looping)
        if not self._looping and remaining_duration is not None and self._stream is not None:
            self._total_samples = self._cursor + max(
                1, int(round(remaining_duration * self.sample_rate))
            )

    def synthesize_offline(
        self,
        freq_hz: float,
        duration: float,
        volume: float,
        sine_coef: np.ndarray,
        cos_coef: np.ndarray,
    ) -> np.ndarray:
        """Offline full-buffer render using Chebyshev recurrence (for WAV export & tests)."""
        sr = self.sample_rate
        num_samples = int(round(duration * sr))
        phases_1 = (2.0 * np.pi * freq_hz / sr) * np.arange(num_samples, dtype=np.float64)
        audio = render_harmonics_block(phases_1, freq_hz, sine_coef, cos_coef, sr)

        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        if peak > 1.0:
            audio /= peak

        fade_len = min(int(0.015 * sr), num_samples // 4)
        if fade_len > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len)))
            audio[:fade_len] *= ramp
            audio[-fade_len:] *= ramp[::-1]

        return np.clip(audio * volume * 0.85, -1.0, 1.0).astype(np.float32)

    def _render_block(self, out_1d: np.ndarray, frames: int) -> bool:
        """Fill `out_1d[:frames]` with float32 samples; return True if playback should stop after this block."""
        fade_len = self._fade_len
        looping = self._looping
        fadeout_pos = self._fadeout_pos

        if fadeout_pos >= 0:
            remaining = max(0, fade_len - fadeout_pos)
            if remaining <= 0:
                out_1d.fill(0.0)
                return True
            n_render = min(frames, remaining)
        elif not looping:
            remaining = self._total_samples - self._cursor
            if remaining <= 0:
                out_1d.fill(0.0)
                return True
            n_render = min(frames, remaining)
        else:
            n_render = frames

        target_freq, target_vol, target_table = self._params
        target_max_h = self._target_max_h
        prev_freq = self._cb_prev_freq
        prev_vol = self._cb_prev_vol
        prev_table = self._cb_prev_table
        prev_max_h = self._cb_prev_max_h
        sr = self.sample_rate

        freq_changed = abs(target_freq - prev_freq) > 1e-6
        table_changed = target_table is not prev_table
        vol_changed = abs(target_vol - prev_vol) > 1e-6

        # If sweeping frequency across prev_table or target_table would push any
        # harmonic above Nyquist, crossfade each table at its own alias-free pitch.
        hi_freq = max(prev_freq, target_freq)
        ramp_would_alias = freq_changed and (
            max(prev_max_h, target_max_h) * hi_freq >= (sr * 0.5 - 1e-6)
        )

        if ramp_would_alias and n_render > 1:
            idx_f = np.arange(n_render, dtype=np.float64)
            step_old = 2.0 * np.pi * prev_freq / sr
            step_new = 2.0 * np.pi * target_freq / sr
            phases_old = self._phase + step_old * idx_f
            phases_new = self._phase + step_new * idx_f
            self._phase = float((self._phase + step_new * n_render) % (2.0 * np.pi))

            alpha = 0.5 * (1.0 - np.cos(np.pi * idx_f / n_render))
            old_sig = sample_wavetable(prev_table, phases_old) * prev_vol
            new_sig = sample_wavetable(target_table, phases_new) * target_vol
            block = (old_sig + alpha * (new_sig - old_sig)) * 0.85
        else:
            # Smooth phase-continuous frequency ramp when pitch changes mid-stream
            if freq_changed and n_render > 1:
                alpha_f = np.linspace(0.0, 1.0, n_render, endpoint=False, dtype=np.float64)
                inst_steps = (2.0 * np.pi / sr) * (prev_freq + alpha_f * (target_freq - prev_freq))
                cum = np.empty(n_render, dtype=np.float64)
                cum[0] = 0.0
                np.cumsum(inst_steps[:-1], out=cum[1:])
                phases_1 = self._phase + cum
                self._phase = float((self._phase + cum[-1] + inst_steps[-1]) % (2.0 * np.pi))
            else:
                step = 2.0 * np.pi * target_freq / sr
                phases_1 = self._phase + step * np.arange(n_render, dtype=np.float64)
                self._phase = float((self._phase + step * n_render) % (2.0 * np.pi))

            # Smooth per-block crossfade when wavetable or volume changed (eliminates zipper noise)
            if table_changed and n_render > 1:
                alpha = np.linspace(0.0, 1.0, n_render, endpoint=False, dtype=np.float64)
                old_sig = sample_wavetable(prev_table, phases_1) * prev_vol
                new_sig = sample_wavetable(target_table, phases_1) * target_vol
                block = (old_sig + alpha * (new_sig - old_sig)) * 0.85
            elif vol_changed and n_render > 1:
                alpha = np.linspace(0.0, 1.0, n_render, endpoint=False, dtype=np.float64)
                gain = (prev_vol + alpha * (target_vol - prev_vol)) * 0.85
                block = sample_wavetable(target_table, phases_1) * gain
            else:
                block = sample_wavetable(target_table, phases_1) * (target_vol * 0.85)

        self._cb_prev_freq = target_freq
        self._cb_prev_vol = target_vol
        self._cb_prev_table = target_table
        self._cb_prev_max_h = target_max_h

        # Apply smooth 15 ms cosine fade-in / fade-out across block boundaries
        if fade_len > 1:
            idx = self._cursor + np.arange(n_render, dtype=np.int64)
            in_mask = idx < fade_len
            if np.any(in_mask):
                block[in_mask] *= 0.5 * (1.0 - np.cos(np.pi * idx[in_mask] / fade_len))

            if fadeout_pos >= 0:
                f_idx = fadeout_pos + np.arange(n_render, dtype=np.int64)
                dist = np.maximum(0, (fade_len - 1) - f_idx)
                block *= 0.5 * (1.0 - np.cos(np.pi * dist / fade_len))
            elif not looping:
                out_start = self._total_samples - fade_len
                out_mask = idx >= out_start
                if np.any(out_mask):
                    dist = (self._total_samples - 1) - idx[out_mask]
                    block[out_mask] *= 0.5 * (1.0 - np.cos(np.pi * dist / fade_len))

        out_1d[:n_render] = np.clip(block, -1.0, 1.0).astype(np.float32)
        if n_render < frames:
            out_1d[n_render:] = 0.0

        self._cursor += n_render
        if fadeout_pos >= 0:
            self._fadeout_pos += n_render
            return self._fadeout_pos >= fade_len
        if not looping and self._cursor >= self._total_samples:
            return True
        return False

    def callback(self, outdata, frames, _time_info, status):
        """Synchronous block renderer kept for direct DSP continuity unit tests."""
        if status and getattr(status, "output_underflow", False):
            self._underflows += 1
        done = self._render_block(outdata[:, 0], frames)
        if done:
            raise sd.CallbackStop()

    def _producer_loop(self, stream: sd.RawOutputStream, gen: int, abort_event: threading.Event):
        """Dedicated background producer feeding PortAudio's pure-C lock-free ring buffer."""
        frames = self.blocksize
        buf = np.empty(frames, dtype=np.float32)
        try:
            while not abort_event.is_set():
                done = self._render_block(buf, frames)
                if abort_event.is_set():
                    break
                underflow = stream.write(buf)
                if underflow:
                    self._underflows += 1
                if done:
                    # Flush one silent tail block so hardware finishes playing the fade-out cleanly
                    if not abort_event.is_set():
                        buf.fill(0.0)
                        stream.write(buf)
                    break
        except Exception as exc:
            if not abort_event.is_set():
                self._last_error = str(exc) or type(exc).__name__
                logger.exception("Audio producer loop failed during playback")
        finally:
            if not abort_event.is_set():
                try:
                    stream.stop()
                except Exception as exc:
                    logger.debug("Error stopping audio stream after playback: %s", exc)
                self._finished_gen = gen

    def start(
        self,
        freq_hz: float,
        duration: float,
        volume: float,
        sine_coef: np.ndarray,
        cos_coef: np.ndarray,
        looping: bool = False,
    ):
        self.close()
        sr = self.sample_rate
        total = max(1, int(round(duration * sr)))
        self._playback_gen += 1
        gen = self._playback_gen
        self._underflows = 0
        self._last_error = None
        self._phase = 0.0
        self._cursor = 0
        self._total_samples = total
        self._fade_len = min(int(0.015 * sr), max(2, total // 4))
        self._looping = bool(looping)
        self._fadeout_pos = -1

        self.update_params(freq_hz, volume, sine_coef, cos_coef, rebuild_table=True)
        self._cb_prev_freq, self._cb_prev_vol, self._cb_prev_table = self._params
        self._cb_prev_max_h = self._target_max_h

        abort_event = threading.Event()
        self._abort_event = abort_event

        stream = sd.RawOutputStream(
            samplerate=sr,
            blocksize=self.blocksize,
            latency=self.latency,
            channels=1,
            dtype="float32",
        )
        stream.start()
        self._stream = stream

        thread = threading.Thread(
            target=self._producer_loop,
            args=(stream, gen, abort_event),
            name=f"FourierAudioProducer-{gen}",
            daemon=True,
        )
        self._thread = thread
        thread.start()

    def stop(self, smooth: bool = False):
        if (
            smooth
            and self._stream is not None
            and self._thread is not None
            and self._thread.is_alive()
            and self._fade_len > 1
        ):
            self._fadeout_pos = 0
            return
        self._playback_gen += 1
        self.close()

    def close(self):
        self._abort_event.set()
        stream = self._stream
        thread = self._thread
        self._stream = None
        self._thread = None

        # Wait for the producer thread to exit stream.write() before aborting/closing
        # so Linux ALSA Pa_WriteStream never races against Pa_AbortStream/Pa_CloseStream.
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        if stream is not None and (thread is None or not thread.is_alive()):
            try:
                stream.abort()
            except Exception as exc:
                logger.debug("Error aborting audio stream during close: %s", exc)
            try:
                stream.close()
            except Exception as exc:
                logger.debug("Error closing audio stream: %s", exc)
        elif stream is not None:
            logger.warning("Audio producer thread did not exit before close timeout; skipping unsafe abort")

    def poll_finished(self) -> bool:
        """Called on the Qt main thread; returns True when an open stream has finished."""
        stream = self._stream
        if stream is None:
            return False
        thread_done = self._thread is None or not self._thread.is_alive()
        if self._finished_gen == self._playback_gen or thread_done:
            self.close()
            return True
        return False
