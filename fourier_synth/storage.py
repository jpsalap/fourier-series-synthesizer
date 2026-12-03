"""16-bit PCM WAV export and validated JSON harmonic patch persistence."""

from __future__ import annotations

import json
import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fourier_synth.dsp import ACTIVE_EPS, MAX_FREQ_HZ, MIN_FREQ_HZ, NUM_HARMONICS


@dataclass
class PatchData:
    sine_coef: np.ndarray
    cos_coef: np.ndarray
    freq: float | None = None
    duration: float | None = None
    cycles: int | None = None
    dc_offset: float = 0.0


def write_wav_pcm16(path: str | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write a mono float audio buffer in [-1, 1] as a 16-bit signed PCM WAV file."""
    out_path = Path(path)
    pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype("<i2")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())

    return out_path


def save_patch(
    path: str | Path,
    freq: float,
    duration: float,
    cycles: int,
    dc_offset: float,
    sine_coef: np.ndarray,
    cos_coef: np.ndarray,
) -> Path:
    """Save synthesizer harmonic state as a sparse, human-readable JSON file."""
    out_path = Path(path)
    payload = {
        "version": 1,
        "freq": float(freq),
        "duration": float(duration),
        "cycles": int(cycles),
        "dc_offset": round(float(dc_offset), 6),
        "sine_coef": {
            str(i + 1): round(float(v), 6)
            for i, v in enumerate(sine_coef)
            if abs(v) > ACTIVE_EPS
        },
        "cos_coef": {
            str(i + 1): round(float(v), 6)
            for i, v in enumerate(cos_coef)
            if abs(v) > ACTIVE_EPS
        },
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def _finite_float(raw_val, name: str) -> float:
    if isinstance(raw_val, bool):
        raise ValueError(f"Invalid boolean value for '{name}'.")
    val = float(raw_val)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value for '{name}'.")
    return val


def load_patch(path: str | Path, num_harmonics: int = NUM_HARMONICS) -> PatchData:
    """Load and validate a JSON harmonic patch, rejecting NaN/Infinity/boolean values."""
    in_path = Path(path)
    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid patch format: expected a JSON object.")

    new_sin = np.zeros(num_harmonics, dtype=np.float64)
    new_cos = np.zeros(num_harmonics, dtype=np.float64)

    def _fill(target: np.ndarray, raw, field_name: str):
        if raw is None:
            return
        if isinstance(raw, dict):
            for k, v in raw.items():
                if v is None:
                    continue
                n = int(k)
                if 1 <= n <= num_harmonics:
                    target[n - 1] = float(np.clip(_finite_float(v, f"{field_name}[{k}]"), -1.0, 1.0))
        elif isinstance(raw, list):
            for idx, v in enumerate(raw[:num_harmonics]):
                if v is None:
                    continue
                target[idx] = float(np.clip(_finite_float(v, f"{field_name}[{idx}]"), -1.0, 1.0))

    _fill(new_sin, data.get("sine_coef", {}), "sine_coef")
    _fill(new_cos, data.get("cos_coef", {}), "cos_coef")

    raw_freq = data.get("freq")
    freq = (
        float(np.clip(_finite_float(raw_freq, "freq"), MIN_FREQ_HZ, MAX_FREQ_HZ))
        if raw_freq is not None
        else None
    )
    raw_duration = data.get("duration")
    duration = (
        float(np.clip(_finite_float(raw_duration, "duration"), 0.2, 10.0))
        if raw_duration is not None
        else None
    )
    raw_cycles = data.get("cycles")
    cycles = (
        int(np.clip(int(round(_finite_float(raw_cycles, "cycles"))), 1, 6))
        if raw_cycles is not None
        else None
    )
    raw_dc = data.get("dc_offset")
    dc_offset = (
        float(np.clip(_finite_float(raw_dc, "dc_offset"), -1.0, 1.0))
        if raw_dc is not None
        else 0.0
    )

    return PatchData(
        sine_coef=new_sin,
        cos_coef=new_cos,
        freq=freq,
        duration=duration,
        cycles=cycles,
        dc_offset=dc_offset,
    )
