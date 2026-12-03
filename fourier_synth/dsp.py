"""Pure NumPy DSP routines for Fourier series synthesis, presets, and band-limited wavetables."""

from __future__ import annotations

import numpy as np


NUM_HARMONICS = 100
BANK_SIZE = 10
ACTIVE_EPS = 1e-4
DEFAULT_SAMPLE_RATE = 44100
WAVETABLE_SIZE = 8192
MIN_FREQ_HZ = 55.0
MAX_FREQ_HZ = 2200.0  # Covers full piano range up to C7 (2093.0 Hz)

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def freq_to_note(freq_hz: float) -> str:
    if freq_hz <= 0:
        return ""
    midi = int(round(69 + 12 * np.log2(freq_hz / 440.0)))
    note = NOTE_NAMES[midi % 12]
    octave = (midi // 12) - 1
    return f"{note}{octave}"


def build_time_basis(
    freq_hz: float, cycles: int, num_harmonics: int = NUM_HARMONICS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t_seconds, sin_basis, cos_basis) scaled with cycles to prevent visual aliasing."""
    num_samples = max(2000, int(cycles) * 1200)
    period = 1.0 / freq_hz
    t = np.linspace(0.0, cycles * period, num=num_samples)
    w = 2.0 * np.pi * freq_hz
    n = np.arange(1, num_harmonics + 1, dtype=np.float64)[:, None]
    phase = n * w * t[None, :]
    return t, np.sin(phase), np.cos(phase)


def compute_preset_coefficients(
    preset_key: str,
    limit: int = NUM_HARMONICS,
    num_harmonics: int = NUM_HARMONICS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (sine_coef, cos_coef) arrays for a named waveform preset."""
    sine_coef = np.zeros(num_harmonics, dtype=np.float64)
    cos_coef = np.zeros(num_harmonics, dtype=np.float64)
    limit = max(1, min(num_harmonics, int(limit)))
    n = np.arange(1, limit + 1, dtype=np.float64)

    if preset_key == "sine":
        sine_coef[0] = 1.0
    elif preset_key == "cosine":
        cos_coef[0] = 1.0
    elif preset_key == "triangle":
        odd_mask = (n % 2) == 1
        cos_coef[:limit][odd_mask] = (8.0 / (np.pi ** 2)) / (n[odd_mask] ** 2)
    elif preset_key == "sawtooth":
        signs = np.where((n % 2) == 1, 1.0, -1.0)
        sine_coef[:limit] = (2.0 / np.pi) * signs / n
    elif preset_key == "square":
        odd_mask = (n % 2) == 1
        # Scaled by pi/4 so b_1 = 1.00 fits cleanly inside the [-1, 1] fader range
        sine_coef[:limit][odd_mask] = 1.0 / n[odd_mask]

    return sine_coef, cos_coef


def compute_ideal_waveform(
    preset_key: str | None, t_seconds: np.ndarray, freq_hz: float
) -> np.ndarray | None:
    """Return the exact analytical target waveform for a preset, or None."""
    if preset_key is None or len(t_seconds) == 0:
        return None
    w = 2.0 * np.pi * freq_hz
    if preset_key == "sine":
        return np.sin(w * t_seconds)
    if preset_key == "cosine":
        return np.cos(w * t_seconds)
    if preset_key == "triangle":
        return (2.0 / np.pi) * np.arcsin(np.clip(np.cos(w * t_seconds), -1.0, 1.0))
    if preset_key == "sawtooth":
        return 2.0 * (((t_seconds * freq_hz + 0.5) % 1.0) - 0.5)
    if preset_key == "square":
        return (np.pi / 4.0) * np.where(np.sin(w * t_seconds) >= 0.0, 1.0, -1.0)
    return None


def compute_approximation_metrics(
    signal: np.ndarray, ideal: np.ndarray
) -> tuple[float, float]:
    """Return (rms_error, energy_captured_pct) comparing signal against ideal."""
    diff = signal - ideal
    mse = float(np.mean(diff ** 2))
    ideal_power = float(np.mean(ideal ** 2))
    rms_err = float(np.sqrt(mse))
    energy_pct = (
        float(np.clip(100.0 * (1.0 - mse / ideal_power), 0.0, 100.0))
        if ideal_power > 1e-12
        else 100.0
    )
    return rms_err, energy_pct


def generate_random_coefficients(
    limit: int = 20,
    num_harmonics: int = NUM_HARMONICS,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate musical 1/n^1.15-weighted sparse harmonic coefficients."""
    rng = rng or np.random.default_rng()
    sine_coef = np.zeros(num_harmonics, dtype=np.float64)
    cos_coef = np.zeros(num_harmonics, dtype=np.float64)

    eff_limit = min(20, max(6, int(limit)))
    n = np.arange(1, eff_limit + 1, dtype=np.float64)
    rolloff = 1.0 / (n ** 1.15)

    sin_vals = rng.uniform(-1.0, 1.0, size=eff_limit) * rolloff
    cos_vals = rng.uniform(-1.0, 1.0, size=eff_limit) * rolloff

    if eff_limit > 1:
        sin_vals[1:] *= rng.random(eff_limit - 1) < 0.55
        cos_vals[1:] *= rng.random(eff_limit - 1) < 0.45

    sin_vals[0] = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 0.90))

    sine_coef[:eff_limit] = np.round(np.clip(sin_vals, -1.0, 1.0), 2)
    cos_coef[:eff_limit] = np.round(np.clip(cos_vals, -1.0, 1.0), 2)
    return sine_coef, cos_coef


def render_harmonics_block(
    phases_1: np.ndarray,
    freq_hz: float,
    sine_coef: np.ndarray,
    cos_coef: np.ndarray,
    sample_rate: float,
) -> np.ndarray:
    """Synthesize band-limited Fourier series samples using Chebyshev recurrence."""
    out = np.zeros(len(phases_1), dtype=np.float64)
    if freq_hz <= 0 or len(phases_1) == 0:
        return out

    nyquist = sample_rate * 0.5
    max_audible = min(len(sine_coef), int(np.floor((nyquist - 1e-6) / freq_hz)))
    if max_audible < 1:
        return out

    audible_active = np.flatnonzero(
        (np.abs(sine_coef[:max_audible]) > ACTIVE_EPS)
        | (np.abs(cos_coef[:max_audible]) > ACTIVE_EPS)
    )
    if len(audible_active) == 0:
        return out

    top_n = int(audible_active[-1]) + 1
    c1 = np.cos(phases_1)
    s1 = np.sin(phases_1)
    two_c1 = 2.0 * c1

    c_prev = np.ones_like(c1)
    s_prev = np.zeros_like(s1)
    c_curr = c1
    s_curr = s1

    for n in range(1, top_n + 1):
        idx = n - 1
        b_n = sine_coef[idx]
        a_n = cos_coef[idx]
        if abs(b_n) > ACTIVE_EPS:
            out += b_n * s_curr
        if abs(a_n) > ACTIVE_EPS:
            out += a_n * c_curr
        if n < top_n:
            c_next = two_c1 * c_curr - c_prev
            s_next = two_c1 * s_curr - s_prev
            c_prev, c_curr = c_curr, c_next
            s_prev, s_curr = s_curr, s_next

    return out


def build_bandlimited_wavetable(
    sine_coef: np.ndarray,
    cos_coef: np.ndarray,
    freq_hz: float,
    sample_rate: float,
) -> np.ndarray:
    """Build a peak-safe single-period band-limited wavetable (+1 guard sample) via irfft."""
    table_ext = np.zeros(WAVETABLE_SIZE + 1, dtype=np.float64)
    if freq_hz <= 0 or sample_rate <= 0:
        return table_ext

    nyquist = sample_rate * 0.5
    max_audible = min(len(sine_coef), int(np.floor((nyquist - 1e-6) / freq_hz)))
    if max_audible < 1:
        return table_ext

    a = cos_coef[:max_audible]
    b = sine_coef[:max_audible]
    if not (np.any(np.abs(a) > ACTIVE_EPS) or np.any(np.abs(b) > ACTIVE_EPS)):
        return table_ext

    spec = np.zeros(WAVETABLE_SIZE // 2 + 1, dtype=np.complex128)
    # irfft(X, n=L)[k] = (2/L) * Re(sum X[n] e^{i n theta_k})
    # X[n] = (L/2) * (a_n - 1j * b_n) reproduces a_n*cos(n*theta) + b_n*sin(n*theta) exactly
    spec[1 : max_audible + 1] = (WAVETABLE_SIZE * 0.5) * (a - 1j * b)
    table = np.fft.irfft(spec, n=WAVETABLE_SIZE)

    peak = float(np.max(np.abs(table)))
    if peak > 1.0:
        table = table / peak

    table_ext[:WAVETABLE_SIZE] = table
    table_ext[WAVETABLE_SIZE] = table[0]
    return table_ext


def sample_wavetable(table_ext: np.ndarray, phases_1: np.ndarray) -> np.ndarray:
    """Fast vectorized linear interpolation from a periodic wavetable."""
    pos = (phases_1 * (WAVETABLE_SIZE / (2.0 * np.pi))) % WAVETABLE_SIZE
    idx = pos.astype(np.intp)
    frac = pos - idx
    return table_ext[idx] + frac * (table_ext[idx + 1] - table_ext[idx])
