# Fourier Series Synthesizer

An interactive desktop application built with **PySide6 (Qt 6)**, **NumPy**, and **sounddevice** for visualizing periodic waveforms from their Fourier series expansion, exploring rotating phasors (epicycles), and playing the synthesized audio live at low latency.

![Fourier Series Synthesizer UI](assets/screenshot.png)

## Overview

The synthesizer reconstructs periodic signals from up to **100 sine ($b_n$) and 100 cosine ($a_n$) harmonics** plus a DC offset ($a_0$):

$$f(t) = a_0 + \sum_{n=1}^{N} \Big[ a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t) \Big], \qquad \omega_0 = 2\pi f_0$$

## Features

- **Native 60 FPS `QPainter` Plots (Zero Matplotlib):**
  - **Time-Domain Waveform** oscilloscope with optional **Ideal Target Overlay** and live **RMS Error / % Energy Captured** convergence badge.
  - Switchable **Spectrum Analyzer** views: **Signed ($a_n, b_n$)**, **Magnitude & Phase ($|c_n|, \phi_n$)** with twin phase axis, and **Log Magnitude (dB)** down to `-60 dB`.
- **60 FPS Animated Epicycles View:** Native `QPainter` rotating-phasor visualization chaining active Fourier circles tip-to-tail with a glowing projection tether, live scrolling waveform trail, and **Pause**, **Speed (`0.1x–4.0x`)**, and **Circles (`1–50`)** controls.
- **200-Harmonic Mixer & Sound-Design Tools:**
  - Separate **Sine ($b_n$)** and **Cosine ($a_n$)** 10-channel fader banks (`n = 1–10` through `91–100`) with live numeric readouts, harmonic frequency tooltips, per-bank zeroing, and double-click-to-reset faders.
  - One-click **Sculpt** actions: **Odd Only**, **Even Only**, **Randomize** ($1/n^{1.15}$-weighted musical timbres), and **Normalize**.
- **Built-In Waveform Presets:** **Sine**, **Cosine**, **Triangle**, **Sawtooth**, and **Square** with configurable **Terms ($N$)** truncation (`1–100`), **DC ($a_0$)** offset, and **Cycles (`1–6`)**.
- **Glitch-Free Low-Latency Audio & Playable Piano:**
  - Precomputed 8,192-sample band-limited `irfft` wavetable engine with per-block crossfading, smooth frequency portamento, automatic sample-rate detection, and 25 ms streaming latency (`Space` to Play/Stop, `∞ Loop` for continuous sculpting).
  - Toggleable **2-Octave Playable Piano** (`C2–C7`, up to `2200 Hz`) with click-drag glissando and last-note-priority QWERTY keyboard input (`A W S E D F T G Y H U J K`).
- **WAV Export & JSON Patches:** Export 16-bit PCM `.wav` audio files and save/load validated `.json` harmonic patches using only Python's standard library.

### Animated Epicycles View

![Fourier Epicycles View](assets/epicycles.png)

## Built-In Presets

| Preset | Non-Zero Coefficients ($1 \le n \le N$) |
| :--- | :--- |
| **Sine** | $b_1 = 1$ |
| **Cosine** | $a_1 = 1$ |
| **Triangle** | $a_n = \dfrac{8}{\pi^2 n^2}$ for odd $n$ |
| **Sawtooth** | $b_n = \dfrac{2}{\pi n}(-1)^{n+1}$ |
| **Square** | $b_n = \dfrac{1}{n}$ for odd $n$ *(scaled by $\frac{\pi}{4}$ so $b_1 = 1$)* |

## Installation

Requires **Python 3.10+** (tested on **Python 3.13.5**) and only 3 runtime dependencies (`PySide6`, `numpy`, `sounddevice`).

### Using Conda (Recommended)

```bash
git clone https://github.com/jpsalap/fourier-series-synthesizer.git
cd fourier-series-synthesizer

conda create -n fourier python=3.13.5 -y
conda activate fourier
pip install -r requirements.txt
```

### Using `venv`

```bash
git clone https://github.com/jpsalap/fourier-series-synthesizer.git
cd fourier-series-synthesizer

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

- Click any **Preset** and sweep **Terms (N)** with **Ideal** enabled to watch the Fourier approximation converge and RMS error drop.
- Switch the **View** toggle to **Epicycles** to see the rotating phasor circles trace your waveform in real time.
- Enable **∞ Loop** (or press `Space`) and drag faders or use **Odd Only / Even Only / Randomize** to hear smooth, click-free live morphing.
- Click **♪ Piano** to play melodies across 2 octaves with your mouse or keyboard (`A–K`).
- Use **Save Patch / Load Patch** (`.json`) and **Export WAV** (`.wav`) to store patches or export synthesized tones.

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```text
.
├── main.py                        # Thin application entry point
├── fourier_synth/
│   ├── dsp.py                     # Pure NumPy Fourier math, presets, ideal targets, irfft wavetables
│   ├── audio.py                   # Real-time wavetable AudioEngine (crossfade + portamento)
│   ├── storage.py                 # 16-bit PCM WAV export & validated JSON patch I/O
│   ├── theme.py                   # Dark-studio palette, platform fonts, Qt stylesheet
│   └── ui/
│       ├── window.py              # Main window controller
│       ├── plots.py               # Native 60 FPS QPainter waveform & 3-mode spectrum canvases
│       ├── epicycles.py           # 60 FPS QPainter rotating-phasor visualization
│       ├── mixer.py               # 10-channel harmonic fader banks & custom controls
│       └── piano.py               # 2-octave playable piano strip
├── tests/
│   ├── test_dsp.py                # Pure DSP, audio continuity, and storage unit tests (no Qt)
│   └── test_ui.py                 # Offscreen PySide6 integration & live audio underflow tests
├── requirements.txt               # Minimal runtime dependencies (PySide6, numpy, sounddevice)
├── assets/
│   ├── screenshot.png             # Main UI preview (native QPainter plots + piano)
│   └── epicycles.png              # Epicycles view preview
└── LICENSE                        # MIT License
```

## License

This project is licensed under the [MIT License](LICENSE).
