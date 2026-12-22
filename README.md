# Fourier Series Synthesizer

An interactive **desktop & web** Fourier Series Synthesizer for visualizing periodic waveforms from their harmonic expansion, exploring rotating phasors (epicycles), and playing synthesized audio live at low latency.

- **Try it in your browser (zero install):** **[https://jpsalap.github.io/fourier-series-synthesizer/](https://jpsalap.github.io/fourier-series-synthesizer/)**
- **Desktop app:** Built with **PySide6 (Qt 6)**, **NumPy**, and **sounddevice** (prebuilt macOS Intel & Apple Silicon `.app` bundles available on [GitHub Releases](https://github.com/jpsalap/fourier-series-synthesizer/releases)).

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

## Web App (Zero Install)

Launch directly in any modern desktop or mobile browser at **[jpsalap.github.io/fourier-series-synthesizer](https://jpsalap.github.io/fourier-series-synthesizer/)**.

Built as zero-build native ES Modules (`web/`) using **HTML5 Canvas 2D** and the **Web Audio API (`PeriodicWave`)**, it includes all desktop features plus web-native extras:

- **Polyphonic Piano Chords:** Play multi-note chords via mouse, touch, or QWERTY keys (`A W S E D F T G Y H U J K`).
- **Instant Shareable Patch Links:** Click **Share Link** to encode your exact harmonics into a `#patch=...` URL anyone can open immediately.
- **Desktop-Compatible Patches & WAV Export:** Load and save `.json` patches interchangeably with the Python desktop app, or render 16-bit PCM `.wav` files in the browser.

To run the web app locally (no Node/npm required):

```bash
python3 -m http.server 8765 --directory web
# Then open http://localhost:8765/
```

## Desktop Installation

Requires **Python 3.10+** (tested on **Python 3.13.5**) and only 3 runtime dependencies (`PySide6`, `numpy`, `sounddevice`).

> **Linux note:** `sounddevice` requires the PortAudio shared library. Install it via your package manager before running the app (for example, `sudo apt-get install libportaudio2` on Debian/Ubuntu, `sudo dnf install portaudio` on Fedora, or `sudo pacman -S portaudio` on Arch Linux).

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

Python desktop & DSP suite:

```bash
python -m unittest discover -s tests -v
```

Web JavaScript suite (zero npm dependencies, requires Node.js 20+):

```bash
npm test
# or: node --test tests/js/*.test.js
```

Linting (Python):

```bash
ruff check fourier_synth tests main.py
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
├── web/                           # Zero-build Web App (GitHub Pages)
│   ├── index.html                 # App layout
│   ├── styles.css                 # Dark-studio theme & custom vertical faders
│   ├── icon.png                   # App icon / favicon
│   └── js/
│       ├── dsp.js                 # Chebyshev Fourier synthesis, presets, ideal metrics, offline buffer
│       ├── audio.js               # Web Audio PeriodicWave engine + polyphonic piano voices
│       ├── plots.js               # 60 FPS Canvas waveform & 3-mode spectrum with hover tooltips
│       ├── epicycles.js           # 60 FPS rotating phasor epicycles animator
│       ├── piano.js               # Interactive 2-octave touch/pointer/QWERTY piano canvas
│       ├── storage.js             # Desktop-compatible JSON patches, WAV encoder, #patch URL hash
│       └── app.js                 # Main web UI controller
├── .github/workflows/
│   ├── ci.yml                     # Runs Ruff lint, Python tests, and Node JS tests on push/PR
│   ├── deploy-pages.yml           # Auto-deploys web/ to GitHub Pages on push to main
│   └── release-macos.yml          # Builds & signs macOS x86_64 + arm64 .app bundles on tag push
├── tests/
│   ├── fixtures/
│   │   └── dsp_parity.json        # Shared mathematical & patch fixtures for Python and JS
│   ├── js/
│   │   ├── audio.test.js          # WebAudioEngine normalization, limiter, and preflight tests
│   │   ├── dsp.test.js            # Web DSP, Chebyshev, preset, and offline synthesis tests
│   │   └── storage.test.js        # Web JSON patch, URL hash, and WAV header tests
│   ├── test_dsp.py                # Pure DSP, audio continuity/anti-aliasing, and storage tests
│   └── test_ui.py                 # Offscreen PySide6 integration & live audio underflow tests
├── package.json                   # Zero-dependency Node ESM test runner script
├── pyproject.toml                 # Ruff linter configuration
├── requirements.txt               # Minimal runtime dependencies (PySide6, numpy, sounddevice)
├── assets/
│   ├── screenshot.png             # Main UI preview (native QPainter plots + piano)
│   └── epicycles.png              # Epicycles view preview
└── LICENSE                        # MIT License
```

## License

This project is licensed under the [MIT License](LICENSE).
