# Fourier Series Synthesizer

An interactive desktop application built with **PySide6 (Qt 6)**, **Matplotlib**, **NumPy**, and **sounddevice** for visualizing periodic waveforms from their Fourier series expansion and listening to the synthesized audio in real time.

![Fourier Series Synthesizer UI](assets/screenshot.png)

## Overview

The synthesizer reconstructs periodic signals from up to **100 sine ($b_n$) and 100 cosine ($a_n$) harmonics** plus a DC offset ($a_0$):

$$f(t) = a_0 + \sum_{n=1}^{N} \Big[ a_n \cos(n \omega_0 t) + b_n \sin(n \omega_0 t) \Big], \qquad \omega_0 = 2\pi f_0$$

## Features

- **Dual Real-Time Plots:** Dark-themed Matplotlib canvas displaying both the **time-domain waveform** (in milliseconds) and the **signed harmonic coefficient spectrum** ($b_n$ in cyan, $a_n$ in violet).
- **200-Harmonic Mixer:** Separate **Sine ($b_n$)** and **Cosine ($a_n$)** fader banks organized in 10-channel pages (`n = 1–10` through `91–100`) with live numeric readouts, harmonic frequency tooltips, per-bank zeroing, and double-click-to-reset sliders.
- **Built-In Waveform Presets:** One-click presets for **Sine**, **Cosine**, **Triangle**, **Sawtooth**, and **Square** waves, paired with a **Terms ($N$)** truncation control (`1–100`) to inspect convergence and the Gibbs phenomenon.
- **Shaping & Display Controls:** Adjustable fundamental frequency ($55\text{–}2000\text{ Hz}$) with automatic musical note detection (e.g., `440.0 Hz · A4`), DC offset ($a_0$), and visible period count (`1–6` cycles).
- **Non-Blocking Audio Engine:** Direct 44.1 kHz synthesis with Nyquist band-limiting (prevents aliasing on high harmonics), automatic peak protection, and 15 ms cosine fade-in/fade-out ramps to eliminate clicks.

## Built-In Presets

| Preset | Non-Zero Coefficients ($1 \le n \le N$) |
| :--- | :--- |
| **Sine** | $b_1 = 1$ |
| **Cosine** | $a_1 = 1$ |
| **Triangle** | $a_n = \dfrac{8}{\pi^2 n^2}$ for odd $n$ |
| **Sawtooth** | $b_n = \dfrac{2}{\pi n}(-1)^{n+1}$ |
| **Square** | $b_n = \dfrac{1}{n}$ for odd $n$ *(scaled by $\frac{\pi}{4}$ so $b_1 = 1$)* |

## Installation

Requires **Python 3.10+** (tested on **Python 3.13.5**).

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

- Click any **Preset** button and adjust **Terms (N)** to watch how adding harmonics shapes the waveform and its timbre.
- Drag any **Sine ($b_n$)** or **Cosine ($a_n$)** fader to sculpt custom waveforms; **double-click** any fader to reset it to `0.00`.
- Use the `◀` / dropdown / `▶` controls to page through harmonics `1–100`.
- Adjust **Freq**, **Dur**, and **Vol**, then click **Play** to hear the synthesized signal.

## Project Structure

```text
.
├── main.py            # PySide6 GUI, vectorized Fourier synthesis, and audio engine
├── mplwidget.py       # Dark-themed dual Matplotlib canvas (waveform + harmonic spectrum)
├── requirements.txt   # Minimal Python dependencies
├── assets/
│   └── screenshot.png # Application preview
└── LICENSE            # MIT License
```

## License

This project is licensed under the [MIT License](LICENSE).
