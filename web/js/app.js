/**
 * Main controller for the zero-build Fourier Series Synthesizer web app.
 * Coordinates DSP synthesis, Web Audio PeriodicWave playback, Canvas plots,
 * Epicycles animation, polyphonic Piano, harmonic fader banks, and patch sharing.
 */

import {
  ACTIVE_EPS,
  BANK_SIZE,
  MAX_FREQ_HZ,
  MIN_FREQ_HZ,
  NUM_HARMONICS,
  clamp,
  computeApproximationMetrics,
  computeIdealWaveform,
  computePresetCoefficients,
  evaluateFourierSeries,
  freqToNote,
  generateRandomCoefficients,
  midiToFreq,
  midiToName,
  synthesizeOfflineBuffer,
} from './dsp.js';
import { WebAudioEngine } from './audio.js';
import {
  buildPatchObject,
  decodePatchFromHash,
  encodePatchToHash,
  encodeWavBlob,
  parsePatchObject,
  triggerDownload,
} from './storage.js';
import { SpectrumCanvas, WaveformCanvas } from './plots.js';
import { EpicycleCanvas } from './epicycles.js';
import { PianoCanvas, QWERTY_SEMITONE_MAP } from './piano.js';

const PRESET_LABELS = {
  sine: 'Sine',
  cosine: 'Cosine',
  triangle: 'Triangle',
  sawtooth: 'Sawtooth',
  square: 'Square',
};

function formatCoef(val) {
  const abs = Math.abs(val);
  if (abs <= ACTIVE_EPS) return '0.00';
  const sign = val < 0 ? '-' : '+';
  if (abs < 0.001) return `${sign}<.001`;
  if (abs < 0.01) return `${sign}${abs.toFixed(3).slice(1)}`;
  return `${sign}${abs.toFixed(2)}`;
}

class FourierSynthApp {
  constructor() {
    this.state = {
      freq: 440.0,
      duration: 2.0,
      cycles: 2,
      dcOffset: 0.0,
      terms: 25,
      volume: 0.5,
      looping: false,
      showIdeal: false,
      activePreset: 'sine',
      activeView: 'plots', // 'plots' | 'epicycles'
      spectrumMode: 'signed', // 'signed' | 'mag_phase' | 'db'
      sineBank: 0,
      cosBank: 0,
      sineCoef: new Float64Array(NUM_HARMONICS),
      cosCoef: new Float64Array(NUM_HARMONICS),
    };

    this.audio = new WebAudioEngine();
    this.audio.onMainPlaybackEnded = () => this._syncPlayButton();

    this._pressedQwerty = new Map(); // key -> midi
    this._statusTimer = null;
    this._lastPeak = 1.0;
    this._lastMetrics = null;

    this._grabElements();
    this._initCanvases();
    this._initBankSelectors();
    this._buildFaderBank('sine');
    this._buildFaderBank('cos');
    this._bindEvents();

    // Load patch from URL hash if present, otherwise default to Sine preset
    if (!this._tryLoadHashPatch()) {
      this.applyPreset('sine', false);
    }
  }

  _grabElements() {
    const $ = (id) => document.getElementById(id);
    this.el = {
      freqInput: $('freq-input'),
      noteBadge: $('note-badge'),
      durInput: $('dur-input'),
      loopBtn: $('loop-btn'),
      volSlider: $('vol-slider'),
      volValue: $('vol-value'),
      playBtn: $('play-btn'),

      presetBtns: Array.from(document.querySelectorAll('.preset-btn')),
      pianoToggleBtn: $('piano-toggle-btn'),
      idealToggleBtn: $('ideal-toggle-btn'),
      termsInput: $('terms-input'),
      dcInput: $('dc-input'),
      cyclesInput: $('cycles-input'),
      clearAllBtn: $('clear-all-btn'),

      viewPlotsBtn: $('view-plots-btn'),
      viewEpicyclesBtn: $('view-epicycles-btn'),
      spectrumControls: $('spectrum-controls'),
      epicyclesControls: $('epicycles-controls'),
      specModeBtns: Array.from(document.querySelectorAll('.spec-mode-btn')),
      epiPauseBtn: $('epi-pause-btn'),
      epiSpeedInput: $('epi-speed-input'),
      epiCirclesInput: $('epi-circles-input'),

      plotsGrid: $('plots-grid'),
      epicyclesWrap: $('epicycles-wrap'),
      waveformCanvas: $('waveform-canvas'),
      spectrumCanvas: $('spectrum-canvas'),
      epicyclesCanvas: $('epicycles-canvas'),

      pianoCard: $('piano-card'),
      pianoCanvas: $('piano-canvas'),
      octDownBtn: $('oct-down-btn'),
      octUpBtn: $('oct-up-btn'),
      octRangeLabel: $('oct-range-label'),

      sculptOddBtn: $('sculpt-odd-btn'),
      sculptEvenBtn: $('sculpt-even-btn'),
      sculptRandBtn: $('sculpt-rand-btn'),
      sculptNormBtn: $('sculpt-norm-btn'),
      loadPatchBtn: $('load-patch-btn'),
      savePatchBtn: $('save-patch-btn'),
      exportWavBtn: $('export-wav-btn'),
      shareLinkBtn: $('share-link-btn'),
      patchFileInput: $('patch-file-input'),

      sineActiveBadge: $('sine-active-badge'),
      sinePrevBtn: $('sine-prev-btn'),
      sineBankSelect: $('sine-bank-select'),
      sineNextBtn: $('sine-next-btn'),
      sineZeroBtn: $('sine-zero-btn'),
      sineFaders: $('sine-faders'),

      cosActiveBadge: $('cos-active-badge'),
      cosPrevBtn: $('cos-prev-btn'),
      cosBankSelect: $('cos-bank-select'),
      cosNextBtn: $('cos-next-btn'),
      cosZeroBtn: $('cos-zero-btn'),
      cosFaders: $('cos-faders'),

      statusMessage: $('status-message'),
      statusTelemetry: $('status-telemetry'),
    };
  }

  _initCanvases() {
    this.waveformPlot = new WaveformCanvas(this.el.waveformCanvas);
    this.spectrumPlot = new SpectrumCanvas(this.el.spectrumCanvas);
    this.epicyclesPlot = new EpicycleCanvas(this.el.epicyclesCanvas);
    this.piano = new PianoCanvas(this.el.pianoCanvas, {
      onNoteOn: (midi, freq, name) => this._handlePianoNoteOn(midi, freq, name),
      onNoteOff: (midi) => this._handlePianoNoteOff(midi),
    });
  }

  _initBankSelectors() {
    const numBanks = NUM_HARMONICS / BANK_SIZE;
    for (const select of [this.el.sineBankSelect, this.el.cosBankSelect]) {
      select.innerHTML = '';
      for (let b = 0; b < numBanks; b++) {
        const start = b * BANK_SIZE + 1;
        const end = start + BANK_SIZE - 1;
        const opt = document.createElement('option');
        opt.value = String(b);
        opt.textContent = `n = ${start} – ${end}`;
        select.appendChild(opt);
      }
    }
  }

  _buildFaderBank(kind) {
    const container = kind === 'sine' ? this.el.sineFaders : this.el.cosFaders;
    const sym = kind === 'sine' ? 'b' : 'a';
    container.innerHTML = '';
    const channels = [];

    for (let slot = 0; slot < BANK_SIZE; slot++) {
      const ch = document.createElement('div');
      ch.className = 'fader-channel';

      const valEl = document.createElement('div');
      valEl.className = 'fader-val';
      valEl.textContent = '0.00';

      const track = document.createElement('div');
      track.className = 'fader-track';
      track.setAttribute('role', 'slider');
      track.setAttribute('tabindex', '0');
      track.setAttribute('aria-valuemin', '-1');
      track.setAttribute('aria-valuemax', '1');
      track.setAttribute('aria-valuenow', '0');

      const rail = document.createElement('div');
      rail.className = 'fader-rail';
      const zeroTick = document.createElement('div');
      zeroTick.className = 'fader-zero-tick';
      const fill = document.createElement('div');
      fill.className = 'fader-fill';
      const thumb = document.createElement('div');
      thumb.className = 'fader-thumb';

      track.append(rail, zeroTick, fill, thumb);

      const labelEl = document.createElement('div');
      labelEl.className = 'fader-label';
      labelEl.textContent = `${sym}${slot + 1}`;

      ch.append(valEl, track, labelEl);
      container.appendChild(ch);

      const setFromClientY = (clientY) => {
        const rect = track.getBoundingClientRect();
        const pad = 7;
        const usable = Math.max(1, rect.height - pad * 2);
        const rel = clamp((clientY - (rect.top + pad)) / usable, 0, 1);
        const rawVal = 1.0 - rel * 2.0; // top=+1, bottom=-1
        // Snap gently near zero for clean zeroing
        const snapped = Math.abs(rawVal) < 0.025 ? 0.0 : Math.round(rawVal * 100) / 100;
        const bank = kind === 'sine' ? this.state.sineBank : this.state.cosBank;
        const idx = bank * BANK_SIZE + slot;
        this._setHarmonicCoef(kind, idx, snapped);
      };

      track.addEventListener('pointerdown', (e) => {
        if (e.button !== 0 && e.pointerType === 'mouse') return;
        e.preventDefault();
        track.focus();
        try {
          track.setPointerCapture(e.pointerId);
        } catch {
          // Ignore capture errors
        }
        setFromClientY(e.clientY);
      });

      track.addEventListener('pointermove', (e) => {
        if (!track.hasPointerCapture(e.pointerId)) return;
        setFromClientY(e.clientY);
      });

      track.addEventListener('dblclick', () => {
        const bank = kind === 'sine' ? this.state.sineBank : this.state.cosBank;
        this._setHarmonicCoef(kind, bank * BANK_SIZE + slot, 0.0);
      });

      track.addEventListener('keydown', (e) => {
        const bank = kind === 'sine' ? this.state.sineBank : this.state.cosBank;
        const idx = bank * BANK_SIZE + slot;
        const arr = kind === 'sine' ? this.state.sineCoef : this.state.cosCoef;
        const step = e.shiftKey ? 0.1 : 0.02;
        if (e.key === 'ArrowUp' || e.key === 'ArrowRight') {
          e.preventDefault();
          this._setHarmonicCoef(kind, idx, clamp(Math.round((arr[idx] + step) * 100) / 100, -1, 1));
        } else if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') {
          e.preventDefault();
          this._setHarmonicCoef(kind, idx, clamp(Math.round((arr[idx] - step) * 100) / 100, -1, 1));
        } else if (e.key === '0' || e.key === 'Backspace' || e.key === 'Delete') {
          e.preventDefault();
          this._setHarmonicCoef(kind, idx, 0.0);
        }
      });

      channels.push({ ch, valEl, track, fill, thumb, labelEl });
    }

    if (kind === 'sine') this._sineChannels = channels;
    else this._cosChannels = channels;
  }

  _bindEvents() {
    // Transport
    this.el.freqInput.addEventListener('input', () => {
      const v = Number(this.el.freqInput.value);
      if (!Number.isFinite(v) || v < MIN_FREQ_HZ || v > MAX_FREQ_HZ) return;
      this.state.freq = v;
      this.el.noteBadge.textContent = freqToNote(v);
      this.audio.updateFrequency(v);
      this._refreshBankUI('sine');
      this._refreshBankUI('cos');
      this._refreshPlotsAndTelemetry();
    });
    this.el.freqInput.addEventListener('change', () => {
      const v = clamp(Number(this.el.freqInput.value) || 440, MIN_FREQ_HZ, MAX_FREQ_HZ);
      this.state.freq = v;
      this.el.freqInput.value = String(Number(v.toFixed(1)));
      this.el.noteBadge.textContent = freqToNote(v);
      this.audio.updateFrequency(v);
      this._refreshPlotsAndTelemetry();
    });

    this.el.durInput.addEventListener('change', () => {
      const v = clamp(Number(this.el.durInput.value) || 2.0, 0.2, 10.0);
      this.state.duration = v;
      this.el.durInput.value = v.toFixed(1);
    });

    this.el.loopBtn.addEventListener('click', () => {
      this.state.looping = !this.state.looping;
      this.el.loopBtn.setAttribute('aria-pressed', String(this.state.looping));
      this.el.durInput.disabled = this.state.looping;
      this.audio.setLooping(this.state.looping, this.state.duration);
    });

    this.el.volSlider.addEventListener('input', () => {
      const pct = clamp(Number(this.el.volSlider.value), 0, 100);
      this.state.volume = pct / 100.0;
      this.el.volValue.textContent = `${Math.round(pct)}%`;
      this.audio.updateVolume(this.state.volume);
      this._updateTelemetry();
    });

    this.el.playBtn.addEventListener('click', () => this.togglePlayback());

    // Presets
    for (const btn of this.el.presetBtns) {
      btn.addEventListener('click', () => this.applyPreset(btn.dataset.preset));
    }

    // Piano & Ideal toggles
    this.el.pianoToggleBtn.addEventListener('click', () => {
      const isOpen = this.el.pianoCard.classList.toggle('hidden') === false;
      this.el.pianoToggleBtn.setAttribute('aria-pressed', String(isOpen));
      if (isOpen) {
        this.piano.render();
      } else {
        this._releaseAllPianoNotes();
      }
    });

    this.el.idealToggleBtn.addEventListener('click', () => {
      this.state.showIdeal = !this.state.showIdeal;
      this.el.idealToggleBtn.setAttribute('aria-pressed', String(this.state.showIdeal));
      this._refreshPlotsAndTelemetry();
    });

    // Global DSP controls
    this.el.termsInput.addEventListener('input', () => {
      if (this.el.termsInput.value.trim() === '') return;
      const n = clamp(Math.round(Number(this.el.termsInput.value)), 1, NUM_HARMONICS);
      if (!Number.isFinite(n)) return;
      this.state.terms = n;
      if (this.state.activePreset) {
        this.applyPreset(this.state.activePreset, false);
      }
    });
    this.el.termsInput.addEventListener('change', () => {
      this.el.termsInput.value = String(this.state.terms);
    });

    this.el.dcInput.addEventListener('input', () => {
      if (this.el.dcInput.value.trim() === '') return;
      const v = Number(this.el.dcInput.value);
      if (!Number.isFinite(v)) return;
      this.state.dcOffset = clamp(v, -1.0, 1.0);
      this._setActivePreset(null);
      this._refreshPlotsAndTelemetry();
    });
    this.el.dcInput.addEventListener('change', () => {
      this.el.dcInput.value = this.state.dcOffset.toFixed(2);
    });

    this.el.cyclesInput.addEventListener('input', () => {
      if (this.el.cyclesInput.value.trim() === '') return;
      const c = clamp(Math.round(Number(this.el.cyclesInput.value)), 1, 6);
      if (!Number.isFinite(c)) return;
      this.state.cycles = c;
      this._refreshPlotsAndTelemetry();
    });
    this.el.cyclesInput.addEventListener('change', () => {
      this.el.cyclesInput.value = String(this.state.cycles);
    });

    this.el.clearAllBtn.addEventListener('click', () => {
      this.state.sineCoef.fill(0);
      this.state.cosCoef.fill(0);
      this.state.dcOffset = 0.0;
      this.el.dcInput.value = '0.00';
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus('Cleared all harmonics and DC offset.');
    });

    // View Switcher
    this.el.viewPlotsBtn.addEventListener('click', () => this._setView('plots'));
    this.el.viewEpicyclesBtn.addEventListener('click', () => this._setView('epicycles'));

    for (const btn of this.el.specModeBtns) {
      btn.addEventListener('click', () => {
        this.state.spectrumMode = btn.dataset.mode;
        for (const b of this.el.specModeBtns) {
          b.classList.toggle('active', b === btn);
        }
        this.spectrumPlot.setMode(this.state.spectrumMode);
      });
    }

    // Epicycles Controls
    this.el.epiPauseBtn.addEventListener('click', () => {
      const nextPaused = !this.epicyclesPlot.isPaused;
      this.epicyclesPlot.setPaused(nextPaused);
      this.el.epiPauseBtn.textContent = nextPaused ? 'Resume' : 'Pause';
    });
    this.el.epiSpeedInput.addEventListener('input', () => {
      if (this.el.epiSpeedInput.value.trim() === '') return;
      const v = clamp(Number(this.el.epiSpeedInput.value), 0.1, 4.0);
      if (Number.isFinite(v)) this.epicyclesPlot.setSpeed(v);
    });
    this.el.epiCirclesInput.addEventListener('input', () => {
      if (this.el.epiCirclesInput.value.trim() === '') return;
      const c = clamp(Math.round(Number(this.el.epiCirclesInput.value)), 1, 50);
      if (Number.isFinite(c)) this.epicyclesPlot.setMaxCircles(c);
    });

    // Piano Octave Controls
    this.el.octDownBtn.addEventListener('click', () => {
      this._releaseAllPianoNotes();
      if (this.piano.setBaseOctave(this.piano.baseOctave - 1)) {
        this.el.octRangeLabel.textContent = this.piano.rangeLabel;
      }
    });
    this.el.octUpBtn.addEventListener('click', () => {
      this._releaseAllPianoNotes();
      if (this.piano.setBaseOctave(this.piano.baseOctave + 1)) {
        this.el.octRangeLabel.textContent = this.piano.rangeLabel;
      }
    });

    // Sculpt Tools
    this.el.sculptOddBtn.addEventListener('click', () => {
      for (let i = 1; i < NUM_HARMONICS; i += 2) {
        this.state.sineCoef[i] = 0;
        this.state.cosCoef[i] = 0;
      }
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus('Kept odd harmonics only (even harmonics zeroed).');
    });

    this.el.sculptEvenBtn.addEventListener('click', () => {
      for (let i = 0; i < NUM_HARMONICS; i += 2) {
        this.state.sineCoef[i] = 0;
        this.state.cosCoef[i] = 0;
      }
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus('Kept even harmonics only (odd harmonics zeroed).');
    });

    this.el.sculptRandBtn.addEventListener('click', () => {
      const { sine, cos } = generateRandomCoefficients(this.state.terms);
      this.state.sineCoef.set(sine);
      this.state.cosCoef.set(cos);
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus('Generated a random harmonic timbre.');
    });

    this.el.sculptNormBtn.addEventListener('click', () => {
      let maxCoef = 0.0;
      for (let i = 0; i < NUM_HARMONICS; i++) {
        maxCoef = Math.max(maxCoef, Math.abs(this.state.sineCoef[i]), Math.abs(this.state.cosCoef[i]));
      }
      if (maxCoef <= ACTIVE_EPS) {
        this._setStatus('Nothing to normalize — all harmonics are zero.', 'warn');
        return;
      }
      const { signal } = evaluateFourierSeries(
        this.state.freq,
        1,
        this.state.sineCoef,
        this.state.cosCoef,
        0.0
      );
      let acPeak = 0.0;
      for (let i = 0; i < signal.length; i++) {
        const a = Math.abs(signal[i]);
        if (a > acPeak) acPeak = a;
      }
      if (acPeak <= ACTIVE_EPS) return;
      const scale = Math.min(1.0 / acPeak, 1.0 / maxCoef);
      for (let i = 0; i < NUM_HARMONICS; i++) {
        this.state.sineCoef[i] = clamp(this.state.sineCoef[i] * scale, -1, 1);
        this.state.cosCoef[i] = clamp(this.state.cosCoef[i] * scale, -1, 1);
      }
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus('Normalized harmonics for unit waveform peak amplitude.', 'ok');
    });

    // File & Share Actions
    this.el.loadPatchBtn.addEventListener('click', () => {
      this.el.patchFileInput.value = '';
      this.el.patchFileInput.click();
    });
    this.el.patchFileInput.addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      file.text().then((text) => {
        try {
          const patch = parsePatchObject(JSON.parse(text));
          this._applyParsedPatch(patch);
          this._setStatus(`Loaded patch "${file.name}".`, 'ok');
        } catch (err) {
          this._setStatus(`Failed to load patch: ${err.message}`, 'warn');
        }
      });
    });

    this.el.savePatchBtn.addEventListener('click', () => {
      const obj = buildPatchObject(this.state);
      const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
      const stamp = `${Math.round(this.state.freq)}Hz`;
      triggerDownload(blob, `fourier-patch-${stamp}.json`);
      this._setStatus('Downloaded desktop-compatible JSON patch.', 'ok');
    });

    this.el.exportWavBtn.addEventListener('click', () => {
      const sr = 44100;
      const err = this.audio.preflightCheck(
        this.state.freq,
        this.state.volume,
        this.state.sineCoef,
        this.state.cosCoef,
        sr
      );
      if (err) {
        this._setStatus(err, 'warn');
        return;
      }
      const samples = synthesizeOfflineBuffer(
        this.state.freq,
        this.state.duration,
        this.state.volume,
        this.state.sineCoef,
        this.state.cosCoef,
        sr
      );
      const blob = encodeWavBlob(samples, sr);
      triggerDownload(blob, `fourier-${Math.round(this.state.freq)}Hz-${this.state.duration.toFixed(1)}s.wav`);
      this._setStatus(`Exported ${this.state.duration.toFixed(1)}s 16-bit WAV (${sr} Hz).`, 'ok');
    });

    this.el.shareLinkBtn.addEventListener('click', () => this._copyShareLink());

    // Bank Navigation
    this.el.sinePrevBtn.addEventListener('click', () => this._stepBank('sine', -1));
    this.el.sineNextBtn.addEventListener('click', () => this._stepBank('sine', 1));
    this.el.sineBankSelect.addEventListener('change', () => {
      this.state.sineBank = Number(this.el.sineBankSelect.value) || 0;
      this._refreshBankUI('sine');
    });
    this.el.sineZeroBtn.addEventListener('click', () => {
      const start = this.state.sineBank * BANK_SIZE;
      this.state.sineCoef.fill(0, start, start + BANK_SIZE);
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus(`Zeroed sine harmonics b${start + 1} – b${start + BANK_SIZE}.`);
    });

    this.el.cosPrevBtn.addEventListener('click', () => this._stepBank('cos', -1));
    this.el.cosNextBtn.addEventListener('click', () => this._stepBank('cos', 1));
    this.el.cosBankSelect.addEventListener('change', () => {
      this.state.cosBank = Number(this.el.cosBankSelect.value) || 0;
      this._refreshBankUI('cos');
    });
    this.el.cosZeroBtn.addEventListener('click', () => {
      const start = this.state.cosBank * BANK_SIZE;
      this.state.cosCoef.fill(0, start, start + BANK_SIZE);
      this._setActivePreset(null);
      this._syncAll();
      this._setStatus(`Zeroed cosine harmonics a${start + 1} – a${start + BANK_SIZE}.`);
    });

    // Keyboard shortcuts (Space = Play/Stop, QWERTY = Polyphonic Piano when visible)
    window.addEventListener('keydown', (e) => this._onKeyDown(e));
    window.addEventListener('keyup', (e) => this._onKeyUp(e));
    window.addEventListener('blur', () => this._releaseAllPianoNotes());
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) this._releaseAllPianoNotes();
    });
    window.addEventListener('hashchange', () => this._tryLoadHashPatch());
  }

  _setView(view) {
    this.state.activeView = view;
    const isPlots = view === 'plots';
    this.el.viewPlotsBtn.classList.toggle('active', isPlots);
    this.el.viewPlotsBtn.setAttribute('aria-selected', String(isPlots));
    this.el.viewEpicyclesBtn.classList.toggle('active', !isPlots);
    this.el.viewEpicyclesBtn.setAttribute('aria-selected', String(!isPlots));

    this.el.plotsGrid.classList.toggle('hidden', !isPlots);
    this.el.spectrumControls.classList.toggle('hidden', !isPlots);
    this.el.epicyclesWrap.classList.toggle('hidden', isPlots);
    this.el.epicyclesControls.classList.toggle('hidden', isPlots);

    this.epicyclesPlot.setVisible(!isPlots);
    if (isPlots) {
      this.waveformPlot.render();
      this.spectrumPlot.render();
    }
  }

  _stepBank(kind, delta) {
    const maxBank = NUM_HARMONICS / BANK_SIZE - 1;
    if (kind === 'sine') {
      this.state.sineBank = clamp(this.state.sineBank + delta, 0, maxBank);
      this.el.sineBankSelect.value = String(this.state.sineBank);
      this._refreshBankUI('sine');
    } else {
      this.state.cosBank = clamp(this.state.cosBank + delta, 0, maxBank);
      this.el.cosBankSelect.value = String(this.state.cosBank);
      this._refreshBankUI('cos');
    }
  }

  _setHarmonicCoef(kind, index, value) {
    const arr = kind === 'sine' ? this.state.sineCoef : this.state.cosCoef;
    if (Math.abs(arr[index] - value) < 1e-6) return;
    arr[index] = value;
    this._setActivePreset(null);
    this._refreshBankUI(kind);
    this.audio.updateHarmonics(this.state.sineCoef, this.state.cosCoef);
    this._refreshPlotsAndTelemetry();
  }

  _setActivePreset(presetKey) {
    this.state.activePreset = presetKey;
    for (const btn of this.el.presetBtns) {
      btn.classList.toggle('active', btn.dataset.preset === presetKey);
    }
  }

  applyPreset(presetKey, announce = true) {
    const { sine, cos } = computePresetCoefficients(presetKey, this.state.terms);
    this.state.sineCoef.set(sine);
    this.state.cosCoef.set(cos);
    this.state.dcOffset = 0.0;
    this.el.dcInput.value = '0.00';
    this._setActivePreset(presetKey);
    this._syncAll();
    if (announce) {
      this._setStatus(`Loaded ${PRESET_LABELS[presetKey] || presetKey} preset (N = ${this.state.terms}).`);
    }
  }

  _applyParsedPatch(patch) {
    this.state.sineCoef.set(patch.sineCoef);
    this.state.cosCoef.set(patch.cosCoef);
    if (patch.freq !== null) {
      this.state.freq = patch.freq;
      this.el.freqInput.value = String(Number(patch.freq.toFixed(1)));
      this.el.noteBadge.textContent = freqToNote(patch.freq);
      this.audio.updateFrequency(patch.freq);
    }
    if (patch.duration !== null) {
      this.state.duration = patch.duration;
      this.el.durInput.value = patch.duration.toFixed(1);
    }
    if (patch.cycles !== null) {
      this.state.cycles = patch.cycles;
      this.el.cyclesInput.value = String(patch.cycles);
    }
    this.state.dcOffset = patch.dcOffset;
    this.el.dcInput.value = patch.dcOffset.toFixed(2);
    this._setActivePreset(null);
    this._syncAll();
  }

  _tryLoadHashPatch() {
    if (!window.location.hash || !window.location.hash.startsWith('#patch=')) return false;
    try {
      const patch = decodePatchFromHash(window.location.hash);
      if (!patch) return false;
      this._applyParsedPatch(patch);
      this._setStatus('Loaded shared patch from URL link.', 'ok');
      return true;
    } catch (err) {
      this._setStatus(`Could not parse shared URL patch: ${err.message}`, 'warn');
      return false;
    }
  }

  async _copyShareLink() {
    const hash = encodePatchToHash(this.state);
    const url = `${window.location.origin}${window.location.pathname}${hash}`;
    window.history.replaceState(null, '', hash);
    try {
      await navigator.clipboard.writeText(url);
      this._setStatus('Copied shareable patch link to clipboard!', 'ok');
    } catch {
      this._setStatus('Updated address bar URL — copy it to share this exact patch!', 'ok');
    }
  }

  togglePlayback() {
    if (this.audio.isPlaying) {
      this.audio.stopMain(true);
      this._syncPlayButton();
      this._setStatus('Playback stopped.');
      return;
    }
    const err = this.audio.startMain(
      this.state.freq,
      this.state.duration,
      this.state.volume,
      this.state.sineCoef,
      this.state.cosCoef,
      this.state.looping
    );
    if (err) {
      this._setStatus(err, 'warn');
      return;
    }
    this._syncPlayButton();
    const modeLabel = this.state.looping ? 'Looping' : `${this.state.duration.toFixed(1)}s`;
    this._setStatus(`Playing ${this.state.freq.toFixed(1)} Hz (${freqToNote(this.state.freq)}) · ${modeLabel}`, 'ok');
  }

  _syncPlayButton() {
    const playing = this.audio.isPlaying;
    this.el.playBtn.classList.toggle('playing', playing);
    this.el.playBtn.textContent = playing ? '■ Stop' : '▶ Play';
  }

  _handlePianoNoteOn(midi, freq, name) {
    // Sync displayed fundamental frequency with latest pressed key
    const clampedFreq = clamp(freq, MIN_FREQ_HZ, MAX_FREQ_HZ);
    this.state.freq = clampedFreq;
    this.el.freqInput.value = String(Number(clampedFreq.toFixed(1)));
    this.el.noteBadge.textContent = name;
    this._refreshBankUI('sine');
    this._refreshBankUI('cos');
    this._refreshPlotsAndTelemetry();

    this.audio.updateHarmonics(this.state.sineCoef, this.state.cosCoef);
    this.audio.updateVolume(this.state.volume);
    const err = this.audio.noteOn(midi, freq);
    if (err) {
      this._setStatus(err, 'warn');
    } else {
      this._setStatus(`Piano · Playing ${name} (${freq.toFixed(1)} Hz)`);
    }
  }

  _handlePianoNoteOff(midi) {
    this.audio.noteOff(midi);
  }

  _releaseAllPianoNotes() {
    this._pressedQwerty.clear();
    this.piano.clearActiveNotes();
    this.audio.releaseAllNotes();
  }

  _onKeyDown(e) {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

    if (e.code === 'Space') {
      e.preventDefault();
      this.togglePlayback();
      return;
    }

    const pianoVisible = !this.el.pianoCard.classList.contains('hidden');
    if (!pianoVisible || e.repeat) return;

    const key = e.key.toLowerCase();
    if (key in QWERTY_SEMITONE_MAP && !this._pressedQwerty.has(key)) {
      e.preventDefault();
      const midi = this.piano.baseMidi + QWERTY_SEMITONE_MAP[key];
      this._pressedQwerty.set(key, midi);
      this.piano.setNoteActive(midi, true);
      this._handlePianoNoteOn(midi, midiToFreq(midi), midiToName(midi));
    }
  }

  _onKeyUp(e) {
    const tag = document.activeElement?.tagName;
    if (e.code === 'Space' && tag !== 'INPUT' && tag !== 'SELECT' && tag !== 'TEXTAREA') {
      e.preventDefault();
      return;
    }
    const key = e.key.toLowerCase();
    const midi = this._pressedQwerty.get(key);
    if (midi !== undefined) {
      this._pressedQwerty.delete(key);
      this.piano.setNoteActive(midi, false);
      this._handlePianoNoteOff(midi);
    }
  }

  _syncAll() {
    this.audio.updateHarmonics(this.state.sineCoef, this.state.cosCoef);
    this._refreshBankUI('sine');
    this._refreshBankUI('cos');
    this._refreshPlotsAndTelemetry();
  }

  _refreshBankUI(kind) {
    const isSine = kind === 'sine';
    const coef = isSine ? this.state.sineCoef : this.state.cosCoef;
    const bank = isSine ? this.state.sineBank : this.state.cosBank;
    const channels = isSine ? this._sineChannels : this._cosChannels;
    const badge = isSine ? this.el.sineActiveBadge : this.el.cosActiveBadge;
    const sym = isSine ? 'b' : 'a';

    let activeCount = 0;
    for (let i = 0; i < NUM_HARMONICS; i++) {
      if (Math.abs(coef[i]) > ACTIVE_EPS) activeCount++;
    }
    badge.textContent = `${activeCount} active`;

    for (let slot = 0; slot < BANK_SIZE; slot++) {
      const n = bank * BANK_SIZE + slot + 1;
      const val = coef[n - 1];
      const active = Math.abs(val) > ACTIVE_EPS;
      const { ch, valEl, track, fill, thumb, labelEl } = channels[slot];

      ch.classList.toggle('is-active', active);
      valEl.textContent = formatCoef(val);
      labelEl.textContent = `${sym}${n}`;

      const hFreq = n * this.state.freq;
      const hFreqStr = hFreq >= 1000 ? `${(hFreq / 1000).toFixed(2)} kHz` : `${hFreq.toFixed(1)} Hz`;
      ch.title = `${sym}ₙ (n = ${n} · ${hFreqStr}) = ${val.toFixed(3)} — Double-click to reset`;
      track.setAttribute('aria-label', `${isSine ? 'Sine' : 'Cosine'} harmonic ${n}`);
      track.setAttribute('aria-valuenow', val.toFixed(3));

      // Position thumb and center-zero fill bar inside 7px padded rail
      const pct = ((1.0 - val) / 2.0) * 100; // +1 -> 0%, 0 -> 50%, -1 -> 100%
      thumb.style.top = `calc(7px + (100% - 14px) * ${(1.0 - val) / 2.0})`;

      if (val >= 0) {
        fill.style.top = `calc(7px + (100% - 14px) * ${(1.0 - val) / 2.0})`;
        fill.style.height = `calc((100% - 14px) * ${val / 2.0})`;
      } else {
        fill.style.top = '50%';
        fill.style.height = `calc((100% - 14px) * ${-val / 2.0})`;
      }
    }
  }

  _refreshPlotsAndTelemetry() {
    const { t, signal } = evaluateFourierSeries(
      this.state.freq,
      this.state.cycles,
      this.state.sineCoef,
      this.state.cosCoef,
      this.state.dcOffset
    );

    let peak = 0.0;
    for (let i = 0; i < signal.length; i++) {
      const a = Math.abs(signal[i]);
      if (a > peak) peak = a;
    }
    this._lastPeak = peak;

    let ideal = null;
    let idealLabel = '';
    let metrics = null;
    if (this.state.showIdeal && this.state.activePreset) {
      ideal = computeIdealWaveform(this.state.activePreset, t, this.state.freq);
      if (ideal) {
        idealLabel = PRESET_LABELS[this.state.activePreset] || '';
        metrics = computeApproximationMetrics(signal, ideal);
      }
    }
    this._lastMetrics = metrics;

    this.waveformPlot.setData({ tSeconds: t, signal, ideal, idealLabel, metrics });
    this.spectrumPlot.setData({
      sineCoef: this.state.sineCoef,
      cosCoef: this.state.cosCoef,
      freqHz: this.state.freq,
    });
    this.epicyclesPlot.setHarmonics(
      this.state.sineCoef,
      this.state.cosCoef,
      this.state.dcOffset,
      this.state.cycles
    );
    this._updateTelemetry();
  }

  _updateTelemetry() {
    let sinCount = 0;
    let cosCount = 0;
    for (let i = 0; i < NUM_HARMONICS; i++) {
      if (Math.abs(this.state.sineCoef[i]) > ACTIVE_EPS) sinCount++;
      if (Math.abs(this.state.cosCoef[i]) > ACTIVE_EPS) cosCount++;
    }
    const note = freqToNote(this.state.freq);
    const parts = [
      `${this.state.freq.toFixed(1)} Hz (${note})`,
      `${sinCount} sin / ${cosCount} cos`,
      `Peak ${this._lastPeak.toFixed(2)}`,
    ];
    if (this._lastMetrics) {
      parts.push(`RMS ${this._lastMetrics.rmsError.toFixed(3)} (${this._lastMetrics.energyPct.toFixed(1)}%)`);
    }
    parts.push(`Vol ${Math.round(this.state.volume * 100)}%`);
    this.el.statusTelemetry.textContent = parts.join(' · ');
  }

  _setStatus(message, tone = 'default') {
    this.el.statusMessage.textContent = message;
    this.el.statusMessage.classList.toggle('status-warn', tone === 'warn');
    this.el.statusMessage.classList.toggle('status-ok', tone === 'ok');
    if (this._statusTimer) clearTimeout(this._statusTimer);
    if (tone !== 'default') {
      this._statusTimer = setTimeout(() => {
        this.el.statusMessage.classList.remove('status-warn', 'status-ok');
      }, 4000);
    }
  }
}

window.addEventListener('DOMContentLoaded', () => {
  window.__fourierApp = new FourierSynthApp();
});
