/**
 * Native Web Audio API synthesizer powered by hardware-accelerated PeriodicWave
 * with click-free parameter smoothing and full polyphonic piano voice support.
 */

import { ACTIVE_EPS, NUM_HARMONICS, estimateAudiblePeak } from './dsp.js';

export class WebAudioEngine {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.limiter = null;

    this._mainOsc = null;
    this._mainNormGain = null;
    this._mainGain = null;
    this._mainStopTimer = null;
    this._isPlayingMain = false;
    this._looping = false;

    /** @type {Map<number, {osc: OscillatorNode, normGain: GainNode, gain: GainNode, freqHz: number}>} */
    this._pianoVoices = new Map();

    this._freq = 440.0;
    this._volume = 0.5;
    this._sineCoef = new Float64Array(NUM_HARMONICS);
    this._cosCoef = new Float64Array(NUM_HARMONICS);
    this._periodicWave = null;
    this._normScale = 1.0;

    this.onMainPlaybackEnded = null;
  }

  get sampleRate() {
    return this.ctx ? this.ctx.sampleRate : 44100;
  }

  get isPlaying() {
    return this._isPlayingMain;
  }

  _ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this._volume * 0.85;
      if (typeof this.ctx.createDynamicsCompressor === 'function') {
        this.limiter = this.ctx.createDynamicsCompressor();
        this.limiter.threshold.value = -1.0;
        this.limiter.knee.value = 0.0;
        this.limiter.ratio.value = 20.0;
        this.limiter.attack.value = 0.001;
        this.limiter.release.value = 0.05;
        this.masterGain.connect(this.limiter);
        this.limiter.connect(this.ctx.destination);
      } else {
        this.limiter = null;
        this.masterGain.connect(this.ctx.destination);
      }
      this._rebuildPeriodicWave();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume();
    }
  }

  computeNormScale(freqHz, sampleRate = this.sampleRate) {
    const peak = estimateAudiblePeak(this._sineCoef, this._cosCoef, freqHz, sampleRate);
    return peak > 1.0 ? 1.0 / peak : 1.0;
  }

  preflightCheck(freqHz, volume, sineCoef, cosCoef, sampleRate = this.sampleRate) {
    if (volume <= 0) {
      return 'Volume is muted (0%) — turn up Vol to hear audio.';
    }
    let hasActive = false;
    for (let i = 0; i < NUM_HARMONICS; i++) {
      if (Math.abs(sineCoef[i]) > ACTIVE_EPS || Math.abs(cosCoef[i]) > ACTIVE_EPS) {
        hasActive = true;
        break;
      }
    }
    if (!hasActive) {
      return 'Signal is silent — raise a fader or select a preset.';
    }
    const sr = Number.isFinite(sampleRate) && sampleRate > 0 ? sampleRate : this.sampleRate;
    const nyquist = sr * 0.5;
    const maxAudible = Math.min(NUM_HARMONICS, Math.floor((nyquist - 1e-6) / freqHz));
    let hasAudible = false;
    for (let i = 0; i < maxAudible; i++) {
      if (Math.abs(sineCoef[i]) > ACTIVE_EPS || Math.abs(cosCoef[i]) > ACTIVE_EPS) {
        hasAudible = true;
        break;
      }
    }
    if (!hasAudible) {
      return `All active harmonics exceed Nyquist (${(nyquist / 1000).toFixed(2)} kHz) — lower frequency or use lower harmonics.`;
    }
    return null;
  }

  _rebuildPeriodicWave() {
    if (!this.ctx) return;
    const real = new Float32Array(NUM_HARMONICS + 1);
    const imag = new Float32Array(NUM_HARMONICS + 1);

    // Keep raw Fourier coefficients in the PeriodicWave (Web Audio band-limits each
    // oscillator at its own frequency) and apply frequency-specific peak normalization
    // via each voice's dedicated normGain node so pitch changes and chords never clip.
    // Web Audio PeriodicWave: x(t) = sum_{n=1..N} [ real[n]*cos(n*w*t) + imag[n]*sin(n*w*t) ]
    for (let n = 1; n <= NUM_HARMONICS; n++) {
      real[n] = this._cosCoef[n - 1];
      imag[n] = this._sineCoef[n - 1];
    }

    this._periodicWave = this.ctx.createPeriodicWave(real, imag, { disableNormalization: true });
    this._normScale = this.computeNormScale(this._freq, this.ctx.sampleRate);

    const now = this.ctx.currentTime;
    if (this._mainOsc) {
      this._mainOsc.setPeriodicWave(this._periodicWave);
    }
    if (this._mainNormGain) {
      this._mainNormGain.gain.setTargetAtTime(this._normScale, now, 0.006);
    }
    for (const voice of this._pianoVoices.values()) {
      voice.osc.setPeriodicWave(this._periodicWave);
      const voiceNorm = this.computeNormScale(voice.freqHz, this.ctx.sampleRate);
      voice.normGain.gain.setTargetAtTime(voiceNorm, now, 0.006);
    }
  }

  updateHarmonics(sineCoef, cosCoef) {
    this._sineCoef.set(sineCoef);
    this._cosCoef.set(cosCoef);
    if (this.ctx) {
      this._rebuildPeriodicWave();
    } else {
      this._normScale = this.computeNormScale(this._freq, this.sampleRate);
    }
  }

  updateFrequency(freqHz) {
    this._freq = freqHz;
    this._normScale = this.computeNormScale(freqHz, this.sampleRate);
    if (this.ctx && this._mainOsc) {
      const now = this.ctx.currentTime;
      this._mainOsc.frequency.setTargetAtTime(freqHz, now, 0.012);
      if (this._mainNormGain) {
        this._mainNormGain.gain.setTargetAtTime(this._normScale, now, 0.006);
      }
    }
  }

  updateVolume(volume) {
    this._volume = volume;
    if (this.ctx && this.masterGain) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.setTargetAtTime(volume * 0.85, now, 0.015);
    }
  }

  setLooping(looping, remainingDurationSec = 2.0) {
    this._looping = Boolean(looping);
    if (!this._isPlayingMain) return;
    if (this._mainStopTimer) {
      clearTimeout(this._mainStopTimer);
      this._mainStopTimer = null;
    }
    if (!this._looping) {
      this._mainStopTimer = setTimeout(() => {
        this.stopMain(true);
      }, Math.max(100, remainingDurationSec * 1000));
    }
  }

  startMain(freqHz, durationSec, volume, sineCoef, cosCoef, looping = false) {
    const err = this.preflightCheck(freqHz, volume, sineCoef, cosCoef);
    if (err) return err;

    this.stopMain(false);
    this._freq = freqHz;
    this._volume = volume;
    this._sineCoef.set(sineCoef);
    this._cosCoef.set(cosCoef);
    this._looping = Boolean(looping);

    this._ensureContext();
    this._rebuildPeriodicWave();

    const now = this.ctx.currentTime;
    this.masterGain.gain.setTargetAtTime(volume * 0.85, now, 0.01);

    const osc = this.ctx.createOscillator();
    const normGain = this.ctx.createGain();
    const gain = this.ctx.createGain();
    osc.frequency.setValueAtTime(freqHz, now);
    osc.setPeriodicWave(this._periodicWave);
    normGain.gain.setValueAtTime(this._normScale, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(1.0, now + 0.015);

    osc.connect(normGain);
    normGain.connect(gain);
    gain.connect(this.masterGain);
    osc.onended = () => {
      try {
        osc.disconnect();
        normGain.disconnect();
        gain.disconnect();
      } catch {
        // Ignore already-disconnected nodes
      }
    };
    osc.start(now);

    this._mainOsc = osc;
    this._mainNormGain = normGain;
    this._mainGain = gain;
    this._isPlayingMain = true;

    if (!this._looping) {
      this._mainStopTimer = setTimeout(() => {
        this.stopMain(true);
      }, Math.max(120, durationSec * 1000));
    }
    return null;
  }

  stopMain(smooth = true) {
    if (this._mainStopTimer) {
      clearTimeout(this._mainStopTimer);
      this._mainStopTimer = null;
    }

    const osc = this._mainOsc;
    const gain = this._mainGain;
    const wasPlaying = this._isPlayingMain;
    this._mainOsc = null;
    this._mainNormGain = null;
    this._mainGain = null;
    this._isPlayingMain = false;

    if (osc && gain && this.ctx) {
      const now = this.ctx.currentTime;
      try {
        gain.gain.cancelScheduledValues(now);
        if (smooth) {
          gain.gain.setValueAtTime(Math.max(0.0001, gain.gain.value), now);
          gain.gain.linearRampToValueAtTime(0.0001, now + 0.02);
          osc.stop(now + 0.025);
        } else {
          osc.stop(now);
        }
      } catch {
        // Ignore already-stopped oscillator
      }
    }

    if (wasPlaying && this.onMainPlaybackEnded) {
      this.onMainPlaybackEnded();
    }
  }

  // ------------------------------------------------------------------
  // Polyphonic Piano Voices (Chords!)
  // ------------------------------------------------------------------
  noteOn(midi, freqHz) {
    const err = this.preflightCheck(freqHz, this._volume, this._sineCoef, this._cosCoef);
    if (err) return err;

    this._ensureContext();
    if (!this._periodicWave) this._rebuildPeriodicWave();

    if (this._pianoVoices.has(midi)) {
      this.noteOff(midi);
    }

    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    const normGain = this.ctx.createGain();
    const gain = this.ctx.createGain();
    const voiceNorm = this.computeNormScale(freqHz, this.ctx.sampleRate);
    osc.frequency.setValueAtTime(freqHz, now);
    osc.setPeriodicWave(this._periodicWave);
    normGain.gain.setValueAtTime(voiceNorm, now);

    // Gentle per-voice headroom scaling so multi-note chords stay clean
    const voiceLevel = 0.72 / Math.sqrt(Math.max(1, this._pianoVoices.size + 1));
    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.linearRampToValueAtTime(voiceLevel, now + 0.015);

    osc.connect(normGain);
    normGain.connect(gain);
    gain.connect(this.masterGain);
    osc.onended = () => {
      try {
        osc.disconnect();
        normGain.disconnect();
        gain.disconnect();
      } catch {
        // Ignore already-disconnected nodes
      }
    };
    osc.start(now);

    this._pianoVoices.set(midi, { osc, normGain, gain, freqHz });
    // Only rebalance previously held voices so we don't clobber the new voice's attack ramp
    this._rebalancePianoVoices(midi);
    return null;
  }

  noteOff(midi) {
    const voice = this._pianoVoices.get(midi);
    if (!voice || !this.ctx) return;
    this._pianoVoices.delete(midi);

    const now = this.ctx.currentTime;
    try {
      voice.gain.gain.cancelScheduledValues(now);
      voice.gain.gain.setValueAtTime(Math.max(0.0001, voice.gain.gain.value), now);
      voice.gain.gain.linearRampToValueAtTime(0.0001, now + 0.035);
      voice.osc.stop(now + 0.04);
    } catch {
      // Ignore already-stopped voice
    }
    this._rebalancePianoVoices();
  }

  releaseAllNotes() {
    for (const midi of Array.from(this._pianoVoices.keys())) {
      this.noteOff(midi);
    }
  }

  _rebalancePianoVoices(excludeMidi = null) {
    if (!this.ctx || this._pianoVoices.size === 0) return;
    const now = this.ctx.currentTime;
    const level = 0.72 / Math.sqrt(this._pianoVoices.size);
    for (const [voiceMidi, voice] of this._pianoVoices.entries()) {
      if (voiceMidi === excludeMidi) continue;
      voice.gain.gain.setTargetAtTime(level, now, 0.02);
    }
  }
}
