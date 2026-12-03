/**
 * Pure JavaScript DSP routines for Fourier series synthesis, presets,
 * analytical ideal waveforms, RMS convergence metrics, and offline synthesis.
 */

export const NUM_HARMONICS = 100;
export const BANK_SIZE = 10;
export const ACTIVE_EPS = 1e-4;
export const MIN_FREQ_HZ = 55.0;
export const MAX_FREQ_HZ = 2200.0;

export const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];

export function freqToNote(freqHz) {
  if (!Number.isFinite(freqHz) || freqHz <= 0) return '';
  const midi = Math.round(69 + 12 * Math.log2(freqHz / 440.0));
  const note = NOTE_NAMES[((midi % 12) + 12) % 12];
  const octave = Math.floor(midi / 12) - 1;
  return `${note}${octave}`;
}

export function midiToFreq(midi) {
  return 440.0 * Math.pow(2.0, (midi - 69) / 12.0);
}

export function midiToName(midi) {
  return `${NOTE_NAMES[((midi % 12) + 12) % 12]}${Math.floor(midi / 12) - 1}`;
}

export function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

export function computePresetCoefficients(presetKey, limit = NUM_HARMONICS) {
  const sine = new Float64Array(NUM_HARMONICS);
  const cos = new Float64Array(NUM_HARMONICS);
  const effLimit = clamp(Math.round(limit), 1, NUM_HARMONICS);

  if (presetKey === 'sine') {
    sine[0] = 1.0;
  } else if (presetKey === 'cosine') {
    cos[0] = 1.0;
  } else if (presetKey === 'triangle') {
    const scale = 8.0 / (Math.PI * Math.PI);
    for (let n = 1; n <= effLimit; n += 2) {
      cos[n - 1] = scale / (n * n);
    }
  } else if (presetKey === 'sawtooth') {
    const scale = 2.0 / Math.PI;
    for (let n = 1; n <= effLimit; n++) {
      const sign = n % 2 === 1 ? 1.0 : -1.0;
      sine[n - 1] = (scale * sign) / n;
    }
  } else if (presetKey === 'square') {
    // Scaled by pi/4 so b_1 = 1.00 fits cleanly inside [-1, 1] faders
    for (let n = 1; n <= effLimit; n += 2) {
      sine[n - 1] = 1.0 / n;
    }
  }
  return { sine, cos };
}

export function generateRandomCoefficients(limit = 20) {
  const sine = new Float64Array(NUM_HARMONICS);
  const cos = new Float64Array(NUM_HARMONICS);
  const effLimit = Math.min(20, Math.max(6, Math.round(limit)));

  for (let n = 1; n <= effLimit; n++) {
    const rolloff = 1.0 / Math.pow(n, 1.15);
    let sv = (Math.random() * 2.0 - 1.0) * rolloff;
    let cv = (Math.random() * 2.0 - 1.0) * rolloff;
    if (n > 1) {
      if (Math.random() >= 0.55) sv = 0.0;
      if (Math.random() >= 0.45) cv = 0.0;
    } else {
      sv = (Math.random() < 0.5 ? -1.0 : 1.0) * (0.55 + Math.random() * 0.35);
    }
    sine[n - 1] = Math.round(clamp(sv, -1.0, 1.0) * 100) / 100;
    cos[n - 1] = Math.round(clamp(cv, -1.0, 1.0) * 100) / 100;
  }
  return { sine, cos };
}

/**
 * Evaluate the Fourier series on a time array using Chebyshev recurrence
 * (only 1 sin/cos per sample regardless of harmonic count).
 */
export function evaluateFourierSeries(freqHz, cycles, sineCoef, cosCoef, dcOffset = 0.0) {
  const numSamples = Math.max(1600, cycles * 1000);
  const period = 1.0 / freqHz;
  const duration = cycles * period;
  const t = new Float64Array(numSamples);
  const signal = new Float64Array(numSamples);
  signal.fill(dcOffset);

  let topN = 0;
  for (let i = NUM_HARMONICS - 1; i >= 0; i--) {
    if (Math.abs(sineCoef[i]) > ACTIVE_EPS || Math.abs(cosCoef[i]) > ACTIVE_EPS) {
      topN = i + 1;
      break;
    }
  }

  const invDenom = duration / (numSamples - 1);
  const w = 2.0 * Math.PI * freqHz;

  for (let k = 0; k < numSamples; k++) {
    const tk = k * invDenom;
    t[k] = tk;
    if (topN === 0) continue;

    const p = w * tk;
    const c1 = Math.cos(p);
    const s1 = Math.sin(p);
    const twoC1 = 2.0 * c1;
    let cPrev = 1.0;
    let sPrev = 0.0;
    let cCurr = c1;
    let sCurr = s1;
    let acc = dcOffset;

    for (let n = 1; n <= topN; n++) {
      const idx = n - 1;
      const bn = sineCoef[idx];
      const an = cosCoef[idx];
      if (bn !== 0.0) acc += bn * sCurr;
      if (an !== 0.0) acc += an * cCurr;
      if (n < topN) {
        const cNext = twoC1 * cCurr - cPrev;
        const sNext = twoC1 * sCurr - sPrev;
        cPrev = cCurr;
        cCurr = cNext;
        sPrev = sCurr;
        sCurr = sNext;
      }
    }
    signal[k] = acc;
  }

  return { t, signal };
}

export function computeIdealWaveform(presetKey, tSeconds, freqHz) {
  if (!presetKey || tSeconds.length === 0) return null;
  const n = tSeconds.length;
  const out = new Float64Array(n);
  const w = 2.0 * Math.PI * freqHz;

  if (presetKey === 'sine') {
    for (let i = 0; i < n; i++) out[i] = Math.sin(w * tSeconds[i]);
    return out;
  }
  if (presetKey === 'cosine') {
    for (let i = 0; i < n; i++) out[i] = Math.cos(w * tSeconds[i]);
    return out;
  }
  if (presetKey === 'triangle') {
    const k = 2.0 / Math.PI;
    for (let i = 0; i < n; i++) {
      out[i] = k * Math.asin(clamp(Math.cos(w * tSeconds[i]), -1.0, 1.0));
    }
    return out;
  }
  if (presetKey === 'sawtooth') {
    for (let i = 0; i < n; i++) {
      const frac = (((tSeconds[i] * freqHz + 0.5) % 1.0) + 1.0) % 1.0;
      out[i] = 2.0 * (frac - 0.5);
    }
    return out;
  }
  if (presetKey === 'square') {
    const amp = Math.PI / 4.0;
    for (let i = 0; i < n; i++) {
      out[i] = Math.sin(w * tSeconds[i]) >= 0.0 ? amp : -amp;
    }
    return out;
  }
  return null;
}

export function computeApproximationMetrics(signal, ideal) {
  let sumSqDiff = 0.0;
  let sumSqIdeal = 0.0;
  const n = signal.length;
  for (let i = 0; i < n; i++) {
    const d = signal[i] - ideal[i];
    sumSqDiff += d * d;
    sumSqIdeal += ideal[i] * ideal[i];
  }
  const mse = sumSqDiff / n;
  const idealPower = sumSqIdeal / n;
  const rmsError = Math.sqrt(mse);
  const energyPct = idealPower > 1e-12
    ? clamp(100.0 * (1.0 - mse / idealPower), 0.0, 100.0)
    : 100.0;
  return { rmsError, energyPct };
}

/**
 * Estimate the peak AC amplitude of audible harmonics over 1 period (for peak-safe audio scaling).
 */
export function estimateAudiblePeak(sineCoef, cosCoef, freqHz, sampleRate) {
  const nyquist = sampleRate * 0.5;
  const maxAudible = Math.min(NUM_HARMONICS, Math.floor((nyquist - 1e-6) / freqHz));
  if (maxAudible < 1) return 0.0;

  let topN = 0;
  for (let i = maxAudible - 1; i >= 0; i--) {
    if (Math.abs(sineCoef[i]) > ACTIVE_EPS || Math.abs(cosCoef[i]) > ACTIVE_EPS) {
      topN = i + 1;
      break;
    }
  }
  if (topN === 0) return 0.0;

  const grid = Math.max(512, topN * 16);
  let peak = 0.0;
  const step = (2.0 * Math.PI) / grid;
  for (let k = 0; k < grid; k++) {
    const p = k * step;
    const c1 = Math.cos(p);
    const s1 = Math.sin(p);
    const twoC1 = 2.0 * c1;
    let cPrev = 1.0, sPrev = 0.0, cCurr = c1, sCurr = s1;
    let acc = 0.0;
    for (let n = 1; n <= topN; n++) {
      const idx = n - 1;
      if (sineCoef[idx] !== 0) acc += sineCoef[idx] * sCurr;
      if (cosCoef[idx] !== 0) acc += cosCoef[idx] * cCurr;
      if (n < topN) {
        const cNext = twoC1 * cCurr - cPrev;
        const sNext = twoC1 * sCurr - sPrev;
        cPrev = cCurr; cCurr = cNext;
        sPrev = sCurr; sCurr = sNext;
      }
    }
    const a = Math.abs(acc);
    if (a > peak) peak = a;
  }
  return peak;
}

/**
 * Render an offline band-limited mono Float32Array buffer (for WAV export).
 */
export function synthesizeOfflineBuffer(freqHz, durationSec, volume, sineCoef, cosCoef, sampleRate = 44100) {
  const numSamples = Math.max(1, Math.round(durationSec * sampleRate));
  const out = new Float32Array(numSamples);

  const nyquist = sampleRate * 0.5;
  const maxAudible = Math.min(NUM_HARMONICS, Math.floor((nyquist - 1e-6) / freqHz));
  if (maxAudible < 1 || volume <= 0) return out;

  let topN = 0;
  for (let i = maxAudible - 1; i >= 0; i--) {
    if (Math.abs(sineCoef[i]) > ACTIVE_EPS || Math.abs(cosCoef[i]) > ACTIVE_EPS) {
      topN = i + 1;
      break;
    }
  }
  if (topN === 0) return out;

  const temp = new Float64Array(numSamples);
  const wStep = (2.0 * Math.PI * freqHz) / sampleRate;
  let peak = 0.0;

  for (let k = 0; k < numSamples; k++) {
    const p = k * wStep;
    const c1 = Math.cos(p);
    const s1 = Math.sin(p);
    const twoC1 = 2.0 * c1;
    let cPrev = 1.0, sPrev = 0.0, cCurr = c1, sCurr = s1;
    let acc = 0.0;
    for (let n = 1; n <= topN; n++) {
      const idx = n - 1;
      if (sineCoef[idx] !== 0) acc += sineCoef[idx] * sCurr;
      if (cosCoef[idx] !== 0) acc += cosCoef[idx] * cCurr;
      if (n < topN) {
        const cNext = twoC1 * cCurr - cPrev;
        const sNext = twoC1 * sCurr - sPrev;
        cPrev = cCurr; cCurr = cNext;
        sPrev = sCurr; sCurr = sNext;
      }
    }
    temp[k] = acc;
    const a = Math.abs(acc);
    if (a > peak) peak = a;
  }

  const norm = peak > 1.0 ? 1.0 / peak : 1.0;
  const gain = norm * volume * 0.85;
  const fadeLen = Math.min(Math.round(0.015 * sampleRate), Math.floor(numSamples / 4));

  for (let k = 0; k < numSamples; k++) {
    let env = 1.0;
    if (fadeLen > 1) {
      if (k < fadeLen) {
        env = 0.5 * (1.0 - Math.cos((Math.PI * k) / fadeLen));
      } else if (k >= numSamples - fadeLen) {
        const dist = numSamples - 1 - k;
        env = 0.5 * (1.0 - Math.cos((Math.PI * dist) / fadeLen));
      }
    }
    out[k] = clamp(temp[k] * gain * env, -1.0, 1.0);
  }
  return out;
}
