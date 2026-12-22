import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

import {
  NUM_HARMONICS,
  computeApproximationMetrics,
  computeIdealWaveform,
  computePresetCoefficients,
  estimateAudiblePeak,
  evaluateFourierSeries,
  freqToNote,
  generateRandomCoefficients,
  midiToFreq,
  midiToName,
  synthesizeOfflineBuffer,
} from '../../web/js/dsp.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const fixtures = JSON.parse(
  readFileSync(resolve(__dirname, '../fixtures/dsp_parity.json'), 'utf8')
);

test('freqToNote and MIDI helpers match shared parity fixtures', () => {
  for (const { freq, note } of fixtures.note_cases) {
    assert.equal(freqToNote(freq), note);
  }
  assert.ok(Math.abs(midiToFreq(69) - 440.0) < 1e-9);
  assert.equal(midiToName(60), 'C4');
  assert.equal(midiToName(96), 'C7');
});

test('preset coefficients match shared mathematical fixtures', () => {
  for (const c of fixtures.preset_cases) {
    const { sine, cos } = computePresetCoefficients(c.preset, c.limit);
    assert.equal(sine.length, NUM_HARMONICS);
    assert.equal(cos.length, NUM_HARMONICS);
    for (let n = 1; n <= NUM_HARMONICS; n++) {
      const expectedSin = c.sine[String(n)] ?? 0.0;
      const expectedCos = c.cos[String(n)] ?? 0.0;
      assert.ok(
        Math.abs(sine[n - 1] - expectedSin) < 1e-12,
        `${c.preset} sin[${n}]: got ${sine[n - 1]}, expected ${expectedSin}`
      );
      assert.ok(
        Math.abs(cos[n - 1] - expectedCos) < 1e-12,
        `${c.preset} cos[${n}]: got ${cos[n - 1]}, expected ${expectedCos}`
      );
    }
  }
});

test('evaluateFourierSeries Chebyshev recurrence matches direct sin/cos sum', () => {
  const { sine, cos } = computePresetCoefficients('sawtooth', 40);
  cos[2] = 0.35;
  cos[6] = -0.22;
  const dc = 0.15;
  const { t, signal } = evaluateFourierSeries(440.0, 2, sine, cos, dc);

  let maxErr = 0.0;
  const w = 2.0 * Math.PI * 440.0;
  for (let i = 0; i < t.length; i += 13) {
    let ref = dc;
    const p = w * t[i];
    for (let n = 1; n <= 40; n++) {
      ref += sine[n - 1] * Math.sin(n * p) + cos[n - 1] * Math.cos(n * p);
    }
    const err = Math.abs(signal[i] - ref);
    if (err > maxErr) maxErr = err;
  }
  assert.ok(maxErr < 1e-10, `Chebyshev maxErr=${maxErr}`);
});

test('preset convergence RMS error decreases with more harmonics', () => {
  const p5 = computePresetCoefficients('square', 5);
  const p50 = computePresetCoefficients('square', 50);
  const s5 = evaluateFourierSeries(440.0, 2, p5.sine, p5.cos, 0.0);
  const s50 = evaluateFourierSeries(440.0, 2, p50.sine, p50.cos, 0.0);
  const ideal = computeIdealWaveform('square', s5.t, 440.0);
  assert.ok(ideal !== null);

  const m5 = computeApproximationMetrics(s5.signal, ideal);
  const m50 = computeApproximationMetrics(s50.signal, ideal);
  assert.ok(m50.rmsError < m5.rmsError);
  assert.ok(m50.energyPct > m5.energyPct);
});

test('estimateAudiblePeak respects Nyquist limit', () => {
  const sine = new Float64Array(NUM_HARMONICS);
  const cos = new Float64Array(NUM_HARMONICS);
  for (let i = 0; i < 20; i++) {
    cos[i] = 1.0; // Constructively sums to 20 at theta = 0 when all are audible
  }
  const peakLow = estimateAudiblePeak(sine, cos, 261.63, 44100);
  const peakHigh = estimateAudiblePeak(sine, cos, 2200.0, 44100);
  assert.ok(peakLow > 19.5, `Expected ~20 at C4, got ${peakLow}`);
  assert.ok(peakHigh < 11.0, `Expected <=10 audible harmonics at 2200 Hz, got ${peakHigh}`);
});

test('synthesizeOfflineBuffer is peak-safe, band-limited, and matches direct synthesis', () => {
  for (const c of fixtures.offline_parity_cases) {
    const { sine, cos } = computePresetCoefficients(c.preset, c.limit);
    const buf = synthesizeOfflineBuffer(c.freq, c.duration, c.volume, sine, cos, c.sample_rate);
    assert.equal(buf.length, Math.round(c.duration * c.sample_rate));

    let maxAbs = 0.0;
    for (let i = 0; i < buf.length; i++) {
      const a = Math.abs(buf[i]);
      if (a > maxAbs) maxAbs = a;
    }
    assert.ok(maxAbs <= 1.0, `${c.name}: maxAbs=${maxAbs}`);
    assert.ok(maxAbs > 0.05, `${c.name}: signal unexpectedly silent`);
    // Fade-in starts at 0
    assert.equal(buf[0], 0.0);

    // Check steady-state samples against direct band-limited sum
    const nyquist = c.sample_rate * 0.5;
    const maxAudible = Math.min(NUM_HARMONICS, Math.floor((nyquist - 1e-6) / c.freq));
    const peak = estimateAudiblePeak(sine, cos, c.freq, c.sample_rate);
    const norm = peak > 1.0 ? 1.0 / peak : 1.0;
    const wStep = (2.0 * Math.PI * c.freq) / c.sample_rate;

    for (const idx of c.check_indices) {
      let ref = 0.0;
      for (let n = 1; n <= maxAudible; n++) {
        ref += sine[n - 1] * Math.sin(n * idx * wStep) + cos[n - 1] * Math.cos(n * idx * wStep);
      }
      const expected = ref * norm * c.volume * 0.85;
      assert.ok(
        Math.abs(buf[idx] - expected) < 5e-3,
        `${c.name}[${idx}]: got ${buf[idx]}, expected ${expected}`
      );
    }
  }

  // All active harmonics above Nyquist -> completely silent buffer
  const s = new Float64Array(NUM_HARMONICS);
  const c = new Float64Array(NUM_HARMONICS);
  s[22] = 1.0; // harmonic 23 * 1000 Hz = 23 kHz > 22.05 kHz
  const silent = synthesizeOfflineBuffer(1000.0, 0.05, 0.5, s, c, 44100);
  assert.ok(silent.every((v) => v === 0.0));
});

test('generateRandomCoefficients stays in [-1, 1] with strong fundamental', () => {
  const { sine, cos } = generateRandomCoefficients(20);
  for (let i = 0; i < NUM_HARMONICS; i++) {
    assert.ok(Math.abs(sine[i]) <= 1.0);
    assert.ok(Math.abs(cos[i]) <= 1.0);
  }
  assert.ok(Math.abs(sine[0]) >= 0.54);
});
