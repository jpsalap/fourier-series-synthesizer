import test from 'node:test';
import assert from 'node:assert/strict';

import { NUM_HARMONICS, estimateAudiblePeak } from '../../web/js/dsp.js';
import { WebAudioEngine } from '../../web/js/audio.js';

class MockAudioParam {
  constructor(initial = 0) {
    this.value = initial;
    this.events = [];
  }
  setValueAtTime(val, t) {
    this.value = val;
    this.events.push({ type: 'setValueAtTime', val, t });
  }
  setTargetAtTime(val, t, tc) {
    this.value = val;
    this.events.push({ type: 'setTargetAtTime', val, t, tc });
  }
  linearRampToValueAtTime(val, t) {
    this.value = val;
    this.events.push({ type: 'linearRampToValueAtTime', val, t });
  }
  cancelScheduledValues(t) {
    this.events.push({ type: 'cancelScheduledValues', t });
  }
}

class MockNode {
  constructor() {
    this.connections = [];
  }
  connect(dest) {
    this.connections.push(dest);
    return dest;
  }
  disconnect() {
    this.connections = [];
  }
}

class MockGainNode extends MockNode {
  constructor() {
    super();
    this.gain = new MockAudioParam(1.0);
  }
}

class MockLimiterNode extends MockNode {
  constructor() {
    super();
    this.threshold = new MockAudioParam(0);
    this.knee = new MockAudioParam(0);
    this.ratio = new MockAudioParam(1);
    this.attack = new MockAudioParam(0);
    this.release = new MockAudioParam(0);
  }
}

class MockOscillatorNode extends MockNode {
  constructor() {
    super();
    this.frequency = new MockAudioParam(440);
    this.periodicWave = null;
    this.started = false;
    this.stopped = false;
    this.onended = null;
  }
  setPeriodicWave(wave) {
    this.periodicWave = wave;
  }
  start() {
    this.started = true;
  }
  stop() {
    this.stopped = true;
  }
}

function makeMockAudioContextClass(sampleRate = 48000) {
  return class MockAudioContext {
    constructor() {
      this.sampleRate = sampleRate;
      this.currentTime = 0.0;
      this.state = 'running';
      this.destination = { kind: 'destination' };
    }
    resume() {}
    createGain() {
      return new MockGainNode();
    }
    createOscillator() {
      return new MockOscillatorNode();
    }
    createDynamicsCompressor() {
      return new MockLimiterNode();
    }
    createPeriodicWave(real, imag, opts) {
      return { real: Float32Array.from(real), imag: Float32Array.from(imag), opts };
    }
  };
}

function makeRichCustomPatch() {
  // Custom harmonic patch whose audible harmonic count increases sharply when pitch drops
  const sine = new Float64Array(NUM_HARMONICS);
  const cos = new Float64Array(NUM_HARMONICS);
  for (let n = 1; n <= 30; n++) {
    cos[n - 1] = 0.8;
  }
  return { sine, cos };
}

test('web audio recalculates normalization when pitch drops from 2200 Hz to C4 (no clipping)', () => {
  const prevWindow = globalThis.window;
  globalThis.window = { AudioContext: makeMockAudioContextClass(48000) };

  try {
    const engine = new WebAudioEngine();
    const { sine, cos } = makeRichCustomPatch();
    const volume = 0.5;

    const err = engine.startMain(2200.0, 2.0, volume, sine, cos, true);
    assert.equal(err, null);

    // Master chain must route through the protective DynamicsCompressorNode limiter
    assert.ok(engine.limiter !== null);
    assert.ok(engine.masterGain.connections.includes(engine.limiter));
    assert.ok(engine.limiter.connections.includes(engine.ctx.destination));

    const normAt2200 = engine._mainNormGain.gain.value;
    const rawPeak2200 = estimateAudiblePeak(sine, cos, 2200.0, 48000);
    const outPeak2200 = rawPeak2200 * normAt2200 * engine.masterGain.gain.value;
    assert.ok(outPeak2200 <= volume * 0.85 + 1e-6, `Peak at 2200 Hz: ${outPeak2200}`);

    // Drop pitch from 2200 Hz down to C4 (261.63 Hz), exposing ~3x more audible harmonics
    engine.updateFrequency(261.63);

    const normAtC4 = engine._mainNormGain.gain.value;
    assert.ok(normAtC4 < normAt2200, 'Expected normGain to decrease when more harmonics become audible');

    const rawPeakC4 = estimateAudiblePeak(sine, cos, 261.63, 48000);
    const outPeakC4 = rawPeakC4 * normAtC4 * engine.masterGain.gain.value;
    assert.ok(
      outPeakC4 <= volume * 0.85 + 1e-6,
      `Expected peak <= ${volume * 0.85} after pitch drop to C4, got ${outPeakC4}`
    );

    engine.stopMain(false);
  } finally {
    globalThis.window = prevWindow;
  }
});

test('web piano voices normalize independently per voice frequency (no clipping on C4 or chords)', () => {
  const prevWindow = globalThis.window;
  globalThis.window = { AudioContext: makeMockAudioContextClass(48000) };

  try {
    const engine = new WebAudioEngine();
    const { sine, cos } = makeRichCustomPatch();
    const volume = 0.5;

    // Initialize engine at 2200 Hz first
    engine.updateFrequency(2200.0);
    engine.updateVolume(volume);
    engine.updateHarmonics(sine, cos);

    // Trigger C4 (261.63 Hz) and C6 (1046.5 Hz) simultaneously
    assert.equal(engine.noteOn(60, 261.63), null);
    assert.equal(engine.noteOn(84, 1046.5), null);

    const voiceC4 = engine._pianoVoices.get(60);
    const voiceC6 = engine._pianoVoices.get(84);
    assert.ok(voiceC4 && voiceC6);

    const rawPeakC4 = estimateAudiblePeak(sine, cos, 261.63, 48000);
    const rawPeakC6 = estimateAudiblePeak(sine, cos, 1046.5, 48000);

    // Each voice's own normalized amplitude before voiceLevel/masterGain must be <= 1.0
    assert.ok(rawPeakC4 * voiceC4.normGain.gain.value <= 1.0 + 1e-6);
    assert.ok(rawPeakC6 * voiceC6.normGain.gain.value <= 1.0 + 1e-6);
    assert.ok(voiceC4.normGain.gain.value < voiceC6.normGain.gain.value);

    // Combined chord peak with master gain stays strictly below digital full scale
    const combinedPeak =
      (rawPeakC4 * voiceC4.normGain.gain.value * voiceC4.gain.gain.value +
        rawPeakC6 * voiceC6.normGain.gain.value * voiceC6.gain.gain.value) *
      engine.masterGain.gain.value;
    assert.ok(combinedPeak < 1.0, `Expected combined chord peak < 1.0, got ${combinedPeak}`);

    engine.releaseAllNotes();
  } finally {
    globalThis.window = prevWindow;
  }
});

test('preflightCheck validates against explicit export sample rate (44.1 kHz vs 48 kHz device)', () => {
  const prevWindow = globalThis.window;
  globalThis.window = { AudioContext: makeMockAudioContextClass(48000) };

  try {
    const engine = new WebAudioEngine();
    const sine = new Float64Array(NUM_HARMONICS);
    const cos = new Float64Array(NUM_HARMONICS);
    sine[22] = 1.0; // Harmonic 23 at 1000 Hz = 23 kHz

    // Initialize 48 kHz AudioContext
    engine._ensureContext();
    assert.equal(engine.sampleRate, 48000);

    // Audible on 48 kHz device (Nyquist = 24 kHz)
    assert.equal(engine.preflightCheck(1000.0, 0.5, sine, cos), null);

    // Must reject when validating for 44.1 kHz WAV export (Nyquist = 22.05 kHz)
    const exportErr = engine.preflightCheck(1000.0, 0.5, sine, cos, 44100);
    assert.ok(exportErr !== null && exportErr.toLowerCase().includes('nyquist'));
  } finally {
    globalThis.window = prevWindow;
  }
});
