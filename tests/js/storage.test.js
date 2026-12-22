import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

import { NUM_HARMONICS, computePresetCoefficients, synthesizeOfflineBuffer } from '../../web/js/dsp.js';
import {
  buildPatchObject,
  decodePatchFromHash,
  encodePatchToHash,
  encodeWavBlob,
  parsePatchObject,
} from '../../web/js/storage.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const fixtures = JSON.parse(
  readFileSync(resolve(__dirname, '../fixtures/dsp_parity.json'), 'utf8')
);

test('JSON patch round-trip and desktop parity fixture compatibility', () => {
  const parsed = parsePatchObject(fixtures.shared_patch);
  assert.equal(parsed.freq, 329.63);
  assert.equal(parsed.duration, 2.5);
  assert.equal(parsed.cycles, 4);
  assert.equal(parsed.dcOffset, -0.125);
  assert.equal(parsed.sineCoef[0], 0.85);
  assert.equal(parsed.sineCoef[2], -0.25);
  assert.equal(parsed.sineCoef[6], 0.12);
  assert.equal(parsed.cosCoef[1], 0.4);
  assert.equal(parsed.cosCoef[4], -0.08);

  const rebuilt = buildPatchObject(parsed);
  assert.deepEqual(rebuilt, fixtures.shared_patch);
});

test('parsePatchObject validates and rejects malformed/non-finite fields', () => {
  assert.throws(() => parsePatchObject(null));
  assert.throws(() => parsePatchObject([]));
  assert.throws(() => parsePatchObject({ freq: Number.NaN }));
  assert.throws(() => parsePatchObject({ freq: Number.POSITIVE_INFINITY }));
  assert.throws(() => parsePatchObject({ freq: true }));
  assert.throws(() => parsePatchObject({ sine_coef: { '1': '' } }));

  // Null optional fields are accepted and default cleanly
  const nulls = parsePatchObject({
    freq: null,
    duration: null,
    cycles: null,
    dc_offset: null,
    sine_coef: { '1': 0.5, '2': null },
  });
  assert.equal(nulls.freq, null);
  assert.equal(nulls.duration, null);
  assert.equal(nulls.cycles, null);
  assert.equal(nulls.dcOffset, 0.0);
  assert.equal(nulls.sineCoef[0], 0.5);
  assert.equal(nulls.sineCoef[1], 0.0);
});

test('URL hash patch encoding round-trips cleanly', () => {
  const parsed = parsePatchObject(fixtures.shared_patch);
  const hash = encodePatchToHash(parsed);
  assert.ok(hash.startsWith('#patch='));

  const decoded = decodePatchFromHash(hash);
  assert.equal(decoded.freq, parsed.freq);
  assert.equal(decoded.duration, parsed.duration);
  assert.equal(decoded.cycles, parsed.cycles);
  assert.equal(decoded.dcOffset, parsed.dcOffset);
  for (let i = 0; i < NUM_HARMONICS; i++) {
    assert.ok(Math.abs(decoded.sineCoef[i] - parsed.sineCoef[i]) < 1e-6);
    assert.ok(Math.abs(decoded.cosCoef[i] - parsed.cosCoef[i]) < 1e-6);
  }
});

test('encodeWavBlob produces valid 16-bit mono PCM WAV header and payload', async () => {
  const { sine, cos } = computePresetCoefficients('sine', 1);
  const sr = 44100;
  const samples = synthesizeOfflineBuffer(440.0, 0.05, 0.5, sine, cos, sr);
  const blob = encodeWavBlob(samples, sr);
  const ab = await blob.arrayBuffer();
  const view = new DataView(ab);

  const str = (off, len) =>
    String.fromCharCode(...new Uint8Array(ab, off, len));

  assert.equal(str(0, 4), 'RIFF');
  assert.equal(str(8, 4), 'WAVE');
  assert.equal(str(12, 4), 'fmt ');
  assert.equal(view.getUint16(20, true), 1); // PCM
  assert.equal(view.getUint16(22, true), 1); // Mono
  assert.equal(view.getUint32(24, true), sr);
  assert.equal(view.getUint16(34, true), 16); // 16-bit
  assert.equal(str(36, 4), 'data');
  assert.equal(view.getUint32(40, true), samples.length * 2);
  assert.equal(ab.byteLength, 44 + samples.length * 2);
});
