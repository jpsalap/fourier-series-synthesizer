/**
 * Desktop-compatible JSON patch persistence, 16-bit PCM WAV encoding,
 * and URL hash encoding (#patch=...) for zero-server link sharing.
 */

import { ACTIVE_EPS, MAX_FREQ_HZ, MIN_FREQ_HZ, NUM_HARMONICS, clamp } from './dsp.js';

export function buildPatchObject({ freq, duration, cycles, dcOffset, sineCoef, cosCoef }) {
  const sineMap = {};
  const cosMap = {};
  for (let i = 0; i < NUM_HARMONICS; i++) {
    if (Math.abs(sineCoef[i]) > ACTIVE_EPS) {
      sineMap[String(i + 1)] = Number(sineCoef[i].toFixed(6));
    }
    if (Math.abs(cosCoef[i]) > ACTIVE_EPS) {
      cosMap[String(i + 1)] = Number(cosCoef[i].toFixed(6));
    }
  }
  return {
    version: 1,
    freq: Number(freq),
    duration: Number(duration),
    cycles: Math.round(cycles),
    dc_offset: Number(dcOffset.toFixed(6)),
    sine_coef: sineMap,
    cos_coef: cosMap,
  };
}

function finiteNumber(raw, name) {
  if (typeof raw === 'boolean' || raw === null || raw === '') {
    throw new Error(`Invalid numeric value for '${name}'.`);
  }
  const val = Number(raw);
  if (!Number.isFinite(val)) {
    throw new Error(`Non-finite numeric value for '${name}'.`);
  }
  return val;
}

export function parsePatchObject(data) {
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error('Invalid patch format: expected a JSON object.');
  }

  const sineCoef = new Float64Array(NUM_HARMONICS);
  const cosCoef = new Float64Array(NUM_HARMONICS);

  const fill = (target, raw, fieldName) => {
    if (!raw) return;
    if (Array.isArray(raw)) {
      const len = Math.min(NUM_HARMONICS, raw.length);
      for (let i = 0; i < len; i++) {
        if (raw[i] == null) continue;
        target[i] = clamp(finiteNumber(raw[i], `${fieldName}[${i}]`), -1.0, 1.0);
      }
    } else if (typeof raw === 'object') {
      for (const [k, v] of Object.entries(raw)) {
        if (v == null) continue;
        const n = parseInt(k, 10);
        if (n >= 1 && n <= NUM_HARMONICS) {
          target[n - 1] = clamp(finiteNumber(v, `${fieldName}[${k}]`), -1.0, 1.0);
        }
      }
    }
  };

  fill(sineCoef, data.sine_coef, 'sine_coef');
  fill(cosCoef, data.cos_coef, 'cos_coef');

  return {
    sineCoef,
    cosCoef,
    freq: data.freq != null ? clamp(finiteNumber(data.freq, 'freq'), MIN_FREQ_HZ, MAX_FREQ_HZ) : null,
    duration: data.duration != null ? clamp(finiteNumber(data.duration, 'duration'), 0.2, 10.0) : null,
    cycles: data.cycles != null ? clamp(Math.round(finiteNumber(data.cycles, 'cycles')), 1, 6) : null,
    dcOffset: data.dc_offset != null ? clamp(finiteNumber(data.dc_offset, 'dc_offset'), -1.0, 1.0) : 0.0,
  };
}

export function encodeWavBlob(floatSamples, sampleRate) {
  const numSamples = floatSamples.length;
  const dataSize = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true);  // PCM format
  view.setUint16(22, 1, true);  // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // Byte rate
  view.setUint16(32, 2, true);  // Block align
  view.setUint16(34, 16, true); // Bits per sample
  writeStr(36, 'data');
  view.setUint32(40, dataSize, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = clamp(Math.round(floatSamples[i] * 32767.0), -32768, 32767);
    view.setInt16(offset, s, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function encodePatchToHash(state) {
  const obj = buildPatchObject(state);
  const json = JSON.stringify(obj);
  const bytes = new TextEncoder().encode(json);
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  const b64 = btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  return `#patch=${b64}`;
}

export function decodePatchFromHash(hash) {
  if (!hash || !hash.startsWith('#patch=')) return null;
  const raw = hash.slice('#patch='.length).replace(/-/g, '+').replace(/_/g, '/');
  const padded = raw + '='.repeat((4 - (raw.length % 4)) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const json = new TextDecoder().decode(bytes);
  return parsePatchObject(JSON.parse(json));
}
