/**
 * Interactive 2-octave playable Canvas piano strip (C2–C7) with click-drag
 * glissando, touch support, polyphonic key highlighting, and QWERTY hints.
 */

import { clamp, midiToFreq, midiToName } from './dsp.js';
import { COLORS } from './plots.js';

export const MIN_BASE_OCTAVE = 2;
export const MAX_BASE_OCTAVE = 5;

/** QWERTY key -> semitone offset from base C (covers C to next C). */
export const QWERTY_SEMITONE_MAP = {
  a: 0,
  w: 1,
  s: 2,
  e: 3,
  d: 4,
  f: 5,
  t: 6,
  g: 7,
  y: 8,
  h: 9,
  u: 10,
  j: 11,
  k: 12,
};

const SEMITONE_TO_QWERTY = Object.fromEntries(
  Object.entries(QWERTY_SEMITONE_MAP).map(([k, v]) => [v, k.toUpperCase()])
);

const BLACK_OFFSETS = new Set([1, 3, 6, 8, 10]);
const FONT_UI = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Segoe UI', sans-serif";
const FONT_MONO = "'SF Mono', 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace";

export class PianoCanvas {
  constructor(canvas, { onNoteOn, onNoteOff } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.onNoteOn = onNoteOn || (() => {});
    this.onNoteOff = onNoteOff || (() => {});

    this.baseOctave = 4; // Displays C4–C6 by default
    this._activeNotes = new Set();
    /** @type {Map<number, number>} pointerId -> currently pressed MIDI note */
    this._pointerNotes = new Map();
    this._whiteKeys = [];
    this._blackKeys = [];

    this._ro = new ResizeObserver(() => {
      this._layoutKeys();
      this.render();
    });
    this._ro.observe(canvas);

    canvas.addEventListener('pointerdown', (e) => this._onPointerDown(e));
    canvas.addEventListener('pointermove', (e) => this._onPointerMove(e));
    canvas.addEventListener('pointerup', (e) => this._onPointerUp(e));
    canvas.addEventListener('pointercancel', (e) => this._onPointerUp(e));
    canvas.addEventListener('lostpointercapture', (e) => this._onPointerUp(e));
  }

  get baseMidi() {
    return (this.baseOctave + 1) * 12; // C4 = 60
  }

  get rangeLabel() {
    return `C${this.baseOctave} – C${this.baseOctave + 2}`;
  }

  setBaseOctave(oct) {
    const next = clamp(Math.round(oct), MIN_BASE_OCTAVE, MAX_BASE_OCTAVE);
    if (next === this.baseOctave) return false;
    this.releaseAllPointerNotes();
    this.baseOctave = next;
    this._layoutKeys();
    this.render();
    return true;
  }

  setNoteActive(midi, active) {
    if (active) this._activeNotes.add(midi);
    else this._activeNotes.delete(midi);
    this.render();
  }

  clearActiveNotes() {
    this._activeNotes.clear();
    this._pointerNotes.clear();
    this.render();
  }

  releaseAllPointerNotes() {
    for (const [, midi] of this._pointerNotes.entries()) {
      this._activeNotes.delete(midi);
      this.onNoteOff(midi);
    }
    this._pointerNotes.clear();
    this.render();
  }

  _layoutKeys() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(1, rect.width);
    const h = Math.max(1, rect.height);
    const base = this.baseMidi;

    // 2 octaves + top C = 25 semitones (15 white keys, 10 black keys)
    const whiteList = [];
    for (let semi = 0; semi <= 24; semi++) {
      if (!BLACK_OFFSETS.has(semi % 12)) {
        whiteList.push(semi);
      }
    }

    const whiteW = w / whiteList.length;
    const blackW = whiteW * 0.62;
    const blackH = h * 0.61;

    this._whiteKeys = whiteList.map((semi, idx) => ({
      midi: base + semi,
      semi,
      x: idx * whiteW,
      y: 0,
      w: whiteW,
      h,
      label: semi % 12 === 0 ? midiToName(base + semi) : '',
      qwerty: SEMITONE_TO_QWERTY[semi] || '',
    }));

    const whitePosBySemi = new Map();
    this._whiteKeys.forEach((wk) => whitePosBySemi.set(wk.semi, wk));

    this._blackKeys = [];
    for (let semi = 0; semi < 24; semi++) {
      if (!BLACK_OFFSETS.has(semi % 12)) continue;
      const leftWhite = whitePosBySemi.get(semi - 1);
      if (!leftWhite) continue;
      this._blackKeys.push({
        midi: base + semi,
        semi,
        x: leftWhite.x + whiteW - blackW * 0.5,
        y: 0,
        w: blackW,
        h: blackH,
        qwerty: SEMITONE_TO_QWERTY[semi] || '',
      });
    }
  }

  _hitTest(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    if (x < 0 || x > rect.width || y < 0 || y > rect.height) return null;

    // Black keys sit on top
    for (const bk of this._blackKeys) {
      if (x >= bk.x && x <= bk.x + bk.w && y >= bk.y && y <= bk.y + bk.h) {
        return bk.midi;
      }
    }
    for (const wk of this._whiteKeys) {
      if (x >= wk.x && x <= wk.x + wk.w && y >= wk.y && y <= wk.y + wk.h) {
        return wk.midi;
      }
    }
    return null;
  }

  _onPointerDown(e) {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    e.preventDefault();
    try {
      this.canvas.setPointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer cannot be captured
    }
    const midi = this._hitTest(e.clientX, e.clientY);
    if (midi !== null) {
      this._pointerNotes.set(e.pointerId, midi);
      this._activeNotes.add(midi);
      this.onNoteOn(midi, midiToFreq(midi), midiToName(midi));
      this.render();
    }
  }

  _onPointerMove(e) {
    if (!this._pointerNotes.has(e.pointerId)) return;
    const prevMidi = this._pointerNotes.get(e.pointerId);
    const nextMidi = this._hitTest(e.clientX, e.clientY);
    if (nextMidi === prevMidi) return;

    if (prevMidi !== null && prevMidi !== undefined) {
      this._pointerNotes.delete(e.pointerId);
      if (!Array.from(this._pointerNotes.values()).includes(prevMidi)) {
        this._activeNotes.delete(prevMidi);
        this.onNoteOff(prevMidi);
      }
    }
    if (nextMidi !== null) {
      this._pointerNotes.set(e.pointerId, nextMidi);
      this._activeNotes.add(nextMidi);
      this.onNoteOn(nextMidi, midiToFreq(nextMidi), midiToName(nextMidi));
    }
    this.render();
  }

  _onPointerUp(e) {
    const midi = this._pointerNotes.get(e.pointerId);
    if (midi === undefined) return;
    this._pointerNotes.delete(e.pointerId);
    if (!Array.from(this._pointerNotes.values()).includes(midi)) {
      this._activeNotes.delete(midi);
      this.onNoteOff(midi);
    }
    this.render();
  }

  render() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(rect.width));
    const h = Math.max(1, Math.round(rect.height));
    const pxW = Math.round(w * dpr);
    const pxH = Math.round(h * dpr);
    if (this.canvas.width !== pxW || this.canvas.height !== pxH) {
      this.canvas.width = pxW;
      this.canvas.height = pxH;
      this._layoutKeys();
    } else if (this._whiteKeys.length === 0) {
      this._layoutKeys();
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = COLORS.bg;
    ctx.fillRect(0, 0, w, h);

    // Draw white keys
    for (const wk of this._whiteKeys) {
      const active = this._activeNotes.has(wk.midi);
      const grad = ctx.createLinearGradient(0, wk.y, 0, wk.y + wk.h);
      if (active) {
        grad.addColorStop(0, '#7dd3fc');
        grad.addColorStop(1, '#38bdf8');
      } else {
        grad.addColorStop(0, '#dce3ec');
        grad.addColorStop(0.15, '#eef2f6');
        grad.addColorStop(1, '#d3dce6');
      }
      ctx.fillStyle = grad;
      ctx.fillRect(wk.x + 0.5, wk.y, wk.w - 1, wk.h - 1);

      ctx.strokeStyle = active ? '#0284c7' : '#30363d';
      ctx.lineWidth = 1;
      ctx.strokeRect(wk.x + 0.5, wk.y + 0.5, wk.w - 1, wk.h - 1.5);

      // Octave C label
      if (wk.label) {
        ctx.fillStyle = active ? '#082f49' : '#475569';
        ctx.font = `700 10px ${FONT_UI}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(wk.label, wk.x + wk.w * 0.5, wk.h - 4);
      }

      // QWERTY hint
      if (wk.qwerty) {
        ctx.fillStyle = active ? '#082f49' : '#64748b';
        ctx.font = `600 9.5px ${FONT_MONO}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(wk.qwerty, wk.x + wk.w * 0.5, wk.h - (wk.label ? 17 : 6));
      }
    }

    // Draw black keys
    for (const bk of this._blackKeys) {
      const active = this._activeNotes.has(bk.midi);
      const grad = ctx.createLinearGradient(0, bk.y, 0, bk.y + bk.h);
      if (active) {
        grad.addColorStop(0, '#c4b5fd');
        grad.addColorStop(1, '#8b5cf6');
      } else {
        grad.addColorStop(0, '#262c36');
        grad.addColorStop(0.85, '#11161d');
        grad.addColorStop(1, '#0b0f14');
      }
      ctx.fillStyle = grad;

      const r = 3;
      ctx.beginPath();
      ctx.moveTo(bk.x, bk.y);
      ctx.lineTo(bk.x + bk.w, bk.y);
      ctx.lineTo(bk.x + bk.w, bk.y + bk.h - r);
      ctx.quadraticCurveTo(bk.x + bk.w, bk.y + bk.h, bk.x + bk.w - r, bk.y + bk.h);
      ctx.lineTo(bk.x + r, bk.y + bk.h);
      ctx.quadraticCurveTo(bk.x, bk.y + bk.h, bk.x, bk.y + bk.h - r);
      ctx.closePath();
      ctx.fill();

      ctx.strokeStyle = active ? '#a78bfa' : '#090c10';
      ctx.lineWidth = 1;
      ctx.stroke();

      if (bk.qwerty) {
        ctx.fillStyle = active ? '#1e1b4b' : '#8b949e';
        ctx.font = `600 9px ${FONT_MONO}`;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(bk.qwerty, bk.x + bk.w * 0.5, bk.y + bk.h - 5);
      }
    }

    ctx.restore();
  }
}
