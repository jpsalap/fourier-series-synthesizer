/**
 * High-DPI 60 FPS Canvas 2D waveform and 3-mode harmonic spectrum plots.
 * Matches the desktop PySide6 dark-studio aesthetic pixel-for-pixel.
 */

import { ACTIVE_EPS, NUM_HARMONICS, clamp } from './dsp.js';

export const COLORS = {
  bg: '#0d1117',
  cardBg: '#161b22',
  plotBg: '#0d1117',
  grid: '#21262d',
  spine: '#30363d',
  zero: '#484f58',
  text: '#e6edf3',
  muted: '#8b949e',
  cyan: '#38bdf8',
  cyanGlow: 'rgba(56, 189, 248, 0.24)',
  cyanFill: 'rgba(56, 189, 248, 0.11)',
  violet: '#a78bfa',
  emerald: '#34d399',
  amber: '#fbbf24',
  hudBg: 'rgba(22, 27, 34, 0.90)',
};

const FONT_MONO = "'SF Mono', 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace";
const FONT_UI = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Segoe UI', sans-serif";

function niceStep(range, targetTicks) {
  if (range <= 0 || !Number.isFinite(range)) return 1;
  const rough = range / Math.max(1, targetTicks);
  const exp = Math.floor(Math.log10(rough));
  const mag = Math.pow(10, exp);
  const norm = rough / mag;
  let step;
  if (norm <= 1.2) step = 1;
  else if (norm <= 2.2) step = 2;
  else if (norm <= 5.2) step = 5;
  else step = 10;
  return step * mag;
}

function niceTicks(vmin, vmax, targetTicks = 5) {
  const step = niceStep(vmax - vmin, targetTicks);
  const start = Math.ceil((vmin - 1e-12) / step) * step;
  const ticks = [];
  for (let v = start; v <= vmax + 1e-9; v += step) {
    const clean = Math.abs(v) < step * 1e-6 ? 0 : v;
    ticks.push(clean);
    if (ticks.length > 32) break;
  }
  return { ticks, step };
}

function formatAxisNum(val, step) {
  if (Math.abs(val) < 1e-9) return '0';
  if (step >= 1) return String(Math.round(val));
  const decimals = Math.min(3, Math.max(1, Math.ceil(-Math.log10(step) - 1e-9)));
  return val.toFixed(decimals);
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const radius = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function syncCanvasSize(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width));
  const h = Math.max(1, Math.round(rect.height));
  const pxW = Math.round(w * dpr);
  const pxH = Math.round(h * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  return { w, h, dpr };
}

export class WaveformCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this._tMs = new Float64Array(0);
    this._signal = new Float64Array(0);
    this._ideal = null;
    this._idealLabel = '';
    this._metrics = null;

    this._ro = new ResizeObserver(() => this.render());
    this._ro.observe(canvas);
  }

  setData({ tSeconds, signal, ideal = null, idealLabel = '', metrics = null }) {
    const n = tSeconds.length;
    this._tMs = new Float64Array(n);
    for (let i = 0; i < n; i++) this._tMs[i] = tSeconds[i] * 1000.0;
    this._signal = signal;
    this._ideal = ideal;
    this._idealLabel = idealLabel;
    this._metrics = metrics;
    this.render();
  }

  render() {
    const { w, h, dpr } = syncCanvasSize(this.canvas);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    // Background
    ctx.fillStyle = COLORS.cardBg;
    ctx.fillRect(0, 0, w, h);

    const padLeft = 52;
    const padRight = 16;
    const padTop = 28;
    const padBottom = 32;
    const pw = Math.max(40, w - padLeft - padRight);
    const ph = Math.max(40, h - padTop - padBottom);

    // Plot interior
    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(padLeft, padTop, pw, ph);

    // Header title (left) + inline legend (right)
    ctx.font = `600 11.5px ${FONT_UI}`;
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const waveTitle = w < 460 ? 'Time-Domain Waveform' : 'Synthesized Time-Domain Waveform';
    ctx.fillText(waveTitle, padLeft, 13);

    // Inline legend (right aligned in header strip — zero overlap with waveform)
    let legendX = padLeft + pw;
    ctx.font = `500 10.5px ${FONT_UI}`;
    ctx.textBaseline = 'middle';
    if (this._ideal && this._idealLabel) {
      const label = `Ideal ${this._idealLabel}`;
      const tw = ctx.measureText(label).width;
      legendX -= tw;
      ctx.fillStyle = COLORS.amber;
      ctx.textAlign = 'left';
      ctx.fillText(label, legendX, 13);
      legendX -= 20;
      ctx.save();
      ctx.strokeStyle = COLORS.amber;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(legendX, 13);
      ctx.lineTo(legendX + 15, 13);
      ctx.stroke();
      ctx.restore();
      legendX -= 14;
    }
    const fLabel = 'f(t)';
    const ftw = ctx.measureText(fLabel).width;
    legendX -= ftw;
    ctx.fillStyle = COLORS.cyan;
    ctx.textAlign = 'left';
    ctx.fillText(fLabel, legendX, 13);
    legendX -= 20;
    ctx.strokeStyle = COLORS.cyan;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    ctx.moveTo(legendX, 13);
    ctx.lineTo(legendX + 15, 13);
    ctx.stroke();

    // Compute bounds
    const tMs = this._tMs;
    const sig = this._signal;
    const ideal = this._ideal;
    const n = sig.length;
    const xMin = 0;
    const xMax = n > 0 ? Math.max(1e-6, tMs[n - 1]) : 1.0;

    let yPeak = 1.05;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(sig[i]);
      if (a > yPeak) yPeak = a;
    }
    if (ideal) {
      for (let i = 0; i < ideal.length; i++) {
        const a = Math.abs(ideal[i]);
        if (a > yPeak) yPeak = a;
      }
    }
    const yLim = Math.max(1.15, yPeak * 1.14);
    const yMin = -yLim;
    const yMax = yLim;

    const toX = (xv) => padLeft + ((xv - xMin) / (xMax - xMin)) * pw;
    const toY = (yv) => padTop + (1.0 - (yv - yMin) / (yMax - yMin)) * ph;

    // Gridlines & ticks
    const yTickInfo = niceTicks(yMin, yMax, Math.max(4, Math.min(7, Math.floor(ph / 36))));
    const xTickInfo = niceTicks(xMin, xMax, Math.max(4, Math.min(8, Math.floor(pw / 85))));

    ctx.lineWidth = 1;
    ctx.font = `10px ${FONT_MONO}`;

    // Horizontal grid
    for (const yv of yTickInfo.ticks) {
      const py = Math.round(toY(yv)) + 0.5;
      if (py < padTop - 1 || py > padTop + ph + 1) continue;
      ctx.strokeStyle = yv === 0 ? COLORS.zero : COLORS.grid;
      ctx.setLineDash(yv === 0 ? [4, 4] : []);
      ctx.beginPath();
      ctx.moveTo(padLeft, py);
      ctx.lineTo(padLeft + pw, py);
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.muted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(formatAxisNum(yv, yTickInfo.step), padLeft - 6, py);
    }

    // Vertical grid
    ctx.setLineDash([]);
    for (const xv of xTickInfo.ticks) {
      const px = Math.round(toX(xv)) + 0.5;
      if (px < padLeft - 1 || px > padLeft + pw + 1) continue;
      ctx.strokeStyle = COLORS.grid;
      ctx.beginPath();
      ctx.moveTo(px, padTop);
      ctx.lineTo(px, padTop + ph);
      ctx.stroke();

      ctx.fillStyle = COLORS.muted;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(formatAxisNum(xv, xTickInfo.step), px, padTop + ph + 5);
    }

    // Clip curves to plot interior
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft, padTop, pw, ph);
    ctx.clip();

    if (n > 1) {
      const zeroY = toY(0);

      // Area fill under f(t) to zero line
      ctx.beginPath();
      ctx.moveTo(toX(tMs[0]), zeroY);
      for (let i = 0; i < n; i++) {
        ctx.lineTo(toX(tMs[i]), toY(sig[i]));
      }
      ctx.lineTo(toX(tMs[n - 1]), zeroY);
      ctx.closePath();
      ctx.fillStyle = COLORS.cyanFill;
      ctx.fill();

      // Optional ideal waveform overlay (break across step discontinuities)
      if (ideal && ideal.length === n) {
        const jumpThresh = 0.35 * (yMax - yMin);
        ctx.save();
        ctx.strokeStyle = COLORS.amber;
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        let moved = false;
        for (let i = 0; i < n; i++) {
          const px = toX(tMs[i]);
          const py = toY(ideal[i]);
          if (!moved || (i > 0 && Math.abs(ideal[i] - ideal[i - 1]) > jumpThresh)) {
            ctx.moveTo(px, py);
            moved = true;
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
        ctx.restore();
      }

      // Outer subtle glow for f(t)
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = toX(tMs[i]);
        const py = toY(sig[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = COLORS.cyanGlow;
      ctx.lineWidth = 5.0;
      ctx.lineJoin = 'round';
      ctx.stroke();

      // Main crisp f(t) line
      ctx.strokeStyle = COLORS.cyan;
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }

    // Top-right HUD pill for Ideal convergence metrics
    if (this._metrics && this._ideal) {
      const text = `RMS ${this._metrics.rmsError.toFixed(3)} · ${this._metrics.energyPct.toFixed(1)}% energy`;
      ctx.font = `600 10.5px ${FONT_MONO}`;
      const tw = ctx.measureText(text).width;
      const pillW = tw + 16;
      const pillH = 22;
      const px = padLeft + pw - pillW - 8;
      const py = padTop + 8;

      drawRoundedRect(ctx, px, py, pillW, pillH, 6);
      ctx.fillStyle = COLORS.hudBg;
      ctx.fill();
      ctx.strokeStyle = COLORS.spine;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = COLORS.amber;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, px + pillW * 0.5, py + pillH * 0.5 + 0.5);
    }

    ctx.restore(); // unclip

    // Plot border
    ctx.strokeStyle = COLORS.spine;
    ctx.lineWidth = 1;
    ctx.strokeRect(padLeft + 0.5, padTop + 0.5, pw - 1, ph - 1);

    // Axis titles
    ctx.fillStyle = COLORS.muted;
    ctx.font = `500 10.5px ${FONT_UI}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('Time (ms)', padLeft + pw * 0.5, h - 3);

    ctx.save();
    ctx.translate(13, padTop + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText('Amplitude', 0, 0);
    ctx.restore();

    ctx.restore();
  }
}

export class SpectrumCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this._sine = new Float64Array(NUM_HARMONICS);
    this._cos = new Float64Array(NUM_HARMONICS);
    this._mode = 'signed'; // 'signed' | 'mag_phase' | 'db'
    this._freqHz = 440.0;
    this._hoverN = null;
    this._plotGeom = null;

    this._ro = new ResizeObserver(() => this.render());
    this._ro.observe(canvas);

    canvas.addEventListener('pointermove', (e) => this._onPointerMove(e));
    canvas.addEventListener('pointerleave', () => {
      if (this._hoverN !== null) {
        this._hoverN = null;
        this.render();
      }
    });
  }

  setMode(mode) {
    this._mode = mode;
    this.render();
  }

  setData({ sineCoef, cosCoef, freqHz }) {
    this._sine.set(sineCoef);
    this._cos.set(cosCoef);
    if (Number.isFinite(freqHz)) this._freqHz = freqHz;
    this.render();
  }

  _onPointerMove(e) {
    if (!this._plotGeom) return;
    const rect = this.canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const { padLeft, padTop, pw, ph, maxN } = this._plotGeom;
    if (x < padLeft || x > padLeft + pw || y < padTop || y > padTop + ph) {
      if (this._hoverN !== null) {
        this._hoverN = null;
        this.render();
      }
      return;
    }
    const slotW = pw / maxN;
    const n = clamp(Math.floor((x - padLeft) / slotW) + 1, 1, maxN);
    if (n !== this._hoverN) {
      this._hoverN = n;
      this.render();
    }
  }

  render() {
    const { w, h, dpr } = syncCanvasSize(this.canvas);
    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = COLORS.cardBg;
    ctx.fillRect(0, 0, w, h);

    const isMagPhase = this._mode === 'mag_phase';
    const isDb = this._mode === 'db';

    const padLeft = 52;
    const padRight = isMagPhase ? 46 : 16;
    const padTop = 28;
    const padBottom = 32;
    const pw = Math.max(40, w - padLeft - padRight);
    const ph = Math.max(40, h - padTop - padBottom);

    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(padLeft, padTop, pw, ph);

    // Determine visible harmonic window
    let highestActive = 1;
    for (let i = NUM_HARMONICS - 1; i >= 0; i--) {
      if (Math.abs(this._sine[i]) > ACTIVE_EPS || Math.abs(this._cos[i]) > ACTIVE_EPS) {
        highestActive = i + 1;
        break;
      }
    }
    const maxN = Math.min(NUM_HARMONICS, Math.max(12, highestActive + 1));
    this._plotGeom = { padLeft, padTop, pw, ph, maxN };

    // Header title + inline legend (compact titles on narrow/mobile viewports to prevent overlap)
    const titles = w < 460
      ? {
          signed: 'Spectrum — Signed',
          mag_phase: 'Spectrum — Mag & Phase',
          db: 'Spectrum — Log (dB)',
        }
      : {
          signed: 'Harmonic Spectrum — Signed Coefficients',
          mag_phase: 'Harmonic Spectrum — Magnitude & Phase',
          db: 'Harmonic Spectrum — Log Magnitude (dB)',
        };
    ctx.font = `600 11.5px ${FONT_UI}`;
    ctx.fillStyle = COLORS.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(titles[this._mode] || titles.signed, padLeft, 13);

    this._drawInlineLegend(ctx, padLeft + pw, 13);

    // Y range per mode
    let yMin, yMax, yTicks, yStep, yLabel;
    if (this._mode === 'signed') {
      yMin = -1.1;
      yMax = 1.1;
      yTicks = [-1.0, -0.5, 0.0, 0.5, 1.0];
      yStep = 0.5;
      yLabel = 'Coefficient';
    } else if (isMagPhase) {
      let maxMag = 1.0;
      for (let i = 0; i < maxN; i++) {
        const m = Math.hypot(this._cos[i], this._sine[i]);
        if (m > maxMag) maxMag = m;
      }
      yMin = 0.0;
      yMax = Math.max(1.12, maxMag * 1.14);
      const info = niceTicks(yMin, yMax, 5);
      yTicks = info.ticks;
      yStep = info.step;
      yLabel = 'Magnitude |cₙ|';
    } else {
      // db
      yMin = -60.0;
      yMax = 6.0;
      yTicks = [-60, -45, -30, -15, 0];
      yStep = 15;
      yLabel = 'Level (dB)';
    }

    const toY = (yv) => padTop + (1.0 - (yv - yMin) / (yMax - yMin)) * ph;
    const slotW = pw / maxN;
    const toCenterX = (n) => padLeft + (n - 0.5) * slotW;

    // Horizontal gridlines & left Y ticks
    ctx.lineWidth = 1;
    ctx.font = `10px ${FONT_MONO}`;
    for (const yv of yTicks) {
      const py = Math.round(toY(yv)) + 0.5;
      if (py < padTop - 1 || py > padTop + ph + 1) continue;
      const isZero = Math.abs(yv) < 1e-9;
      ctx.strokeStyle = isZero ? COLORS.zero : COLORS.grid;
      ctx.setLineDash(isZero ? [4, 4] : []);
      ctx.beginPath();
      ctx.moveTo(padLeft, py);
      ctx.lineTo(padLeft + pw, py);
      ctx.stroke();

      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.muted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(isDb ? `${Math.round(yv)}` : formatAxisNum(yv, yStep), padLeft - 6, py);
    }

    // Right-side phase axis for Mag & Phase (padded to [-1.12π, 1.12π] so ±π dots clear borders)
    const phaseLim = Math.PI * 1.12;
    const toPhaseY = (phi) => padTop + (1.0 - (phi + phaseLim) / (2.0 * phaseLim)) * ph;

    if (isMagPhase) {
      const phaseTicks = [
        { val: -Math.PI, label: '-π' },
        { val: -Math.PI / 2, label: '-π/2' },
        { val: 0, label: '0' },
        { val: Math.PI / 2, label: 'π/2' },
        { val: Math.PI, label: 'π' },
      ];
      ctx.fillStyle = COLORS.amber;
      ctx.font = `10px ${FONT_MONO}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      for (const pt of phaseTicks) {
        const py = toPhaseY(pt.val);
        ctx.fillText(pt.label, padLeft + pw + 6, py);
      }

      ctx.save();
      ctx.translate(w - 9, padTop + ph * 0.5);
      ctx.rotate(Math.PI / 2);
      ctx.fillStyle = COLORS.amber;
      ctx.font = `500 10px ${FONT_UI}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText('Phase (rad)', 0, 0);
      ctx.restore();
    }

    // X ticks (integer harmonics, skipping the final edge tick if too close to the previous step)
    const xStep = Math.max(1, Math.ceil(maxN / Math.max(4, Math.floor(pw / 44))));
    ctx.setLineDash([]);
    ctx.font = `10px ${FONT_MONO}`;
    let lastTickN = -Infinity;
    for (let n = 1; n <= maxN; n++) {
      const isStep = n === 1 || n % xStep === 0;
      const isEnd = n === maxN && n - lastTickN >= Math.max(2, Math.ceil(xStep * 0.6));
      if (isStep || isEnd) {
        if (n > 1 && n - lastTickN < Math.max(1, Math.floor(xStep * 0.5))) continue;
        lastTickN = n;
        const px = toCenterX(n);
        ctx.strokeStyle = COLORS.grid;
        ctx.beginPath();
        ctx.moveTo(Math.round(px) + 0.5, padTop);
        ctx.lineTo(Math.round(px) + 0.5, padTop + ph);
        ctx.stroke();

        ctx.fillStyle = COLORS.muted;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText(String(n), px, padTop + ph + 5);
      }
    }

    // Hover column highlight
    if (this._hoverN !== null && this._hoverN >= 1 && this._hoverN <= maxN) {
      const hx = padLeft + (this._hoverN - 1) * slotW;
      ctx.fillStyle = 'rgba(230, 237, 243, 0.05)';
      ctx.fillRect(hx, padTop, slotW, ph);
    }

    // Clip bars to interior
    ctx.save();
    ctx.beginPath();
    ctx.rect(padLeft, padTop, pw, ph);
    ctx.clip();

    if (this._mode === 'signed') {
      const zeroY = toY(0);
      const barW = Math.max(2, Math.min(14, slotW * 0.36));
      for (let i = 0; i < maxN; i++) {
        const cx = toCenterX(i + 1);
        const bn = this._sine[i];
        const an = this._cos[i];
        if (Math.abs(bn) > ACTIVE_EPS) {
          const yVal = toY(bn);
          ctx.fillStyle = COLORS.cyan;
          ctx.fillRect(cx - barW - 0.5, Math.min(yVal, zeroY), barW, Math.max(1.5, Math.abs(zeroY - yVal)));
        }
        if (Math.abs(an) > ACTIVE_EPS) {
          const yVal = toY(an);
          ctx.fillStyle = COLORS.violet;
          ctx.fillRect(cx + 0.5, Math.min(yVal, zeroY), barW, Math.max(1.5, Math.abs(zeroY - yVal)));
        }
      }
    } else if (isMagPhase) {
      const baseY = toY(0);
      const barW = Math.max(3, Math.min(20, slotW * 0.56));
      for (let i = 0; i < maxN; i++) {
        const bn = this._sine[i];
        const an = this._cos[i];
        const mag = Math.hypot(an, bn);
        if (mag <= ACTIVE_EPS) continue;

        const cx = toCenterX(i + 1);
        const yVal = toY(mag);
        ctx.fillStyle = 'rgba(52, 211, 153, 0.84)';
        ctx.fillRect(cx - barW * 0.5, yVal, barW, Math.max(1.5, baseY - yVal));

        // Standard cosine-reference Fourier phase: c_n cos(n*w*t + phi_n) => phi_n = atan2(-b_n, a_n)
        const phi = Math.atan2(-bn, an);
        const py = toPhaseY(phi);
        ctx.fillStyle = COLORS.amber;
        ctx.beginPath();
        ctx.arc(cx, py, Math.min(4.2, Math.max(2.6, slotW * 0.14)), 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = COLORS.bg;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    } else {
      // Log dB
      const baseY = padTop + ph;
      const barW = Math.max(3, Math.min(20, slotW * 0.58));
      for (let i = 0; i < maxN; i++) {
        const mag = Math.hypot(this._cos[i], this._sine[i]);
        if (mag <= ACTIVE_EPS) continue;
        const db = clamp(20.0 * Math.log10(mag), -60.0, 6.0);
        const cx = toCenterX(i + 1);
        const yVal = toY(db);
        ctx.fillStyle = COLORS.cyan;
        ctx.fillRect(cx - barW * 0.5, yVal, barW, Math.max(1.5, baseY - yVal));
      }
    }

    // Hover inspection tooltip pill
    if (this._hoverN !== null && this._hoverN >= 1 && this._hoverN <= maxN) {
      const idx = this._hoverN - 1;
      const bn = this._sine[idx];
      const an = this._cos[idx];
      const mag = Math.hypot(an, bn);
      const freq = this._hoverN * this._freqHz;
      const freqStr = freq >= 1000 ? `${(freq / 1000).toFixed(2)} kHz` : `${freq.toFixed(1)} Hz`;
      let detail;
      if (this._mode === 'signed') {
        detail = `n=${this._hoverN} (${freqStr}) · b=${bn.toFixed(3)} · a=${an.toFixed(3)}`;
      } else if (isMagPhase) {
        const deg = mag > ACTIVE_EPS ? `${((Math.atan2(-bn, an) * 180) / Math.PI).toFixed(0)}°` : '—';
        detail = `n=${this._hoverN} (${freqStr}) · |c|=${mag.toFixed(3)} · φ=${deg}`;
      } else {
        const dbStr = mag > ACTIVE_EPS ? `${(20 * Math.log10(mag)).toFixed(1)} dB` : '-∞ dB';
        detail = `n=${this._hoverN} (${freqStr}) · ${dbStr}`;
      }

      ctx.font = `500 10.5px ${FONT_MONO}`;
      const tw = ctx.measureText(detail).width;
      const pillW = tw + 16;
      const pillH = 22;
      const px = padLeft + pw - pillW - 8;
      const py = padTop + 8;

      drawRoundedRect(ctx, px, py, pillW, pillH, 6);
      ctx.fillStyle = COLORS.hudBg;
      ctx.fill();
      ctx.strokeStyle = COLORS.spine;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = COLORS.text;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(detail, px + pillW * 0.5, py + pillH * 0.5 + 0.5);
    }

    ctx.restore(); // unclip

    // Border
    ctx.strokeStyle = COLORS.spine;
    ctx.lineWidth = 1;
    ctx.strokeRect(padLeft + 0.5, padTop + 0.5, pw - 1, ph - 1);

    // Axis titles
    ctx.fillStyle = COLORS.muted;
    ctx.font = `500 10.5px ${FONT_UI}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText('Harmonic Index (n)', padLeft + pw * 0.5, h - 3);

    ctx.save();
    ctx.translate(13, padTop + ph * 0.5);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    ctx.restore();
  }

  _drawInlineLegend(ctx, rightEdge, y) {
    ctx.font = `500 10.5px ${FONT_UI}`;
    ctx.textBaseline = 'middle';
    let rx = rightEdge;

    if (this._mode === 'signed') {
      const items = [
        { label: 'aₙ (cos)', color: COLORS.violet },
        { label: 'bₙ (sin)', color: COLORS.cyan },
      ];
      for (const item of items) {
        const tw = ctx.measureText(item.label).width;
        rx -= tw;
        ctx.fillStyle = item.color;
        ctx.textAlign = 'left';
        ctx.fillText(item.label, rx, y);
        rx -= 13;
        ctx.fillStyle = item.color;
        ctx.fillRect(rx, y - 4, 9, 8);
        rx -= 12;
      }
    } else if (this._mode === 'mag_phase') {
      const pLabel = 'φₙ (phase)';
      const ptw = ctx.measureText(pLabel).width;
      rx -= ptw;
      ctx.fillStyle = COLORS.amber;
      ctx.textAlign = 'left';
      ctx.fillText(pLabel, rx, y);
      rx -= 12;
      ctx.beginPath();
      ctx.arc(rx + 4, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
      rx -= 14;

      const mLabel = '|cₙ|';
      const mtw = ctx.measureText(mLabel).width;
      rx -= mtw;
      ctx.fillStyle = COLORS.emerald;
      ctx.fillText(mLabel, rx, y);
      rx -= 13;
      ctx.fillRect(rx, y - 4, 9, 8);
    } else {
      const dLabel = '20 log₁₀|cₙ|';
      const dtw = ctx.measureText(dLabel).width;
      rx -= dtw;
      ctx.fillStyle = COLORS.cyan;
      ctx.textAlign = 'left';
      ctx.fillText(dLabel, rx, y);
      rx -= 13;
      ctx.fillRect(rx, y - 4, 9, 8);
    }
  }
}
