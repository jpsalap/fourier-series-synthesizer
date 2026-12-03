/**
 * Real-time 60 FPS Canvas 2D Fourier Epicycles animator.
 * Visualizes aₙ cos(nθ) + bₙ sin(nθ) = rₙ sin(nθ + φₙ) as rotating phasors
 * projecting horizontally onto the synthesized time-domain waveform.
 */

import { ACTIVE_EPS, NUM_HARMONICS, clamp } from './dsp.js';
import { COLORS } from './plots.js';

const FONT_MONO = "'SF Mono', 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace";
const FONT_UI = "-apple-system, BlinkMacSystemFont, 'SF Pro Text', 'Inter', 'Segoe UI', sans-serif";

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

export class EpicycleCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');

    this._sine = new Float64Array(NUM_HARMONICS);
    this._cos = new Float64Array(NUM_HARMONICS);
    this._dcOffset = 0.0;
    this._cycles = 2;
    this._phasors = [];
    this._totalActive = 0;

    this._theta = 0.0;
    this._speed = 1.0; // cycles per ~4 seconds at 1.0x
    this._maxCircles = 20;
    this._paused = false;
    this._visible = false;
    this._rafId = null;
    this._lastTime = null;

    this._ro = new ResizeObserver(() => this.render());
    this._ro.observe(canvas);
  }

  setHarmonics(sineCoef, cosCoef, dcOffset = 0.0, cycles = this._cycles) {
    this._sine.set(sineCoef);
    this._cos.set(cosCoef);
    this._dcOffset = dcOffset;
    this._cycles = clamp(Math.round(cycles || 2), 1, 6);
    this._rebuildPhasors();
    this.render();
  }

  setSpeed(speed) {
    this._speed = clamp(speed, 0.1, 4.0);
  }

  setMaxCircles(count) {
    this._maxCircles = clamp(Math.round(count), 1, 50);
    this._rebuildPhasors();
    this.render();
  }

  setPaused(paused) {
    this._paused = Boolean(paused);
    if (this._paused) {
      this._stopLoop();
      this.render();
    } else if (this._visible) {
      this._startLoop();
    }
  }

  get isPaused() {
    return this._paused;
  }

  setVisible(visible) {
    this._visible = Boolean(visible);
    if (this._visible && !this._paused) {
      this._startLoop();
    } else {
      this._stopLoop();
    }
    if (this._visible) {
      this.render();
    }
  }

  _rebuildPhasors() {
    const list = [];
    for (let i = 0; i < NUM_HARMONICS; i++) {
      const bn = this._sine[i];
      const an = this._cos[i];
      const radius = Math.hypot(an, bn);
      if (radius > ACTIVE_EPS) {
        list.push({
          n: i + 1,
          radius,
          phi: Math.atan2(an, bn),
          isCosDominant: Math.abs(an) > Math.abs(bn),
        });
      }
    }
    this._totalActive = list.length;
    list.sort((a, b) => b.radius - a.radius);
    this._phasors = list.slice(0, this._maxCircles);
  }

  _startLoop() {
    if (this._rafId !== null) return;
    this._lastTime = performance.now();
    const tick = (now) => {
      if (!this._visible || this._paused) {
        this._rafId = null;
        return;
      }
      const dt = Math.min(0.05, Math.max(0, (now - this._lastTime) / 1000.0));
      this._lastTime = now;
      // 1.0x completes 1 full cycle every 4.2 seconds (pleasant educational speed)
      this._theta = (this._theta + dt * this._speed * ((2.0 * Math.PI) / 4.2)) % (2.0 * Math.PI);
      this.render();
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this._rafId !== null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    this._lastTime = null;
  }

  _evaluateSum(theta) {
    let val = this._dcOffset;
    for (let i = 0; i < this._phasors.length; i++) {
      const p = this._phasors[i];
      val += p.radius * Math.sin(p.n * theta + p.phi);
    }
    return val;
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
    }

    const ctx = this.ctx;
    ctx.save();
    ctx.scale(dpr, dpr);

    // Background card + plot interior
    ctx.fillStyle = COLORS.cardBg;
    ctx.fillRect(0, 0, w, h);

    const pad = 14;
    const innerX = pad;
    const innerY = pad;
    const innerW = Math.max(80, w - pad * 2);
    const innerH = Math.max(80, h - pad * 2);

    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(innerX, innerY, innerW, innerH);

    // Split left (circles) and right (scrolling trace)
    const circleZoneW = Math.max(140, Math.min(innerW * 0.42, innerH * 0.92));
    const cx = innerX + circleZoneW * 0.5;
    const cy = innerY + innerH * 0.5 + 8;
    const traceLeft = innerX + circleZoneW + 18;
    const traceRight = innerX + innerW - 14;
    const traceW = Math.max(60, traceRight - traceLeft);

    // Safe uniform scale so phasor circles never collide with trace or top HUD
    let sumRadii = 0.0;
    let highestN = 1;
    for (const p of this._phasors) {
      sumRadii += p.radius;
      if (p.n > highestN) highestN = p.n;
    }
    const maxExtent = Math.max(1.15, sumRadii + Math.abs(this._dcOffset));
    const maxVertR = Math.max(30, innerH * 0.42 - 14);
    const maxHorizR = Math.max(30, circleZoneW * 0.44);
    const scale = Math.min(maxVertR, maxHorizR) / maxExtent;

    // Subtle gridlines inside trace region (2 vertical divisions per cycle)
    ctx.strokeStyle = COLORS.grid;
    ctx.lineWidth = 1;
    ctx.setLineDash([]);
    const numGridCols = this._cycles * 2;
    for (let k = 0; k <= numGridCols; k++) {
      const gx = traceLeft + (traceW * k) / numGridCols;
      ctx.beginPath();
      ctx.moveTo(Math.round(gx) + 0.5, innerY + 34);
      ctx.lineTo(Math.round(gx) + 0.5, innerY + innerH - 12);
      ctx.stroke();
    }

    // Zero baseline across both regions
    ctx.strokeStyle = COLORS.zero;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(innerX + 12, Math.round(cy) + 0.5);
    ctx.lineTo(traceRight, Math.round(cy) + 0.5);
    ctx.stroke();

    // Vertical center axis for circle origin
    ctx.beginPath();
    ctx.moveTo(Math.round(cx) + 0.5, innerY + 36);
    ctx.lineTo(Math.round(cx) + 0.5, innerY + innerH - 12);
    ctx.stroke();
    ctx.setLineDash([]);

    // Vertical divider between circles & waveform trace
    ctx.strokeStyle = COLORS.spine;
    ctx.beginPath();
    ctx.moveTo(Math.round(traceLeft) + 0.5, innerY + 34);
    ctx.lineTo(Math.round(traceLeft) + 0.5, innerY + innerH - 12);
    ctx.stroke();

    // Walk rotating phasor chain (starting at DC offset along Y)
    let x = cx;
    let y = cy - this._dcOffset * scale;

    if (Math.abs(this._dcOffset) > ACTIVE_EPS) {
      ctx.strokeStyle = 'rgba(139, 148, 158, 0.55)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x, y);
      ctx.stroke();
    }

    for (let i = 0; i < this._phasors.length; i++) {
      const p = this._phasors[i];
      const rPx = p.radius * scale;
      const angle = p.n * this._theta + p.phi;
      const nx = x + rPx * Math.cos(angle);
      const ny = y - rPx * Math.sin(angle);

      const baseColor = p.isCosDominant ? 'rgba(167, 139, 250, 0.34)' : 'rgba(56, 189, 248, 0.34)';
      const armColor = p.isCosDominant ? 'rgba(167, 139, 250, 0.88)' : 'rgba(56, 189, 248, 0.88)';

      // Circle
      if (rPx >= 1.2) {
        ctx.strokeStyle = baseColor;
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        ctx.arc(x, y, rPx, 0, Math.PI * 2);
        ctx.stroke();
      }

      // Radius arm
      ctx.strokeStyle = armColor;
      ctx.lineWidth = i === 0 ? 1.8 : 1.3;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(nx, ny);
      ctx.stroke();

      // Joint dot
      ctx.fillStyle = COLORS.text;
      ctx.beginPath();
      ctx.arc(nx, ny, i === this._phasors.length - 1 ? 3.5 : 1.8, 0, Math.PI * 2);
      ctx.fill();

      x = nx;
      y = ny;
    }

    // Amber dashed projection tether from phasor tip to waveform leading point
    ctx.save();
    ctx.strokeStyle = COLORS.amber;
    ctx.lineWidth = 1.35;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(traceLeft, y);
    ctx.stroke();
    ctx.restore();

    // Alias-free waveform trace matching the active Cycles setting (1–6 cycles)
    const spanRad = 2.0 * Math.PI * this._cycles;
    const numPoints = Math.min(2400, Math.max(360, this._cycles * highestN * 20));
    ctx.save();
    ctx.beginPath();
    ctx.rect(traceLeft, innerY, traceW, innerH);
    ctx.clip();

    if (this._phasors.length > 0 || Math.abs(this._dcOffset) > ACTIVE_EPS) {
      ctx.beginPath();
      for (let k = 0; k <= numPoints; k++) {
        const frac = k / numPoints;
        const px = traceLeft + frac * traceW;
        const sampleTheta = this._theta - frac * spanRad;
        const val = this._evaluateSum(sampleTheta);
        const py = cy - val * scale;
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = COLORS.cyanGlow;
      ctx.lineWidth = 5.0;
      ctx.lineJoin = 'round';
      ctx.stroke();

      ctx.strokeStyle = COLORS.cyan;
      ctx.lineWidth = 2.0;
      ctx.stroke();
    }
    ctx.restore();

    // Glowing leading-edge dot on waveform
    ctx.fillStyle = COLORS.amber;
    ctx.beginPath();
    ctx.arc(traceLeft, y, 4.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = COLORS.bg;
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // Empty state prompt
    if (this._phasors.length === 0 && Math.abs(this._dcOffset) <= ACTIVE_EPS) {
      ctx.fillStyle = COLORS.muted;
      ctx.font = `500 12px ${FONT_UI}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('Raise any harmonic fader or select a preset to animate epicycles', innerX + innerW * 0.5, cy);
    }

    // Top-left HUD pill
    const deg = Math.round(((this._theta * 180) / Math.PI) % 360);
    const circleNote =
      this._totalActive > this._phasors.length
        ? `${this._phasors.length}/${this._totalActive} circles`
        : `${this._phasors.length} ${this._phasors.length === 1 ? 'circle' : 'circles'}`;
    const hudText = `Epicycles · ${circleNote} · θ = ${String(deg).padStart(3, ' ')}° · ${this._speed.toFixed(1)}x${this._paused ? ' · PAUSED' : ''}`;

    ctx.font = `600 10.5px ${FONT_MONO}`;
    const hudW = ctx.measureText(hudText).width + 18;
    const hudH = 22;
    const hudX = innerX + 10;
    const hudY = innerY + 9;
    drawRoundedRect(ctx, hudX, hudY, hudW, hudH, 6);
    ctx.fillStyle = COLORS.hudBg;
    ctx.fill();
    ctx.strokeStyle = COLORS.spine;
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.fillStyle = this._paused ? COLORS.amber : COLORS.text;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(hudText, hudX + 9, hudY + hudH * 0.5 + 0.5);

    // Outer plot border
    ctx.strokeStyle = COLORS.spine;
    ctx.lineWidth = 1;
    ctx.strokeRect(innerX + 0.5, innerY + 0.5, innerW - 1, innerH - 1);

    ctx.restore();
  }
}
