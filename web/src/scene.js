// A small 3D painter on a 2D canvas: enough for boxes, tubes, lines and labels.
'use strict';
const css = name => {
  const probe = css.probe ||= document.body.appendChild(Object.assign(document.createElement('i'), { hidden: true }));
  probe.style.color = `var(${name})`;
  return getComputedStyle(probe).color;
};
const rgba = (color, alpha) => {
  const n = color.match(/[\d.]+/g).map(Number);
  const s = color.startsWith('color(') ? 255 : 1;
  return `rgba(${n[0] * s},${n[1] * s},${n[2] * s},${alpha})`;
};
const fitCanvas = canvas => {
  const r = devicePixelRatio || 1, w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) {
    canvas.width = Math.round(w * r); canvas.height = Math.round(h * r);
  }
  const g = canvas.getContext('2d');
  g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, w, h);
  return [g, w, h];
};

class Scene {
  constructor(canvas, view, redraw) {
    Object.assign(this, { canvas, view, items: [] });
    let last = null;
    canvas.addEventListener('pointerdown', e => { last = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointerup', () => { last = null; });
    canvas.addEventListener('pointermove', e => {
      if (!last) return;
      this.turn((e.clientX - last[0]) * .006, (e.clientY - last[1]) * .006);
      last = [e.clientX, e.clientY]; redraw();
    });
    canvas.addEventListener('wheel', e => {
      e.preventDefault(); this.zoom(Math.exp(e.deltaY * .001)); redraw();
    }, { passive: false });
    canvas.addEventListener('keydown', e => {
      const d = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, -.1], ArrowDown: [0, .1] }[e.key];
      if (d) this.turn(...d); else if (e.key === '+') this.zoom(.9); else if (e.key === '-') this.zoom(1.1); else return;
      e.preventDefault(); redraw();
    });
  }
  turn(dx, dy) { this.view.yaw += dx; this.view.pitch = Math.max(-1.4, Math.min(1.4, this.view.pitch + dy)); }
  zoom(k) { this.view.dist = Math.max(this.view.near, Math.min(this.view.far, this.view.dist * k)); }
  begin() {
    [this.g, this.w, this.h] = fitCanvas(this.canvas);
    this.items = [];
    const { yaw, pitch } = this.view;
    this.m = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
    // Fit the subject on narrow screens as well as wide ones.
    this.f = Math.min(this.w / this.view.width, this.h / this.view.height) * this.view.base;
  }
  project([x, y, z]) {
    const [cy, sy, cp, sp] = this.m, c = this.view.target;
    x -= c[0]; y -= c[1]; z -= c[2];
    const u = cy * x + sy * z, d = -sy * x + cy * z;
    const v = cp * y - sp * d, depth = sp * y + cp * d;
    const k = this.f / (this.view.dist - depth);
    return [this.w / 2 + u * k, this.h / 2 - v * k, depth];
  }
  add(depth, draw) { this.items.push([depth, draw]); }
  poly(points, fill, stroke, bias = 0, width = 1) {
    const p = points.map(q => this.project(q));
    this.add(p.reduce((s, q) => s + q[2], 0) / p.length + bias, g => {
      g.beginPath(); p.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.closePath();
      if (fill) { g.fillStyle = fill; g.fill(); }
      if (stroke) { g.strokeStyle = stroke; g.lineWidth = width; g.stroke(); }
    });
  }
  line(points, stroke, width = 1.5, bias = 0, dash = []) {
    const p = points.map(q => this.project(q));
    this.add(p.reduce((s, q) => s + q[2], 0) / p.length + bias, g => {
      g.beginPath(); p.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]));
      g.strokeStyle = stroke; g.lineWidth = width; g.setLineDash(dash); g.stroke(); g.setLineDash([]);
    });
  }
  box([x, y, z], [a, b, c], color, alpha, bias = 0) {
    const v = [-1, 1].flatMap(i => [-1, 1].flatMap(j => [-1, 1].map(k => [x + i * a, y + j * b, z + k * c])));
    for (const [f, shade] of [[[0, 1, 3, 2], .75], [[4, 5, 7, 6], .75], [[0, 1, 5, 4], .5], [[2, 3, 7, 6], 1], [[0, 2, 6, 4], .85], [[1, 3, 7, 5], .85]])
      this.poly(f.map(i => v[i]), rgba(color, alpha * shade), rgba(color, Math.min(1, alpha + .35)), bias);
  }
  disc([x, y, z], r, color, alpha) {
    const ring = Array.from({ length: 40 }, (_, i) => [x, y + r * Math.sin(i * Math.PI / 20), z + r * Math.cos(i * Math.PI / 20)]);
    this.poly(ring, rgba(color, alpha), rgba(color, .8));
  }
  label(p, text, color, dy = 0) {
    const q = this.project(p), narrow = this.w < 600;
    if (narrow) text = text.split(' on ')[0];
    this.add(1e6, g => {
      g.font = `${narrow ? 11 : 13}px "Helvetica Neue",Arial,sans-serif`; g.textAlign = 'center'; g.fillStyle = color;
      text.split('\n').forEach((s, i) => g.fillText(s, q[0], q[1] + dy + 16 * i));
    });
  }
  end() { this.items.sort((a, b) => a[0] - b[0]); for (const [, draw] of this.items) draw(this.g); }
}

// Simple chart. series: {x, y, color, dots, name, width}. Returns the x scale for scrubbing.
function chart(canvas, series, { xlabel, ylabel, mark, zero, y0, y1 }) {
  const [g, w, h] = fitCanvas(canvas), L = 58, R = 14, T = 26, B = 40;
  const xs = series.flatMap(s => [s.x[0], s.x[s.x.length - 1]]), ys = series.flatMap(s => Array.from(s.y));
  const a = Math.min(...xs), b = Math.max(...xs);
  let lo = y0 ?? Math.min(...ys, ...(zero ? [0] : [])), hi = y1 ?? Math.max(...ys);
  const room = (hi - lo || 1) * .08; if (y0 === undefined) lo -= room; if (y1 === undefined) hi += room;
  const X = v => L + (v - a) / (b - a) * (w - L - R), Y = v => h - B - (v - lo) / (hi - lo) * (h - T - B);
  const soft = css('--soft'), rule = css('--line'), ink = css('--ink');
  g.font = '13px "Helvetica Neue",Arial,sans-serif'; g.lineWidth = 1; g.fillStyle = soft; g.strokeStyle = rule;
  const ticks = (p, q, n) => {
    const raw = (q - p) / n, e = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 5, 10].find(m => m * e >= raw) * e, out = [];
    for (let v = Math.ceil(p / s) * s; v <= q + 1e-9; v += s) out.push(+v.toFixed(9));
    return out;
  };
  g.textAlign = 'right';
  for (const v of ticks(lo, hi, 4)) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(w - R, Y(v)); g.stroke(); g.fillText(v, L - 7, Y(v) + 4); }
  g.textAlign = 'center';
  for (const v of ticks(a, b, Math.max(3, w / 90))) g.fillText(v, X(v), h - B + 17);
  g.fillText(xlabel, (L + w - R) / 2, h - 6);
  g.textAlign = 'left'; g.fillText(ylabel, 4, 15);
  let nx = w - R; g.textAlign = 'right';
  for (const s of series.filter(s => s.name).reverse()) {
    g.fillStyle = ink; g.fillText(s.name, nx, 15); nx -= g.measureText(s.name).width + 8;
    g.fillStyle = s.color; g.fillRect(nx - 10, 6, 10, 10); nx -= 24;
  }
  for (const s of series) {
    g.strokeStyle = g.fillStyle = s.color; g.lineWidth = s.width || 2;
    if (s.dots) for (let i = 0; i < s.x.length; i++) { g.beginPath(); g.arc(X(s.x[i]), Y(s.y[i]), 3.2, 0, 7); g.fill(); }
    else { g.beginPath(); s.x.forEach((v, i) => i ? g.lineTo(X(v), Y(s.y[i])) : g.moveTo(X(v), Y(s.y[i]))); g.stroke(); }
  }
  if (mark) {
    g.strokeStyle = ink; g.lineWidth = 1; g.beginPath(); g.moveTo(X(mark[0]), T); g.lineTo(X(mark[0]), h - B); g.stroke();
    if (mark[1] !== undefined) { g.fillStyle = css('--accent'); g.strokeStyle = css('--bg'); g.lineWidth = 2; g.beginPath(); g.arc(X(mark[0]), Y(mark[1]), 6, 0, 7); g.fill(); g.stroke(); }
  }
  return px => Math.max(0, Math.min(1, (px - L) / (w - L - R)));
}
