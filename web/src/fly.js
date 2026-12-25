// The flight view: a path and the tones that make it.
'use strict';
const KF = LAMBDA * 6500 / SOUND, ETA = .25, BAND = 20;
const ease = u => u ** 3 * (10 - 15 * u + 6 * u * u);
const PATHS = {
  'Lift, carry, set down': {
    f: (u, z) => u < 1 / 3 ? [-15, 0, z * ease(3 * u)] : u < 2 / 3 ? [-15 + 30 * ease(3 * u - 1), 0, z] : [15, 0, z * ease(3 - 3 * u)],
    code: (z, t) => `t = ${t} / 3\npath = (ak.line((-15, 0, 0), (-15, 0, ${z}), t)\n        + ak.line((-15, 0, ${z}), (15, 0, ${z}), t)\n        + ak.line((15, 0, ${z}), (15, 0, 0), t))`,
  },
  'Diagonal climb': { f: (u, z) => [-20 + 40 * ease(u), 12 - 24 * ease(u), z * ease(u)], code: (z, t) => `path = ak.line((-20, 12, 0), (20, -12, ${z}), ${t})` },
  Helix: { f: (u, z) => { const s = ease(u), a = 4 * Math.PI * s; return [14 * Math.cos(a), 14 * Math.sin(a), z * s]; }, code: (z, t) => `path = ak.helix(radius=14, height=${z}, turns=2, duration=${t})` },
  'Figure of eight': { f: (u, z) => [18 * Math.sin(2 * Math.PI * u), 10 * Math.sin(4 * Math.PI * u), z * (1 - Math.cos(2 * Math.PI * u)) / 2], code: (z, t) => `w = 2 * np.pi / ${t}\npath = ak.parametric(lambda t: (18 * np.sin(w * t), 10 * np.sin(2 * w * t),\n                                ${z} * (1 - np.cos(w * t)) / 2), ${t})` },
};
$('path').innerHTML = Object.keys(PATHS).map(k => `<option>${k}</option>`).join('');
let plan, clock = 0, running = !quiet;

function makePlan() {
  const p = PATHS[$('path').value], z = +$('z').value, T = +$('dur').value, N = 1200;
  const pts = Array.from({ length: N + 1 }, (_, i) => p.f(i / N, z)), G = [0], c = LAMBDA / (2 * KF * KF);
  for (let i = 1; i <= N; i++) G.push(G[i - 1] + c * (pts[i][2] + pts[i - 1][2]) / 2 * T / N);
  const side = Math.max(...pts.flatMap(q => [Math.abs(q[0]), Math.abs(q[1])])) / KF, span = Math.max(...G) - Math.min(...G);
  const fading = side + span > BAND, step = fading ? (BAND - side) / (1 + ETA) : BAND, rest = -(Math.max(...G) + Math.min(...G)) / 2 / step;
  plan = { p, z, T, N, pts, G, fading, step, xi: fading ? [-.25, .25] : [rest, rest] };
  plan.fade = ETA * step / (c * z || 1e-9);
  $('zv').textContent = `${z} um`; $('tv').textContent = `${T} us`;
  $('flynote').textContent = !fading ? 'This move is short enough for one plain sweep per channel: no hand-overs and no shadows.'
    : `Tones are ${step.toFixed(1)} MHz apart, so the weak shadow tweezers that appear during a hand-over sit ${(KF * step).toFixed(0)} um away, off this grid. The fastest hand-over takes ${plan.fade.toFixed(0)} us; sound needs ${TAU.toFixed(1)} us to cross the crystal.${plan.fade < 2 * TAU ? ' That is under two crossings, so the trap depth will dip.' : ''}`;
  $('code').textContent = `import numpy as np\nimport aodlkit as ak\n\n${p.code(z, T)}\nak.make_waveforms(path).save("move.npz")`;
}
// Audible tones of one axis at sample i: [slot, position on the ladder, amplitude].
function tones(i, axis) {
  if (!plan.fading) return [[0, plan.G[i] / plan.step + plan.xi[axis], 1]];
  const g = plan.G[i] / plan.step + plan.xi[axis], out = [];
  for (let n = Math.ceil(-g - .7); n <= -g + .7; n++) {
    const a = Math.sqrt(Math.max(0, Math.cos(Math.PI / 2 * Math.min(1, Math.max(0, (Math.abs(g + n) - .5 * (1 - ETA)) / ETA)))));
    if (a > .01) out.push([n, g + n, a]);
  }
  return out;
}

const sky = new Scene($('sky'), { yaw: -.6, pitch: .42, dist: 150, near: 60, far: 320, base: 148, width: 88, height: 48, target: [0, 6, 0] }, () => drawFly(false));
function drawSky(i) {
  sky.begin();
  const ink = css('--ink'), soft = css('--soft'), red = css('--accent'), P = ([x, y, z]) => [x, 1.6 * z, -y];
  for (let v = -30; v <= 30; v += 10) for (const l of [[[v, -20, 0], [v, 20, 0]], ...(Math.abs(v) <= 20 ? [[[-30, v, 0], [30, v, 0]]] : [])]) sky.line(l.map(P), rgba(soft, .3), 1, -99);
  sky.line([[-30, -20, 0], [-30, -20, 12]].map(P), rgba(soft, .8), 1); for (const z of [0, 4, 8, 12]) sky.label(P([-32.5, -20, z]), `${z}`, soft, 4);
  sky.label(P([-30, -20, 12]), 'z (um)', soft, -14); sky.label(P([0, -25, 0]), 'x (um), 10 um grid', soft); sky.label(P([36, 0, 0]), 'y', soft);
  for (let k = 0; k < plan.N; k += 10) sky.line([plan.pts[k], plan.pts[k + 10]].map(P), k < i ? ink : rgba(soft, .7), k < i ? 2.5 : 1.5);
  const [x, y, z] = plan.pts[i]; sky.line([[x, y, 0], [x, y, z]].map(P), rgba(soft, .7), 1, 0, [3, 3]);
  const spot = (cx, cy) => { // The hourglass of a focused beam, widened to be visible.
    const R = h => .9 * Math.sqrt(1 + (h / 4.7) ** 2), ring = h => Array.from({ length: 12 }, (_, k) => P([cx + R(h) * Math.cos(k * Math.PI / 6), cy + R(h) * Math.sin(k * Math.PI / 6), z + h]));
    for (let h = -7.5; h < 7.5; h += 1.5) { const a = ring(h), b = ring(h + 1.5); for (let k = 0; k < 12; k++) sky.poly([a[k], a[(k + 1) % 12], b[(k + 1) % 12], b[k]], rgba(red, 0.3 / Math.sqrt(1 + (h / 4.7) ** 2))); }
    const q = sky.project(P([cx, cy, z])); sky.add(1e5, g => { g.fillStyle = red; g.beginPath(); g.arc(q[0], q[1], 5, 0, 7); g.fill(); });
  };
  spot(x, y);
  sky.end();
}
function drawTones(i) {
  const [g, w, h] = fitCanvas($('tones')), L = 46, R = 10, soft = css('--soft'), X = k => L + k / plan.N * (w - L - R);
  g.font = '13px "Helvetica Neue",Arial,sans-serif';
  [0, 1].forEach(axis => {
    const top = 24 + axis * (h - 30) / 2, H = (h - 30) / 2 - 34, Y = f => top + H - (f + 10) / 20 * H;
    g.fillStyle = rgba(soft, .16);
    for (let k = 0, from = null; k <= plan.N; k += 4) {
      const busy = tones(k, axis).length > 1;
      if (busy && from === null) from = k;
      if (from !== null && (!busy || k === plan.N)) { g.fillRect(X(from), top, X(k) - X(from), H); from = null; }
    }
    g.strokeStyle = css('--line'); g.fillStyle = soft; g.textAlign = 'right';
    for (const f of [-10, 0, 10]) { g.beginPath(); g.moveTo(L, Y(f)); g.lineTo(w - R, Y(f)); g.stroke(); g.fillText(100 + f, L - 7, Y(f) + 4); }
    g.textAlign = 'left'; g.fillText('MHz', 4, top - 9);
    let nx = L; [2 * axis, 2 * axis + 1].forEach(ch => { g.fillStyle = css('--c' + ch); g.fillRect(nx, top - 18, 10, 10); g.fillStyle = css('--ink'); g.fillText(NAMES[ch], nx + 15, top - 9); nx += 52; });
    [2 * axis, 2 * axis + 1].forEach(ch => {
      const color = css('--c' + ch), at = (k, l) => SIDE[ch] * plan.pts[k][axis] / (2 * KF) + l * plan.step; g.lineWidth = ch % 2 ? 2 : 5; // A wide under B narrow, so that both show where they coincide
      for (let k = 0; k < plan.N; k += 4) { const next = new Map(tones(k + 4, axis).map(v => [v[0], v])); for (const [n, l, a] of tones(k, axis)) { const m = next.get(n); if (!m) continue; g.strokeStyle = rgba(color, a * a); g.beginPath(); g.moveTo(X(k), Y(at(k, l))); g.lineTo(X(k + 4), Y(at(k + 4, m[1]))); g.stroke(); } }
    });
    g.lineWidth = 1; g.strokeStyle = css('--ink'); g.beginPath(); g.moveTo(X(i), top); g.lineTo(X(i), top + H); g.stroke();
  });
  g.fillStyle = soft; g.textAlign = 'center'; for (let k = 0; k <= 4; k++) g.fillText(k < 4 ? k * plan.T / 4 : `${plan.T} us`, Math.min(X(k * plan.N / 4), w - 24), h - 8);
}
function drawFly(fresh) {
  if ($('fly').hidden) return;
  if (fresh) makePlan();
  const i = Math.round(clock * plan.N); $('now').value = clock; $('nv').textContent = `${(clock * plan.T).toFixed(0)} us`;
  drawSky(i); drawTones(i);
}
$('path').onchange = $('z').oninput = $('dur').oninput = () => drawFly(true);
$('now').oninput = e => { running = false; clock = +e.target.value; label(); drawFly(false); };
const label = () => { $('play').textContent = running ? 'Pause' : 'Play'; $('play').setAttribute('aria-pressed', running); };
$('play').onclick = () => { running = !running; label(); };
$('copy').onclick = async () => { try { await navigator.clipboard.writeText($('code').textContent); $('copy').textContent = 'Copied'; } catch { $('copy').textContent = 'Select the text to copy it'; } setTimeout(() => { $('copy').textContent = 'Copy'; }, 1500); };
let prior = 0;
(function loop(t = 0) { const dt = Math.min(.05, (t - prior) / 1e3); prior = t; if (running && plan && !$('fly').hidden) { clock = (clock + dt / 8) % 1; drawFly(false); } requestAnimationFrame(loop); })();
label(); addEventListener('resize', () => drawFly(false));
