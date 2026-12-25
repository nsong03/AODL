// The calibration bench: every step is a scan that can be scrubbed by hand or played through.
'use strict';
const $ = id => document.getElementById(id);
const steadyDrive = steady(0), STEADY = [0, 0, 0, 0].map(() => steadyDrive), FAR = 9000, NAMES = ['Ax', 'Bx', 'Ay', 'By'];
const quiet = matchMedia('(prefers-reduced-motion: reduce)').matches;
const rand = m => (2 * Math.random() - 1) * m, noisy = v => v * (1 + .01 * (Math.random() + Math.random() - 1));
let bench, steps, state = { step: 0, scan: 0, at: .5 }, found = new Set(), playing = null, slow = 0;

function newBench(perfect) {
  const r = m => perfect ? 0 : rand(m);
  bench = {
    delay: [r(1.2), r(1.2), r(1.2), r(1.2)], mag: [1 + r(.03), 1 + r(.03)],
    offA: [r(900), r(900)], offB: [r(900), r(900)], z0: r(2500),
  };
  found = new Set();
  measure();
}

// Do every scan once. Later steps use the results of earlier ones, as on a real bench.
function measure() {
  const none = [0, 0], result = {};
  const flash = (drives, A, B, ts) => {
    const still = [0, 1].map(a => drives[2 * a] === steadyDrive ? power(pupil(bench, a, 0, drives, A, B)) : null);
    return ts.reduce((s, t) => {
      const px = still[0] ?? power(pupil(bench, 0, t, drives, A, B));
      return s + (px < 1e-7 ? 0 : px * (still[1] ?? power(pupil(bench, 1, t, drives, A, B))));
    }, 0);
  };

  // 1. Focus
  const zs = grid(-6000, 6000, 41), lens = pupil(bench, 0, 0, STEADY, none, none);
  const radius = zs.map(z => {
    const xs = grid(-260, 260, 131), I = focusTo(lens, z - bench.z0, xs), top = Math.max(...I);
    let s = 0, m = 0; xs.forEach((x, i) => { if (I[i] > .02 * top) { s += I[i]; m += I[i] * x * x; } });
    return noisy(2 * Math.sqrt(m / s));
  });
  const c = polyfit(zs, radius.map(v => v * v), 2);
  result.z0 = -c[1] / (2 * c[2]);
  const focus = [{ name: 'Camera z', x: zs, y: radius, unit: 'mm', div: 1e3, curve: z => Math.sqrt(Math.max(0, c[0] + c[1] * z + c[2] * z * z)), best: result.z0 }];

  // 2. Apertures
  const A = [0, 0], B = [0, 0], center = [];
  for (const [pair, axis] of [['B', 0], ['B', 1], ['A', 0], ['A', 1]]) {
    const xs = grid(-6000, 6000, 41), own = pair === 'A' ? A : B, before = [[...A], [...B]];
    const y = xs.map(s => { own[axis] = s; return noisy(flash(STEADY, A, B, [0])); });
    own[axis] = edgeFit(xs, y);
    center.push({ name: `Pair ${pair}, ${'xy'[axis]}`, pair, axis, x: xs, y, unit: 'mm', div: 1e3, best: own[axis], before });
  }
  Object.assign(result, { A, B });

  // 3. Frequency scale
  const dfs = grid(-8.5, 8.5, 13), scale = NAMES.map((name, ch) => {
    const axis = ch >> 1;
    const y = dfs.map(df => {
      const guess = SIDE[ch] * df * K0, xs = grid(guess - 90, guess + 90, 91);
      const I = focusTo(pupil(bench, axis, 0, STEADY.map((d, k) => k === ch ? steady(df) : d), A, B), 0, xs);
      let s = 0, m = 0; xs.forEach((x, i) => { s += I[i]; m += I[i] * x; });
      return m / s + rand(.25);
    });
    const fit = polyfit(dfs, y, 1);
    return { name, ch, x: dfs, y: y.map((v, i) => v - SIDE[ch] * K0 * dfs[i]), unit: 'MHz', div: 1, curve: d => fit[0] + fit[1] * d - SIDE[ch] * K0 * d, ratio: K0 / Math.abs(fit[1]) };
  });
  result.ratio = scale.map(s => s.ratio);

  // 4. Timing
  const shifts = grid(-6, 6, 49), burst = grid(-7, 7, 57), on = steadyDrive, lag = [0, 0];
  const timing = [0, 1].map(axis => {
    const make = s => [0, 1, 2, 3].map(ch => ch >> 1 === axis ? pulse(SIDE[ch] * s / 2, 1) : on);
    const y = shifts.map(s => noisy(flash(make(s), A, B, burst))), fit = gaussFit(shifts, y);
    lag[axis] = -fit.center;
    return { name: ['Ax with Bx', 'Ay with By'][axis], axis, x: shifts, y, unit: 'us', div: 1, make, curve: fit.curve, best: fit.center };
  });
  const sync = (tx, ty) => [tx, tx, ty, ty].map((t, ch) => pulse(t - SIDE[ch] * lag[ch >> 1] / 2, 2));
  const pairs = s => sync(-s / 2, s / 2), fine = grid(-7, 7, 113);
  const yb = shifts.map(s => noisy(flash(pairs(s), A, B, fine))), between = gaussFit(shifts, yb);
  timing.push({ name: 'x with y', x: shifts, y: yb, unit: 'us', div: 1, make: pairs, curve: between.curve, best: between.center });
  const together = pairs(between.center);
  const yg = shifts.map(s => noisy(flash(together, A, B, grid(s - .15, s + .15, 5)))), gate = gaussFit(shifts, yg);
  timing.push({ name: 'Shutter', x: shifts, y: yg, unit: 'us', div: 1, make: () => together, gate: true, curve: gate.curve, best: gate.center });
  const mean = [gate.center + between.center / 2, gate.center - between.center / 2];
  result.delay = SIDE.map((s, ch) => mean[ch >> 1] + s * lag[ch >> 1] / 2);
  // What the delays really are once the crystals are centred.
  result.trueDelay = SIDE.map((s, ch) => bench.delay[ch] - s * ((ch % 2 ? bench.offB : bench.offA)[ch >> 1] + (ch % 2 ? B : A)[ch >> 1]) / SOUND);

  // 5. Check: hold a tweezer 3 mm out of plane, with and without the calibration.
  const Z = 3000, step = 8, eta = .25;
  const program = cal => NAMES.map((_, ch) => {
    const axis = ch >> 1, r = cal ? result.ratio : [1, 1, 1, 1], d = cal ? result.delay[ch] : 0;
    const rate = LAMBDA * Z / (K0 * K0 * (1 / r[2 * axis] + 1 / r[2 * axis + 1])), xi = axis ? .25 : -.25;
    return u => {
      u += d; let re = 0, im = 0; const g = rate * u / step + xi;
      for (let n = Math.ceil(-g - .7); n <= -g + .7; n++) {
        const a = Math.sqrt(Math.max(0, Math.cos(Math.PI / 2 * Math.min(1, Math.max(0, (Math.abs(g + n) - .5 * (1 - eta)) / eta)))));
        const p = 2 * Math.PI * r[ch] * (rate * u * u / 2 + (n + xi) * step * u);
        re += a * Math.cos(p); im -= a * Math.sin(p);
      }
      return [re, im];
    };
  });
  const drives = { raw: program(false), cal: program(true) }, ts = grid(0, 210, 71), xs = grid(-110, 110, 34);
  const look = (d, t) => {
    const I = [0, 1].map(() => new Float64Array(xs.length)); let bright = 0;
    for (let k = 0; k < 4; k++) {
      const I1 = [0, 1].map(a => focusTo(pupil(bench, a, t + k / 4 / step / 2, d, A, B), Z, xs));
      I1.forEach((v, a) => v.forEach((q, i) => { I[a][i] += q / 4; }));
      bright += Math.max(...I1[0]) * Math.max(...I1[1]) / 4;
    }
    const mid = I.map(v => v.reduce((s, q, i) => s + q * xs[i], 0) / v.reduce((s, q) => s + q, 0));
    return [Math.hypot(...mid), bright];
  };
  const raw = ts.map(t => look(drives.raw, t)), cal = ts.map(t => look(drives.cal, t)), best = Math.max(...cal.map(v => v[1]));
  const check = [['Sideways error', 0, 'error (um)', 1], ['Brightness', 1, 'relative brightness', best]].map(([name, k, ylabel, unit]) =>
    ({ name, x: ts, y: cal.map(v => v[k] / unit), raw: raw.map(v => v[k] / unit), ylabel, unit: 'us', div: 1, drives, Z }));

  steps = [
    { title: 'Focus', text: 'All four channels play their centre frequency. The camera moves along the beam, and the spot is smallest in the focal plane.', knob: 'Camera position', ylabel: 'spot radius (um)', scans: focus, view: 260 },
    { title: 'Centre the crystals', text: 'Each pair rides its XY stage across the beam. The light dims when an edge of the crystal cuts the beam, so the middle lies halfway between the two edges. Skip this step if the pairs are on fixed mounts.', knob: 'Stage position', ylabel: 'relative power', scans: center, view: 110 },
    { title: 'Frequency scale', text: 'Each channel steps across its band while the others wait. A relay that magnifies slightly makes B steer more or less per MHz than A. Stretching the B frequency range by the measured ratio corrects both steering and focusing.', knob: 'Tone, from band centre', ylabel: 'displacement beyond nominal (um)', scans: scale, view: 1250 },
    { title: 'Timing', text: 'Short pulses of sound cross the beam from opposite sides. Light reaches the camera only where they overlap, so the spot is brightest when they meet at the centre of the beam. Any shift needed to get there is the timing error.', knob: 'Applied time shift', ylabel: 'relative power', scans: timing, view: 260 },
    { title: 'Check', text: 'A tweezer is held 3 mm out of plane, which keeps every tone sweeping and handing over. Uncorrected, it slides sideways and jumps back at each hand-over. The same request with the calibration applied stays put.', knob: 'Time', ylabel: '', scans: check, view: 110 },
  ];
  steps.result = result;
}

function results() {
  const r = steps.result, ns = v => `${(1e3 * v).toFixed(0)} ns`, mm = v => `${(v / 1e3).toFixed(2)} mm`;
  const rows = [
    [0, 'Focal plane', mm(bench.z0), mm(r.z0)],
    [1, 'Pair A off centre (x, y)', bench.offA.map(mm).join(', '), r.A.map(v => mm(-v)).join(', ')],
    [1, 'Pair B off centre (x, y)', bench.offB.map(mm).join(', '), r.B.map(v => mm(-v)).join(', ')],
    [2, 'Relay magnification (x, y)', bench.mag.map(m => m.toFixed(4)).join(', '), [r.ratio[1] / r.ratio[0], r.ratio[3] / r.ratio[2]].map(m => m.toFixed(4)).join(', ')],
    ...NAMES.map((n, i) => [3, `Delay of ${n}`, ns(r.trueDelay[i]), ns(r.delay[i])]),
  ];
  $('results').innerHTML = rows.map(([s, a, b, c]) => `<tr><td>${a}</td><td>${b}</td><td>${found.has(s) ? c : 'not yet measured'}</td></tr>`).join('');
}

// What the hardware is doing at the current point of the current scan.
function setup() {
  const s = steps[state.step], scan = s.scans[state.scan], r = steps.result;
  const x = scan.x[0] + state.at * (scan.x[scan.x.length - 1] - scan.x[0]);
  const now = { x, scan, s, A: [...r.A], B: [...r.B], z: 0, drives: STEADY, df: [0, 0, 0, 0], times: [0], pulses: false };
  if (state.step === 0) Object.assign(now, { A: [0, 0], B: [0, 0], z: x - bench.z0 });
  if (state.step === 1) { [now.A, now.B] = scan.before.map(v => [...v]); now[scan.pair][scan.axis] = x; }
  if (state.step === 2) { now.df[scan.ch] = x; now.drives = now.df.map(steady); }
  if (state.step === 3) Object.assign(now, { drives: scan.make(x), pulses: true, times: scan.gate ? grid(x - .15, x + .15, 4) : grid(-7, 7, 71) });
  if (state.step === 4) Object.assign(now, { drives: found.show === 'raw' ? scan.drives.raw : scan.drives.cal, z: scan.Z, times: [0, 1, 2, 3].map(k => x + k / 64) });
  return now;
}

function drawCamera(now) {
  const n = 110, v = now.s.view, xs = grid(-v, v, n), sum = new Float64Array(n * n);
  for (const t of now.times) {
    const p = [0, 1].map(a => pupil(bench, a, t, now.drives, now.A, now.B));
    if (power(p[0]) * power(p[1]) < 1e-7) continue;
    const I = p.map(q => focusTo(q, now.z, xs));
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) sum[j * n + i] += I[0][i] * I[1][n - 1 - j];
  }
  const top = Math.max(...sum), ref = [.25, 1, 1, 0, 0][state.step];
  let full = ref ? Math.max(top, ref * .15) : top || 1;
  if (state.step === 3) { // Show pulses on a fixed scale, so that the brightness change is visible.
    full = now.scan.peak ||= (() => { const at = state.at; const b = now.scan; const best = (b.best - b.x[0]) / (b.x[b.x.length - 1] - b.x[0]); state.at = best; const m = setup(); state.at = at; return brightest(m); })();
  }
  const c = $('cam'), g = c.getContext('2d'), img = g.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const u = Math.min(1, sum[i] / full) ** .6;
    img.data.set([255 * Math.min(1, u * 1.6), 255 * Math.max(0, u * 1.5 - .5), 255 * Math.max(0, u * 1.6 - .7), 255], 4 * i);
  }
  const small = drawCamera.tmp ||= Object.assign(document.createElement('canvas'), { width: n, height: n });
  small.getContext('2d').putImageData(img, 0, 0);
  g.imageSmoothingEnabled = true; g.drawImage(small, 0, 0, c.width, c.height);
  g.strokeStyle = 'rgba(255,255,255,.35)'; g.beginPath(); g.moveTo(110, 0); g.lineTo(110, 220); g.moveTo(0, 110); g.lineTo(220, 110); g.stroke();
  $('camnote').textContent = `Camera image, ${2 * v >= 1000 ? (2 * v / 1000).toFixed(1) + ' mm' : 2 * v + ' um'} wide`;
}
function brightest(now) {
  return now.times.reduce((s, t) => { const p = [0, 1].map(a => focusTo(pupil(bench, a, t, now.drives, now.A, now.B), 0, [0])[0]); return s + p[0] * p[1]; }, 0) || 1;
}

// Where the sound is, as the light sees it.
function drawStrip(now) {
  const c = $('strip'); c.hidden = state.step !== 3; if (c.hidden) return;
  const [g, w, h] = fitCanvas(c), axis = now.scan.axis ?? 0, X = q => w / 2 + q / 4400 * (w / 2 - 10), base = h - 26;
  const ink = css('--ink'), soft = css('--soft');
  const area = (f, color) => { g.fillStyle = color; g.beginPath(); g.moveTo(X(-HALF), base); for (let q = -HALF; q <= HALF; q += 60) g.lineTo(X(q), base - f(q) * (h - 50)); g.lineTo(X(HALF), base); g.fill(); };
  area(q => Math.exp(-2 * (q / BEAM) ** 2), rgba(css('--accent'), .22));
  const env = ch => q => {
    const pair = ch % 2 ? bench.offB[axis] + now.B[axis] : bench.offA[axis] + now.A[axis], loc = ch % 2 ? q / bench.mag[axis] - pair : q - pair;
    return now.drives[ch](slow - bench.delay[ch] - SIDE[ch] * loc / SOUND)[0];
  };
  [2 * axis, 2 * axis + 1].forEach(ch => {
    const f = env(ch); area(f, rgba(css('--c' + ch), .65));
    g.fillStyle = ink; g.font = '13px "Helvetica Neue",Arial,sans-serif'; g.textAlign = ch % 2 ? 'left' : 'right';
    g.fillText(ch % 2 ? `${NAMES[ch]} sound \u2192` : `\u2190 ${NAMES[ch]} sound`, ch % 2 ? 4 : w - 4, 14);
  });
  g.strokeStyle = soft; g.beginPath(); g.moveTo(X(-HALF), base); g.lineTo(X(HALF), base); g.stroke();
  g.fillStyle = soft; g.textAlign = 'center'; g.fillText('beam, seen by the light (7.5 mm wide)', w / 2, h - 8);
}

const scene = new Scene($('scene'), { yaw: -.38, pitch: .3, dist: 100, near: 45, far: 220, base: 98, width: 76, height: 25, target: [28, -2.4, 0] }, () => draw(true));
function drawScene(now) {
  scene.begin();
  const steel = css('--soft'), ink = css('--ink'), beam = css('--accent'), glass = css('--c0');
  const at = { A: 0, L1: 8, L2: 24, B: 32, L3: 40, focus: 56 }, camera = at.focus + (now.z + (state.step === 4 ? -3000 : 0)) / 900;
  // Paraxial rays through the bench. Angles are exaggerated; the relay flips the image.
  const trace = (axis, start) => {
    let y = start, a = 0, z = -9; const out = [[z, y]], go = to => { y += a * (to - z); z = to; out.push([z, y]); };
    go(at.A); a += SIDE[2 * axis] * now.df[2 * axis] * .021; go(at.L1); a -= y / 8;
    go(16); go(at.L2); a -= y / 8; go(at.B); a -= SIDE[2 * axis + 1] * now.df[2 * axis + 1] * .021;
    go(at.L3); a -= y / 16; for (const q of [44, 48, 52, 55]) go(q);
    go(Math.max(55.1, camera)); return out;
  };
  const rays = [0, 1].map(k => [trace(k, -1.52), trace(k, 1.52)]);
  const ring = i => Array.from({ length: 14 }, (_, k) => {
    const c = Math.cos(k * Math.PI / 7), s = Math.sin(k * Math.PI / 7), mix = (r, u) => (r[0][i][1] + r[1][i][1]) / 2 + u * (r[1][i][1] - r[0][i][1]) / 2;
    return [rays[0][0][i][0], mix(rays[1], s), mix(rays[0], c)];
  });
  const n = rays[0][0].length;
  for (let i = 1; i < n; i++) { const p = ring(i - 1), q = ring(i); for (let k = 0; k < 14; k++) scene.poly([p[k], p[(k + 1) % 14], q[(k + 1) % 14], q[k]], rgba(beam, .13)); }

  // Table and rails
  scene.line([[-9, -7.5, 0], [64, -7.5, 0]], rgba(steel, .5), 2, -50);
  for (const x of [at.L1, at.L2, at.L3]) { scene.disc([x, 0, 0], 4.6, glass, .16); scene.line([[x, -4.6, 0], [x, -7.5, 0]], rgba(steel, .7), 2, -20); }
  for (const pair of ['A', 'B']) {
    const s = pair === 'A' ? now.A : now.B, o = pair === 'A' ? bench.offA : bench.offB, flip = pair === 'A' ? 1 : -1;
    const dx = flip * (s[0] + o[0]) / 1e3, dy = flip * (s[1] + o[1]) / 1e3, x0 = at[pair];
    const live = state.step === 1 && now.scan.pair === pair;
    scene.box([x0, -6.6 + dy * .5, dx * .5], [2.6, .45, 5.4], live ? beam : steel, live ? .5 : .28, -8);
    [0, 1].forEach(axis => {
      const ch = 2 * axis + (pair === 'B' ? 1 : 0), x = x0 + (axis ? 1.1 : -1.1), color = css('--c' + ch), pt = v => axis ? [x, dy + v, dx] : [x, dy, dx + v];
      scene.box([x, dy, dx], [.55, 3.75, 3.75], color, .13);
      // Sound: planes of constant phase, or one slab per pulse. In the lab frame both run the same way.
      const slab = (v, alpha) => { const c = pt(v), e = 3.7; scene.poly(axis ? [[x - .5, c[1], dx - e], [x + .5, c[1], dx - e], [x + .5, c[1], dx + e], [x - .5, c[1], dx + e]] : [[x - .5, dy - e, c[2]], [x + .5, dy - e, c[2]], [x + .5, dy + e, c[2]], [x - .5, dy + e, c[2]]], rgba(color, alpha), rgba(color, Math.min(1, alpha + .15))); };
      for (let v = -3.6; v <= 3.6; v += .3) {
        if (now.pulses && now.drives[ch] !== steadyDrive) { const loc = flip * v * 1e3, a = now.drives[ch](slow - bench.delay[ch] - SIDE[ch] * loc / SOUND)[0]; if (a > .12) slab(v, .75 * a); }
        else { const w = 1.2 * (1 + now.df[ch] * .05); if (Math.abs(((v + slow * .4) / w % 1 + 1) % 1 - .5) < .15 / w) slab(v, .3); }
      }
      scene.label([x, dy + 3.75, dx], NAMES[ch], ink, -8);
    });
    scene.label([x0, -7.5, 5.4], `Pair ${pair} on XY stage`, steel, 20);
  }
  scene.box([camera + .9, 0, 0], [.8, 2.8, 2.8], steel, .55); scene.poly([[camera, -2, -2], [camera, 2, -2], [camera, 2, 2], [camera, -2, 2]], rgba(ink, .55), ink);
  scene.box([camera + .9, -6.6, 0], [2.2, .45, 3.4], state.step === 0 ? beam : steel, state.step === 0 ? .5 : .28, -8);
  scene.line([[camera + .9, -2.8, 0], [camera + .9, -6.2, 0]], rgba(steel, .8), 3);
  scene.label([16, -7.5, 5.4], '4f relay', steel, 20); scene.label([at.L3, 4.6, 0], 'Final lens', steel, -10);
  scene.label([camera + .9, -7.5, 4], 'Camera on z stage', steel, 20); scene.label([-9, 1.6, 0], 'Laser', steel, -10);
  scene.end();
}

let toFraction = null;
function draw(sceneOnly) {
  if ($('bench').hidden) return;
  const now = setup(), { s, scan, x } = now;
  drawScene(now); drawStrip(now);
  if (sceneOnly) return;
  drawCamera(now);
  const color = scan.ch !== undefined ? css('--c' + scan.ch) : css('--ink'), div = scan.div, X = scan.x.map(v => v / div);
  const top = [1, 3].includes(state.step) ? Math.max(...scan.y) : 1, series = [];
  if (scan.raw) series.push({ x: X, y: scan.raw, color: css('--accent'), name: 'uncalibrated' }, { x: X, y: scan.y, color: css('--c0'), name: 'calibrated' });
  else {
    if (scan.curve) { const fine = grid(scan.x[0], scan.x[scan.x.length - 1], 200); series.push({ x: fine.map(v => v / div), y: fine.map(v => scan.curve(v) / top), color: rgba(css('--soft'), .8), width: 1.5 }); }
    series.push({ x: X, y: scan.y.map(v => v / top), color, dots: true });
  }
  const shown = scan.raw && found.show === 'raw' ? scan.raw : scan.y, k = state.at * (scan.x.length - 1), i = Math.min(scan.x.length - 2, Math.floor(k));
  const reach = Math.max(3, ...scan.y.map(Math.abs)) * 1.1, range = state.step === 2 ? { y0: -reach, y1: reach } : {};
  toFraction = chart($('plot'), series, { xlabel: `${s.knob.toLowerCase()} (${scan.unit})`, ylabel: scan.ylabel || s.ylabel, zero: true, ...range, mark: [x / div, (shown[i] + (k - i) * (shown[i + 1] - shown[i])) / top] });
  $('title').textContent = s.title; $('text').textContent = s.text; $('knob').textContent = s.knob; $('scrub').value = state.at;
  $('value').textContent = `${(x / div).toFixed(2)} ${scan.unit}`;
  $('caption').textContent = caption(scan);
}
function caption(scan) {
  if (state.step === 2) return `${scan.name} moves the tweezer ${(K0 / scan.ratio).toFixed(2)} um per MHz. Nominal is ${K0.toFixed(2)}.`;
  if (state.step === 4) { const pp = v => (Math.max(...v)).toFixed(1); return state.scan ? 'The light is averaged over the beat between overlapping tones.' : `Largest error: ${pp(scan.raw)} um before, ${pp(scan.y)} um after. The spot radius is 17 um.`; }
  if (state.step === 3 && !scan.gate && scan.axis !== undefined) return `Best at ${scan.best.toFixed(3)} us. On the table both sounds run the same way; the relay flips the image, so the light sees them collide.`;
  return `Best at ${(scan.best / scan.div).toFixed(scan.unit === 'us' ? 3 : 2)} ${scan.unit}.`;
}

function controls() {
  $('steps').innerHTML = steps.map((s, i) => `<button data-i="${i}" aria-pressed="${i === state.step}">${s.title}</button>`).join('');
  const list = steps[state.step].scans, extra = state.step === 4 ? `<button data-show="${found.show === 'raw' ? 'cal' : 'raw'}">${found.show === 'raw' ? 'Camera: uncalibrated' : 'Camera: calibrated'}</button>` : '';
  $('scans').innerHTML = (list.length > 1 ? list.map((s, i) => `<button data-i="${i}" aria-pressed="${i === state.scan}">${s.name}</button>`).join('') : '') + extra;
  $('run').textContent = playing ? 'Stop' : 'Run all steps';
  results();
}
function select(step, scan = 0, at) {
  state = { step, scan, at: at ?? .5 };
  const s = steps[step].scans[scan];
  if (at === undefined && s.best !== undefined) state.at = Math.max(0, Math.min(1, (s.best - s.x[0]) / (s.x[s.x.length - 1] - s.x[0])));
  controls(); draw();
}
function stop() { playing = null; controls(); }
$('steps').onclick = e => { if (e.target.dataset.i) { stop(); select(+e.target.dataset.i); } };
$('scans').onclick = e => {
  const d = e.target.dataset; if (d.show) { found.show = d.show; controls(); draw(); } else if (d.i) { stop(); select(state.step, +d.i); }
};
$('scrub').oninput = e => { if (playing) stop(); state.at = +e.target.value; draw(); };
const drag = e => { if (e.buttons && toFraction) { if (playing) stop(); state.at = toFraction(e.offsetX); draw(); } };
$('plot').onpointerdown = $('plot').onpointermove = drag;
$('new').onclick = () => { stop(); newBench(false); select(state.step); };
$('ideal').onclick = () => { stop(); newBench(true); select(state.step); };
$('run').onclick = () => { if (playing) return stop(); found = new Set(); playing = { hold: 0 }; select(0, 0, 0); };

let before = 0;
function tick(t) {
  const dt = Math.min(.05, (t - before) / 1e3); before = t;
  if (!$('bench').hidden) {
    slow += dt * (state.step === 3 ? 2.2 : 1.5); if (state.step === 3 && slow > 7) slow = -7;
    if (playing) {
      const s = steps[state.step], scan = s.scans[state.scan];
      if (state.at < 1 && !playing.hold) { state.at = Math.min(1, state.at + dt / (s.scans.length > 1 ? 1.3 : 2.5)); draw(); }
      else if (!playing.hold) { playing.hold = .6; if (scan.best !== undefined) state.at = (scan.best - scan.x[0]) / (scan.x[scan.x.length - 1] - scan.x[0]); draw(); }
      else if ((playing.hold -= dt) <= 0) {
        playing.hold = 0;
        if (state.scan + 1 < s.scans.length) select(state.step, state.scan + 1, 0);
        else { found.add(state.step); if (state.step < 4) select(state.step + 1, 0, 0); else stop(); }
      } else draw(true);
    } else if (!quiet) draw(true);
  }
  requestAnimationFrame(tick);
}
newBench(false); select(3); requestAnimationFrame(tick);
addEventListener('resize', () => draw());
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => draw());
$('tab-bench').onclick = $('tab-fly').onclick = e => {
  const fly = e.target.id === 'tab-fly';
  $('bench').hidden = fly; $('fly').hidden = !fly;
  $('tab-bench').setAttribute('aria-selected', !fly); $('tab-fly').setAttribute('aria-selected', fly);
  if (fly) drawFly(true); else draw();
};
