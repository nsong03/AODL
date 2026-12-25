// The same optics as aodlkit/hardware/simulated.py, reduced to what a web page needs.
// Units: um, us, MHz. Channels: Ax Bx Ay By. Positions q are in the frame of the light.
'use strict';
const LAMBDA = .808, SOUND = 650, HALF = 3750, BEAM = 1520, FOCAL = 1e5, TAU = 2 * HALF / SOUND;
const K0 = LAMBDA * FOCAL / SOUND, SIDE = [-1, 1, -1, 1], NQ = 256;
const Q = Float64Array.from({ length: NQ }, (_, i) => HALF * 1.1 * (2 * (i + .5) / NQ - 1));
const NORM = Q.reduce((s, q) => s + Math.exp(-((q / BEAM) ** 2)), 0);

// Drive envelopes: f(u) -> [re, im], u = time at which the sample should reach the beam centre.
const steady = df => u => [Math.cos(2 * Math.PI * df * u), -Math.sin(2 * Math.PI * df * u)];
const pulse = (center, fwhm) => u => [Math.exp(-2.7726 * ((u - center) / fwhm) ** 2), 0];

// Light in the pupil along one axis at time t.
function pupil(bench, axis, t, drives, stageA, stageB) {
  const re = new Float64Array(NQ), im = new Float64Array(NQ), m = bench.mag[axis];
  const oa = bench.offA[axis] + stageA[axis], ob = bench.offB[axis] + stageB[axis];
  const da = bench.delay[2 * axis], db = bench.delay[2 * axis + 1];
  for (let i = 0; i < NQ; i++) {
    const q = Q[i], a = q - oa, b = q / m - ob;
    if (Math.abs(a) > HALF || Math.abs(b) > HALF) continue;
    const A = drives[2 * axis](t - da + a / SOUND), B = drives[2 * axis + 1](t - db - b / SOUND);
    const w = Math.exp(-((q / BEAM) ** 2)) / NORM;
    re[i] = w * (A[0] * B[0] - A[1] * B[1]); im[i] = w * (A[0] * B[1] + A[1] * B[0]);
  }
  return [re, im];
}
// Intensity at positions x in the plane z.
function focusTo([re, im], z, xs) {
  return Float64Array.from(xs, x => {
    let u = 0, v = 0;
    for (let i = 0; i < NQ; i++) if (re[i] || im[i]) {
      const p = Math.PI * z * Q[i] ** 2 / (LAMBDA * FOCAL ** 2) - 2 * Math.PI * x * Q[i] / (LAMBDA * FOCAL);
      const c = Math.cos(p), s = Math.sin(p);
      u += re[i] * c - im[i] * s; v += re[i] * s + im[i] * c;
    }
    return u * u + v * v;
  });
}
const power = ([re, im]) => { let s = 0; for (let i = 0; i < NQ; i++) s += re[i] ** 2 + im[i] ** 2; return s * NQ / 3; };
const grid = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

// Small fits.
function solve(A, y) {
  const n = y.length, M = A.map((r, i) => [...r, y[i]]);
  for (let i = 0; i < n; i++) {
    let p = i; for (let k = i; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k;
    [M[i], M[p]] = [M[p], M[i]];
    for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
function polyfit(x, y, deg, w = x.map(() => 1)) {
  const A = [], b = [];
  for (let i = 0; i <= deg; i++) {
    A.push(Array.from({ length: deg + 1 }, (_, j) => x.reduce((s, v, k) => s + w[k] * v ** (i + j), 0)));
    b.push(x.reduce((s, v, k) => s + w[k] * y[k] * v ** i, 0));
  }
  return solve(A, b);
}
// Gaussian fit: a parabola through log(y), weighted so that the bright points decide.
function gaussFit(x, y) {
  const top = Math.max(...y), keep = x.map((_, i) => i).filter(i => y[i] > .1 * top);
  const c = polyfit(keep.map(i => x[i]), keep.map(i => Math.log(y[i])), 2, keep.map(i => y[i] ** 2));
  const mid = -c[1] / (2 * c[2]);
  return { center: mid, curve: v => Math.exp(c[0] + c[1] * v + c[2] * v * v) };
}
// Midpoint between the two half-height crossings.
function edgeFit(x, y) {
  const half = Math.max(...y) / 2, cross = [];
  for (let i = 1; i < x.length; i++) if ((y[i] - half) * (y[i - 1] - half) < 0)
    cross.push(x[i - 1] + (x[i] - x[i - 1]) * (half - y[i - 1]) / (y[i] - y[i - 1]));
  return (cross[0] + cross[cross.length - 1]) / 2;
}
