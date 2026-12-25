// The core idea on one axis: notes heard across the beam, and where the rays go.
'use strict';
const KNOBS = ['noteA', 'sweepA', 'noteB', 'sweepB'], KI = LAMBDA * 6500 / SOUND;
const PRESETS = {
  'At rest': [0, 0, 0, 0],
  'Move with B only': [0, 0, .5, 1.2],
  'Move with the pair': [-.25, -.6, .25, .6],
  'Hold a height': [0, .6, 0, .6],
};
$('presets').innerHTML = Object.keys(PRESETS).map(k => `<button>${k}</button>`).join('');
function setKnobs(values) { KNOBS.forEach((k, i) => { $(k).value = values[i]; }); drawIdea(); }
for (const b of $('presets').children) b.onclick = () => setKnobs(PRESETS[b.textContent]);
KNOBS.forEach(k => { $(k).oninput = () => drawIdea(); });

function drawIdea() {
  if ($('idea').hidden) return;
  const [nA, sA, nB, sB] = KNOBS.map(k => +$(k).value), rA = sA / 10, rB = sB / 10; // MHz, MHz per us
  const x = KI * (nB - nA), z = KI * 6500 / SOUND * (rA + rB), speed = KI * (rB - rA);
  const signed = v => (Math.abs(v) < .005 ? 0 : v).toFixed(2);
  $('noteAv').textContent = `${(100 + nA).toFixed(2)} MHz`; $('noteBv').textContent = `${(100 + nB).toFixed(2)} MHz`;
  $('sweepAv').textContent = `${signed(sA)} MHz per 10 us`; $('sweepBv').textContent = `${signed(sB)} MHz per 10 us`;
  const flat = Math.abs(z) < .4, still = Math.abs(speed) < .04;
  $('verdict').textContent = flat && still ? 'The gap is even and steady: a tweezer at rest.'
    : flat ? 'Both lines tilt together, so the gap is even: the tweezer moves and stays sharp in the plane.'
    : still ? 'The lines tilt opposite ways, so the gap is a wedge. A wedge is a lens: the tweezer sits still, out of the plane.'
    : 'The gap is a wedge while the tweezer moves: it leaves the plane. If the other axis does not match, that is astigmatism.';
  $('where').textContent = `x = ${x.toFixed(1)} um, height = ${(Math.abs(z) < .05 ? 0 : z).toFixed(1)} um, speed = ${(Math.abs(speed) < .005 ? 0 : speed).toFixed(2)} m/s`;

  const font = '13px "Helvetica Neue",Arial,sans-serif', soft = css('--soft'), ink = css('--ink'), red = css('--accent');
  { // Notes heard across the beam.
    const [g, w, h] = fitCanvas($('notes')), L = 46, X = q => L + (q / BEAM + 1) / 2 * (w - L - 12), Y = f => 28 + (1.7 - f) / 3.4 * (h - 74);
    const A = q => nA + rA * q / SOUND, B = q => nB - rB * q / SOUND;
    g.font = font; g.strokeStyle = css('--line'); g.fillStyle = soft; g.textAlign = 'right';
    g.lineWidth = 1;
    for (const f of [-1, 0, 1]) { g.beginPath(); g.moveTo(L, Y(f)); g.lineTo(w - 12, Y(f)); g.stroke(); g.fillText(100 + f, L - 7, Y(f) + 4); }
    g.textAlign = 'left'; g.fillText('MHz heard', 4, 14);
    g.fillStyle = rgba(soft, .2); g.beginPath(); g.moveTo(X(-BEAM), Y(A(-BEAM))); g.lineTo(X(BEAM), Y(A(BEAM))); g.lineTo(X(BEAM), Y(B(BEAM))); g.lineTo(X(-BEAM), Y(B(-BEAM))); g.fill();
    [[A, '--c0', 6], [B, '--c1', 3]].forEach(([f, c, width]) => { g.strokeStyle = css(c); g.lineWidth = width; g.beginPath(); g.moveTo(X(-BEAM), Y(f(-BEAM))); g.lineTo(X(BEAM), Y(f(BEAM))); g.stroke(); });
    g.fillStyle = css('--c0'); g.fillRect(w - 110, 5, 10, 10); g.fillStyle = css('--c1'); g.fillRect(w - 56, 5, 10, 10);
    g.fillStyle = ink; g.fillText('A', w - 95, 14); g.fillText('B', w - 41, 14);
    g.fillStyle = soft; g.textAlign = 'center'; g.fillText('position across the 3 mm beam', (L + w) / 2, h - 10);
    g.textAlign = 'left'; g.fillText('sound of B \u2192', L, h - 28); g.textAlign = 'right'; g.fillText('\u2190 sound of A', w - 12, h - 28);
  }
  { // Rays near the focus, to scale with each other.
    const [g, w, h] = fitCanvas($('rays')), X = v => 14 + (v + 26) / 52 * (w - 28), Y = u => (h - 24) / 2 - u / 22 * (h - 24) / 2;
    g.font = font; g.setLineDash([3, 4]); g.strokeStyle = soft; g.beginPath(); g.moveTo(X(0), 18); g.lineTo(X(0), h - 24); g.stroke(); g.setLineDash([]);
    g.save(); g.beginPath(); g.rect(0, 0, w, h - 24); g.clip(); g.strokeStyle = rgba(red, .6); g.lineWidth = 1.5;
    for (let k = -5; k <= 5; k++) { const q = k / 5 * BEAM, at = v => x + q * (v - z) / 6500; g.beginPath(); g.moveTo(X(-26), Y(at(-26))); g.lineTo(X(26), Y(at(26))); g.stroke(); }
    g.fillStyle = red; g.beginPath(); g.arc(X(z), Y(x), 5, 0, 7); g.fill(); g.restore();
    g.fillStyle = soft; g.textAlign = 'center'; g.fillText('the plane', X(0), 13);
    for (const v of [-20, -10, 0, 10, 20]) g.fillText(v ? v : '0', X(v), h - 8);
    g.textAlign = 'left'; g.fillText('height (um)', 4, h - 24);
  }
}
$('tab-idea').onclick = () => {
  for (const name of ['bench', 'fly', 'idea']) { $(name).hidden = name !== 'idea'; $('tab-' + name).setAttribute('aria-selected', name === 'idea'); }
  drawIdea();
};
for (const name of ['bench', 'fly']) $('tab-' + name).addEventListener('click', () => { $('idea').hidden = true; $('tab-idea').setAttribute('aria-selected', false); });
setKnobs(PRESETS['Move with the pair']);
addEventListener('resize', drawIdea);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', drawIdea);
if (location.hash === '#idea') $('tab-idea').click();
