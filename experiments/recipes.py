"""The code behind the four experiments, ready to copy.

These are ideas tested in simulation. They change only what the waveform generator plays:
the path, the loudness of the tones, or their phases. Nothing here has met a real device.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, ifft
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, least_squares, linprog, minimize
from scipy.special import j1

import aodlkit as ak
from aodlkit.atoms import Atom

# ---------------------------------------------------------------- 1. lead the atom


def soft_push(ramp: float = 0.05):
    """A profile for ``ak.line``: push at full strength, then brake at full strength.

    ``ramp`` is the part of the move over which each corner is rounded off.
    """
    u = np.linspace(0, 1, 4001)
    push = np.interp(
        u, [0, ramp, 0.5 - ramp / 2, 0.5 + ramp / 2, 1 - ramp, 1], [0, 1, 1, -1, -1, 0]
    )
    push = np.sin(0.5 * np.pi * push)  # no sudden corners
    push -= push.mean()
    place = np.cumsum(np.cumsum(push))
    return lambda s: np.interp(s, u, place / place[-1])


def lead(path, config=None, atom=None):
    """Tell the tweezer where to be so that the *atom* follows ``path``.

    Two small shifts, both proportional to the acceleration:

    * the atom hangs behind the tweezer that pulls it, so go ahead by that much;
    * the tweezer cuts corners, because the beam averages over the sound inside it, so it already
      leads a little by itself.

    ``path`` should rest for 10 us or so at both ends. Only sideways motion is corrected.
    """
    config, atom = config or ak.AODLConfig(), atom or Atom()
    t = np.arange(-30, path.duration + 30, 0.02)
    want = path(np.clip(t, 0, path.duration)).copy()

    calm = np.hanning(103)[1:-1]  # 2 us wide: faster changes are lost in the beam anyway
    calm /= calm.sum()

    def bend(x):
        x = np.gradient(np.gradient(x, t, axis=1), t, axis=1)
        return np.stack([np.convolve(np.pad(row, 50, "edge"), calm, "valid") for row in x])

    # Where in a Gaussian well is the slope just enough to pull this hard?
    pull = bend(want[:2])
    size = np.hypot(*pull)
    w = config.waist
    behind = np.linspace(0, w / 2, 1001)
    slope = 4 * atom.depth * behind / w**2 * np.exp(-2 * (behind / w) ** 2)
    ahead = pull * np.interp(size, slope, behind) / np.maximum(size, 1e-12)
    # The beam averages the tune over +-w/(2v); undo it to first order.
    blur = (config.beam_radius / config.sound_speed) ** 2 / 4
    want[:2] += ahead - blur * (pull + bend(ahead))
    return ak.parametric(lambda s: [np.interp(s, t, x) for x in want], path.duration)


# ---------------------------------------------------------------- 2. quicker hand-overs


def paper_fade(duration: float):
    """Loudness of a new tone against time from mid-swap: the paper's shape."""
    return lambda t: np.sqrt(np.sin(0.5 * np.pi * np.clip(t / duration + 0.5, 0, 1)))


def swap_light(loudness, t, config=None):
    """Light on the atom at times ``t`` during a swap, old and new tweezer together."""
    config = config or ak.AODLConfig()
    q, beam = _across(config)
    t = np.asarray(t, float)[:, None]
    new = (loudness(t + q) * loudness(t - q)) @ beam
    old = (loudness(-t - q) * loudness(-t + q)) @ beam
    return new**2 + old**2


def quick_fade(duration: float, config=None, knots: int = 22):
    """A fade designed for the light that comes out, not for the loudness that goes in.

    The loudness is free at ``knots`` times; least squares makes the light level.
    """
    config = config or ak.AODLConfig()
    when = np.linspace(-0.5 * duration, duration, knots)
    t = np.linspace(0, duration, 81)

    def shape(x):
        curve = PchipInterpolator(when, np.r_[0, x])
        return lambda s: np.where(s <= when[0], 0, curve(np.clip(s, when[0], when[-1])))

    def miss(x):
        level = x[-1] ** 4
        uneven = (swap_light(shape(x), t, config) - level) / (level + 0.05)
        return np.r_[60 * uneven, 3 * (1 - x[-1]), 0.02 * np.diff(np.r_[0, x], 2)]

    start = np.clip(paper_fade(duration)(when[1:]), 0.02, 0.97)
    best = least_squares(miss, start, bounds=(0, 1), max_nfev=100)
    return shape(best.x)


def fade_time(height: float, config=None) -> float:
    """Length of each fade when a tweezer is held at ``height``, fading half the time [us]."""
    config = config or ak.AODLConfig()
    step = config.bandwidth / 1.5
    return 0.5 * step * 2 * config.axial_scale / height


def hold_high(height: float, duration: float, loudness, config=None):
    """Hold one tweezer at ``height`` with hand-overs shaped by ``loudness``."""
    config = config or ak.AODLConfig()
    fade = fade_time(height, config)
    cycle, step = 2 * fade, config.bandwidth / 1.5
    channels = []
    for shift in (0.0, 0.5):  # x and y take turns
        tones = []
        for k in range(-int(duration / cycle) - 2, int(duration / cycle) + 3):

            def place(t, k=k + shift):  # on the ladder, in steps from the middle
                return (t - 0.5 * duration) / cycle + k

            if place(0) > 1.2 or place(duration) < -1.2:
                continue
            tones.append(
                ak.Tone(
                    lambda t, p=place: config.f_center + step * p(t),
                    lambda t, p=place: np.minimum(
                        loudness(p(t) * cycle + fade), loudness(fade - p(t) * cycle)
                    ),
                )
            )
        channels += [tones, tones]
    return ak.from_tones(channels, duration, config)


def _across(config):
    """Places across the beam as times of travel [us], and the weight of the light there."""
    q = np.linspace(-0.5, 0.5, 81) * config.fill_time
    beam = np.exp(-((q * config.sound_speed / config.beam_radius) ** 2))
    return q, beam / beam.sum()


# ---------------------------------------------------------------- 3. fewer ghosts


def least_ghost(columns: int, ratio: float) -> float:
    """The dimmest that the brighter ghost can be, for any loudness of the B tones.

    ``ratio`` is the power of the new A tone over that of the old one.
    """
    n = columns
    sites = np.zeros((n, n + 2))
    for j in range(n):
        sites[j, j], sites[j, j + 1] = 1, ratio
    ghosts = np.zeros((2, n + 2))
    ghosts[0, 0], ghosts[1, n], ghosts[:, -1] = ratio, 1, -1
    goal = np.zeros(n + 2)
    goal[-1] = 1
    return linprog(goal, A_ub=ghosts, b_ub=[0, 0], A_eq=sites, b_eq=np.ones(n)).x[-1]


def usual_powers(progress, columns: int):
    """Powers of (old A, new A, B tones) through a swap: the paper's way."""
    angle = 0.5 * np.pi * np.clip(progress, 0, 1)
    b = np.ones((columns + 1, np.size(progress)))
    b[0] = np.sin(0.5 * np.pi * np.clip(progress / 0.06, 0, 1)) ** 4
    b[-1] = np.sin(0.5 * np.pi * np.clip((1 - progress) / 0.06, 0, 1)) ** 4
    return np.cos(angle) ** 2, np.sin(angle) ** 2, b


def paired_powers(progress, columns: int, sites=1.0):
    """The same, but B is played so that sites stay level and the ghosts have no partner.

    Halfway, both A tones are equally strong and B plays every second tone at double power.
    ``sites`` can ask for slightly uneven light, to correct a measured ripple.
    """
    u = np.clip(np.asarray(progress, float), 0, 1)
    first = u < 0.5
    v = np.where(first, 2 * u, 2 - 2 * u)
    ratio = v**3 * (10 - 15 * v + 6 * v**2)  # weak A tone over strong A tone
    strong, weak = 1 / (1 + ratio), ratio / (1 + ratio)
    sites = np.broadcast_to(sites, (columns, u.size))
    up, down = np.zeros((2, columns + 1, u.size))
    # Site k is lit twice: old A with B tone k + 1, and new A with B tone k.
    for k in range(columns):  # old A is strong: solve from the end whose ghost is worst
        up[k + 1] = (sites[k] - weak * up[k]) / strong
    for k in reversed(range(columns)):
        down[k] = (sites[k] - weak * down[k + 1]) / strong
    b = np.maximum(np.where(first, up, down), 0)
    return np.where(first, strong, weak), np.where(first, weak, strong), b


def swap(powers, columns: int, spacing: float, height: float, config=None, **options):
    """Waveforms for one ladder step of an array held at ``height``, with the swap mid-way.

    Returns the waveforms and their length [us]. y holds a single row, to keep things clear.
    """
    config = config or ak.AODLConfig()
    step = spacing / config.lateral_scale
    climb = height / (2 * config.axial_scale)
    duration = step / climb
    t = np.linspace(-20, duration + 20, 2401)
    old, new, b = powers(2 * t / duration - 0.5, columns, **options)

    def tone(place, power, phase=0.0):
        return ak.Tone(
            lambda s: config.f_center + climb * (s - 0.5 * duration) + place * step,
            lambda s: np.sqrt(np.interp(s, t, power)),
            phase,
        )

    a = [tone(0.5, old), tone(-0.5, new)]
    b = [
        tone(0.5 + k - 0.5 * (columns + 1), row, k * (k - 1) / (2 * columns))
        for k, row in enumerate(b)
    ]
    y = [ak.Tone(lambda s: config.f_center + climb * (s - 0.5 * duration))]
    return ak.from_tones([a, b, y, y], duration, config), duration


# ---------------------------------------------------------------- 4. more light


def loudest(phases, points: int = 512) -> float:
    """Highest crest of equal, evenly spaced tones, over the crest of one tone."""
    n = len(phases)
    x = np.arange(points) / points
    return float(np.abs(np.exp(2j * np.pi * (np.outer(x, np.arange(n)) + phases)).sum(1)).max())


def quadratic_phases(n: int) -> np.ndarray:
    """The usual choice (Schroeder), in turns."""
    k = np.arange(n)
    return k * (k - 1) / (2 * n)


def best_phases(n: int, tries: int = 20, seed: int = 1) -> np.ndarray:
    """Search for the phases with the lowest crest, starting from many random ones."""
    x = np.arange(8 * n) / (8 * n)
    waves = np.exp(2j * np.pi * np.outer(x, np.arange(n)))

    def crest(free, power=12):
        z = waves * np.exp(2j * np.pi * np.r_[0, 0, free])
        total = z.sum(1)
        size = np.abs(total)
        mean = np.mean(size**power)
        # d|total|/d(phase k) = Im(conj(total) * -wave k) / |total|, in turns
        slope = -2 * np.pi * np.imag(np.conj(total)[:, None] * z[:, 2:])
        slope = np.mean(size[:, None] ** (power - 2) * slope, axis=0) * mean ** (1 / power - 1)
        return mean ** (1 / power), slope

    rng = np.random.default_rng(seed)
    runs = [minimize(crest, rng.random(n - 2), jac=True, method="BFGS") for _ in range(tries)]
    found = [np.r_[0, 0, run.x] % 1 for run in runs]
    return min(found, key=loudest)


def pre_distort(rf, channel: int, depth: float, config=None):
    """Bend the drive so that the crystal's own bending undoes it.

    A crystal driven ``depth`` radians deep answers to loudness ``m`` with ``J1(depth m)``.
    The sum of tones has a slowly varying loudness; replace it by the one whose *answer* is
    what was wanted. ``channel`` is the one with many tones.
    """
    config = config or ak.AODLConfig()
    samples = rf.samples.astype(float).copy()
    freq = np.fft.fftfreq(samples.shape[1], 1 / rf.sample_rate)
    wave = 2 * ifft(np.where(freq > 0, fft(samples[channel]), 0))
    size = np.abs(wave)
    peak = brentq(lambda x: j1(x + 1e-4) - j1(x - 1e-4), 1.5, 2.2)
    m = np.linspace(0, min(1, peak / depth), 4001)
    answer = 2 * j1(depth * m) / depth
    wanted = size / size.max() * answer[-1]
    wave = np.interp(wanted, answer, m) * np.exp(1j * np.angle(wave))
    # The correction lives a little outside the band. Allow it half a band on each side.
    reach = config.bandwidth
    spectrum = np.where(np.abs(np.abs(freq) - config.f_center) < reach, fft(wave), 0)
    wave = ifft(spectrum).real
    top = np.abs(wave).max()
    samples[channel] = wave / top
    level = list(rf.meta["tone_level"])
    level[channel] *= answer[-1] / top
    meta = {**rf.meta, "tone_level": level}
    return ak.Waveforms(samples.astype(np.float32), rf.sample_rate, rf.t0, meta)
