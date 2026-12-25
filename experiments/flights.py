"""Arrays that lift, turn and stretch at once, with ghosts kept away from other atoms.

The code behind experiments 5 to 8, tested in simulation only. Three ideas:

* swap *half the array* at a time, so that ghosts are faint (``hold_array``);
* swap the *whole chord* by a step of your choice, so that ghosts land where nobody is (``fly``);
* let a planner choose the moment and the step of every swap (``plan_swaps``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from recipes import paired_powers, paper_fade, quick_fade, usual_powers
from scipy.optimize import linprog

import aodlkit as ak
from aodlkit.optics import Microscope

DEVICE = ak.AODLConfig()
K = DEVICE.lateral_scale  # um per MHz
CLIMB = 1 / (2 * DEVICE.axial_scale)  # MHz per us, for each um of height


# ---------------------------------------------------------------- quiet chords


def quiet(tones, duration: float, tries: int = 24, rounds: int = 3, seed: int = 0):
    """Choose starting phases that keep the crest of a channel low, for any set of tones.

    Works on the real thing: the loudness of the sum is sampled over the whole flight, and one
    phase after the other is turned to wherever the highest crest is lowest.
    """
    if len(tones) < 3:
        return tones
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, 4001)
    look = np.sort(rng.uniform(0, duration, 5000))
    parts = []
    for tone in tones:
        f = np.broadcast_to(
            tone.frequency(t) if callable(tone.frequency) else tone.frequency, t.shape
        )
        turns = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1] - 200) * np.diff(t))])
        a = tone.amplitude(look) if callable(tone.amplitude) else tone.amplitude
        parts.append(a * np.exp(2j * np.pi * np.interp(look, t, turns)))
    parts = np.array(parts)
    turn = np.exp(2j * np.pi * np.arange(16) / 16)

    def crest(phases):
        return np.abs(np.exp(2j * np.pi * phases) @ parts).max()

    best = min((rng.uniform(size=len(tones)) for _ in range(tries)), key=crest)
    for _ in range(rounds):
        for k in range(len(tones)):
            now = np.exp(2j * np.pi * best)
            rest = now @ parts - now[k] * parts[k]
            best[k] = np.argmin(np.abs(rest + turn[:, None] * parts[k]).max(1)) / 16
    return [ak.Tone(tone.frequency, tone.amplitude, p) for tone, p in zip(tones, best, strict=True)]


# ---------------------------------------------------------------- 5. swap half the array


def least_ghost(weights, rungs, columns: int) -> float:
    """The dimmest that the brightest ghost can be when A plays ``weights`` on ``rungs``.

    B may play any note at any loudness, as long as all ``columns`` sites are equally bright.
    """
    notes = columns + max(rungs)
    sites, ghosts = np.zeros((columns, notes + 1)), {}
    for p, rung in zip(weights, rungs, strict=True):
        for b in range(notes):
            place = b - rung
            if 0 <= place < columns:
                sites[place, b] += p
            else:
                ghosts.setdefault(place, np.zeros(notes + 1))[b] += p
    rows = np.array(list(ghosts.values()))
    rows[:, -1] = -1
    goal = np.zeros(notes + 1)
    goal[-1] = 1
    found = linprog(goal, A_ub=rows, b_ub=np.zeros(len(rows)), A_eq=sites, b_eq=np.ones(columns))
    return found.x[-1] if found.status == 0 else np.inf


def hold_array(style: str, columns: int, spacing: float, height: float, sites=1.0):
    """One ladder step of a row of tweezers held at ``height``, with one swap in the middle.

    ``style`` is ``"usual"``, ``"paired"`` (experiment 3), ``"half"`` (the ladder moves by half
    the array at a time) or ``"aim 2.5"`` (it moves by 2.5 sites, or any other number). ``sites``
    asks for slightly uneven light, to correct a measured ripple: one row per site, at times
    evenly spaced from -20 us to 20 us after the end. The notes play on for one filling time at
    both ends. Returns ``(rf, duration)``.
    """
    pitch = spacing / K
    rungs = {"usual": 1, "paired": 1, "half": columns // 2}.get(style)
    step = pitch * (rungs or float(style.split()[-1]))
    duration = step / (height * CLIMB)
    grid = np.linspace(-20, duration + 20, 2401)
    sites = np.broadcast_to(sites, (columns, grid.size))
    hang = DEVICE.fill_time
    progress = 2 * grid / duration - 0.5

    def tone(place, power):
        return ak.Tone(
            lambda t: DEVICE.f_center + height * CLIMB * (t - hang - 0.5 * duration) + place,
            lambda t: np.sqrt(np.interp(np.asarray(t) - hang, grid, power)),
        )

    first = -0.5 * (columns - 1) * pitch
    if style == "usual":
        old, new, b = usual_powers(progress, columns)
        edge = np.vstack([sites[:1], sites, sites[-1:]])
        notes = list(enumerate(b * (old * edge[:-1] + new * edge[1:])))
    elif rungs:  # `rungs` separate chains of sites, each swapped in pairs
        notes = []
        for chain in range(rungs):
            old, new, b = paired_powers(progress, columns // rungs, sites[chain::rungs])
            notes += [(chain + rungs * k, row) for k, row in enumerate(b)]
    if rungs:
        chord = [tone(first - 0.5 * step + k * pitch, row) for k, row in notes]
    else:
        fade = _fade(0.5 * duration)
        new, old = fade(grid - 0.5 * duration) ** 2, fade(0.5 * duration - grid) ** 2
        chord = [
            tone(first + k * pitch + side, power * sites[k])
            for side, power in ((0.5 * step, old), (-0.5 * step, new))
            for k in range(columns)
        ]
    a = [tone(0.5 * step, old), tone(-0.5 * step, new)]
    y = [ak.Tone(lambda t: DEVICE.f_center + height * CLIMB * (t - hang - 0.5 * duration))]
    long = duration + 2 * hang
    rf = ak.from_tones([a, quiet(chord, long), y, y], long, DEVICE)
    return ak.Waveforms(rf.samples, rf.sample_rate, rf.t0 - hang, rf.meta), duration


@lru_cache(maxsize=64)
def _designed(length: float):
    return quick_fade(length)


def _fade(length: float):
    """Loudness of an entering note: designed for level light when the fade is short."""
    return paper_fade(length) if length > 40 else _designed(round(length, 1))


# ---------------------------------------------------------------- 6 to 8. whole chords


@dataclass(frozen=True)
class Swap:
    """Replace every note on both crystals of one axis by a fresh one ``step`` MHz lower.

    A negative ``step`` starts the new notes higher up, for notes that fall (below the plane).
    """

    time: float  #: middle of the swap [us]
    step: float  #: [MHz]
    fade: float = 23.0  #: length of the cross-fade [us]
    half: bool = False  #: a half-array step: ``step`` must be half the width of an even array


@dataclass
class Flight:
    """Waveforms for a moving array, and the notes they were made from."""

    rf: ak.Waveforms
    duration: float
    columns: object
    rows: object
    height: object
    swaps: tuple
    notes: list = field(repr=False)

    def scope(self, average: float = 0.6) -> Microscope:
        return Microscope(self.rf, DEVICE, average=average)

    @property
    def light(self) -> float:
        """Share of the laser light in each tweezer, if the highest crest is full drive."""
        return float(np.prod(np.square(self.rf.meta["tone_level"])))

    def band(self) -> tuple[float, float]:
        """Lowest and highest audible note [MHz]."""
        t = np.linspace(0, self.duration + 2 * DEVICE.fill_time, 1500)  # the notes start early
        heard = [tone.frequency(t)[tone.amplitude(t) > 0.02] for ch in self.notes for tone in ch]
        heard = np.concatenate(heard)
        return float(heard.min()), float(heard.max())


def climb(height, duration: float):
    """How far all notes have climbed [MHz] at each time, for a height given in um."""
    t = np.linspace(-30, duration + 30, 8001)
    rate = CLIMB * height(np.clip(t, 0, duration))
    total = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(t))])
    total -= np.interp(0, t, total)
    return lambda s: np.interp(s, t, total)


def _chord(places, t):
    """Offsets of the notes on A (one) and B (one per site) that put sites at ``places``."""
    x = np.atleast_2d(places(np.atleast_1d(np.asarray(t, float))))
    middle = x.mean(0)
    return -0.5 * middle / K, (x - 0.5 * middle) / K


def fly(columns, rows, height, duration: float, swaps=((), ()), start=(None, None)) -> Flight:
    """Waveforms for an array of any shape on any flight.

    ``columns(t)`` and ``rows(t)`` give the x and y of every column and row in um, one line per
    site; ``height(t)`` gives the height of the array. ``swaps`` lists the swaps in x and in y.
    ``start`` is where each ladder begins, in MHz from the band centre; by default the notes of
    the first leg are centred in the band. The array waits at both ends for one filling time, so
    that no moment of the flight hears the notes begin or end.
    """
    hang, risen = DEVICE.fill_time, climb(height, duration)
    channels = []
    for places, plan, first in zip((columns, rows), swaps, start, strict=True):
        plan = sorted(plan, key=lambda s: s.time)
        if first is None:
            low, high = _room(places, risen, duration, 0, plan[0].time if plan else duration)
            first = 0.5 * (low + high)
        make = _half_chord if plan and plan[0].half else _whole_chord
        for tones in make(places, plan, lambda t, o=first: risen(t) + o, duration):
            late = [
                ak.Tone(
                    lambda t, f=tone.frequency: f(np.asarray(t, float) - hang),
                    lambda t, a=tone.amplitude: a(np.asarray(t, float) - hang),
                )
                for tone in tones
            ]
            channels.append(quiet(late, duration + 2 * hang))
    rf = ak.from_tones(channels, duration + 2 * hang, DEVICE)
    rf = ak.Waveforms(rf.samples, rf.sample_rate, rf.t0 - hang, rf.meta)
    return Flight(rf, duration, columns, rows, height, tuple(map(tuple, swaps)), channels)


def _whole_chord(places, plan, ladder, duration):
    """Notes of A and B when every swap replaces all of them."""
    count = np.atleast_2d(places(np.zeros(1))).shape[0]
    a, b = [], []
    for leg, below in enumerate(np.cumsum([0.0, *(s.step for s in plan)])):
        enter = plan[leg - 1] if leg else None
        leave = plan[leg] if leg < len(plan) else None

        def loud(t, enter=enter, leave=leave):
            up = _fade(enter.fade)(t - enter.time) if enter else np.ones_like(t)
            down = _fade(leave.fade)(leave.time - t) if leave else np.ones_like(t)
            return np.minimum(up, down)

        def note(t, k=None, below=below):
            on_a, on_b = _chord(places, np.clip(t, 0, duration))
            return DEVICE.f_center + ladder(t) - below + (on_a if k is None else on_b[k])

        a.append(ak.Tone(note, loud))
        b += [ak.Tone(lambda t, k=k, note=note: note(t, k), loud) for k in range(count)]
    return a, b


def _half_chord(places, plan, ladder, duration):
    """Notes of A and B when the ladder moves by half an evenly spaced array at each swap."""
    x = np.atleast_2d(places(np.linspace(0, duration, 50)))
    count, pitch = len(x), float(x[1, 0] - x[0, 0]) / K
    if count % 2 or np.ptp(np.diff(x, axis=0)) > 1e-6:
        raise ValueError("half steps need an even number of evenly spaced columns that keep apart")
    half = count // 2
    grid = np.arange(-30, duration + 30, 0.1)
    on_a, on_b = [np.ones(grid.size)], {k: np.ones(grid.size) for k in range(count)}
    lowest = 0  # the B note that serves the first site
    for s in plan:
        way = 1 if s.step > 0 else -1
        old, new, b = paired_powers((grid - s.time) / s.fade + 0.5, 2)
        on_a[-1] = np.where(grid < s.time - 0.5 * s.fade, on_a[-1], old)
        on_a.append(new)
        for chain in range(half):
            for k in range(3):
                name = lowest + chain + half * (k - 1 if way > 0 else 1 - k + 1)
                before = on_b.get(name, np.zeros(grid.size))
                on_b[name] = np.where(grid < s.time - 0.5 * s.fade, before, b[k])
        lowest -= way * half

    def loud(power):
        return lambda t: np.sqrt(np.interp(t, grid, power))

    def note(t, step, b=None):
        first, second = _chord(places, np.clip(t, 0, duration))
        place = first if b is None else second[0] + b * pitch
        return DEVICE.f_center + ladder(t) - step + place

    below = np.cumsum([0.0, *(half * pitch * np.sign(s.step) for s in plan)])
    a = [ak.Tone(lambda t, d=d: note(t, d), loud(p)) for d, p in zip(below, on_a, strict=True)]
    b = [ak.Tone(lambda t, k=k: note(t, 0.0, k), loud(p)) for k, p in sorted(on_b.items())]
    return a, b


def _room(places, risen, duration, begin, end):
    """Lowest and highest ladder position that keep every note in the band from begin to end."""
    hang = DEVICE.fill_time
    t = np.linspace(begin - hang, end + hang, 80)
    on_a, on_b = _chord(places, np.clip(t, 0, duration))
    every = np.vstack([on_a, on_b]) + risen(t)
    half = 0.5 * DEVICE.bandwidth
    return float((-half - every.min(0)).max()), float((half - every.max(0)).min())


# ---------------------------------------------------------------- where ghosts would land


def spot(distance, out_of_focus):
    """Light of a tweezer along one axis, ``distance`` um away and ``out_of_focus`` um above."""
    wide = 1 + (out_of_focus / DEVICE.rayleigh_range) ** 2
    return np.exp(-2 * distance**2 / (DEVICE.waist**2 * wide)) / np.sqrt(wide)


def ghost_chart(
    columns, rows, height, duration, atoms, axis, times, steps, *, fade=23.0, half=False
):
    """Worst ghost light on any atom, for a swap at each of ``times`` with each of ``steps``.

    ``atoms`` has one row per resting atom: x, y, z in um. The atoms on board count too, except
    for ``half`` steps, where notes are shared between sites on purpose.
    Shape ``(times, steps)``; 1 is the light of a full tweezer.
    """
    moving, across = (columns, rows) if axis == 0 else (rows, columns)
    atoms = np.asarray(atoms, float).reshape(-1, 3)
    chart = np.zeros((len(times), len(steps)))
    for i, time in enumerate(times):
        for part in (-0.4, -0.2, 0.0, 0.2, 0.4):  # through the swap
            now = np.clip([time + part * fade], 0, duration)
            place = np.atleast_2d(moving(now))[:, 0]
            side = np.atleast_2d(across(now))[:, 0]
            off = float(np.asarray(height(now)).ravel()[0]) - atoms[:, 2]
            wide = spot(atoms[:, 1 - axis, None] - side, off[:, None]).max(1)
            for sign in (1, -1):
                ghosts = place[:, None] + sign * K * np.asarray(steps)
                if half:  # the others fall on sites and are part of the plan
                    ghosts = ghosts[len(place) // 2 :] if sign > 0 else ghosts[: len(place) // 2]
                gap = np.abs(atoms[:, axis, None, None] - ghosts).min(1)
                light = (spot(gap, off[:, None]) * wide[:, None]).max(0) if len(atoms) else 0
                if not half:
                    own = np.abs(place[:, None, None] - ghosts).min(1)
                    light = np.maximum(light, spot(own, 0.0).max(0))
                level = 0.25 if half else max(np.cos(np.pi * part), 0) / 2
                chart[i] = np.maximum(chart[i], level * light)
    return chart


def plan_swaps(
    columns, rows, height, duration, atoms, axis, *, fade=23.0, half=False, busy=(), charge=0.01
):
    """Choose the moments and steps of all swaps on one axis, given where other atoms are.

    Every note must stay in the band. Among all ways to do that, this finds the one with the
    least ghost light on any atom, summed over the swaps, plus ``charge`` for each swap.
    ``busy`` lists swaps of the other axis, which are not allowed to overlap. With ``half``
    every step is half the array. Returns ``(start, swaps)`` for :func:`fly`.
    """
    places = columns if axis == 0 else rows
    risen = climb(height, duration)
    times = np.arange(0.6 * fade, duration - 0.6 * fade, 4.0)
    free = [all(abs(now - s.time) > 0.55 * (fade + s.fade) for s in busy) for now in times]
    tick, steps = 0.2, np.arange(0.6, 14, 0.2)
    if half:
        x = np.atleast_2d(places(np.zeros(1)))[:, 0]
        steps = np.array([(x[len(x) // 2] - x[0]) / K])
        tick = steps[0] / 24
    chart = ghost_chart(
        columns, rows, height, duration, atoms, axis, times, steps, fade=fade, half=half
    )
    chart[~np.array(free)] = np.inf
    slots = np.arange(-60, 60, tick)  # ladder positions [MHz]

    # Room for the ladder at every time, while the array waits at either end too.
    hang = DEVICE.fill_time
    t = np.linspace(-hang, duration + hang, 400)
    on_a, on_b = _chord(places, np.clip(t, 0, duration))
    every = np.vstack([on_a, on_b]) + risen(t)
    edge = 0.5 * DEVICE.bandwidth - 0.1
    low, high = -edge - every.min(0), edge - every.max(0)

    def fits(begin, end):
        inside = (t >= begin - max(0.5 * fade, hang)) & (t <= end + max(0.5 * fade, hang))
        return (slots >= low[inside].max()) & (slots <= high[inside].min())

    # The cheapest way to have just swapped at each time, onto each ladder position.
    moves = slots[:, None] - slots[None, :]  # from the old position (row) to the new (column)
    which = np.abs(np.abs(moves)[..., None] - steps).argmin(-1) if half else None
    if which is None:
        which = np.clip(np.rint((np.abs(moves) - steps[0]) / tick).astype(int), 0, len(steps) - 1)
    legal = np.abs(np.abs(moves) - steps[which]) < 0.4 * tick
    rising = np.interp(times, t, np.gradient(risen(t), t)) >= 0
    cost = np.full((len(times), len(slots)), np.inf)
    back = np.full((len(times), len(slots), 2), -1)
    for i, now in enumerate(times):
        way = (moves > 0) if rising[i] else (moves < 0)
        price = np.where(legal & way, chart[i][which], np.inf) + charge
        for j in range(-1, i):
            if j >= 0 and now - times[j] < 1.5 * fade:
                continue
            before = (
                np.where(fits(times[j], now), cost[j], np.inf)
                if j >= 0
                else (np.where(fits(0, now), 0.0, np.inf))
            )
            open_ = np.flatnonzero(np.isfinite(before))
            if not open_.size:
                continue
            total = before[open_, None] + price[open_]
            best = total.argmin(0)
            value = total[best, np.arange(len(slots))]
            better = value < cost[i]
            cost[i][better] = value[better]
            back[i][better] = np.stack([np.full(len(slots), j), open_[best]], 1)[better]
    ends = [(np.where(fits(0, duration), 0, np.inf), -1)]
    ends += [(np.where(fits(times[i], duration), cost[i], np.inf), i) for i in range(len(times))]
    value, i, k = min((c.min(), i, int(c.argmin())) for c, i in ends)
    if not np.isfinite(value):
        raise ak.RangeError("no set of swaps keeps all notes in the band; try a shorter fade")
    swaps = []
    while i >= 0:
        j, old = back[i, k]
        swaps.append(Swap(float(times[i]), float(slots[old] - slots[k]), fade, half))
        i, k = int(j), int(old)
    return float(slots[k]), tuple(reversed(swaps))


def regular_swaps(places, height, duration, step, *, fade=23.0, turn=0.0):
    """The careless way: one fixed ``step``, taken whenever the ladder has climbed that far."""
    risen = climb(height, duration)
    t = np.linspace(0, duration, 4000)
    rungs = np.arange(1, 200) * step - (0.5 - turn) * step
    times = np.interp(rungs[rungs < risen(t[-1])], risen(t), t)
    return 0.0, tuple(Swap(float(s), step, fade) for s in times if fade < s < duration - fade)


# ---------------------------------------------------------------- three routes to try them on


@dataclass(frozen=True)
class Route:
    """An array, where it should go, and the resting atoms it must not disturb."""

    columns: object
    rows: object
    height: object
    duration: float
    atoms: np.ndarray = field(repr=False)  #: x, y, z of each atom at rest [um]

    @property
    def path(self):
        return self.columns, self.rows, self.height, self.duration

    def swaps(self, half=False, fade=23.0):
        """Planned swaps for both axes, as ``(swaps, start)`` for :func:`fly`."""
        how = {"half": half, "fade": fade}
        first, x = plan_swaps(*self.path, self.atoms, 0, **how)
        second, y = plan_swaps(*self.path, self.atoms, 1, busy=x, **how)
        return (x, y), (first, second)

    def careless(self, step, fade=23.0):
        """One fixed step whenever the ladder has climbed that far, x and y in turn."""
        x = regular_swaps(self.columns, self.height, self.duration, step, fade=fade)[1]
        y = regular_swaps(self.rows, self.height, self.duration, step, fade=fade, turn=0.5)[1]
        return (x, y), (0.0, 0.0)

    def own_light(self, t):
        """Light that the array itself puts on each atom in passing, ghosts apart."""
        t = np.atleast_1d(t)
        off = self.height(t)[:, None] - self.atoms[:, 2]
        x = spot(self.columns(t).T[:, :, None] - self.atoms[:, 0], off[:, None]).max(1)
        return x * spot(self.rows(t).T[:, :, None] - self.atoms[:, 1], off[:, None]).max(1)


def _go(t, start, stop):
    """A smooth step from 0 to 1."""
    u = np.clip((np.asarray(t, float) - start) / (stop - start), 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def _lattice(xs, ys, z, taken):
    """Atoms on a grid, except where the array starts or lands."""
    return [
        (x, y, z)
        for x in xs
        for y in ys
        if not any(np.abs(c - x).min() < 1 and np.abs(r - y).min() < 1 for c, r in taken)
    ]


def _over_a_lattice(slide, height, duration, count=4):
    place = (np.arange(count) - (count - 1) / 2) * 20.0

    def columns(t):
        return place[:, None] - 10 + 30 * slide(np.atleast_1d(t))

    def rows(t):
        return place[:, None] + 0 * np.atleast_1d(np.asarray(t, float))

    taken = [(place - 10, place), (place + 20, place)]
    atoms = _lattice(np.arange(-90, 91, 10.0), np.arange(-50, 51, 10.0), 0.0, taken)
    return Route(columns, rows, height, duration, np.array(atoms))


def hop() -> Route:
    """A 4 x 4 array jumps 30 um over a filled lattice."""
    return _over_a_lattice(
        lambda t: _go(t, 90, 280), lambda t: 12 * (_go(t, 0, 140) - _go(t, 230, 370)), 370.0
    )


def weave() -> Route:
    """The same trip, first above the lattice and then below it."""
    return _over_a_lattice(
        lambda t: 0.5 * (_go(t, 60, 200) + _go(t, 300, 440)),
        lambda t: 12 * (_go(t, 0, 140) - 2 * _go(t, 140, 360) + _go(t, 360, 500)),
        500.0,
    )


def upstairs() -> Route:
    """A 4 x 2 array leaves one lattice, turns, stretches, and lands in another, 20 um higher."""

    def pitch(t):
        return 20 + 5 * _go(t, 140, 330)

    def columns(t):
        t = np.atleast_1d(np.asarray(t, float))
        return (np.arange(4) - 1.5)[:, None] * pitch(t) - 12.5 + 25 * _go(t, 120, 340)

    def rows(t):
        t = np.atleast_1d(np.asarray(t, float))
        return (np.arange(2) - 0.5)[:, None] * pitch(t) + 15 * _go(t, 120, 340)

    def height(t):
        return 10 * (_go(t, 0, 140) + _go(t, 330, 470))

    begin, end = ((columns(t)[:, 0], rows(t)[:, 0]) for t in (0, 560))
    atoms = _lattice(np.arange(-80, 81, 10.0), np.arange(-50, 61, 10.0), 0.0, [begin])
    above = np.arange(-4, 11) * 12.5
    atoms += _lattice(end[0][0] + above, end[1][0] + above[:-4], 20.0, [end])
    return Route(columns, rows, height, 560.0, np.array(atoms))


# ---------------------------------------------------------------- judging a flight


def light_on(scope, atoms, t):
    """Light of the moving array on resting ``atoms`` (x, y, z in um): shape (times, atoms)."""
    atoms = np.asarray(atoms, float).reshape(-1, 3)
    out = np.zeros((len(t), len(atoms)))
    for z in np.unique(atoms[:, 2]):
        here = atoms[:, 2] == z
        x, on_x = np.unique(atoms[here, 0], return_inverse=True)
        y, on_y = np.unique(atoms[here, 1], return_inverse=True)
        out[:, here] = scope.line(0, t, x, z)[:, on_x] * scope.line(1, t, y, z)[:, on_y]
    return out


def light_on_board(scope, route, t):
    """Light at every site of the flying array: shape (times, columns, rows)."""
    z = route.height(t)
    x = scope.line(0, t, np.atleast_2d(route.columns(t)).T, z)
    y = scope.line(1, t, np.atleast_2d(route.rows(t)).T, z)
    return x[:, :, None] * y[:, None, :]
