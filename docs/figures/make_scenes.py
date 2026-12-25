"""More animations for tutorials 3, 4 and 8: ``python make_scenes.py [name ...]``.

Near the focus everything is drawn to scale. Each ray leaves the final lens at its own place in
the beam, and is aimed by the notes that this place hears at that moment. The camera pictures
are not made of rays: they are the diffraction of the simulated RF.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from make_lessons import clean, head
from make_tutorials import (
    BEND,
    COLORS,
    CROSS,
    FOCAL,
    GAP,
    GRID,
    HERE,
    INK,
    RAY,
    RED,
    RELAY,
    SHOWN,
    SOFT,
    TILT,
    C,
    K,
    Tune,
    crystal,
    ease,
    lens,
    trace,
    write,
)  # fmt: skip

import aodlkit as ak
from aodlkit.optics import Microscope

sys.path.insert(0, str(HERE.parents[1] / "experiments"))
import flights
from recipes import paired_powers, usual_powers

SLOPE = C.beam_radius / C.focal_length  # of the ray at the edge of the beam
CHANNEL = {"Ax": "#2a78d6", "Bx": "#eb6834", "Ay": "#7fb2ec", "By": "#f5ab8b"}
VIOLET, GREEN, GOLD = "#7a1fa2", "#0f8a6a", "#e08a00"


# ---------------------------------------------------------------- drawing in 3D


class Eye:
    """A camera without perspective, so that lengths stay comparable."""

    def __init__(self, turn=-55.0, tilt=18.0):
        a, b = np.deg2rad([turn, tilt])
        self.right = np.array([-np.sin(a), np.cos(a), 0])
        self.up = np.array([-np.cos(a) * np.sin(b), -np.sin(a) * np.sin(b), np.cos(b)])

    def __call__(self, x, y, z):
        r = np.stack(np.broadcast_arrays(x, y, z)).astype(float)
        return np.tensordot(self.right, r, 1), np.tensordot(self.up, r, 1)


def beam_rays(rings=((1.0, 16), (0.55, 8))):
    """Places in the round beam, in beam radii."""
    out = []
    for radius, count in rings:
        turn = np.linspace(0, 2 * np.pi, count, endpoint=False) + 0.2
        out.append(np.stack([radius * np.cos(turn), radius * np.sin(turn)]))
    return np.hstack(out)


BEAM = beam_rays()


def aimed(notes, t):
    """Where each ray crosses the atom plane [um], from the notes that it hears."""
    a_x, b_x, a_y, b_y = notes
    p, q = BEAM * CROSS
    return K * (b_x(t + p) - a_x(t - p)), K * (b_y(t + q) - a_y(t - q))


def cone(ax, eye, x0, y0, low, high, color=RED, alpha=0.6, width=1.1):
    """The rays between two heights, given where they cross the atom plane."""
    z = np.array([low, high], float)
    for k in range(BEAM.shape[1]):
        u, v = eye(x0[k] - BEAM[0, k] * SLOPE * z, y0[k] - BEAM[1, k] * SLOPE * z, z)
        ax.plot(u, v, color=color, lw=width, alpha=alpha * (1 if k < 16 else 0.7), zorder=3)


def floor(ax, eye, half_x, half_y, step=10, z=0.0, color=GRID):
    """A ruled plane."""
    for x in np.arange(-half_x, half_x + 1e-6, step):
        ax.plot(*eye(x, np.array([-half_y, half_y]), z), color=color, lw=0.9, zorder=1)
    for y in np.arange(-half_y, half_y + 1e-6, step):
        ax.plot(*eye(np.array([-half_x, half_x]), y, z), color=color, lw=0.9, zorder=1)


def flat(value):
    return lambda t: value + 0 * np.asarray(t, float)


def bump(t, start, stop, ramp):
    """Rises from 0 to 1 after ``start`` and comes back before ``stop``."""
    return ease((t - start) / ramp) - ease((t - stop + ramp) / ramp)


def swept(rate, begin, end):
    """The integral of ``rate`` [MHz/us], as a function."""
    s = np.linspace(begin, end, 12000)
    total = np.concatenate([[0], np.cumsum(rate(s)[1:] * np.diff(s))])
    return lambda t: np.interp(t, s, total)


CLIMB = 1 / (2 * C.axial_scale)  # MHz per us, for each um of height


# ---------------------------------------------------------------- tutorial 3


def knobs():
    """Four knobs: two steer, two focus; one of them alone makes a line."""
    leg = 60.0

    def x(t):
        return 13 * (bump(t, 4, 30, 12) - bump(t, 30, 56, 12))

    def y(t):
        return 13 * (bump(t, leg + 4, leg + 30, 12) - bump(t, leg + 30, leg + 56, 12))

    def both(t):
        return 16 * bump(t, 2 * leg + 2, 3 * leg - 2, 20)

    def only(t):
        return 16 * bump(t, 3 * leg + 2, 4 * leg - 2, 20)

    rise_x = swept(lambda s: CLIMB * (both(s) + only(s)), -30, 4 * leg + 30)
    rise_y = swept(lambda s: CLIMB * both(s), -30, 4 * leg + 30)
    middle_x, middle_y = 0.5 * rise_x(4 * leg), 0.5 * rise_y(4 * leg)
    notes = (
        lambda t: 100 - x(t) / K / 2 + rise_x(t) - middle_x,
        lambda t: 100 + x(t) / K / 2 + rise_x(t) - middle_x,
        lambda t: 100 - y(t) / K / 2 + rise_y(t) - middle_y,
        lambda t: 100 + y(t) / K / 2 + rise_y(t) - middle_y,
    )
    rf = ak.from_frequencies(lambda t: tuple(n(t) for n in notes), 4 * leg, C)
    times = np.linspace(2, 4 * leg - 2, 112)
    scope = Microscope(rf, C)
    u = np.linspace(-20, 20, 161)
    height = both(times) + 0.5 * only(times)
    pictures = [
        (scope.line(1, times, u, z)[:, :, None] * scope.line(0, times, u, z)[:, None, :])
        for z in (0.0, height)
    ]
    words = (
        (
            "Knob 1: B up, A down, on the x pair",
            "The gap between the notes grows. All rays turn together: the tweezer goes along x.",
        ),
        (
            "Knob 2: B up, A down, on the y pair",
            "The same on the other axis: the tweezer goes along y.",
        ),
        (
            "Knob 3: all four notes climb",
            "Each ray is turned by its own amount, so they meet higher up. The tweezer rises.",
        ),
        (
            "What to avoid: only the x pair climbs",
            "The x rays meet above, the y rays still meet below: two crossed lines instead of a spot.",
        ),
    )
    eye = Eye(-58, 16)

    def one(k):
        t = times[k]
        stage = min(int(t // leg), 3)
        fig = plt.figure(figsize=(12, 6.6))
        head(fig, *words[stage])
        ax = fig.add_axes((0.0, 0.01, 0.52, 0.86))
        floor(ax, eye, 20, 20)
        cone(ax, eye, *aimed(notes, t), -34, 40)
        z_x, z_y = both(t) + only(t), both(t)
        for z, along in ((z_x, 0), (z_y, 1)):
            if stage == 3 and abs(z_x - z_y) > 2:  # each axis draws the other into a line
                reach = SLOPE * abs(z_x - z_y) * np.array([-1, 1])
                line = (x(t) + 0 * reach, reach, z) if along == 0 else (reach, y(t) + 0 * reach, z)
                ax.plot(*eye(*line), color=INK, lw=3.5, zorder=5, solid_capstyle="round")
        if stage < 3 or abs(z_x - z_y) <= 2:
            ax.plot(*eye(x(t), y(t), z_x), "o", mfc="none", mec=INK, ms=13, mew=2, zorder=5)
            ax.plot(*eye(x(t), y(t), np.array([0, z_x])), color=INK, lw=1, ls=":", zorder=4)
        for text, at in (("x", (24, 0, 0)), ("y", (0, 24, 0))):
            ax.text(*eye(*at), text, fontsize=13, color=SOFT, ha="center")
        ax.text(*eye(-20, -20, -6), "atom plane, 40 um wide", fontsize=9.5, color=SOFT)
        ax.set(xlim=(-31, 31), ylim=(-38, 44), aspect="equal")
        ax.axis("off")

        tune = fig.add_axes((0.58, 0.53, 0.40, 0.29))
        s = np.linspace(0, 4 * leg, 600)
        for name, f, wide in zip(CHANNEL, notes, (5, 2.4, 5, 2.4), strict=True):
            tune.plot(s, f(s), color=CHANNEL[name], lw=wide, label=name)
        tune.axvline(t, color=INK, lw=1.2)
        for q in range(1, 4):
            tune.axvline(q * leg, color=GRID, lw=1)
        tune.set(xlim=(0, 4 * leg), ylim=(95.5, 104.5), yticks=[96, 100, 104])
        tune.legend(frameon=False, ncols=4, fontsize=9.5, loc="upper left")
        clean(tune, "The four notes (MHz)", "time (us)", "")
        for j, (stack, name) in enumerate(
            zip(pictures, ("Camera in the atom plane", "Camera at the tweezer"), strict=True)
        ):
            cam = fig.add_axes((0.58 + 0.21 * j, 0.075, 0.19, 0.345))
            cam.imshow(np.sqrt(stack[k]), extent=(-20, 20, -20, 20), origin="lower",
                       cmap="inferno", vmin=0, vmax=1)  # fmt: skip
            cam.set(xticks=[-20, 0, 20], yticks=[-20, 0, 20])
            clean(cam, name, "x (um)", "y (um)" if j == 0 else "")
        return fig, 1400 if k in (0, 111) or (k % 28) == 14 else 120

    write("scene_knobs", (one(k) for k in range(len(times))))


def hold():
    """Holding x costs nothing. Holding z uses up the band, and then the tweezer falls."""
    T, top = 190.0, 20.0

    def slide(t):
        return 12 * ease((np.asarray(t, float) - 5) / 40)

    still = (lambda t: 100 - slide(t) / K / 2, lambda t: 100 + slide(t) / K / 2)
    rise = swept(lambda s: CLIMB * top * ease((s - 5) / 40), -30, T + 40)

    def climbing(t):
        return np.minimum(91.0 + rise(t), 110.0)

    end = float(np.interp(19.0, rise(np.linspace(0, T, 4000)), np.linspace(0, T, 4000)))
    times = np.linspace(0, T - 4, 95)
    u, z = np.linspace(-16, 16, 97), np.linspace(-14, 32, 70)
    films = []
    for notes in ((*still, flat(100.0), flat(100.0)), (climbing,) * 4):
        scope = Microscope(
            ak.from_frequencies(lambda t, n=notes: tuple(f(t) for f in n), T, C), C, average=0.0
        )
        stack = np.stack([scope.line(0, times, u, v) for v in z], 1)
        stack *= np.stack([scope.line(1, times, [0.0], v)[:, 0] for v in z], 1)[:, :, None]
        films.append(stack)

    def one(k):
        t = times[k]
        fig = plt.figure(figsize=(12, 6.8))
        gone = t > end
        head(
            fig,
            "Holding a place, and holding a height",
            "The band has run out. The notes stop climbing, and the tweezer drops back into the plane."
            if gone
            else "Left: once there, the notes rest. Right: once there, the notes must keep climbing.",
        )
        for j, (film, name) in enumerate(
            zip(films, ("Stay at x = 12 um", f"Stay at z = {top:.0f} um"), strict=True)
        ):
            left = 0.06 + 0.49 * j
            ax = fig.add_axes((left, 0.40, 0.42, 0.42))
            ax.imshow(np.sqrt(film[k]), extent=(-16, 16, -14, 32), origin="lower", cmap="inferno",
                      vmin=0, vmax=1, aspect="auto")  # fmt: skip
            ax.axhline(0, color="white", lw=0.8, ls=":")
            goal = (slide(t), 0) if j == 0 else (0, top * ease((t - 5) / 40))
            ax.plot(*goal, "o", mfc="none", mec="#7fe3d0", ms=20, mew=2)
            clean(ax, f"{name}: side view", "x (um)", "z (um)" if j == 0 else "")
            band = fig.add_axes((left, 0.09, 0.42, 0.20))
            s = np.linspace(0, t, 300)
            for f, color, wide in zip(
                still if j == 0 else (climbing, climbing), COLORS, (5, 2), strict=False
            ):
                band.plot(s, f(s), color=color, lw=wide)
            for edge in (90, 110):
                band.axhline(edge, color=RED, lw=1.5)
            band.set(xlim=(0, T), ylim=(88.5, 111.5), yticks=[90, 100, 110])
            now = still[1](t) if j == 0 else climbing(t)
            band.plot(t, now, "o", color=INK, ms=6)
            left_over = 100 * (1 if j == 0 else (110 - climbing(t)) / 19)
            clean(band, f"Notes (red: ends of the band), {left_over:.0f}% of the climb left"
                  if j else "Notes A and B (red: ends of the band)", "time (us)", "MHz")  # fmt: skip
        pause = 2500 if k in (0, 94) or abs(t - 60) < 1 else 130
        return fig, pause

    write("scene_hold", (one(k) for k in range(len(times))))


def helix():
    """A full 3D flight: rays, trail and the four notes."""
    T, radius, top = 200.0, 13.0, 18.0

    def turn(t):
        return 2 * np.pi * 1.5 * ease(np.asarray(t, float) / T)

    path = ak.parametric(
        lambda t: [
            radius * (1 - np.cos(turn(t))) - radius,
            radius * np.sin(turn(t)),
            top * np.sin(0.5 * np.pi * ease(np.asarray(t, float) / T)) ** 2,
        ],
        T,
    )
    plan = ak.plan(path, C)
    slots = [plan.slots(ch)[0] for ch in range(4)]
    notes = [
        lambda t, ch=ch, s=s: plan.frequency(ch, s, np.atleast_1d(t)) for ch, s in enumerate(slots)
    ]
    times = np.linspace(4, T - 4, 100)
    seen = Microscope(plan.render(), C).track(times, path(times))
    want = path(times)
    s = np.linspace(0, T, 500)
    line = path(s)
    u = np.linspace(-5, 5, 61)
    scope = Microscope(plan.render(), C)
    across = scope.line(0, times, want[0][:, None] + u, want[2])
    down = scope.line(1, times, want[1][:, None] + u, want[2])

    def one(k):
        t, r = times[k], want[:, k]
        eye = Eye(-60 + 30 * k / len(times), 20)
        fig = plt.figure(figsize=(12, 6.6))
        head(fig, "Any path you like", "Four notes steer and focus at once. "
             "Dots: where the simulated tweezer was. Line: what was asked for.")  # fmt: skip
        ax = fig.add_axes((0.0, 0.01, 0.55, 0.86))
        floor(ax, eye, 20, 20)
        ax.plot(*eye(line[0], line[1], 0), color=SOFT, lw=1, ls=":", zorder=2)
        ax.plot(*eye(*line), color=INK, lw=1.3, zorder=4)
        cone(ax, eye, *aimed(notes, t), -24, 36, alpha=0.5)
        got = np.vstack([seen.position, seen.focus.mean(0)])[:, : k + 1 : 3]
        ax.scatter(*eye(*got), s=30, c=got[2], cmap="viridis", vmin=0, vmax=top, zorder=5)
        ax.plot(*eye(r[0], r[1], np.array([0, r[2]])), color=INK, lw=1, ls=":", zorder=4)
        ax.plot(*eye(*r), "o", mfc="none", mec=INK, ms=14, mew=2, zorder=6)
        ax.set(xlim=(-33, 33), ylim=(-28, 40), aspect="equal")
        ax.axis("off")
        tune = fig.add_axes((0.62, 0.50, 0.36, 0.33))
        for name, f in zip(CHANNEL, notes, strict=True):
            tune.plot(s, f(s), color=CHANNEL[name], lw=1, alpha=0.4)
            past = s[s <= t]
            tune.plot(past, f(past), color=CHANNEL[name], lw=2.6, label=name)
            tune.plot(t, f(t), "o", color=CHANNEL[name], ms=6)
        tune.set(xlim=(0, T), ylim=(89, 111), yticks=[90, 100, 110])
        tune.legend(frameon=False, ncols=4, fontsize=9.5, loc="upper left")
        clean(tune, "The four notes (MHz)", "time (us)", "")
        cam = fig.add_axes((0.62, 0.07, 0.17, 0.31))
        cam.imshow(np.outer(down[k], across[k]), extent=(-5, 5, -5, 5), origin="lower",
                   cmap="inferno", vmin=0, vmax=1)  # fmt: skip
        clean(cam, "Riding along", "x (um)", "y (um)")
        error = 1e3 * np.linalg.norm(np.r_[seen.position[:, k], seen.focus[:, k].mean()] - r)
        fig.text(0.83, 0.30, f"x {r[0]:6.1f} um\ny {r[1]:6.1f} um\nz {r[2]:6.1f} um", fontsize=13,
                 color=INK, family="monospace", va="center")  # fmt: skip
        fig.text(0.83, 0.15, f"off by {error:.0f} nm", fontsize=12, color=SOFT)
        return fig, 1800 if k in (0, len(times) - 1) else 120

    write("scene_helix", (one(k) for k in range(len(times))))


# ---------------------------------------------------------------- tutorial 4


def fade(place, eta=0.5):
    """Loudness (amplitude) of a note at ``place`` on the ladder, in rungs from the middle."""
    return np.sqrt(np.cos(np.pi / 2 * np.clip((np.abs(place) - (1 - eta) / 2) / eta, 0, 1)))


def forever():
    """The endless climb. The film shows two rungs of it and then repeats without a seam."""
    top, step = 20.0, C.bandwidth / 1.5
    cycle = step / (CLIMB * top)
    count = 96
    phase = np.arange(count) / count * 2  # in rungs
    paint = (VIOLET, GREEN)
    p = np.linspace(-1, 1, 11)
    low, high = -16.0, 44.0

    def one(k):
        now = phase[k]
        fig = plt.figure(figsize=(12, 6.6))
        head(
            fig,
            "Climbing for ever",
            "Every note climbs and none leaves the band. As one fades out, the next has faded in.",
        )
        shares = {}
        for j, (axis, late) in enumerate((("x pair", 0.0), ("y pair", 0.5))):
            ax = fig.add_axes((0.06 + 0.15 * j, 0.10, 0.12, 0.72))
            ax.axhspan(90, 110, color="#f4f6f9", lw=0)
            for edge in (90, 110):
                ax.axhline(edge, color=RED, lw=1.8)
            for rung in range(-2, 5):
                place = now + late - rung
                loud = float(fade(place))
                if loud < 0.02:
                    continue
                color = paint[rung % 2]
                shares.setdefault(axis, []).append((color, loud**4))
                y = 100 + step * place
                ax.plot([-0.75 * loud, 0.75 * loud], [y, y], color=color, lw=2 + 9 * loud,
                        solid_capstyle="round")  # fmt: skip
                ax.annotate("", (0.0, y + 2.4), (0.0, y + 0.5),
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6})  # fmt: skip
            ax.set(xlim=(-1, 1), ylim=(88, 112), xticks=[], yticks=[90, 100, 110] if j == 0 else [])
            clean(ax, f"Notes, {axis}", "", "MHz" if j == 0 else "")

        ax = fig.add_axes((0.375, 0.03, 0.33, 0.79))
        ax.axhline(0, color=SOFT, lw=1, ls=":")
        ax.text(-14.5, 0.8, "atom plane", fontsize=9.5, color=SOFT)
        z = np.array([low, high])
        for nudge, (color, power) in zip((-0.12, 0.12), shares["x pair"][:2], strict=False):
            for q in p:
                x0 = q * SLOPE * top
                ax.plot(x0 - q * SLOPE * z + nudge, z, color=color, lw=1.8, alpha=0.9 * power**0.7)
        ax.plot(0, top, "o", mfc="none", mec=INK, ms=20, mew=2.4, zorder=5)
        ax.text(1.8, top + 0.2, "atom", fontsize=11, color=INK, va="center")
        ax.set(xlim=(-15, 15), ylim=(low, high))
        clean(ax, "Side view: both notes aim at one point")
        ax.axis("off")

        light = fig.add_axes((0.77, 0.13, 0.21, 0.69))
        s = np.linspace(0, 2, 400)
        parts = [np.zeros_like(s), np.zeros_like(s)]
        for rung in range(-2, 5):
            parts[rung % 2] += fade(s - rung) ** 4
        light.fill_between(s * cycle, 0, parts[0], color=paint[0], alpha=0.75, lw=0)
        light.fill_between(
            s * cycle, parts[0], parts[0] + parts[1], color=paint[1], alpha=0.75, lw=0
        )
        light.plot(s * cycle, parts[0] + parts[1], color=INK, lw=2.5)
        light.axvline(now * cycle, color=INK, lw=1.4)
        light.set(xlim=(0, 2 * cycle), ylim=(0, 1.25), yticks=[0, 1])
        clean(light, "Light on the atom, by note", "time (us)", "")
        return fig, 120

    write("scene_forever", (one(k) for k in range(count)))


def pairings():
    """Who meets whom during a swap, and where each pair lands."""
    top, step = 20.0, C.bandwidth / 1.5
    cycle = step / (CLIMB * top)
    tones = []
    for late in (0.0, 0.5):
        channel = [
            ak.Tone(
                lambda t, r=rung, g=late: 100 + step * (t / cycle - 0.5 + g - r),
                lambda t, r=rung, g=late: fade(t / cycle - 0.5 + g - r),
            )
            for rung in range(-1, 3)
        ]
        tones += [channel, channel]
    rf = ak.from_tones(tones, 2 * cycle, C)
    times = np.linspace(0.5, 1.5, 72) * cycle  # one swap of the x pair, at the middle
    scope = Microscope(rf, C, average=0.4)
    u = np.linspace(-135, 135, 1081)
    light = scope.line(0, times, u, top) * scope.line(1, times, [0.0], top)
    names = (("old", VIOLET), ("new", GREEN))

    def one(k):
        g = times[k] / cycle - 1
        a = {"old": float(fade(g + 0.5)), "new": float(fade(g - 0.5))}
        fig = plt.figure(figsize=(12, 6.6))
        busy = min(a.values()) > 0.05
        head(fig, "Four pairs, three places", "Two notes on A and two on B make four beams. "
             "Equal pairs land on the atom. Mixed pairs are the ghosts."
             if busy else "One note on each crystal: one beam, one tweezer.")  # fmt: skip
        ax = fig.add_axes((0.05, 0.40, 0.9, 0.47))
        ax.set(xlim=(-150, 150), ylim=(-0.4, 5.6))
        ax.axis("off")
        where = {
            ("old", "old"): -14,
            ("new", "new"): 14,
            ("old", "new"): -K * step,
            ("new", "old"): K * step,
        }
        for (on_a, c_a), (on_b, _) in [(m, n) for m in names for n in names]:
            strength = (a[on_a] * a[on_b]) ** 2
            x = where[on_a, on_b]
            shade = c_a if on_a == on_b else GOLD
            box = plt.Rectangle(
                (x - 13, 2.9), 26, 1.9, fc=shade, ec=INK, lw=1.2, alpha=0.08 + 0.8 * strength
            )
            ax.add_patch(box)
            ink = "white" if strength > 0.45 else INK
            ax.text(x, 4.25, f"A {on_a}", ha="center", va="center", fontsize=12, color=ink)
            ax.text(x, 3.5, f"B {on_b}", ha="center", va="center", fontsize=12, color=ink)
            ax.text(x, 5.05, f"{strength:.2f}", ha="center", fontsize=12, color=INK)
            goal = 0 if on_a == on_b else x
            if strength > 0.02:
                ax.annotate("", (goal, 0.1), (x, 2.8),
                            arrowprops={"arrowstyle": "-|>", "color": shade, "lw": 1 + 5 * strength})  # fmt: skip
        ax.text(-150, 4.9, "light", fontsize=10, color=SOFT)
        cam = fig.add_axes((0.05, 0.27, 0.9, 0.12))
        cam.imshow(light[k][None].repeat(2, 0), extent=(-150 * 0.9, 150 * 0.9, 0, 1), aspect="auto",
                   cmap="inferno", vmin=0, vmax=1)  # fmt: skip
        cam.set(xlim=(-150, 150), xticks=[], yticks=[])
        cam.set_facecolor("black")
        graph = fig.add_axes((0.05, 0.09, 0.9, 0.17))
        graph.fill_between(u, light[k], color=RED, alpha=0.8, lw=0.8)
        graph.set(xlim=(-150, 150), ylim=(0, 1.15), yticks=[0, 0.5, 1])
        clean(graph, "", "x (um), simulated light at the height of the tweezer", "light")
        return fig, 4500 if abs(k - 35.5) < 0.6 and k == 36 else 1200 if k in (0, 71) else 130

    write("scene_pairings", (one(k) for k in range(len(times))))


def powers(style, progress, n):
    """Powers of the old and new A note and of the B notes, and the ladder step in sites."""
    if style == "half":
        old, new, b = paired_powers(np.atleast_1d(progress), 2)
        return old[0], new[0], np.repeat(b[:, 0], n // 2), n // 2
    old, new, b = (usual_powers if style == "usual" else paired_powers)(np.atleast_1d(progress), n)
    return old[0], new[0], b[:, 0], 1


def chain(ax, now, style="usual", n=4, wide=9.0):
    """Who lights which site, ``now`` ladder steps into an endless climb."""
    leg, part = int(now // 1), now % 1
    old, new, b, k = powers(style, 2 * part - 0.5, n)
    paint = (VIOLET, GREEN)[:: 1 if leg % 2 == 0 else -1]
    a = ((0, old, wide * k * part * 0.6), (k, new, wide * k * (part - 1) * 0.6))
    lit = np.zeros((n + 2 * k, 2))

    def x_b(i):
        return wide * (i - k + k * part - 0.5 * (n - 1))

    def x_s(s):
        return wide * (s - 0.5 * (n - 1))

    far = x_s(n - 1 + k) + 0.5 * wide
    for text, y, color in (("A", 9.0, COLORS[0]), ("B", 5.6, COLORS[1])):
        ax.text(-far - 5, y, text, fontsize=17, color=color, weight="bold", va="center")
    for j, (_, p, x) in enumerate(a):
        if p > 0.004:
            ax.add_patch(plt.Rectangle((x - 1, 8.2), 2, 1.6 * p, fc=paint[j], ec=INK, lw=0.8))
    for i, loud in enumerate(b):
        if loud < 0.01:
            continue
        ax.add_patch(plt.Rectangle((x_b(i) - 1, 4.7), 2, 0.8 * loud, fc="#f3a87f", ec=INK, lw=0.8))
        for j, (gain, p, x) in enumerate(a):
            site, power = i - k + gain, p * loud
            if power < 0.01:
                continue
            color = paint[j] if 0 <= site < n else GOLD
            lit[site + k, j] += power
            ax.plot([x, x_b(i)], [8.1, 4.75 + 0.8 * loud], color=color, lw=0.6 + 3 * power,
                    alpha=0.35 + 0.4 * min(power, 1))  # fmt: skip
            ax.annotate("", (x_s(site), 1.7), (x_b(i), 4.6),
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 0.6 + 4 * power,
                                    "alpha": 0.4 + 0.5 * min(power, 1)})  # fmt: skip
    for site in range(-k, n + k):
        ghost, x, low = not 0 <= site < n, x_s(site), 0.0
        for j in (0, 1):
            size = 1.5 * lit[site + k, j]
            ax.add_patch(
                plt.Rectangle((x - 1.6, low), 3.2, size, fc=GOLD if ghost else paint[j], lw=0)
            )
            low += size
        edge = {"ec": GOLD, "ls": ":"} if ghost else {"ec": INK}
        ax.add_patch(plt.Rectangle((x - 1.6, 0), 3.2, 1.5, fc="none", lw=1.2, **edge))
        text = f"ghost\n{lit[site + k].sum():.2f}" if ghost else f"site {site + 1}"
        ax.text(x, -0.25, text, ha="center", va="top", fontsize=10, color=GOLD if ghost else INK)
    ax.set(xlim=(-far - 7, far + 1), ylim=(-1.7, 10.6))
    ax.axis("off")


def swap_frames(count, legs=2):
    """Places along an endless climb, slower while notes are being swapped, and pauses."""
    part = np.linspace(0, 1, count, endpoint=False)
    return [
        (leg + p, 1500 if abs(p - 0.5) < 0.5 / count else 130) for leg in range(legs) for p in part
    ]


def conveyor():
    """An array that climbs: each site is passed from one B note to the next."""

    def one(now, ms):
        fig = plt.figure(figsize=(12, 6.4))
        head(fig, "A climbing array is a bucket chain", "All notes climb. When A changes to its next "
             "note, every site is passed on to the neighbouring B note.")  # fmt: skip
        chain(fig.add_axes((0.02, 0.0, 0.96, 0.86)), now)
        return fig, ms

    write("scene_conveyor", (one(*f) for f in swap_frames(40)))


# ---------------------------------------------------------------- tutorial 8

SHADES = ("#2563eb", RED, GREEN)


class Chord(tuple):
    """Several tunes in one crystal, drawn as their sum."""

    def __call__(self, t):
        return np.mean([tune(t) for tune in self], 0)

    def pattern(self, t):
        return np.mean([tune.pattern(t) for tune in self], 0)


def chord():
    """Rays of a row of three: sliding keeps every focus in the plane, stretching does not."""
    T, index = 34.0, np.arange(3) - 1.0
    span = (-7.0, T + 7)

    def go(t):
        return ease(np.asarray(t, float) / T)

    def slide(t):
        return -7 + 14 * go(t)

    stories = (
        (lambda t: 100 - slide(t) / K / 2,
         [lambda t, i=i: 100 + slide(t) / K / 2 + 10 * i / K for i in index],
         lambda t: slide(t) + 10 * index,
         "Sliding: A and B share the work. In each column the gap is level, so each focus is sharp."),
        (flat(100.0),
         [lambda t, i=i: 100 + i * (9 + 8 * go(t)) / K for i in index],
         lambda t: index * (9 + 8 * go(t)),
         "Stretching: A cannot fall for one column and climb for another. The outer foci leave the plane."),
    )  # fmt: skip
    times = np.arange(span[0], span[1] + 1e-9, 1.2)
    u, z = np.linspace(-22, 22, 221), np.linspace(-11, 11, 45)
    films = []
    for a, b, _, _ in stories:
        shift = 12.0 - span[0]
        play = [[ak.Tone(lambda t, f=f, s=shift: f(t - s), 1, q / 3) for q, f in enumerate(ch)]
                for ch in ([a], b)]  # fmt: skip
        still = [ak.Tone(100.0)]
        scope = Microscope(
            ak.from_tones([*play, still, still], span[1] + shift + 12, C), C, average=0.3
        )
        films.append(np.stack([scope.line(0, times + shift, u, h) for h in z], 1))
    b_at = 4 * RELAY
    plane, end = b_at + GAP + FOCAL, b_at + GAP + FOCAL + 1.8

    def one(j, k):
        (a, b, goal, caption), t = stories[j], times[k]
        tune_a, tune_b = Tune(a, span), Chord(Tune(f, span) for f in b)
        fig = plt.figure(figsize=(12, 6.9))
        head(fig, "One note on A, a chord on B", caption)
        ax = fig.add_axes((0.01, 0.43, 0.98, 0.44))
        first = TILT + BEND * (tune_a(t + RAY * CROSS) - 100)
        top = RELAY * first
        for s0, y0, s1, y1 in ((-1.9, RAY, 0, RAY), (0, RAY, RELAY, RAY + top),
                               (RELAY, RAY + top, 3 * RELAY, top - RAY), (3 * RELAY, top - RAY, b_at, -RAY)):  # fmt: skip
            ax.plot([s0, s1], [y0, y1], color=INK, lw=1.2, alpha=0.55, zorder=3)
        for tune, shade in zip(tune_b, SHADES, strict=True):
            slope = BEND * (tune(t - RAY * CROSS) - 100) - (first - TILT)
            for s0, y0, s1, y1 in trace(b_at, -RAY, slope, end):
                ax.plot([s0, s1], [y0, y1], color=shade, lw=1.3, alpha=0.7, zorder=3)
        crystal(ax, 0.0, tune_a, t, "A", COLORS[0])
        crystal(ax, b_at, tune_b, t, "B", COLORS[1])
        for s, name in ((RELAY, "relay"), (3 * RELAY, "relay"), (b_at + GAP, "lens")):
            lens(ax, s, 2.1, name)
        ax.plot([plane, plane], [-2.4, 2.4], color=INK, lw=1.2, ls=":", zorder=4)
        ax.text(plane, -2.7, "atom plane", ha="center", fontsize=9, color=SOFT)
        ax.text(-1.9, -1.45, "laser in", fontsize=10, color=INK)
        for x in goal(t):
            ax.plot(plane, x * SHOWN, "o", mfc="none", mec=INK, ms=15, mew=2, zorder=5)
        ax.set(xlim=(-2.0, end + 0.1), ylim=(-2.8, 3.1))
        ax.axis("off")

        s = np.linspace(*span, 300)
        played = fig.add_axes((0.06, 0.085, 0.27, 0.26))
        played.axvspan(t - CROSS, t + CROSS, color="#f6d365", alpha=0.55, lw=0)
        played.plot(s, a(s), color=INK, lw=4, alpha=0.6)
        for f, shade in zip(b, SHADES, strict=True):
            played.plot(s, f(s), color=shade, lw=2.4)
        played.set(xlim=span, ylim=(97, 103), yticks=[98, 100, 102])
        clean(played, "Notes: A grey, B in colour", "time (us)", "MHz")
        gap = fig.add_axes((0.41, 0.085, 0.24, 0.26))
        y = np.linspace(-1, 1, 60)
        for f, shade in zip(b, SHADES, strict=True):
            gap.plot(K * (f(t + y * CROSS) - a(t - y * CROSS)), y, color=shade, lw=3)
        gap.set(xlim=(-22, 22), ylim=(-1.05, 1.05), yticks=[-1, 1])
        gap.set_yticklabels(["bottom", "top"])
        clean(gap, "Where each part of the beam aims", "x (um)", "")
        seen = fig.add_axes((0.73, 0.085, 0.25, 0.26))
        seen.imshow(np.sqrt(films[j][k].T), extent=(-11, 11, -22, 22), origin="lower",
                    cmap="inferno", vmin=0, vmax=1, aspect="auto")  # fmt: skip
        seen.axvline(0, color="white", lw=1, ls=":")
        clean(seen, "Simulated light, x focus", "height above the plane (um)", "x (um)")
        middle = abs(t - T / 2) < 0.61
        return fig, 5000 if middle else 1600 if k in (0, len(times) - 1) else 140

    write("scene_chord", (one(j, k) for j in (0, 1) for k in range(len(times))))


def moves():
    """Four things to ask of a grid, seen by a camera in the atom plane."""
    T, pitch = 80.0, 12.0
    x0, y0 = (np.arange(4) - 1.5) * pitch, (np.arange(3) - 1.0) * pitch

    def go(t):
        return ease(np.asarray(t, float) / T)

    def grid(columns, rows, height=None):
        """Tones for sites at ``columns(t)`` and ``rows(t)``, the average speed taken by A."""
        risen = flights.climb(height or flat(0.0), T)
        channels = []
        for places in (columns, rows):

            def mean(t, p=places):
                return np.mean(p(np.atleast_1d(t)), 0)

            channels.append([ak.Tone(lambda t, m=mean: 100 + risen(t) - m(t) / 2 / K)])
            count = len(places(np.zeros(1)))
            channels.append([
                ak.Tone(lambda t, i=i, p=places, m=mean: 100 + risen(t) + (p(np.atleast_1d(t))[i] - m(t) / 2) / K,
                        1, i * (i - 1) / 2 / count)
                for i in range(count)
            ])  # fmt: skip
        return Microscope(ak.from_tones(channels, T, C), C, average=0.6)

    fixed_x, fixed_y = (lambda t: x0[:, None] + 0 * t), (lambda t: y0[:, None] + 0 * t)

    def one_x(t):
        return x0[:, None] + 6 * (np.arange(4) == 2)[:, None] * go(t)

    def one_y(t):
        return y0[:, None] + 6 * (np.arange(3) == 1)[:, None] * go(t)

    cases = (
        ("Slide: fine", grid(lambda t: x0[:, None] + 9 * go(t), lambda t: y0[:, None] + 7 * go(t)),
         lambda t: (x0[:, None] + 9 * go(t), y0[None] + 7 * go(t))),
        ("Lift: fine (blurred here, sharp higher up)", grid(fixed_x, fixed_y, lambda t: 12 * go(t)),
         lambda t: (x0[:, None], y0[None])),
        ("Stretch: fine if slow", grid(lambda t: x0[:, None] * (1 + 0.45 * go(t)), fixed_y),
         lambda t: (x0[:, None] * (1 + 0.45 * go(t)), y0[None])),
        ("Move one tweezer: impossible", grid(one_x, one_y),
         lambda t: (x0[:, None] + 6 * go(t) * ((np.arange(4) == 2)[:, None] & (np.arange(3) == 1)),
                    y0[None] + 6 * go(t) * ((np.arange(4) == 2)[:, None] & (np.arange(3) == 1)))),
    )  # fmt: skip
    times = np.linspace(1, T - 1, 45)
    u, v = np.linspace(-34, 34, 273), np.linspace(-21, 21, 169)
    films = [(s.line(1, times, v), s.line(0, times, u)) for _, s, _ in cases]

    def one(k):
        fig = plt.figure(figsize=(12, 8.2))
        fig.text(0.012, 0.955, "What a grid can do", fontsize=16, color=INK, weight="bold")
        fig.text(0.012, 0.915, "Camera in the atom plane. Rings: where the tweezers were asked to be.",
                 fontsize=12.5, color=INK)  # fmt: skip
        for j, ((name, _, wish), (down, across)) in enumerate(zip(cases, films, strict=True)):
            ax = fig.add_axes((0.05 + 0.49 * (j % 2), 0.49 - 0.435 * (j // 2), 0.45, 0.37))
            ax.imshow(np.sqrt(np.outer(down[k], across[k])), extent=(-34, 34, -21, 21), origin="lower",
                      cmap="inferno", vmin=0, vmax=1, aspect="auto")  # fmt: skip
            x, y = np.broadcast_arrays(*wish(times[k]))
            ax.plot(x.ravel(), y.ravel(), "o", mfc="none", mec="#7fe3d0", ms=15, mew=1.4)
            clean(ax, name, "x (um)" if j > 1 else "", "y (um)" if j % 2 == 0 else "")
        return fig, 2500 if k in (0, len(times) - 1) else 130

    write("scene_moves", (one(k) for k in range(len(times))))


def site_cones(ax, eye, flight, t, low, high, color=RED, alpha=0.3, rays=16):
    """The rays of every site of an array, aimed by the loudest notes of the moment."""
    now = t + C.fill_time
    a_x, b_x, a_y, b_y = (
        [tone.frequency for tone in ch if np.ravel(tone.amplitude(np.array([now])))[0] > 0.7]
        for ch in flight.notes
    )
    p, q = BEAM[:, :rays] * CROSS
    z = np.array([low, high], float)
    for i in b_x:
        x0 = K * (i(now + p) - a_x[0](now - p))
        for j in b_y:
            y0 = K * (j(now + q) - a_y[0](now - q))
            for k in range(rays):
                u, v = eye(x0[k] - BEAM[0, k] * SLOPE * z, y0[k] - BEAM[1, k] * SLOPE * z, z)
                ax.plot(u, v, color=color, lw=0.8, alpha=alpha, zorder=3)


def parade():
    """A 4 x 2 array takes off, flies over resting atoms and lands."""
    T, pitch = 200.0, 15.0

    def go(t, a, b):
        return ease((np.asarray(t, float) - a) / (b - a))

    def columns(t):
        return ((np.arange(4) - 1.5) * pitch - 15)[:, None] + 30 * go(np.atleast_1d(t), 45, 155)

    def rows(t):
        return ((np.arange(2) - 0.5) * pitch)[:, None] + 7.5 * np.sin(
            2 * np.pi * go(np.atleast_1d(t), 45, 155))  # fmt: skip

    def height(t):
        return 10 * (go(t, 0, 90) - go(t, 110, 200))

    flight = flights.fly(columns, rows, height, T)
    times = np.linspace(0, T, 72)
    u, v = np.linspace(-50, 50, 301), np.linspace(-22, 22, 133)
    scope = flight.scope()
    across, down = scope.line(0, times, u), scope.line(1, times, v)
    board = flights.light_on_board(scope, flight, times)
    eye = Eye(-62, 24)
    s = np.linspace(0, T, 300)

    def one(k):
        t = times[k]
        fig = plt.figure(figsize=(12, 6.8))
        head(fig, "An array in flight", "The grid moves as one block: one A note, four and two B notes, "
             "all climbing while it is up.")  # fmt: skip
        ax = fig.add_axes((0.0, 0.0, 0.62, 0.87))
        floor(ax, eye, 50, 20)
        site_cones(ax, eye, flight, t, -14, 26)
        x, y, z = columns(t)[:, 0], rows(t)[:, 0], float(height(t))
        for i in range(4):
            for j in range(2):
                ax.plot(*eye(columns(s)[i], rows(s)[j], height(s)), color=SOFT, lw=0.7, zorder=2)
                ax.plot(*eye(x[i], y[j], z), "o", color=INK, ms=6, zorder=6)
        ax.set(xlim=(-52, 52), ylim=(-32, 40), aspect="equal")
        ax.axis("off")
        cam = fig.add_axes((0.65, 0.53, 0.33, 0.28))
        cam.imshow(np.sqrt(np.outer(down[k], across[k])), extent=(-50, 50, -22, 22), origin="lower",
                   cmap="inferno", vmin=0, vmax=1, aspect="auto")  # fmt: skip
        clean(cam, "Light in the atom plane", "x (um)", "y (um)")
        lift = fig.add_axes((0.65, 0.09, 0.33, 0.30))
        lift.plot(s, height(s), color=INK, lw=2)
        lift.plot(t, z, "o", color=INK, ms=8)
        lift.set(xlim=(0, T), ylim=(-0.5, 12))
        low = board[k].min()
        clean(lift, f"Height (um). Dimmest of the 8 traps: {low:.0%}", "time (us)", "")
        return fig, 1500 if k in (0, len(times) - 1) else 130

    write("scene_parade", (one(k) for k in range(len(times))))


SCENES = (knobs, hold, helix, forever, pairings, conveyor, chord, moves, parade)

if __name__ == "__main__":
    for make in SCENES:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
