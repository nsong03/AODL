"""Pictures for experiments 5 to 8: ``python make_ghosts.py [name ...]``.

All light comes from the simulated RF. In the 3D views, rays and ghosts are placed by the notes
that each part of the beam hears at that moment.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from make_lessons import clean, head, save
from make_scenes import (
    BEAM,
    CROSS,
    GOLD,
    GREEN,
    SLOPE,
    VIOLET,
    Eye,
    chain,
    flights,
    swap_frames,
)  # fmt: skip
from make_tutorials import INK, RED, SOFT, C, K, write

import aodlkit as ak
from aodlkit.optics import Microscope

# ---------------------------------------------------------------- 5, half the array


def half():
    """The usual swap and the half-array swap, side by side."""
    n, spacing, z = 4, 20.0, 4.0
    frames = swap_frames(40)
    part = np.array([now % 1 for now, _ in frames])
    u = np.linspace(-80, 80, 641)
    light = {}
    for style in ("usual", "half"):
        rf, T = flights.hold_array(style, n, spacing, z)
        scope = Microscope(rf, C, average=1.2)
        light[style] = scope.line(0, part * T, u, z) * scope.line(1, part * T, [0.0], z)

    def one(k):
        fig = plt.figure(figsize=(13, 7.2))
        head(fig, "Pass on one site at a time, or half the array at once",
             "Left: the usual way. Right: the ladder moves by two sites, and B plays its notes in "
             "pairs. Orange: ghosts.")  # fmt: skip
        for j, (style, name) in enumerate(
            (("usual", "One site per swap"), ("half", "Half the array per swap"))
        ):
            ax = fig.add_axes((0.02 + 0.49 * j, 0.30, 0.47, 0.54))
            chain(ax, frames[k][0], style, n)
            ax.set_title(name, fontsize=12.5, color=INK)
            graph = fig.add_axes((0.05 + 0.49 * j, 0.09, 0.42, 0.17))
            graph.fill_between(u, light[style][k], color=GOLD, lw=0)
            inside = np.abs(u) < 0.5 * n * spacing
            graph.fill_between(u[inside], light[style][k][inside], color=RED, lw=0)
            graph.axhline(1, color=SOFT, lw=0.8, ls=":")
            graph.set(xlim=(-80, 80), ylim=(0, 1.15), yticks=[0, 0.5, 1])
            clean(graph, "Simulated light", "x (um)", "")
        return fig, frames[k][1]

    write("ghost_half", (one(k) for k in range(len(frames))))


def landscape():
    """Least possible ghost for every mix of three A notes."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6), layout="constrained")
    m = 48
    mix = np.array([(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)]) / m
    corner = np.array([[0.0, 0.0], [0.5, np.sqrt(3) / 2], [1.0, 0.0]])  # old, one rung on, two on
    for ax, n in zip(axes, (4, 3), strict=True):
        worst = np.array([flights.least_ghost(w, (0, 1, 2), n) for w in mix])
        x, y = (mix @ corner).T
        view = ax.tricontourf(
            x, y, worst, levels=np.linspace(0, 0.5, 21), cmap="YlOrBr", extend="max"
        )
        ax.tricontour(x, y, worst, levels=[0.01], colors=[GREEN], linewidths=2)
        for spot, text, side in zip(corner, ("only the\nold note", "only the note\none rung on", "only the note\ntwo rungs on"),
                                    ((-0.02, -0.03, "top"), (0.0, 0.03, "bottom"), (0.02, -0.03, "top")), strict=True):  # fmt: skip
            ax.plot(*spot, "o", color=INK, ms=9)
            ax.text(
                spot[0] + side[0], spot[1] + side[1], text, ha="center", va=side[2], fontsize=11
            )
        arrow = {"arrowstyle": "-|>", "lw": 2.5, "shrinkA": 8, "shrinkB": 8}
        if n == 4:
            ax.annotate("", corner[1], corner[0], arrowprops=arrow | {"color": VIOLET})
            ax.annotate("", corner[2], corner[0], arrowprops=arrow | {"color": RED})
            ax.text(0.17, 0.50, "one rung:\npass at 0.33", ha="right", color=VIOLET, fontsize=12)
            ax.text(
                0.5,
                -0.05,
                "half the array:\npass at 0.25",
                ha="center",
                va="top",
                color=RED,
                fontsize=12,
            )
        else:
            way = corner.mean(0)
            ax.annotate("", way, corner[0], arrowprops=arrow | {"color": RED})
            ax.annotate("", corner[2], way, arrowprops=arrow | {"color": RED})
            ax.text(0.5, -0.05, "through the lake:\n0.38, not 0.50", ha="center", va="top",
                    color=RED, fontsize=12)  # fmt: skip
        ax.set(xlim=(-0.2, 1.2), ylim=(-0.16, 1.0), aspect="equal")
        ax.axis("off")
        ax.set_title(f"{n} sites", fontsize=14, color=INK)
    fig.colorbar(view, ax=axes, shrink=0.7, label="brightest ghost, for the best chord on B",
                 ticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5])  # fmt: skip
    save(fig, "ghost_map")


# ---------------------------------------------------------------- 6, aim


def aim():
    """Ghosts on atoms, and ghosts between atoms: only the ladder step differs."""
    z, T = 6.0, 300.0

    def still(n):
        return lambda t: ((np.arange(n) - (n - 1) / 2) * 20.0)[:, None] + 0 * np.atleast_1d(t)

    def height(t):
        return z + 0 * np.asarray(t, float)

    times = np.linspace(8, T - 8, 100)
    u, v = np.linspace(-79, 79, 475), np.linspace(-64, 64, 385)
    films = []
    for reach in (40.0, 45.0):
        x = tuple(flights.Swap(s, reach / K, 46.0) for s in (75.0, 225.0))
        y = (flights.Swap(150.0, reach / K, 46.0),)
        scope = flights.fly(still(4), still(2), height, T, (x, y)).scope(0.8)
        films.append((scope.line(0, times, u, z), scope.line(1, times, v, z)))
    atoms = np.array([(x, y) for x in np.arange(-70, 71, 10) for y in np.arange(-60, 61, 10)])
    own = (np.abs(np.abs(atoms[:, 0]) - 20) == 10) & (np.abs(atoms[:, 1]) == 10)

    def one(k):
        fig = plt.figure(figsize=(12.5, 5.9))
        head(fig, "Aim the ghosts between the atoms",
             "A 4 x 2 array hovers inside a filled lattice, 6 um above the focal plane. "
             "Rings: resting atoms. Real light, seen from above.")  # fmt: skip
        for j, ((across, down), name) in enumerate(zip(films, (
            "Step 40 um: ghosts on top of atoms", "Step 45 um: ghosts between atoms"), strict=True)):  # fmt: skip
            ax = fig.add_axes((0.05 + 0.485 * j, 0.10, 0.455, 0.68))
            ax.imshow(np.sqrt(np.outer(down[k], across[k])), extent=(-79, 79, -64, 64), origin="lower",
                      cmap="inferno", vmin=0, vmax=1, aspect="auto")  # fmt: skip
            ax.plot(*atoms[~own].T, "o", mfc="none", mec="#7fe3d0", ms=8, mew=0.9)
            level = (down[k][np.abs(v[:, None] - atoms[~own, 1]).argmin(0)]
                     * across[k][np.abs(u[:, None] - atoms[~own, 0]).argmin(0)]).max()  # fmt: skip
            ax.set(xlim=(-79, 79), ylim=(-64, 64))
            clean(ax, f"{name}. Worst atom: {level:.2f}", "x (um)", "" if j else "y (um)")
        fig.text(0.985, 0.945, f"{times[k]:.0f} us", ha="right", fontsize=13, color=SOFT)
        middle = min(abs(times[k] - s) for s in (75, 150, 225)) < 1.5
        return fig, 1800 if middle else 120

    write("ghost_aim", (one(k) for k in range(len(times))))


# ---------------------------------------------------------------- 7 and 8, flights


def pairs(flight, axis, t):
    """Every pair of notes at time ``t``: where it lands, its power, and the two notes."""
    now = np.array([t + C.fill_time])
    a, b = (
        [(tone.frequency, float(np.ravel(tone.amplitude(now))[0]) ** 2) for tone in ch]
        for ch in flight.notes[2 * axis : 2 * axis + 2]
    )
    return [
        (K * float((g(now) - f(now))[0]), p * q, f, g) for f, p in a for g, q in b if p * q > 0.02
    ]


def show_flight(ax, eye, flight, t, low, high, rays=8):
    """Rays of every site, and orange balls where the ghosts are."""
    z, now = float(np.ravel(flight.height(np.array([t])))[0]), t + C.fill_time
    wanted = flight.columns(np.array([t]))[:, 0], flight.rows(np.array([t]))[:, 0]
    found, sites, extra = [pairs(flight, axis, t) for axis in (0, 1)], [], []
    for pair, want in zip(found, wanted, strict=True):
        sites.append(
            [max((q for q in pair if abs(q[0] - w) < 1), key=lambda q: q[1]) for w in want]
        )
        extra.append([q for q in pair if np.abs(want - q[0]).min() >= 1])
    beam = BEAM[:, : 16 : 16 // rays]  # from the rim
    p, q = beam * CROSS
    span = np.array([low, high], float)
    for x, _, a_x, b_x in sites[0]:
        for y, _, a_y, b_y in sites[1]:
            x0, y0 = K * (b_x(now + p) - a_x(now - p)), K * (b_y(now + q) - a_y(now - q))
            for k in range(beam.shape[1]):
                ax.plot(*eye(x0[k] - beam[0, k] * SLOPE * span, y0[k] - beam[1, k] * SLOPE * span, span),
                        color=RED, lw=0.8, alpha=0.28, zorder=3)  # fmt: skip
            ax.plot(*eye(x, y, z), "o", color=INK, ms=5, zorder=7)
    for along, line, side in ((0, extra[0], sites[1]), (1, extra[1], sites[0])):
        for place, power, *_ in line:
            for other in side:
                at = (place, other[0], z) if along == 0 else (other[0], place, z)
                ax.plot(*eye(*at), "o", color=GOLD, ms=4 + 9 * min(power, 1), alpha=0.85, zorder=6)


def dots(ax, eye, atoms, light):
    """Resting atoms on their grids: grey or blue, and orange when light falls on them."""
    u, v = eye(*atoms.T)
    for z, color in zip(np.unique(atoms[:, 2]), ("#9aa3af", "#6ea3dc"), strict=False):
        here = atoms[atoms[:, 2] == z]
        ax.scatter(*eye(*here.T), s=10, color=color, lw=0, zorder=2)
        (x0, y0, _), (x1, y1, _) = here.min(0), here.max(0)
        for x in np.unique(here[:, 0]):
            ax.plot(*eye(x, np.array([y0, y1]), z), color=color, lw=0.6, alpha=0.35, zorder=1)
        for y in np.unique(here[:, 1]):
            ax.plot(*eye(np.array([x0, x1]), y, z), color=color, lw=0.6, alpha=0.35, zorder=1)
    lit = light > 0.03
    if lit.any():
        ax.scatter(u[lit], v[lit], s=20 + 220 * light[lit], color=GOLD, lw=0, zorder=5, alpha=0.8)


def package_flight(route, count, spacing):
    """The same route, as the package's own planner flies it."""
    path = ak.parametric(
        lambda t: [route.columns(t).mean(0), route.rows(t).mean(0), route.height(t)], route.duration
    )
    plan = ak.plan(path, C, array=count, site_spacing=spacing, fading=True)
    return flights.Flight(
        plan.render(), route.duration, route.columns, route.rows, route.height, (), []
    )


def hop():
    """A 4 x 4 array hops over a filled lattice, with the usual and with planned swaps."""
    route = flights.hop()
    planned = flights.fly(*route.path, *route.swaps(half=True, fade=32.0))
    usual = package_flight(route, 4, 20.0)
    times = np.linspace(0, route.duration, 90)
    u, v = np.linspace(-95, 95, 381), np.linspace(-55, 55, 221)
    films, falls = [], []
    for flight in (usual, planned):
        scope = flight.scope(0.8)
        films.append((scope.line(0, times, u), scope.line(1, times, v)))
        falls.append(flights.light_on(scope, route.atoms, times))
    eye = Eye(-60, 32)

    def one(k):
        t = times[k]
        fig = plt.figure(figsize=(13, 7.0))
        head(fig, "A hop over a storage lattice", "Swaps are taken half an array at a time, while the "
             "array is high and between the columns of resting atoms.")  # fmt: skip
        ax = fig.add_axes((0.0, 0.0, 0.56, 0.88))
        dots(ax, eye, route.atoms, falls[1][k])
        show_flight(ax, eye, planned, t, -10, 26, rays=4)
        ax.set(xlim=(-82, 82), ylim=(-58, 62), aspect="equal")
        ax.axis("off")
        for j, ((across, down), fall, name) in enumerate(zip(films, falls, ("Usual swaps", "Planned swaps"), strict=True)):  # fmt: skip
            cam = fig.add_axes((0.60, 0.51 - 0.43 * j, 0.385, 0.32))
            cam.imshow(np.sqrt(np.outer(down[k], across[k])), extent=(-95, 95, -55, 55), origin="lower",
                       cmap="inferno", vmin=0, vmax=1, aspect="auto")  # fmt: skip
            cam.plot(*route.atoms[:, :2].T, "o", mfc="none", mec="#7fe3d0", ms=6, mew=0.7)
            clean(cam, f"{name}: light on the worst resting atom {fall[k].max():.2f}", "x (um)" if j else "", "y (um)")  # fmt: skip
        return fig, 1500 if k in (0, len(times) - 1) else 150

    write("ghost_hop", (one(k) for k in range(len(times))))


def upstairs():
    """Lift, turn, stretch, and land on an occupied upper floor."""
    route = flights.upstairs()
    planned = flights.fly(*route.path, *route.swaps())
    careless = flights.fly(*route.path, *route.careless(5.0))
    T = route.duration
    times, fine = np.linspace(0, T, 100), np.linspace(0, T, 220)
    fall = flights.light_on(planned.scope(0.6), route.atoms, times)
    own = route.own_light(fine)
    ghost = [
        (flights.light_on(f.scope(0.6), route.atoms, fine) - own).max(1)
        for f in (careless, planned)
    ]
    s = np.linspace(0, T, 400)
    columns, rows, height = route.columns(s), route.rows(s), route.height(s)

    def one(k):
        t = times[k]
        eye = Eye(-68 + 22 * k / len(times), 17)
        fig = plt.figure(figsize=(13, 7.4))
        head(fig, "To the upper floor", "Eight tweezers lift off, turn, stretch from 20 to 25 um, and land "
             "between atoms that are already there. Orange: ghosts.")  # fmt: skip
        ax = fig.add_axes((0.0, 0.0, 0.60, 0.88))
        dots(ax, eye, route.atoms, fall[k])
        for x in columns:
            for y in rows:
                ax.plot(*eye(x, y, height), color=SOFT, lw=0.6, zorder=2)
        show_flight(ax, eye, planned, t, -8, 32, rays=8)
        for z, text, color in ((0, "ground floor", "#6b7480"), (20, "upper floor", "#3b7dc4")):
            ax.text(-90, -36 if z == 0 else 50, text, fontsize=12, color=color)
        ax.set(xlim=(-92, 92), ylim=(-40, 55))
        ax.axis("off")
        for axis, name in ((0, "Notes on B, x (MHz)"), (1, "Notes on B, y (MHz)")):
            tune = fig.add_axes((0.65, 0.66 - 0.245 * axis, 0.335, 0.16))
            for tone in planned.notes[2 * axis + 1]:
                loud = np.ravel(tone.amplitude(s + C.fill_time))
                note = np.where(loud > 0.05, tone.frequency(s + C.fill_time), np.nan)
                tune.scatter(
                    s, note, s=4, c=[(0.1, 0.45, 0.42, a) for a in np.clip(loud, 0, 1)], lw=0
                )
            tune.axvline(t, color=INK, lw=1.2)
            tune.set(xlim=(0, T), ylim=(89, 111), yticks=[90, 100, 110])
            clean(tune, name, "", "")
        trace = fig.add_axes((0.65, 0.09, 0.335, 0.22))
        for line, color, label in zip(
            ghost, (GOLD, GREEN), ("fixed step of 40 um", "planned"), strict=True
        ):
            trace.plot(fine, line, color=color, lw=2, label=label)
        trace.axvline(t, color=INK, lw=1.2)
        trace.set(xlim=(0, T), ylim=(0, 0.12))
        trace.legend(frameon=False, fontsize=10, loc="upper right")
        clean(trace, "Ghost light on the worst resting atom", "time (us)", "")
        return fig, 1500 if k in (0, len(times) - 1) else 150

    write("ghost_upstairs", (one(k) for k in range(len(times))))


PICTURES = (half, landscape, aim, hop, upstairs)

if __name__ == "__main__":
    for make in PICTURES:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
