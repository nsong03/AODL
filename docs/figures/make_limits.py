"""Measure and plot the numbers in ``docs/limits.md``: ``python make_limits.py [name ...]``.

Everything is measured from sampled RF with ``aodlkit.optics.Microscope``.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

import aodlkit as ak
from aodlkit import limits
from aodlkit.hardware import HiddenErrors
from aodlkit.optics import Microscope
from aodlkit.report import COLORS, INK, SOFT
from aodlkit.report import _style as _full_style

HERE = Path(__file__).parent
C = ak.AODLConfig()
K = C.lateral_scale


def averaging(spacing):
    """Averaging time [us] that covers several beats of tones ``spacing`` MHz apart."""
    return max(0.4, 3.0 / spacing)


def _style(ax, title):
    _full_style(ax, title, ax.get_xlabel(), ax.get_ylabel())


def ease(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- height


def height():
    """Where a tweezer can go, and for how long."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.linspace(0, limits.lateral_reach(C), 300)
    free = 1 - x / limits.lateral_reach(C)
    for hold, color in ((50, "#9cc5f5"), (100, "#5fa3ec"), (200, COLORS[0])):
        z = limits.hold_time(C, 1.0) * free / hold
        left.plot(x, z, color=color, lw=2)
        at = 95 if hold == 200 else 30
        left.text(at, np.interp(at, x, z) + 1, f"{hold} us, one sweep", color=SOFT, fontsize=9)
    forever = [limits.sustained_height(C, lateral=v, eta=0.5) for v in x]
    left.fill_between(x, 0, forever, color=COLORS[1], alpha=0.25, lw=0)
    left.plot(x, forever, color=COLORS[1], lw=2)
    left.text(4, 4, "for ever, with fading tones", color=INK, fontsize=9)
    left.set(xlim=(0, 162), ylim=(0, 75))
    _style(left, "One tweezer: height against sideways distance")
    left.set_xlabel("distance from the axis (um)")
    left.set_ylabel("height |Z| (um)")

    m = np.arange(1, 17)
    for eta, color in ((0.5, COLORS[1]), (0.25, COLORS[3])):
        z = [limits.sustained_height(C, array=int(k), eta=eta) for k in m]
        right.plot(m, z, "o-", color=color, lw=2, ms=5, label=f"widest spacing, eta = {eta}")
    for spacing, color in ((10, COLORS[2]),):
        z = [limits.sustained_height(C, array=int(k), site_spacing=spacing, eta=0.5) for k in m]
        z = [v or np.nan for v in z]
        right.plot(m, z, "s-", color=color, lw=2, ms=5, label="10 um spacing, eta = 0.5")
    right.set(ylim=(0, 50), xticks=[1, 4, 8, 12, 16])
    right.legend(frameon=False)
    _style(right, "Arrays: height that can be held for ever")
    right.set_xlabel("sites per side")
    save(fig, "limits_height")


def ripple():
    """How hard the height limit is: depth ripple against height."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    cases = (
        ("one tweezer", {}, (14, 20, 28, 40, 56, 80), COLORS[0]),
        (
            "4 x 4, 20 um apart",
            {"array": 4, "site_spacing": 20},
            (3, 4.5, 6, 8.5, 12, 17),
            COLORS[1],
        ),
    )
    for name, options, heights, color in cases:
        found = []
        for z in heights:
            p = ak.hold((0, 0, z), 40.0)
            tones = ak.plan(p, C, fading=True, eta=0.5, taper="minjerk", **options)
            # One full ladder step contains one x fade and one y fade.
            step = tones.spacing * 2 * C.axial_scale / z
            p = ak.hold((0, 0, z), step)
            tones = ak.plan(p, C, fading=True, eta=0.5, taper="minjerk", **options)
            t = np.linspace(0, step, 60)
            scope = Microscope(tones.render(), C, average=averaging(tones.spacing))
            corner = 1.5 * options.get("site_spacing", 0)
            u = np.full((t.size, 1), corner)
            level = scope.line(0, t, u, z)[:, 0] * scope.line(1, t, u, z)[:, 0]
            found.append(100 * np.ptp(level) / level.mean())
        limit = limits.sustained_height(
            C, eta=0.5, array=options.get("array", 1), site_spacing=options.get("site_spacing")
        )
        print(name, "limit", round(limit, 1), np.round(found, 2).tolist())
        ax.loglog(heights, found, "o-", color=color, lw=2, label=name)
        ax.axvline(limit, color=color, ls=":", lw=1.5)
    ax.set_xticks([3, 5, 10, 20, 50], ["3", "5", "10", "20", "50"])
    ax.set_xticks([], minor=True)
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.legend(frameon=False)
    _style(ax, "Trap depth ripple while holding a height (dotted: rule of thumb)")
    ax.set_xlabel("height |Z| (um)")
    ax.set_ylabel("peak-to-peak ripple (%)")
    save(fig, "limits_ripple")


# ---------------------------------------------------------------- ghosts


def ghosts():
    """Ghosts during a hand-over: one tweezer and an array."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for ax, (name, options, reach, z) in zip(
        axes,
        (
            ("One tweezer", {}, 150, 10.0),
            ("4 x 4 array", {"array": 4, "site_spacing": 20}, 65, 3.0),
        ),
        strict=False,
    ):
        p = ak.hold((0, 0, z), 400.0)
        tones = ak.plan(p, C, fading=True, eta=0.25, **options)
        scope = Microscope(tones.render(), C, average=averaging(tones.spacing))
        m, step = options.get("array", 1), tones.spacing
        sites = (np.arange(m) - (m - 1) / 2) * step * K
        outside = np.array([sites[0] - step * K, sites[-1] + step * K])
        t = np.linspace(0, 400, 801)
        g = tones.ladder[0][np.searchsorted(tones.grid, t)] / step + tones.offsets[0]
        wave = scope.line(0, t, np.r_[sites, outside], z)
        off = wave[:, m:] / wave[:, :m].mean()
        print(name, "ghosts at", outside.round(1), "peak", off.max(0).round(2), "sites", sites)
        phase = g % 1
        order = np.argsort(phase)
        axes[2].plot(
            phase[order], off.max(1)[order], color=COLORS[0 if m == 1 else 1], lw=2, label=name
        )
        middle = t[np.argmin(np.abs(phase - (0.5 if m == 1 else 0.44)))]
        u = np.linspace(-reach, reach, 500)
        ix, iy = (scope.line(a, middle, u, z)[0] for a in (0, 1))
        image = np.outer(iy, ix)
        ax.imshow(
            image / image[np.abs(u) < 35].max(),
            extent=(-reach, reach, -reach, reach),
            origin="lower",
            cmap="inferno",
            norm=LogNorm(1e-3, 1),
        )
        ax.set_title(f"{name}, during an x hand-over", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("x (um)", color=SOFT)
        for place in outside:
            ax.text(place, sites[-1] + 0.09 * reach, "ghost", color="w", ha="center", fontsize=8)
        ax.tick_params(colors=SOFT, labelsize=8)
    axes[2].legend(frameon=False, loc="upper left")
    axes[2].set(ylim=(0, 1.2), xlim=(0, 1))
    _style(axes[2], "Brightest x ghost over one ladder step (tweezer = 1)")
    axes[2].set_xlabel("position on the ladder (steps)")
    save(fig, "limits_ghosts")


def comb(columns, duration, phases, depth, *, shared="midrange"):
    """RF for one moving row of tweezers on x, and a microscope with mixing switched on.

    ``columns(t)`` gives the column positions, shape (columns, times). ``depth`` is the phase
    modulation of one B tone [rad].
    """
    pad = 1.25 * C.fill_time
    t0 = -pad
    n = int((duration + 2 * pad) * C.sample_rate)
    emitted = t0 + np.arange(n) / C.sample_rate
    x = columns(np.clip(emitted + 0.5 * C.fill_time, 0, duration))
    a = -0.25 * (x.max(0) + x.min(0)) / K if shared == "midrange" else 0 * x[0]
    dt = 1 / C.sample_rate
    turns = np.cumsum(C.f_center + a) * dt
    tones = np.cumsum(C.f_center + a + x / K, axis=1) * dt + np.asarray(phases)[:, None]
    b = np.cos(2 * np.pi * tones).sum(0)
    peak = np.abs(b).max()
    rest = np.cos(2 * np.pi * C.f_center * emitted)
    samples = np.stack([np.cos(2 * np.pi * turns), b / peak, rest, rest]).astype(np.float32)
    rf = ak.Waveforms(samples, C.sample_rate, t0, {})
    return Microscope(rf, C, HiddenErrors(saturation=depth * peak), average=2.0), peak


def brightest_ghost(scope, t, x):
    """Brightest light on the x line away from every column, relative to the mean column."""
    u = np.linspace(-90, 90, 721)
    wave = scope.line(0, t, u)
    away = np.abs(u[None, :, None] - x.T[:, None, :]).min(axis=2) > 3.5 * C.waist
    at = np.abs(u[None, :, None] - x.T[:, None, :]).argmin(axis=1)
    sites = np.take_along_axis(wave, at, axis=1)
    return (wave * away).max(1) / sites.mean(1), sites


def schroeder(m):
    n = np.arange(m)
    return n * (n - 1) / (2 * m)


def mixing():
    """Ghosts from tones mixing inside a crystal."""
    m, pitch = 8, 12.0
    n = np.arange(m) - (m - 1) / 2
    rng = np.random.default_rng(1)
    sets = {
        "all phases equal": np.zeros(m),
        "random phases": rng.random(m),
        "Schroeder phases (used here)": schroeder(m),
    }
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    depths = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    t = np.linspace(5, 35, 6)
    for (name, phase), color in zip(sets.items(), (COLORS[1], COLORS[3], COLORS[0]), strict=True):
        found = []
        for depth in depths:
            scope, peak = comb(lambda t: np.outer(n * pitch, np.ones(t.size)), 40, phase, depth)
            ghost, sites = brightest_ghost(scope, t, np.outer(n * pitch, np.ones(t.size)))
            found.append(ghost.max())
            if depth == 0.4:
                each = sites.mean(0)
                spread = np.ptp(each) / each.mean()
                print(name, "ghost", round(ghost.max(), 4), "crest", round(peak / 2, 2),
                      "spread %.0f%%" % (100 * spread))  # fmt: skip
        left.semilogy(depths, found, "o-", color=color, lw=2, label=name)
    left.legend(frameon=False)
    left.set_ylim(1e-6, 30)
    _style(left, "Eight tones at rest: brightest mixing ghost")
    left.set_xlabel("drive per tone (rad)")
    left.set_ylabel("ghost / tweezer")

    T = 160.0
    outer = np.abs(n) / np.abs(n).max()
    moves = {
        "slide 30 um": lambda t: n[:, None] * pitch - 15 + 30 * ease(t / T),
        "spread evenly, 9 to 12 um": lambda t: n[:, None] * (9 + 3 * ease(t / T)),
        "spread one column at a time": lambda t: (
            n[:, None] * (9 + 3 * ease((t - 100 * (1 - outer[:, None])) / 60))
        ),
    }
    t = np.linspace(-5, T + 5, 60)
    for (name, move), color in zip(moves.items(), (COLORS[0], COLORS[2], COLORS[1]), strict=True):
        scope, _ = comb(move, T, schroeder(m), 0.4)
        ghost, _ = brightest_ghost(scope, t, move(np.clip(t, 0, T)))
        print(name, "start/max/end", ghost[0].round(4), ghost.max().round(4), ghost[-1].round(4))
        right.semilogy(t, ghost, color=color, lw=2, label=name)
    right.legend(frameon=False)
    right.set_ylim(1e-3, 1)
    _style(right, "The same row in motion, 0.4 rad per tone")
    right.set_xlabel("time (us)")
    save(fig, "limits_mixing")


# ---------------------------------------------------------------- moving arrays


def moving():
    """Position, focus and depth of the sites of a moving array."""
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.5, 3.9), layout="constrained")
    m, T = 5, 100.0
    n = np.arange(m) - (m - 1) / 2
    t = np.linspace(0, T, 41)
    for ax, title, move in (
        (a, "Slide 60 um in 100 us", lambda t: n[:, None] * 12 - 30 + 60 * ease(t / T)),
        (b, "Spread from 8 to 20 um in 100 us", lambda t: n[:, None] * (8 + 12 * ease(t / T))),
    ):
        scope, _ = comb(move, T, schroeder(m), 0.02)
        scope.average = 0.0  # no hand-overs, and neighbours are too far to interfere
        x = move(t)
        for k in range(m):
            found = scope.track(t, np.stack([x[k], 0 * t, 0 * t]), depth=4)
            blue = plt.cm.Blues(0.35 + 0.13 * k)
            ax.plot(t, found.focus[0], color=blue, lw=2, label=f"column {k + 1}")
            print(title, k + 1, "focus", found.focus[0][np.abs(found.focus[0]).argmax()].round(2),
                  "x error", np.abs(found.position[0] - x[k]).max().round(3))  # fmt: skip
        ax.set_ylim(-9, 9)
        _style(ax, title)
        ax.set_xlabel("time (us)")
    a.set_ylabel("height of the x focus (um)")
    b.legend(frameon=False, fontsize=8, ncols=2, loc="lower center")

    distance = 60.0
    times = np.array([25, 30, 35, 45, 60, 80, 120])
    pair, single = [], []
    for T in times:
        t = np.linspace(0, T, 31)
        path = ak.line((-distance / 2, 0, 0), (distance / 2, 0, 0), T)
        pair.append(
            Microscope(ak.make_waveforms(path, C), C).track(t, path(t), depth=1).depth.min()
        )

        def curves(t, T=T):
            return 100, 100 + distance / K * (ease(t / T) - 0.5), 100, 100

        rf = ak.from_frequencies(curves, T, C)
        single.append(Microscope(rf, C).track(t, path(t), depth=1).depth.min())
    print(
        "shortest depth",
        dict(
            zip(
                times.tolist(),
                zip(np.round(pair, 3), np.round(single, 3), strict=True),
                strict=True,
            )
        ),
    )
    c.plot(times, pair, "o-", color=COLORS[0], lw=2, label="AODL")
    c.plot(times, single, "o-", color=COLORS[1], lw=2, label="ordinary deflectors")
    c.set(ylim=(0, 1.05))
    c.legend(frameon=False, loc="lower right")
    _style(c, "Lowest trap depth in a 60 um slide")
    c.set_xlabel("duration (us)")
    save(fig, "limits_moving")


if __name__ == "__main__":
    makers = [height, ripple, ghosts, mixing, moving]
    for make in makers:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
