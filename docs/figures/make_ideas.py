"""Pictures for the experiments: ``python make_ideas.py [name ...]``."""

import sys

import matplotlib.pyplot as plt
import numpy as np
from make_lessons import CMAP, NEW, OLD, clean, head, save
from make_tutorials import COLORS, GRID, HERE, INK, RED, SOFT, C, write
from matplotlib.patches import FancyBboxPatch, Rectangle

import aodlkit as ak
from aodlkit.atoms import carry
from aodlkit.optics import Microscope

sys.path.insert(0, str(HERE.parents[1] / "experiments"))
from recipes import (
    lead,
    paired_powers,
    paper_fade,
    quick_fade,
    soft_push,
    swap,
    swap_light,
    usual_powers,
)


def leading():
    """The same push, with the tweezer on the atom's path and with the tweezer ahead."""
    T, rest = 66.0, 12.0
    here, there = (-32.5, 0, 0), (32.5, 0, 0)
    path = ak.hold(here, rest) + ak.line(here, there, T, soft_push()) + ak.hold(there, 30)
    total = path.duration
    looks = []
    for name, sent in (("tweezer on the path", path), ("tweezer ahead of the atom", lead(path))):
        scope = Microscope(ak.make_waveforms(sent, C), C)
        flight = carry(scope, path, total, atoms=200)
        looks.append((name, sent, scope, flight))
    frames = np.linspace(6, total - 4, 76)
    u = np.linspace(-3.2, 3.2, 161)

    def one(k):
        now = frames[k]
        fig = plt.figure(figsize=(12, 5.6))
        head(fig, "Pulling an atom sideways, 65 um in 66 us",
             "The bowl is the trap, drawn around the path the atom should follow (dotted).")  # fmt: skip
        for j, (name, sent, scope, flight) in enumerate(looks):
            ax = fig.add_axes((0.05 + 0.49 * j, 0.12, 0.44, 0.66))
            centre = path(now)[0, 0]
            bowl = -scope.line(0, now, centre + u)[0]
            ax.plot(u, bowl, color=INK, lw=2.5)
            ax.fill_between(u, bowl, -1.35, color="#eef2f7", lw=0)
            row = np.abs(flight.t - now).argmin()
            x = flight.offset[row, 0]
            seen = np.flatnonzero(np.abs(x[:40]) < 3.2)
            ax.plot(x[seen], np.interp(x[seen], u, bowl) + 0.04, "o", ms=7, color=COLORS[1],
                    mec="white", mew=0.6)  # fmt: skip
            ax.axvline(0, color=RED, lw=1.2, ls=":")
            ahead = (sent(now) - path(now))[0, 0]
            if abs(ahead) > 0.03:
                ax.annotate("", (ahead, -1.18), (0, -1.18),
                            arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 2})  # fmt: skip
            kept = np.mean(np.abs(flight.offset[: row + 1, 0]).max(0) < 3)
            ax.set(xlim=(-3.2, 3.2), ylim=(-1.35, 0.25), yticks=[])
            clean(ax, f"{name}: {100 * kept:.0f}% on board", "distance from the path (um)", "")
        phase = now - rest
        word = "waiting" if phase < 0 else "speeding up" if phase < T / 2 else "braking"
        word = "arrived" if phase > T else word
        fig.text(0.985, 0.945, f"{phase:.0f} us, {word}", ha="right", fontsize=13, color=SOFT)
        return fig, 1500 if k in (0, len(frames) - 1) else 130

    write("idea_lead", (one(k) for k in range(len(frames))))


def fades():
    """Why short fades dim the light, and what a designed one does about it."""
    cross = C.beam_radius / C.sound_speed
    y = np.linspace(-1.7, 1.7, 200)
    beam = np.exp(-(y**2))
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.1), layout="constrained")
    for ax, T, name in zip(axes, (60.0, 11.5), ("Slow fade (60 us)", "Quick fade (11.5 us)"),
                           strict=False):  # fmt: skip
        h = paper_fade(T)
        one, two = h(-T / 5 + y * cross), h(-T / 5 - y * cross)
        ax.fill_between(y, 0, beam, color=RED, alpha=0.13, lw=0)
        ax.plot(y, one, color=COLORS[0], lw=2.5, label="heard in A")
        ax.plot(y, two, color=COLORS[1], lw=2.5, label="heard in B")
        ax.plot(y, one * two, color=INK, lw=3, label="A x B")
        ax.set(ylim=(0, 1.05), xticks=[-1, 0, 1])
        clean(ax, name, "across the beam (beam radii)", "loudness of the new tone")
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    T = 11.5
    t = np.linspace(-9, 13, 300)
    new = quick_fade(T)
    ax = axes[2]
    ax.plot(t, paper_fade(T)(t), color=SOFT, lw=2, ls="--", label="the paper's")
    ax.plot(t, new(t), color=NEW, lw=3, label="designed")
    ax.set(ylim=(0, 1.05))
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    clean(ax, "Two ways to fade in", "time from mid-swap (us)", "loudness")

    ax = axes[3]
    ax.plot(t, swap_light(paper_fade(T), t), color=SOFT, lw=2, ls="--")
    ax.plot(t, swap_light(new, t), color=NEW, lw=3)
    ax.set(ylim=(0.8, 1.05))
    clean(ax, "Light on the atom", "time from mid-swap (us)", "")
    save(fig, "idea_fades")


def table():
    """Which tones meet where, half-way through a swap."""
    fig = plt.figure(figsize=(13, 5.3))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 13), ylim=(0, 5.3))
    ax.axis("off")
    for x0, title, b in (
        (0.4, "Today: every B tone plays", (1, 1, 1, 1, 1)),
        (6.9, "Paired: every second B tone, twice as strong", (0, 2, 0, 2, 0)),
    ):
        ax.text(x0, 4.95, title, fontsize=14, weight="bold", color=INK, va="center")
        ax.text(x0 + 0.1, 4.35, "B tones", fontsize=11, color=COLORS[1], va="center")
        for k, power in enumerate(b):
            x = x0 + 1.75 + 0.82 * k
            ax.add_patch(Rectangle((x - 0.2, 3.95), 0.4, 0.36 * power, color=COLORS[1]))
            ax.plot([x - 0.25, x + 0.25], [3.95] * 2, color=COLORS[1], lw=1.5)
        sums = np.zeros(6)
        for i, (name, color, shift) in enumerate((("old A", OLD, 0), ("new A", NEW, 1))):
            y = 3.15 - 0.95 * i
            ax.text(x0 + 0.1, y, f"{name}\nhalf power", fontsize=10.5, color=color, va="center")
            for k, power in enumerate(b):
                light = 0.5 * power
                where = k + shift - 1  # -1 and 4 are ghosts
                sums[where + 1] += light
                ghost = where in (-1, 4)
                x = x0 + 1.75 + 0.82 * k
                ax.add_patch(FancyBboxPatch((x - 0.33, y - 0.33), 0.66, 0.66,
                             boxstyle="round,pad=0.02", ec="none",
                             fc="#f2f2f2" if not light else "#fbdca5" if ghost else color,
                             alpha=1 if ghost or not light else 0.25 + 0.6 * light))  # fmt: skip
                place = "ghost" if ghost else f"site {where + 1}"
                ax.text(x, y, f"{place}\n{light:g}", fontsize=9.5, ha="center", va="center",
                        color="#b9b9b9" if not light else INK, linespacing=1.4)  # fmt: skip
        ax.text(x0 + 0.1, 0.95, "total", fontsize=11, color=INK, va="center")
        for k, total in enumerate(sums):
            x = x0 + 1.34 + 0.82 * k
            ghost = k in (0, 5)
            ax.add_patch(Rectangle((x - 0.24, 0.7), 0.48, 0.6 * total,
                         color="#e08a00" if ghost else INK))  # fmt: skip
            ax.plot([x - 0.28, x + 0.28], [0.7] * 2, color=SOFT, lw=1)
            ax.text(x, 0.45, "ghost" if ghost else f"site {k}", fontsize=10, ha="center",
                    color="#b36b00" if ghost else INK)  # fmt: skip
    ax.plot([6.6, 6.6], [0.3, 5.0], color=GRID, lw=1.5)
    save(fig, "idea_ghosts")


def ghosts():
    """One swap of a row of four, both ways, from the RF."""
    n, spacing, height = 4, 20.0, 4.0
    looks = []
    for name, powers in (("today", usual_powers), ("paired", paired_powers)):
        rf, T = swap(powers, n, spacing, height)
        scope = Microscope(rf, C, average=0.8)
        frames = np.linspace(4, T - 4, 60)
        u, v = np.linspace(-62, 62, 420), np.linspace(-6, 6, 41)
        across = scope.line(0, frames, u, height)
        down = scope.line(1, frames, v, height)
        t = np.linspace(-20, T + 20, 2401)
        old, new, b = powers(2 * t / T - 0.5, n)
        looks.append((name, across, down, [np.stack([np.interp(frames, t, r) for r in part])
                                           for part in ((old, new), b)]))  # fmt: skip

    def one(k):
        fig = plt.figure(figsize=(12, 5.8))
        head(fig, "Swapping tones under a row of four tweezers",
             "Bars: strength of the notes. Pictures: what a camera would see. "
             "Orange arrows point at ghosts.")  # fmt: skip
        for i, (name, across, down, (a, b)) in enumerate(looks):
            y = 0.50 - 0.42 * i
            ax = fig.add_axes((0.05, y, 0.11, 0.27))
            ax.bar([0, 1], a[:, k], 0.6, color=[NEW, OLD][::-1])
            ax.set(ylim=(0, 2.15), yticks=[], xticks=[0, 1])
            ax.set_xticklabels(["old", "new"])
            clean(ax, f"{name}: A")
            ax = fig.add_axes((0.19, y, 0.17, 0.27))
            ax.bar(range(n + 1), b[:, k], 0.6, color=COLORS[1])
            ax.set(ylim=(0, 2.15), yticks=[], xticks=[])
            clean(ax, "B")
            ax = fig.add_axes((0.40, y, 0.58, 0.27))
            ax.imshow(np.sqrt(np.clip(np.outer(down[k], across[k]), 0, 1)), cmap=CMAP, vmin=0,
                      vmax=1, extent=(-62, 62, -6, 6), aspect="auto", origin="lower")  # fmt: skip
            worst = 0.0
            for side in (-50, 50):
                level = across[k][np.abs(u - side) < 3].max()
                worst = max(worst, level)
                if level > 0.02:
                    ax.annotate("", (side, 1.8), (side, 5.6), arrowprops={
                        "arrowstyle": "-|>", "color": "#ffb347", "lw": 1 + 2 * level})  # fmt: skip
            ax.set(yticks=[])
            clean(ax, f"brightest ghost: {100 * worst:.0f}% of a tweezer", "x (um)" if i else "")
        return fig, 2500 if k == 30 else 130

    write("idea_ghosts_swap", (one(k) for k in range(60)))


IDEAS = (leading, fades, table, ghosts)

if __name__ == "__main__":
    for make in IDEAS:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
