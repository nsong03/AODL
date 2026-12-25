"""Animations for the tutorials: ``python make_tutorials.py [name ...]``.

The rays are drawn to scale near the focus. A ray through the beam at ``q`` lands at
``K (f_B(q) - f_A(q))``, where ``f(q)`` is the frequency the sound at ``q`` was
launched with. ``q`` is measured as in ``aodlkit``, mirrored, so that ray has slope ``+q / F``.
"""

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import aodlkit as ak
from aodlkit.report import COLORS, GRID, INK, SOFT

HERE = Path(__file__).parent
C = ak.AODLConfig()
K, V, F = C.lateral_scale, C.sound_speed, C.focal_length
RED = "#c8102e"
Q = np.linspace(-1.0, 1.0, 201) * C.beam_radius  # across the beam
EDGE = 0.5 * C.aperture


def ease(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def write(name, frames, ms=60):
    """Save figures as a small looping GIF, pausing at the end."""
    images = []
    for fig in frames:
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=80, facecolor="white")
        plt.close(fig)
        images.append(Image.open(buffer).convert("RGB"))
    sample = Image.new("RGB", (images[0].width, 3 * images[0].height))
    for k, im in enumerate((images[0], images[len(images) // 2], images[-1])):
        sample.paste(im, (0, k * im.height))
    palette = sample.quantize(160)
    images = [im.quantize(160, palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(
        HERE / f"{name}.gif",
        save_all=True,
        append_images=images[1:],
        duration=[ms] * (len(images) - 1) + [900],
        loop=0,
        optimize=True,
    )


def crystal(ax, f, direction, name, color):
    """A crystal coloured by the note each slice of sound was launched with."""
    ax.imshow(
        f[None], extent=(-EDGE / 1e3, EDGE / 1e3, 0, 1), aspect="auto", cmap="coolwarm",
        vmin=97,
        vmax=103,
    )  # fmt: skip
    for x in (-C.beam_radius / 1e3, C.beam_radius / 1e3):
        ax.axvline(x, color=RED, lw=1.5)
    start, end = (-3.6, -2.2) if direction > 0 else (3.6, 2.2)
    ax.annotate(
        "", (end, 0.5), (start, 0.5), arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 2}
    )
    ax.set(yticks=[], xticks=[])
    ax.set_ylabel(name, rotation=0, color=color, fontsize=13, ha="right", va="center")
    ax.spines[:].set_visible(False)


def scene(t, f_a, f_b, target, title, note):
    """One frame: the crystals, the notes across the beam, and the rays near the focus."""
    fig = plt.figure(figsize=(10.5, 4.6), layout="constrained")
    grid = fig.add_gridspec(4, 2, height_ratios=[1, 1, 0.15, 5], width_ratios=[1, 1.15])
    wide = np.linspace(-EDGE, EDGE, 300)
    crystal(fig.add_subplot(grid[0, 0]), f_a(t + wide / V), -1, "A", COLORS[0])
    crystal(fig.add_subplot(grid[1, 0]), f_b(t - wide / V), +1, "B", COLORS[1])

    ax = fig.add_subplot(grid[3, 0])
    a, b = f_a(t + Q / V), f_b(t - Q / V)
    ax.plot(Q / 1e3, a, color=COLORS[0], lw=3, label="A")
    ax.plot(Q / 1e3, b, color=COLORS[1], lw=3, label="B")
    ax.fill_between(Q / 1e3, a, b, color=GRID, alpha=0.6, lw=0)
    ax.set(ylim=(96.5, 103.5), xlim=(-1.55, 1.55))
    ax.set_xlabel("position across the beam (mm)", color=SOFT)
    ax.set_ylabel("note heard there (MHz)", color=SOFT)
    ax.legend(frameon=False, loc="upper right", ncols=2)

    rays = fig.add_subplot(grid[:, 1])
    z = np.array([-26.0, 26.0])
    for q, start in list(zip(Q, K * (b - a), strict=True))[::20]:
        rays.plot(z, start + q * z / F, color=RED, alpha=0.55, lw=1.3)
    rays.axvline(0, color=SOFT, lw=1, ls=":")
    rays.plot(target[1], target[0], "o", mfc="none", mec=INK, ms=17, mew=1.8)
    rays.set(xlim=(-26, 26), ylim=(-23, 23))
    rays.set_xlabel("z, along the light (um)", color=SOFT)
    rays.set_ylabel("x (um)", color=SOFT)
    rays.set_title("Rays near the focus (circle: where the atom is)", loc="left", fontsize=10)
    for one in (ax, rays):
        one.tick_params(colors=SOFT, labelsize=8)
        one.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    fig.text(0.01, 0.005, note, color=SOFT, fontsize=9.5)
    fig.get_layout_engine().set(rect=(0, 0.05, 1, 0.95))
    return fig


T = 60.0
TIMES = np.linspace(-6, T + 6, 45)


def lone():
    """One moving deflector: the tweezer leaves the focal plane."""

    def x(t):
        return -15 + 30 * ease(t / T)

    write(
        "tutorial_lone",
        (
            scene(
                t, lambda s: 100 + 0 * s, lambda s: 100 + x(s) / K, (x(t), 0),
                "An ordinary deflector: only B moves the tweezer",
                "The beam hears old notes on one side and new ones on the other, "
                "so its rays cross beside the atom.",
            )
            for t in TIMES
        ),
    )  # fmt: skip


def pair():
    """A counter-propagating pair: the gap between the lines stays even."""

    def x(t):
        return -15 + 30 * ease(t / T)

    write(
        "tutorial_pair",
        (
            scene(
                t, lambda s: 100 - x(s) / K / 2, lambda s: 100 + x(s) / K / 2, (x(t), 0),
                "An AODL pair, same move: B up, A down",
                "Both lines tilt the same way, so the gap between them is even "
                "and every ray lands on the atom.",
            )
            for t in TIMES
        ),
    )  # fmt: skip


def lift():
    """Both deflectors sweep up: the focus rises."""
    scale = C.wavelength / (2 * K**2)

    def z(t):
        return 16 * ease(t / T)

    s = np.linspace(-20, T + 20, 4000)
    climb = scale * np.concatenate([[0], np.cumsum(z(s)[1:] * np.diff(s))])

    def note(t):
        return 97 + np.interp(t, s, climb)

    write(
        "tutorial_lift",
        (
            scene(
                t, note, note, (0, z(t)),
                "Both up together: the tweezer rises",
                "Now the lines tilt opposite ways. The gap grows evenly across the beam: "
                "that is a lens. The notes must keep climbing.",
            )
            for t in TIMES
        ),
    )  # fmt: skip


def ladder():
    """Fading-Shepard: rungs climb for ever inside a fixed window."""
    write("tutorial_ladder", map(rungs, np.linspace(0, 1, 40, endpoint=False)), ms=80)


def rungs(g, eta=0.5):
    """One frame of :func:`ladder`, ``g`` steps up."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9, 3.9), layout="constrained", width_ratios=[1.2, 1]
    )
    ghost = 0.0
    for n in range(-2, 3):
        place = n + g
        u = np.clip((abs(place) - (1 - eta) / 2) / eta, 0, 1)
        power = np.cos(np.pi / 2 * u)
        if power > 1e-3 and u > 0:
            ghost = np.cos(np.pi / 2 * u) * np.sin(np.pi / 2 * u)
        left.barh(place, power, height=0.07, color=COLORS[0])
    edge = np.linspace(-0.75, 0.75, 200)
    window = np.cos(np.pi / 2 * np.clip((np.abs(edge) - (1 - eta) / 2) / eta, 0, 1))
    left.plot(window, edge, color=SOFT, ls=":", lw=1.5)
    left.set(xlim=(0, 1.1), ylim=(-0.9, 0.9), yticks=[-0.75, 0, 0.75])
    left.set_yticklabels(["bottom\nof band", "middle", "top\nof band"])
    left.set_xlabel("power of each note", color=SOFT)
    left.set_title("Notes climb; the window (dotted) stays", loc="left", fontsize=10)
    for place, power, name in (
        (-1, ghost, "ghost"), (0, 1.0, "tweezer"), (1, ghost, "ghost"),
    ):  # fmt: skip
        right.bar(place, power, width=0.35, color=RED if place == 0 else COLORS[3])
        right.text(place, power + 0.04, name if power > 0.02 else "", ha="center", color=INK)
    right.set(xlim=(-1.7, 1.7), ylim=(0, 1.2), xticks=[-1, 0, 1])
    right.set_xticklabels(["one rung left", "where asked", "one rung right"])
    right.set_title("Light in the focal plane, along x", loc="left", fontsize=10)
    for ax in (left, right):
        ax.tick_params(colors=SOFT, labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


if __name__ == "__main__":
    for make in (lone, pair, lift, ladder):
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
