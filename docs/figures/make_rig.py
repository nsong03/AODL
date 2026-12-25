"""Diagrams for tutorials 10 and 11: ``python make_rig.py [name ...]``.

The bench is a sketch; curves, pulses and spots are computed.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from make_lessons import CMAP, clean, head, save
from make_tutorials import COLORS, GRID, INK, RED, SOFT, write
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

import aodlkit as ak
from aodlkit.calibrate.analysis import aperture_power

BENCH = ak.AODLConfig.camera_bench()
FAINT = "#d8d8d8"


def arrow(ax, a, b, color=INK, width=1.8, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, color=color,
                                 lw=width, shrinkA=0, shrinkB=0, zorder=6))  # fmt: skip


def tag(ax, x, y, text, color=INK, size=10.5, **more):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, zorder=8,
            linespacing=1.3, **more)  # fmt: skip


def block(ax, x, y, w, h, face, edge, zorder=4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02",
                                fc=face, ec=edge, lw=1.6, zorder=zorder))  # fmt: skip


#: Where things stand along the beam.
AT = {"laser": 0.4, "shutter": 1.9, "A": 3.9, "relay1": 5.2, "relay2": 7.2, "B": 8.5,
      "lens": 10.1, "camera": 12.6}  # fmt: skip


def bench(ax, wrong=False):
    """The whole bench from the side. ``wrong`` moves things off their ideal places."""
    drop = (0.22, -0.2) if wrong else (0.0, 0.0)
    ax.set(xlim=(-0.6, 13.9), ylim=(-2.75, 3.4))
    ax.axis("off")
    half = 0.28
    s = [AT["laser"], AT["lens"], AT["camera"] - (0.35 if wrong else 0), AT["camera"] + 0.001]
    ax.fill_between(s[:2], -half, half, color=RED, alpha=0.28, lw=0, zorder=2)
    if wrong:
        focus = s[2] - 0.25
        rest = half * (AT["camera"] - focus) / (focus - s[1])
        ax.fill_between([s[1], focus, AT["camera"]], [-half, -0.015, -rest], [half, 0.015, rest],
                        color=RED, alpha=0.28, lw=0, zorder=2)  # fmt: skip
    else:
        ax.fill_between([s[1], AT["camera"]], [-half, -0.015], [half, 0.015], color=RED,
                        alpha=0.28, lw=0, zorder=2)  # fmt: skip
    block(ax, AT["laser"], 0, 1.1, 0.7, "#fde7ea", RED)
    tag(ax, AT["laser"], 0, "laser")
    block(ax, AT["shutter"], 0, 0.5, 0.9, "#efe9f7", "#7a1fa2")
    for name, off, color in (("A", drop[0], COLORS[0]), ("B", drop[1], COLORS[1])):
        x = AT[name]
        for k, letter in enumerate("xy"):
            block(ax, x + 0.52 * (k - 0.5), off, 0.36, 1.35, "#e4effb" if name == "A" else
                  "#fdeadd", color)  # fmt: skip
            tag(ax, x + 0.52 * (k - 0.5), off - 0.5, f"{name}{letter}", color, 10, weight="bold")
        ax.add_patch(Rectangle((x - 0.65, -1.45), 1.3, 0.22, fc="#ececec", ec=SOFT, zorder=3))
        ax.plot([x, x], [-1.23, off - 0.7], color=SOFT, lw=2, zorder=1)
    for name in ("relay1", "relay2", "lens"):
        ax.add_patch(Ellipse((AT[name], 0), 0.2, 1.7, fc="#dbe8f7", ec="#7ba7d9", zorder=3))
    lean = 9 if wrong else 0
    x = AT["camera"]
    ax.add_patch(Rectangle((x, -0.6), 0.22, 1.2, fc="#d6f3ea", ec=COLORS[2], lw=1.8, zorder=5,
                           angle=lean, rotation_point="center"))  # fmt: skip
    ax.add_patch(Rectangle((x - 0.75, -1.45), 1.6, 0.22, fc="#ececec", ec=SOFT, zorder=3))
    ax.plot([x + 0.1] * 2, [-1.23, -0.6], color=SOFT, lw=2, zorder=1)
    block(ax, 6.2, 2.6, 2.6, 0.75, "#fff3d6", COLORS[3])
    tag(ax, 6.2, 2.6, "AWG: four outputs", weight="bold")
    for k, (name, i) in enumerate((("A", 0), ("A", 1), ("B", 0), ("B", 1))):
        x0, x1 = 5.3 + 0.6 * k, AT[name] + 0.52 * (i - 0.5)
        top = (drop[0] if name == "A" else drop[1]) + 0.72
        y = 1.95 - 0.18 * (abs(k - 1.5) < 1)
        color = COLORS[0] if name == "A" else COLORS[1]
        ax.plot([x0, x0, x1, x1], [2.2, y, y, top], color=color, lw=1.8, zorder=1)


# ---------------------------------------------------------------- 10, the rig


def parts():
    """Who does what."""
    fig, ax = plt.subplots(figsize=(13.4, 6.2))
    bench(ax)
    for x, text in (
        (AT["A"], "first pair, on x and y stages\nrig.stage_a"),
        (AT["B"], "second pair, on x and y stages\nrig.stage_b"),
        (AT["camera"], "camera, on a z stage\nrig.camera, rig.z_stage"),
    ):
        tag(ax, x, -1.95, text, size=10.5)
    tag(ax, AT["shutter"], -0.95, "shutter\nrig.shutter", size=10.5)
    tag(ax, AT["shutter"], 0.98, "opens for a\nchosen moment", SOFT, 10)
    tag(ax, 6.2, 3.2, "rig.awg", size=10.5)
    tag(ax, 6.2, 0.98, "relay: images A onto B,\nupside down", SOFT, 10)
    tag(ax, AT["lens"], 1.15, "final lens", SOFT, 10)
    save(fig, "rig_1_parts")


def numbers():
    """The device numbers, and what they turn into."""
    fig = plt.figure(figsize=(13.2, 5.6))
    ax = fig.add_axes((0.0, 0.0, 1, 1))
    ax.set(xlim=(0, 13.2), ylim=(0, 5.6))
    ax.axis("off")
    ax.text(0.3, 5.15, "You type in five numbers", fontsize=15, weight="bold", color=INK)
    ax.text(8.95, 5.15, "and they fix everything else", fontsize=15, weight="bold", color=INK)
    x, y = 2.7, 2.5
    ax.imshow(0.8 + 0.2 * np.cos(np.linspace(0, 46 * np.pi, 500))[None], cmap="Blues", vmin=0,
              vmax=2.2, extent=(x - 1.9, x + 1.9, y - 0.5, y + 0.5), zorder=2, aspect="auto")  # fmt: skip
    ax.add_patch(Rectangle((x - 1.9, y - 0.5), 3.8, 1, fc="none", ec=COLORS[1], lw=1.8, zorder=3))
    ax.add_patch(Rectangle((x - 2.1, y - 0.5), 0.2, 1, color=SOFT, zorder=3))
    ax.fill_between([x - 0.77, x + 0.77], 0.6, 4.35, color=RED, alpha=0.25, lw=0, zorder=4)
    arrow(ax, (x - 1.9, 1.75), (x + 1.9, 1.75), style="<|-|>")
    tag(ax, x - 1.35, 1.45, "aperture\n7.5 mm")
    arrow(ax, (x, 3.75), (x + 0.77, 3.75), RED, style="<|-|>")
    tag(ax, x + 1.75, 3.75, "beam radius\n1.52 mm", RED)
    arrow(ax, (x - 1.75, 3.2), (x - 0.9, 3.2), COLORS[1])
    tag(ax, x - 1.35, 3.52, "sound, 650 m/s", COLORS[1])
    tag(ax, x, 0.35, "laser, 0.808 um", RED)
    ax.add_patch(Ellipse((6.3, 2.5), 0.28, 2.2, fc="#dbe8f7", ec="#7ba7d9", zorder=3))
    ax.fill_between([5.3, 6.3], 1.73, 3.27, color=RED, alpha=0.25, lw=0)
    ax.fill_between([6.3, 8.3], [1.73, 2.47], [3.27, 2.53], color=RED, alpha=0.25, lw=0)
    arrow(ax, (6.3, 1.2), (8.3, 1.2), style="<|-|>")
    tag(ax, 7.3, 0.85, "focal length, 100 mm\n(6.5 mm with atoms)")
    c = BENCH
    rows = (
        (f"{c.lateral_scale:.0f} um", "sideways, per MHz", "wavelength x focal length / sound"),
        (f"{c.waist:.0f} um", "tweezer radius", "a wider beam makes it smaller"),
        (f"{c.rayleigh_range / 1e3:.2f} mm", "depth of focus", "grows as the radius squared"),
        (f"{c.fill_time:.1f} us", "for sound to fill a crystal", "aperture / sound"),
    )
    for k, (value, what, why) in enumerate(rows):
        yy = 4.3 - 1.05 * k
        ax.text(10.35, yy, value, fontsize=16, weight="bold", color=COLORS[0], ha="right",
                va="center")  # fmt: skip
        ax.text(10.55, yy + 0.13, what, fontsize=12, color=INK, va="center")
        ax.text(10.55, yy - 0.2, why, fontsize=9.5, color=SOFT, va="center")
    save(fig, "rig_2_numbers")


def errors():
    """The same bench as it really is."""
    fig, ax = plt.subplots(figsize=(13.4, 6.4))
    bench(ax, wrong=True)
    notes = (
        ("1", (4.45, 1.95), "1. cables and amplifiers\ndelay each channel"),
        ("2", (3.0, 0.62), "2. crystals sit\noff the beam"),
        ("3", (6.2, 0.62), "3. the relay magnifies\nby not quite 1"),
        ("4", (12.05, 0.55), "4. the focus is not\nwhere you put the camera"),
        ("5", (13.25, 0.62), "5. the camera is turned\nand shifted"),
    )
    spots = ((2.0, 2.75), (1.95, -2.15), (6.2, -2.15), (9.95, 2.35), (12.8, 2.35))
    for (number, at, text), place in zip(notes, spots, strict=True):
        ax.plot(*at, "o", ms=20, color=RED, zorder=7)
        tag(ax, *at, number, "white", 11, weight="bold")
        tag(ax, *place, text, size=11)
    tag(ax, 12.7, -2.15, "drawn far too large:\nreally fractions of a mm and of a us", SOFT, 10)
    save(fig, "rig_3_errors")


def clock():
    """One replay of the record: RF, sound, gate, camera."""
    tau = BENCH.fill_time
    fig, ax = plt.subplots(figsize=(12.6, 4.9), layout="constrained")
    t0, end = -1.5 * tau, 20 + 1.5 * tau
    rows = (
        (3, "RF from the AWG", t0, end, COLORS[3]),
        (2, "crystals full of sound", 0, 20, COLORS[0]),
        (1, "shutter open", 5, 6, "#7a1fa2"),
        (0, "camera exposing", t0 - 6, end + 6, COLORS[2]),
    )
    for y, name, a, b, color in rows:
        ax.add_patch(FancyBboxPatch((a, y - 0.24), b - a, 0.48, boxstyle="round,pad=0,"
                     "rounding_size=0.12", fc=color, ec="none", alpha=0.85))  # fmt: skip
        ax.text(-26.5, y, name, fontsize=12, color=INK, va="center", ha="right")
    ax.annotate("", (0, 2.55), (t0, 2.55), arrowprops={"arrowstyle": "<|-|>", "color": INK})
    ax.text(t0 / 2, 2.5, "head start, so that\nsound is there in time", ha="center", va="top",
            fontsize=10, color=SOFT)  # fmt: skip
    for t, text in ((t0, "sample 0\n(rf.t0)"), (0, "path time 0"), (20, "path ends")):
        ax.axvline(t, color=SOFT, lw=1, ls=":")
        ax.text(t, 3.62, text, ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.annotate("gate=(5, 1): only this 1 us\nof light reaches the camera", (6.1, 1), (12, 1.0),
                fontsize=10.5, va="center", color="#7a1fa2",
                arrowprops={"arrowstyle": "-|>", "color": "#7a1fa2"})  # fmt: skip
    ax.set(xlim=(-26, 46), ylim=(-0.5, 4.35), yticks=[])
    ax.set_xlabel("path time (us)", color=SOFT)
    ax.spines[["left", "right", "top"]].set_visible(False)
    save(fig, "rig_4_clock")


# ---------------------------------------------------------------- 11, the alignment


def _spot(ax, x, y, radius, scale=1.0):
    u = np.linspace(-1, 1, 41)
    image = np.exp(-2 * (u[:, None] ** 2 + u**2) / radius**2) / radius**2 * scale
    view = ax.inset_axes((x - 0.42, y - 0.8, 0.84, 1.6), transform=ax.transData)
    view.imshow(np.sqrt(np.clip(image, 0, 1)), cmap=CMAP, vmin=0, vmax=1)
    view.set(xticks=[], yticks=[])


def focus():
    """Step 1."""
    fig, (ax, low) = plt.subplots(2, 1, figsize=(11.5, 6.2), layout="constrained",
                                  height_ratios=(1.25, 1), sharex=True)  # fmt: skip
    z = np.linspace(-3.4, 3.4, 300)
    r = np.sqrt(1 + z**2)
    ax.fill_between(z, -0.22 * r - 1, 0.22 * r - 1, color=RED, alpha=0.25, lw=0)
    stops = np.linspace(-3, 3, 7)
    for s in stops:
        ax.plot([s, s], [-1.75, -0.25], color=COLORS[2], lw=3)
        size = np.sqrt(1 + s**2)
        _spot(ax, s, 0.95, 0.27 * size, 0.27**2)
        low.plot(s, size, "o", ms=8, color=COLORS[2])
    ax.text(-3.45, 1.95, "what the camera sees at each stop", fontsize=11, color=INK)
    ax.text(-3.45, -2.25, "the camera, carried along the beam by its z stage", fontsize=11,
            color=COLORS[2])  # fmt: skip
    ax.set(xlim=(-3.6, 3.6), ylim=(-2.4, 2.2), aspect="auto")
    ax.axis("off")
    low.plot(z, r, color=INK, lw=1.5)
    low.axvline(0, color=RED, lw=1.5, ls=":")
    low.annotate("lowest point of the fit:\nthe focal plane", (0, 1), (0.55, 2.7), fontsize=11,
                 arrowprops={"arrowstyle": "-|>", "color": INK})  # fmt: skip
    low.set(ylim=(0, 3.6), yticks=[1])
    low.set_yticklabels(["smallest"])
    clean(low, "", "camera position (depths of focus)", "spot radius")
    save(fig, "align_1_focus")


def centre():
    """Step 2."""
    fig, (ax, low) = plt.subplots(2, 1, figsize=(11.5, 5.8), layout="constrained",
                                  height_ratios=(1, 1.15), sharex=True)  # fmt: skip
    half, w, true = 3.75, 1.52, 0.8
    for s, note in ((-3.4, "beam hits one edge"), (true, "beam in the middle"),
                    (5.0, "beam hits the other edge")):  # fmt: skip
        ax.add_patch(Rectangle((s - 0.18 * half, -0.35), 0.36 * half, 0.7, fc="#e4effb",
                               ec=COLORS[0], lw=1.8))  # fmt: skip
        offset = 0.18 * (true - s)
        ax.add_patch(Rectangle((s + offset - 0.18 * w, -0.9), 0.36 * w, 1.8, color=RED, alpha=0.3,
                               lw=0))  # fmt: skip
        ax.text(s, -1.25, note, ha="center", fontsize=11, color=INK)
        low.plot(s, aperture_power(np.array([s]), 1, true, half, w)[0], "o", ms=10,
                 color=COLORS[0], zorder=5)  # fmt: skip
    ax.text(-6.4, 0.95, "the crystal (blue) is carried across the fixed beam (red)", fontsize=11,
            color=INK)  # fmt: skip
    ax.set(ylim=(-1.45, 1.25))
    ax.axis("off")
    x = np.linspace(-6.4, 7.4, 300)
    low.plot(x, aperture_power(x, 1, true, half, w), color=INK, lw=1.5)
    low.axvline(true, color=RED, lw=1.5, ls=":")
    low.annotate("halfway between the edges:\nleave the crystal here", (true, 0.62), (-2.6, 0.2),
                 fontsize=11, arrowprops={"arrowstyle": "-|>", "color": INK})  # fmt: skip
    low.set(xlim=(-6.6, 7.6), ylim=(0, 1.12), yticks=[0, 1])
    low.set_yticklabels(["dark", "full"])
    clean(low, "", "crystal stage position (mm)", "light in the tweezer")
    save(fig, "align_2_centre")


def scale():
    """Step 3."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained",
                             width_ratios=(1.25, 1))  # fmt: skip
    f = np.linspace(-8, 8, 7)
    pull = {"A": -1.02, "B": 1.0}
    ax = axes[0]
    ax.imshow(np.zeros((2, 2)), extent=(-10.5, 10.5, -4.4, 4.4), cmap=CMAP, vmin=0, vmax=1)
    u, v = np.meshgrid(np.linspace(-10.5, 10.5, 420), np.linspace(-4.4, 4.4, 176))
    glow = np.zeros_like(u)
    for y, name in ((2, "A"), (-2, "B")):
        for d in f:
            glow += np.exp(-((u - pull[name] * d) ** 2 + (v - y) ** 2) / 0.09)
        ax.annotate("", (pull[name] * 9.6, y - 0.95), (-pull[name] * 9.6, y - 0.95),
                    arrowprops={"arrowstyle": "-|>", "color": "white", "lw": 1.5})  # fmt: skip
        ax.text(0, y + 0.85, f"stepping {name}'s note up, one picture per step", ha="center",
                color="white", fontsize=11)  # fmt: skip
    ax.imshow(glow, extent=(-10.5, 10.5, -4.4, 4.4), cmap=CMAP, origin="lower", vmin=0, vmax=1)
    ax.set(xticks=[], yticks=[])
    clean(ax, "The spot walks across the camera")
    ax = axes[1]
    for name, color in zip("AB", COLORS[:2], strict=True):
        ax.plot(f, pull[name] * f, "o", ms=8, color=color)
        ax.plot(f, pull[name] * f, color=color, lw=2)
        ax.text(5.0, pull[name] * 5.0 + (2.0 if name == "B" else -2.6), name, color=color,
                fontsize=14, weight="bold", ha="right")  # fmt: skip
    ax.text(0, 8.6, "steepness = um per MHz:\nyour ruler, one per channel", ha="center", va="top",
            fontsize=11, color=INK)  # fmt: skip
    ax.set(xticks=[-8, 0, 8], yticks=[])
    clean(ax, "Position against note", "note, from the middle of the band (MHz)", "position")
    save(fig, "align_3_scale")


def timing():
    """Step 4: pulses of sound collide; the flash shows where they met."""
    v = 0.65  # mm/us
    shifts = (-2.5, 0.0, 2.5)
    names = ("A is late: they meet off to one side", "in step: they meet in the middle",
             "B is late: they meet off to the other side")  # fmt: skip
    y = np.linspace(-3.75, 3.75, 500)
    beam = np.exp(-2 * (y / 1.52) ** 2)
    size = 1.0 * v / 2.355 * 1.4

    def pulses(t, s):
        a = np.exp(-(((y - (3.0 - v * (t + s / 2))) / size) ** 2))
        b = np.exp(-(((y + (3.0 - v * (t - s / 2))) / size) ** 2))
        return a, b

    def flash(t, s):
        a, b = pulses(t, s)
        return np.trapezoid(a * b * np.sqrt(beam), y) ** 2

    times = np.linspace(0, 9.2, 56)
    light = np.array([[flash(t, s) for t in times] for s in shifts])
    done = np.cumsum(light, axis=1)
    top = done[1, -1]
    grid = np.linspace(-6, 6, 121)
    fine = np.linspace(-4, 14, 200)
    curve = np.array([sum(flash(t, s) for t in fine) for s in grid])
    curve /= curve.max()
    dots = np.interp(shifts, grid, curve)

    def one(k):
        t = times[k]
        fig = plt.figure(figsize=(12, 6.2))
        head(fig, "Timing two crystals with a flash",
             "There is only light where both pulses (blue and orange) and the beam (red) "
             "overlap.")  # fmt: skip
        for i, (s, name) in enumerate(zip(shifts, names, strict=True)):
            ax = fig.add_axes((0.03, 0.60 - 0.255 * i, 0.50, 0.185))
            a, b = pulses(t, s)
            ax.fill_between(y, 0, 1.15 * np.sqrt(beam), color=RED, alpha=0.13, lw=0)
            ax.fill_between(y, 0, a, color=COLORS[0], alpha=0.55, lw=0)
            ax.fill_between(y, 0, b, color=COLORS[1], alpha=0.55, lw=0)
            both = a * b * np.sqrt(beam)
            ax.fill_between(y, 0, both, color="#fff200", ec=INK, lw=0.8, zorder=5)
            ax.set(xlim=(-3.75, 3.75), ylim=(0, 1.2), yticks=[], xticks=[-1.52, 0, 1.52])
            ax.set_xticklabels(["", "beam centre", ""] if i == 2 else [])
            clean(ax, name)
            glow = fig.add_axes((0.55, 0.60 - 0.255 * i, 0.096, 0.185))
            u = np.linspace(-3, 3, 61)
            shown = np.exp(-(u[:, None] ** 2 + u**2)) * done[i, k] / top
            glow.imshow(np.sqrt(shown), cmap=CMAP, vmin=0, vmax=1)
            glow.set(xticks=[], yticks=[])
            if i == 0:
                glow.set_title("camera", fontsize=11, loc="left")
        ax = fig.add_axes((0.71, 0.14, 0.27, 0.58))
        ax.plot(grid, curve, color=GRID, lw=2)
        for s, d, i in zip(shifts, dots, range(3), strict=True):
            ax.plot(s, d * done[i, k] / done[i, -1], "o", ms=11, color=INK)
        if k == len(times) - 1:
            ax.plot(grid, curve, color=INK, lw=2)
            ax.axvline(0, color=RED, ls=":")
            ax.text(-5.8, 1.08, "the peak\nis the\ncorrection\nto apply", fontsize=10.5, va="top")
        ax.set(xlim=(-6, 6), ylim=(0, 1.12), yticks=[])
        clean(ax, "Brightness against shift", "how much later B is sent (us)")
        return fig, 5000 if k == len(times) - 1 else 110

    write("align_4_timing", (one(k) for k in range(len(times))))


DIAGRAMS = (parts, numbers, errors, clock, focus, centre, scale, timing)

if __name__ == "__main__":
    for make in DIAGRAMS:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
