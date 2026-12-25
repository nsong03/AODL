"""Animations for the tutorials: ``python make_tutorials.py [name ...]``.

The beam is traced ray by ray through the crystals, the relay and the final lens. Angles and
the spacing of the sound stripes are exaggerated so that they can be seen; the notes, the
timing and the camera pictures are to scale and come from ``aodlkit``.

Drawing units: the beam radius is 1. Sound travels down in both crystals. The relay turns the
beam upside down, so for the light the two sounds run opposite ways.
"""

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Rectangle
from PIL import Image

import aodlkit as ak
from aodlkit.optics import Microscope
from aodlkit.report import COLORS, GRID, INK, SOFT

HERE = Path(__file__).parent
C = ak.AODLConfig()
K = C.lateral_scale
CROSS = C.beam_radius / C.sound_speed  # us for sound to go from the beam centre to its edge
RED = "#c8102e"
#: Ray colour: bent less than the middle of the beam, the same, or more.
RAYS = LinearSegmentedColormap.from_list("rays", ["#2563eb", RED, "#f59e0b"])

FOCAL, RELAY, GAP = 3.5, 2.0, 1.5  # final lens, relay lenses, crystal to final lens
SHOWN = 0.12  # drawing units per um in the focal plane
BEND = SHOWN * K / FOCAL  # slope per MHz
TILT = 0.35  # slope given by the band centre, 100 MHz
HALF = 0.5 * C.aperture / C.beam_radius
RAY = np.linspace(-1, 1, 13)


def ease(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def write(name, frames):
    """Save ``(figure, milliseconds)`` pairs as a looping GIF."""
    images, times = [], []
    for fig, ms in frames:
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=88, facecolor="white")
        plt.close(fig)
        images.append(Image.open(buffer).convert("RGB"))
        times.append(ms)
    picks = [images[k * (len(images) - 1) // 5] for k in range(6)]
    sample = Image.new("RGB", (picks[0].width, 6 * picks[0].height))
    for k, im in enumerate(picks):
        sample.paste(im, (0, k * im.height))
    palette = sample.quantize(255)
    images = [im.quantize(255, palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(
        HERE / f"{name}.gif",
        save_all=True,
        append_images=images[1:],
        duration=times,
        loop=0,
        optimize=True,
    )


class Tune:
    """One channel: a note against time, and the stripes it draws in the crystal."""

    def __init__(self, note, span):
        self.t = np.linspace(span[0] - 20, span[1] + 20, 8000)
        self.f = np.broadcast_to(np.asarray(note(self.t), float), self.t.shape)
        rate = 0.65 + 0.16 * (self.f - 100)  # stripes per us, exaggerated
        self.stripes = np.concatenate([[0], np.cumsum(rate[1:] * np.diff(self.t))])

    def __call__(self, t):
        return np.interp(t, self.t, self.f)

    def pattern(self, t):
        return np.cos(2 * np.pi * np.interp(t, self.t, self.stripes))


# ---------------------------------------------------------------- drawing the optics


def crystal(ax, s, tune, t, name, color):
    """A crystal at ``s`` with sound travelling down, tinted by note."""
    y = np.linspace(-HALF, HALF, 260)
    note = tune(t + y * CROSS)
    tint = plt.cm.coolwarm(np.clip((note - 100) / 4 + 0.5, 0, 1))[:, :3]
    shade = 0.72 + 0.28 * tune.pattern(t + y * CROSS)
    image = np.clip(tint * shade[:, None], 0, 1)[:, None]
    ax.imshow(
        image, extent=(s - 0.28, s + 0.28, -HALF, HALF), origin="lower", aspect="auto", zorder=1
    )
    ax.add_patch(Rectangle((s - 0.28, HALF), 0.56, 0.16, color=SOFT, zorder=2))
    ax.text(s, HALF + 0.28, name, ha="center", fontsize=13, color=color, weight="bold")
    ax.annotate(
        "",
        (s - 0.45, 1.35),
        (s - 0.45, 2.25),
        arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.8},
    )
    ax.text(s - 0.53, 1.85, "sound", ha="right", va="center", fontsize=9, color=SOFT)


def lens(ax, s, height, name):
    ax.add_patch(Ellipse((s, 0), 0.24, 2 * height, fc="#dbe8f7", ec="#7ba7d9", zorder=1))
    ax.text(s, -height - 0.33, name, ha="center", fontsize=9, color=SOFT)


def draw(ax, points, slopes, power=1.0, width=1.6, middle=None):
    """Draw one bundle; each ray changes colour where it is bent."""
    for k in range(points[0].size):
        for (s0, y0, s1, y1), slope in zip(points[1], slopes, strict=True):
            level = slope[slope.size // 2] if middle is None else middle
            shade = RAYS(np.clip(0.5 + (slope[k] - level) / 0.18, 0, 1))
            ax.plot([s0, s1], [y0[k], y1[k]], color=shade, lw=width, alpha=0.85 * power, zorder=3)


def trace(s, y, slope, target):
    """Rays from the last crystal, at ``s``, through the final lens and past the focus."""
    at, end = s + GAP, target
    y1 = y + slope * GAP
    after = slope - y1 / FOCAL
    return [(s, y, at, y1), (at, y1, end, y1 + after * (end - at))]


def one_crystal(ax, tune, t, absolute=False):
    """Input beam, one crystal, lens, focus. Returns where the atom plane is."""
    ray = np.linspace(-1, 1, 12) if absolute else RAY
    slope = BEND * (tune(t + ray * CROSS) - 100)
    start, end = -2.4, GAP + FOCAL + 2.0
    legs = [(start, ray + TILT * start, 0.0, ray), *trace(0.0, ray, slope, end)]
    draw(ax, (ray, legs), [0 * ray, slope, slope], middle=0.0 if absolute else None)
    crystal(ax, 0.0, tune, t, "one deflector", INK)
    lens(ax, GAP, 2.1, "lens")
    ax.text(start, -2.55, "laser in", fontsize=10, color=RED)
    ax.set_xlim(start - 0.1, end + 0.1)
    return GAP + FOCAL


def two_crystals(ax, a, b, t):
    """Input beam, A, relay, B, lens, focus."""
    first = TILT + BEND * (a(t + RAY * CROSS) - 100)
    top = RELAY * first
    slope = BEND * (b(t - RAY * CROSS) - 100) - (first - TILT)
    at_b, end = 4 * RELAY, 4 * RELAY + GAP + FOCAL + 2.0
    legs = [
        (-1.9, RAY, 0.0, RAY),
        (0.0, RAY, RELAY, RAY + top),
        (RELAY, RAY + top, 3 * RELAY, top - RAY),
        (3 * RELAY, top - RAY, at_b, -RAY),
        *trace(at_b, -RAY, slope, end),
    ]
    draw(ax, (RAY, legs), [0 * RAY, first, first, first, slope, slope])
    crystal(ax, 0.0, a, t, "A", COLORS[0])
    crystal(ax, at_b, b, t, "B", COLORS[1])
    lens(ax, RELAY, 2.1, "relay")
    lens(ax, 3 * RELAY, 2.1, "relay")
    lens(ax, at_b + GAP, 2.1, "lens")
    ax.text(-1.9, -1.45, "laser in", fontsize=10, color=RED)
    ax.set_xlim(-2.0, end + 0.1)
    return at_b + GAP + FOCAL


def atom(ax, plane, x, z=0.0):
    """Dotted focal plane, and a ring where the tweezer was asked to be."""
    spread = z / C.focal_length * C.beam_radius * SHOWN / FOCAL  # slope per unit of beam
    rise = FOCAL**2 * spread / (1 + (GAP - FOCAL) * spread)
    ax.plot([plane, plane], [-2.2, 2.2], color=SOFT, lw=1, ls=":", zorder=1)
    if x is not None:
        ax.plot(plane + rise, x * SHOWN, "o", mfc="none", mec=INK, ms=17, mew=2, zorder=5)
    ax.text(plane, -2.6, "atom plane", ha="center", fontsize=9, color=SOFT)


# ---------------------------------------------------------------- one frame


def frame(t, span, a, b, x, z, title, caption, view, labels=(), lone=False, fixed=False):
    """The optics on top; notes played, notes heard, and the tweezer below."""
    fig = plt.figure(figsize=(12, 6.9))
    top = fig.add_axes((0.01, 0.44, 0.98, 0.44))
    plane = one_crystal(top, b, t, fixed) if lone else two_crystals(top, a, b, t)
    atom(top, plane, None if fixed else x(t), z(t))
    top.set_ylim(-2.75, 3.1)
    top.axis("off")
    for text, xy, at in labels:
        top.annotate(
            text, xy, at, fontsize=10.5, ha="center", va="center", zorder=9,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#fff7d6", "ec": "#d9b100"},
            arrowprops={"arrowstyle": "-", "color": "#d9b100", "lw": 1.5},
        )  # fmt: skip
    fig.text(0.012, 0.955, title, fontsize=16, color=INK, weight="bold")
    fig.text(0.012, 0.905, caption, fontsize=12.5, color=INK)

    played = fig.add_axes((0.06, 0.085, 0.27, 0.27))
    heard = fig.add_axes((0.41, 0.085, 0.24, 0.27))
    seen = fig.add_axes((0.73, 0.085, 0.24, 0.27))
    times = np.linspace(*span, 400)
    played.axvspan(t - CROSS, t + CROSS, color="#f6d365", alpha=0.55, lw=0)
    tunes = ((b, COLORS[1], "B", 3),) if lone else ((a, COLORS[0], "A", 6), (b, COLORS[1], "B", 3))
    for tune, color, name, width in tunes:
        played.plot(times, tune(times), color=color, lw=width, label=None if lone else name)
    y = np.linspace(-1, 1, 60)
    if not lone:
        heard.fill_betweenx(y, a(t - y * CROSS), b(t + y * CROSS), color=GRID, alpha=0.7, lw=0)
        heard.plot(a(t - y * CROSS), y, color=COLORS[0], lw=6)
        played.legend(frameon=False, loc="upper left", ncols=2, fontsize=10)
    heard.plot(b(t + y * CROSS), y, color=COLORS[1], lw=3)
    played.set(xlim=span, ylim=(98, 102), yticks=[98, 100, 102])
    played.set_title("Notes played (yellow: in the beam now)", loc="left", fontsize=11)
    played.set_xlabel("time (us)", color=SOFT)
    heard.set(xlim=(98, 102), ylim=(-1.05, 1.05), yticks=[-1, 1], xticks=[98, 100, 102])
    heard.set_yticklabels(["bottom", "top"])
    heard.set_title(
        "Note heard across the beam" + ("" if lone else ", at B"), loc="left", fontsize=11
    )
    for ax in (played, heard):
        ax.set_ylabel("MHz" if ax is played else "", color=SOFT)
    heard.set_xlabel("MHz", color=SOFT)
    image, extent, name, labels_xy = view
    seen.imshow(image, extent=extent, origin="lower", cmap="inferno", vmin=0, vmax=1, aspect="auto")
    seen.set_title(name, loc="left", fontsize=11)
    seen.set_xlabel(labels_xy[0], color=SOFT)
    seen.set_ylabel(labels_xy[1], color=SOFT)
    for ax in (played, heard, seen):
        ax.tick_params(colors=SOFT, labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    return fig


def views(times, a, b, x, span, side=False, fixed=False):
    """What a perfect camera sees at each time: face on, or from the side."""
    extra = 12.0  # play on past both ends, so that no frame hears the tune stop
    shift = extra - span[0]

    def curves(s):
        return a(s - shift), b(s - shift), 100, 100

    scope = Microscope(ak.from_frequencies(curves, span[1] - span[0] + 2 * extra, C), C)
    u = np.linspace(-5, 5, 81)
    row = np.linspace(-7.75, 7.75, 125)  # the panel is wider than it is tall
    at = np.asarray(times) + shift
    if side:
        z = np.linspace(-8, 24, 65)
        stack = np.stack([scope.line(0, at, u, v) for v in z], axis=2)
        extent, name = (-8, 24, -5, 5), "Side view of the tweezer"
        return [(im, extent, name, ("height above the plane (um)", "x (um)")) for im in stack]
    if fixed:
        wide = np.linspace(-15, 15, 241)
        across, down = scope.line(0, at, wide), scope.line(1, at, 1.936 * u)
        words = ("x (um)", "y (um)")
        return [
            (np.outer(d, c), (-15, 15, -9.68, 9.68), "The tweezer on a camera", words)
            for d, c in zip(down, across, strict=True)
        ]
    centre = np.array([x(t) for t in times])
    across = scope.line(0, at, centre[:, None] + row)
    down = scope.line(1, at, u)
    name = "The tweezer on a camera"
    return [
        (np.outer(d, c), (-7.75, 7.75, -5, 5), f"{name}: {100 * d.max() * c.max():.0f}% bright",
         ("x, following the atom (um)", "y (um)"))
        for d, c in zip(down, across, strict=True)
    ]  # fmt: skip


def scene(
    name,
    title,
    a,
    b,
    x,
    z,
    span,
    captions,
    stops,
    *,
    lone=False,
    side=False,
    fixed=False,
    step=0.65,
):
    """Animate ``span`` in small steps, freezing at each time in ``stops``."""
    a, b = Tune(a, span), Tune(b, span)
    times = np.arange(span[0], span[1] + 1e-9, step)
    frozen = {int(np.abs(times - t).argmin()): (labels, ms) for t, labels, ms in stops}
    pictures = views(times, a, b, x, span, side, fixed)

    def frames():
        for k, t in enumerate(times):
            caption = next(text for until, text in captions if t <= until)
            labels, ms = frozen.get(k, ((), 130))
            if callable(labels):
                labels = labels(t, a, b)
            if k in (0, len(times) - 1):
                ms = max(ms, 1500)
            yield (
                frame(t, span, a, b, x, z, title, caption, pictures[k], labels, lone, fixed),
                ms,
            )

    write(name, frames())


# ---------------------------------------------------------------- the stories


def still(value):
    return lambda t: value + 0 * np.asarray(t, float)


def note():
    """A sudden change of note: the front crosses the beam and rays switch one by one."""

    def tune(t):
        return 98.9 + 2.2 * np.clip((t + 0.1) / 0.2, 0, 1)

    def x(t):
        return K * (tune(t) - 100)

    def labels(t, a, b):
        return (
            (
                "already hears the new, higher note:\nfiner stripes, bent more",
                (0.3, 0.75),
                (2.9, 2.6),
            ),
            ("still hears the old note", (0.3, -0.7), (1.0, -2.5)),
        )

    scene(
        "tutorial_note", "A deflector bends light with sound", still(100.0), tune, x, still(0.0),
        (-7, 7),
        [(-CROSS, "A steady note: every ray meets the same stripes and bends by the same angle."),
         (CROSS, "The note jumps up. Sound needs 5 us to cross the beam, "
          "so the rays switch one by one."),
         (99, "The new note fills the beam: all rays agree again, and the spot has moved.")],
        [(0.0, labels, 6000)], lone=True, fixed=True, step=0.2,
    )  # fmt: skip


SPAN = (-7.0, 47.0)


def place(t):
    return -10 + 20 * ease(np.asarray(t, float) / 40)


def lone():
    """One moving deflector: the tweezer leaves the focal plane."""

    def labels(t, a, b):
        return (
            (f"new note, {b(t + CROSS):.2f} MHz:\nbent more", (0.3, 0.95), (2.75, 2.65)),
            (f"old note, {b(t - CROSS):.2f} MHz:\nbent less", (0.3, -0.95), (0.95, -2.35)),
            (
                "the rays cross\nbeyond the atom",
                (GAP + FOCAL + 0.9, 0.05),
                (GAP + FOCAL + 1.1, -1.5),
            ),
        )

    scene(
        "tutorial_lone", "One deflector, moving", still(100.0), lambda t: 100 + place(t) / K,
        place, still(0.0), SPAN,
        [(0, "At rest: all rays bend equally and meet at the atom."),
         (43, "While the note climbs, the top of the beam hears a newer note than the bottom."),
         (99, "At rest again: sharp again.")],
        [(20.0, labels, 6000)], lone=True,
    )  # fmt: skip


def pair():
    """A counter-propagating pair: B undoes what A does to the shape of the beam."""
    b_at = 4 * RELAY

    def labels(t, a, b):
        return (
            ("1. A bends the rays unevenly", (0.5, 0.95), (2.3, 2.75)),
            ("2. the relay turns the beam over", (2 * RELAY, 0.6), (2 * RELAY, -1.9)),
            (
                "3. B is uneven the other way:\nthe rays agree again",
                (b_at + 0.4, 0.6),
                (b_at + 2.75, 2.65),
            ),
            ("sharp, on the atom", (b_at + GAP + FOCAL, -0.1), (b_at + GAP + FOCAL, -1.6)),
        )

    scene(
        "tutorial_pair", "An AODL pair, same move", lambda t: 100 - place(t) / K / 2,
        lambda t: 100 + place(t) / K / 2, place, still(0.0), SPAN,
        [(0, "At rest: A bends the beam up, B bends it back down."),
         (43, "Moving: B climbs while A falls. Each beam is uneven on its own, but B cancels A."),
         (99, "At rest again. The spot was sharp all the way.")],
        [(20.0, labels, 8000)],
    )  # fmt: skip


def lift():
    """Both deflectors sweep up: the unevenness adds and makes a lens."""
    rate = C.wavelength / (2 * K**2)
    b_at = 4 * RELAY

    def z(t):
        return 14 * ease(np.asarray(t, float) / 40)

    s = np.linspace(-40, 80, 6000)
    climb = np.concatenate([[0], np.cumsum(rate * z(s)[1:] * np.diff(s))])

    def tune(t):
        return 98.5 + np.interp(t, s, climb)

    def labels(t, a, b):
        return (
            ("1. A bends the rays unevenly", (0.5, 0.95), (2.3, 2.75)),
            ("2. B adds the same unevenness again", (b_at + 0.4, 0.6), (b_at + 2.95, 2.75)),
            (
                "3. the rays still meet at one point,\nfurther along: the tweezer rose",
                (b_at + GAP + FOCAL + 0.9, -0.1),
                (b_at + GAP + FOCAL - 0.1, -1.7),
            ),
        )

    scene(
        "tutorial_lift", "An AODL pair, both notes climbing", tune, tune, still(0.0), z, SPAN,
        [(0, "At rest in the plane."),
         (40, "Both climb. Now B adds to A, "
          "and the beam leaves B slightly spread: that is a lens."),
         (99, "Holding the height. The spot is still, yet the notes must keep climbing.")],
        [(30.0, labels, 8000)], side=True,
    )  # fmt: skip


# ---------------------------------------------------------------- hand-over


def handover():
    """Two notes at once: four beams, two of them on the atom."""
    eta = 0.5
    turn = np.concatenate([np.linspace(-0.5, 0.5, 70, endpoint=False)])

    def level(place):
        return np.sqrt(np.cos(np.pi / 2 * np.clip((abs(place) - (1 - eta) / 2) / eta, 0, 1)))

    def one(g):
        # g runs over one ladder step; the swap happens as g passes zero.
        old, new = 0.5 + g, -0.5 + g
        amplitude = {"old": level(old), "new": level(new)}
        busy = min(amplitude.values()) > 0.03
        fig = plt.figure(figsize=(12, 6.6))
        ax = fig.add_axes((0.01, 0.40, 0.98, 0.47))
        shift = {"old": 0.13, "new": -0.13}
        ray = np.linspace(-0.8, 0.8, 5)
        at_b, plane = 4 * RELAY, 4 * RELAY + GAP + FOCAL
        for y in ray:
            ax.plot([-1.9, 0], [y, y], color=RED, lw=1.6, alpha=0.85)
        for on_a, pa in amplitude.items():
            color = {"old": "#7a1fa2", "new": "#0f8a6a"}[on_a]
            first = TILT + shift[on_a]
            head = RELAY * first
            if pa > 0.03:
                for y in ray:
                    ax.plot(
                        [0, RELAY, 3 * RELAY, at_b], [y, y + head, head - y, -y],
                        color=color, lw=1.5, alpha=0.8 * pa**2,
                    )  # fmt: skip
            for on_b, pb in amplitude.items():
                strength = (pa * pb) ** 2
                if strength < 2e-3:
                    continue
                slope = shift[on_b] - shift[on_a]
                goal = on_a == on_b
                for y in ray:
                    (s0, y0, s1, y1), (_, _, s2, y2) = trace(at_b, -y, slope, plane + 1.2)
                    ax.plot(
                        [s0, s1, s2], [y0, y1, y2], color=color if goal else "#e08a00",
                        lw=1.5, alpha=0.85 * strength**0.7,
                    )  # fmt: skip
        ghost = (amplitude["old"] * amplitude["new"]) ** 2
        for s, name, color in ((0, "A", COLORS[0]), (at_b, "B", COLORS[1])):
            ax.add_patch(
                Rectangle((s - 0.28, -HALF), 0.56, 2 * HALF, fc="#e9edf2", ec=SOFT, zorder=0)
            )
            ax.text(s, HALF + 0.2, name, ha="center", fontsize=13, color=color, weight="bold")
        for s in (RELAY, 3 * RELAY, at_b + GAP):
            lens(ax, s, 2.1, "")
        ax.plot(plane, 0, "o", mfc="none", mec=INK, ms=18, mew=2, zorder=5)
        ax.text(plane + 0.25, 0.42, "atom", fontsize=10, color=INK)
        for sign in (-1, 1):
            if ghost > 0.02:
                y = sign * 0.26 * FOCAL
                ax.text(plane + 0.25, y + 0.42, "ghost", fontsize=10, color="#b36b00")
        ax.set(xlim=(-2, plane + 1.6), ylim=(-2.75, 2.95))
        ax.axis("off")

        ladder = fig.add_axes((0.07, 0.085, 0.36, 0.25))
        edge = np.linspace(-0.76, 0.76, 200)
        ladder.plot(edge, [level(v) ** 2 for v in edge], color=SOFT, ls=":", lw=1.5)
        for place, name, color in ((old, "old note", "#7a1fa2"), (new, "new note", "#0f8a6a")):
            power = level(place) ** 2
            if power > 1e-3:
                ladder.bar(place, power, width=0.035, color=color)
                ladder.text(place, power + 0.05, name, ha="center", fontsize=10, color=color)
        ladder.set(xlim=(-0.85, 0.85), ylim=(0, 1.25), xticks=[-0.75, 0, 0.75], yticks=[0, 1])
        ladder.set_xticklabels(["bottom of band", "middle", "top of band"])
        ladder.set_title("Strength of each note as it climbs", loc="left", fontsize=11)
        bars = fig.add_axes((0.56, 0.085, 0.38, 0.25))
        parts = (amplitude["old"] ** 4, amplitude["new"] ** 4)
        bars.bar(0, parts[0], 0.4, color="#7a1fa2")
        bars.bar(0, parts[1], 0.4, bottom=parts[0], color="#0f8a6a")
        bars.bar([-1, 1], [ghost, ghost], 0.4, color="#e08a00")
        bars.set(xlim=(-1.6, 1.6), ylim=(0, 1.25), xticks=[-1, 0, 1], yticks=[0, 1])
        bars.set_xticklabels(["ghost: new A, old B", "on the atom", "ghost: old A, new B"])
        bars.set_title("Light at each spot", loc="left", fontsize=11)
        for one_ax in (ladder, bars):
            one_ax.tick_params(colors=SOFT, labelsize=9)
            one_ax.spines[["top", "right"]].set_visible(False)
        fig.text(0.012, 0.95, "Handing over to a fresh note", fontsize=16, color=INK, weight="bold")
        caption = (
            "Two notes on each crystal make four beams. "
            "Matching notes land on the atom; "
            "mixed ones make ghosts."
            if busy
            else "One note on each crystal: one beam, one tweezer."
        )  # fmt: skip
        fig.text(0.012, 0.90, caption, fontsize=12.5, color=INK)
        middle = abs(g) < 1e-9
        return fig, 5000 if middle else 160

    write("tutorial_handover", (one(g) for g in turn))


STORIES = (note, lone, pair, lift, handover)

if __name__ == "__main__":
    for make in STORIES:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
