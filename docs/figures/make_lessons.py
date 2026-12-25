"""Pictures for tutorials 5 to 9: ``python make_lessons.py [name ...]``.

Everything that shows light or a waveform is computed by ``aodlkit``, not drawn by hand.
"""

import sys
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from make_tutorials import COLORS, GRID, HERE, INK, RED, SOFT, C, K, ease, write

import aodlkit as ak
from aodlkit.atoms import carry
from aodlkit.optics import Microscope

CMAP = "inferno"
OLD, NEW, GHOST = "#7a1fa2", "#0f8a6a", "#e08a00"
RATE = 1 / (2 * C.axial_scale)  # MHz/us of climb per um of height


def clean(ax, title="", x="", y=""):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.set_xlabel(x, color=SOFT)
    ax.set_ylabel(y, color=SOFT)
    ax.tick_params(colors=SOFT, labelsize=9)
    ax.spines[["top", "right"]].set_visible(False)


def head(fig, title, caption):
    fig.text(0.012, 0.945, title, fontsize=16, color=INK, weight="bold")
    fig.text(0.012, 0.89, caption, fontsize=12.5, color=INK)


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=110, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def window(place, eta=0.5, tones=1):
    """Loudness of a tone at ``place`` on the ladder (in steps from the middle)."""
    u = np.clip((np.abs(place) - (tones - eta) / 2) / eta, 0, 1)
    return np.cos(np.pi / 2 * u)


# ---------------------------------------------------------------- 5, the endless tune


def ladder():
    """Notes climb for ever; loudness depends only on where a note is in the band."""
    step, eta = 13.3, 0.5
    shades = (OLD, NEW, COLORS[0], RED)
    count = 24  # frames per step

    def one(g):
        fig = plt.figure(figsize=(12, 5.6))
        head(fig, "A tune that climbs for ever",
             "Every note climbs at the same rate. Its loudness depends only on where it is "
             "in the band.")  # fmt: skip
        tune = fig.add_axes((0.06, 0.12, 0.42, 0.66))
        gain = fig.add_axes((0.55, 0.12, 0.17, 0.66), sharey=tune)
        total = fig.add_axes((0.81, 0.12, 0.17, 0.66))
        past = np.linspace(-1.6, 0, 240)
        base = 0.0
        for n in range(-2, 5):
            place = g + n - 1
            line, now = place + past, place
            color = shades[n % 4]
            for a, b in zip(range(0, 236, 4), range(4, 240, 4), strict=True):
                loud = window(line[a:b].mean(), eta)
                if loud > 0.02:
                    tune.plot(past[a : b + 1], 100 + step * line[a : b + 1], color=color,
                              lw=5 * loud, alpha=0.35 + 0.65 * loud, solid_capstyle="butt")  # fmt: skip
            power = window(now, eta) ** 2
            if power > 1e-3:
                tune.plot(0, 100 + step * now, "o", ms=14 * np.sqrt(power), color=color)
                gain.plot(window(now, eta), 100 + step * now, "o", ms=13, color=color)
                gain.plot([0, window(now, eta)], [100 + step * now] * 2, color=color, lw=3)
                total.bar(0, power, 0.5, bottom=base, color=color)
                base += power
        band = np.linspace(-0.76, 0.76, 300)
        gain.plot(window(band, eta), 100 + step * band, color=SOFT, lw=1.5, ls=":")
        for ax in (tune, gain):
            ax.axhspan(110, 112.5, color="#f3f3f3")
            ax.axhspan(87.5, 90, color="#f3f3f3")
        tune.text(-1.57, 110.6, "above the band: silent", fontsize=9, color=SOFT)
        tune.text(-1.57, 88.2, "below the band: silent", fontsize=9, color=SOFT)
        tune.axvline(0, color=INK, lw=1)
        tune.set(xlim=(-1.6, 0.06), ylim=(87.5, 112.5), xticks=[-1, 0])
        tune.set_xticklabels(["one step ago", "now"])
        gain.set(xlim=(0, 1.12), xticks=[0, 1])
        total.set(xlim=(-0.6, 0.6), ylim=(0, 1.15), xticks=[], yticks=[0, 0.5, 1])
        total.axhline(1, color=INK, lw=1, ls=":")
        clean(tune, "Notes on one crystal", "", "MHz")
        clean(gain, "Loudness now")
        clean(total, "Light on the atom")
        return fig, 120

    write("lesson_ladder", (one(g) for g in np.arange(4 * count) / count))


# ---------------------------------------------------------------- 6, the terms


def _focus(amplitude, turns):
    """Side view of the light near the focus, from the field across the beam (beam radii)."""
    q = np.linspace(-2, 2, 400)
    field = np.exp(-(q**2)) * amplitude(q) * np.exp(2j * np.pi * turns(q))
    u, z = np.linspace(-5, 5, 161), np.linspace(-14, 14, 141)
    at = q * C.beam_radius
    scale = C.wavelength * C.focal_length
    kernel = np.exp(-2j * np.pi / scale * np.outer(at, u))
    lens = np.exp(1j * np.pi / (scale * C.focal_length) * np.outer(z, at**2))
    seen = np.abs((field * lens) @ kernel) ** 2
    return q, seen.T / np.exp(-(q**2)).sum() ** 2


def _terms(name, title, rows, label):
    fig, axes = plt.subplots(
        2, len(rows), figsize=(3.5 * len(rows), 6.6), height_ratios=(1, 1.35), layout="constrained"
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=15, weight="bold", color=INK)
    for k, (word, effect, amplitude, turns, curve, limits) in enumerate(rows):
        q, seen = _focus(amplitude, turns)
        top, low = axes[:, k]
        top.fill_between(q, limits[0], np.exp(-2 * q**2) * (limits[1] - limits[0]) * 0.55 + limits[0],
                         color="#fbe3e6", lw=0)  # fmt: skip
        top.plot(q, 0 * q + curve(0 * q), color=SOFT, lw=1.2, ls=":")
        top.plot(q, curve(q), color=COLORS[0], lw=3)
        top.set(xlim=(-1.6, 1.6), ylim=limits, xticks=[-1, 0, 1])
        clean(top, word, "place across the beam (beam radii)", label if k == 0 else "")
        low.imshow(seen, extent=(-14, 14, -5, 5), origin="lower", cmap=CMAP, aspect="auto",
                   vmin=0, vmax=1)  # fmt: skip
        low.axhline(0, color="white", lw=0.6, ls=":")
        low.axvline(0, color="white", lw=0.6, ls=":")
        clean(low, effect, "height z (um)", "x (um)" if k == 0 else "")
    save(fig, name)


def loudness():
    """The three amplitude terms."""

    def one(q):
        return 1 + 0 * q

    _terms(
        "lesson_terms_loudness",
        "Changing the loudness: what the beam sees (top) and what the tweezer does (bottom)",
        [
            ("A: the level", "brightness only", lambda q: 0.8 * one(q), lambda q: 0 * q,
             lambda q: 0.8 * one(q), (0, 1.5)),
            ("A′: the slope", "the light cone leans over", lambda q: 1 + 0.55 * q,
             lambda q: 0 * q, lambda q: 1 + 0.55 * q, (0, 2.1)),
            ("A″: the curvature", "a narrower beam: a fatter spot",
             lambda q: np.clip(1 - 0.55 * q**2, 0, None), lambda q: 0 * q,
             lambda q: np.clip(1 - 0.55 * q**2, 0, None), (0, 1.5)),
        ],
        "loudness A",
    )  # fmt: skip


def phase():
    """The four phase terms."""

    def flat(q):
        return 1 + 0 * q

    tilt, bend, twist = 0.7, 0.32, 0.45
    _terms(
        "lesson_terms_phase",
        "Changing the phase: what the beam sees (top) and what the tweezer does (bottom)",
        [
            ("φ: a constant", "nothing you can see", flat, lambda q: 0 * q + 0.4,
             lambda q: 0 * q + 0.4, (-1.5, 1.5)),
            ("φ′: a slope = the note", "moves sideways", flat, lambda q: tilt * q,
             lambda q: tilt * q, (-1.5, 1.5)),
            ("φ″: a bowl = a changing note", "moves along z", flat, lambda q: -bend * q**2,
             lambda q: -bend * q**2, (-1.5, 1.5)),
            ("φ‴: an S = changing even faster", "a comet tail (coma)", flat,
             lambda q: twist * q**3, lambda q: twist * q**3, (-1.5, 1.5)),
        ],
        "phase (turns)",
    )  # fmt: skip


def cancel():
    """What two facing crystals add up to, term by term."""
    q = np.linspace(-1.5, 1.5, 200)
    rows = (
        ("slope: the note", lambda s: s, "the DIFFERENCE of the notes: x"),
        ("bowl: a changing note", lambda s: s**2, "the SUM of the sweeps: z"),
        ("S: a change of the change", lambda s: s**3, "coma from the DIFFERENCE"),
    )
    fig, axes = plt.subplots(3, 4, figsize=(12.5, 7.6), layout="constrained", sharex=True)
    fig.suptitle(
        "Crystal A hears the tune from the other side, so odd terms flip sign",
        x=0.01, ha="left", fontsize=15, weight="bold", color=INK,
    )  # fmt: skip
    titles = ("A alone", "B alone", "both play the same", "A plays the opposite")
    for i, (name, shape, rule) in enumerate(rows):
        a, b = shape(-q) * 0.5, shape(q) * 0.5
        for j, (ax, curve, color) in enumerate(
            zip(axes[i], (a, b, a + b, b - a), (COLORS[0], COLORS[1], RED, RED), strict=True)
        ):
            ax.axhline(0, color=GRID, lw=1)
            ax.plot(q, curve, color=color, lw=3)
            dead = np.abs(curve).max() < 1e-9
            if dead:
                ax.text(0, 0.35, "cancels", ha="center", fontsize=12, color=color, weight="bold")
            ax.set(ylim=(-2.4, 2.4), yticks=[])
            clean(ax, titles[j] if i == 0 else "", "across the beam" if i == 2 else "",
                  name if j == 0 else "")  # fmt: skip
            if j == 3:
                ax.text(1.04, 0.5, rule, transform=ax.transAxes, fontsize=11, color=INK,
                        va="center", wrap=True)  # fmt: skip
    save(fig, "lesson_cancel")


# ---------------------------------------------------------------- 7, over the fence


def hop():
    """Lift, carry over three atoms, set down; then come back underneath."""
    high, width, site = 15.0, 56.0, 14.0
    left = -width / 2
    points = [(left, 0, 0), (left, 0, high), (-left, 0, high), (-left, 0, 0),
              (-left, 0, -high), (left, 0, -high), (left, 0, 0)]  # fmt: skip
    times = [70, 100, 70, 70, 100, 70]
    path = ak.waypoints(points, times)
    planned = ak.plan(path, C, fading=False)
    scope = Microscope(planned.render(), C)
    total = path.duration
    frames = np.linspace(0, total, 73)
    u, z = np.linspace(left - 9, 9 - left, 250), np.linspace(-26, 26, 79)
    glow = np.stack([scope.line(0, frames, u, h) * scope.line(1, frames, [0.0], h) for h in z], 1)
    sites = np.array([-site, 0, site])
    still = np.zeros((z.size, u.size))
    spread = 1 + (z[:, None] / C.rayleigh_range) ** 2
    for s in sites:
        still += np.exp(-2 * (u - s) ** 2 / (C.waist**2 * spread)) / spread
    t = np.linspace(0, total, 500)
    notes = [planned.frequency(ch, planned.slots(ch)[0], t) for ch in (0, 1)]
    height = path(t)[2]
    middle = planned.frequency(3, planned.slots(3)[0], t)

    def one(k):
        now, at = frames[k], path(frames[k])[:, 0]
        fig = plt.figure(figsize=(12, 6.5))
        going = now < total / 2
        head(fig, "Over the fence, and back underneath",
             ("Above the plane the notes must climb, and the climb uses up the band."
              if going else "Below the plane they fall again: the return trip refunds the band."))  # fmt: skip
        ax = fig.add_axes((0.06, 0.41, 0.92, 0.40))
        ax.imshow(np.sqrt(np.clip(glow[k] + 0.55 * still, 0, 1)), origin="lower", cmap=CMAP,
                  extent=(u[0], u[-1], z[0], z[-1]), aspect="auto", vmin=0, vmax=1)  # fmt: skip
        for s in sites:
            ax.plot(s, 0, "o", ms=8, color="#4cc9f0")
        ax.plot(at[0], at[2], "o", ms=9, color="#7CFC9A", mec="black")
        where = path(np.linspace(0, now, 200))
        ax.plot(where[0], where[2], color="#7CFC9A", lw=1.2, ls=":")
        ax.text(sites[1], -11, "atoms that must not notice", color="#4cc9f0", ha="center",
                fontsize=10)  # fmt: skip
        clean(ax, "Side view (brightness as its square root)", "x (um)", "z (um)")
        low = fig.add_axes((0.06, 0.09, 0.40, 0.22))
        low.axhline(0, color=GRID)
        done = t <= now
        low.fill_between(t[done], 0, height[done], where=height[done] > 0, color="#f7b2ad")
        low.fill_between(t[done], 0, height[done], where=height[done] < 0, color="#a8dadc")
        low.plot(t, height, color=SOFT, lw=1)
        low.set(xlim=(0, total), ylim=(-19, 19))
        clean(low, "Height: the shaded area is what costs band", "time (us)", "z (um)")
        low = fig.add_axes((0.56, 0.09, 0.42, 0.22))
        low.plot(t, middle, color=SOFT, lw=1, ls=":")
        for curve, name, color in zip(notes, "AB", COLORS[:2], strict=True):
            low.plot(t[done], curve[done], color=color, lw=2.5, label=name)
        for edge in C.band:
            low.axhline(edge, color=RED, lw=1)
        low.set(xlim=(0, total), ylim=(88.5, 111.5), yticks=[90, 100, 110])
        low.legend(frameon=False, ncols=2, fontsize=9, loc="upper right")
        clean(low, "Notes (red: edges of the band)", "time (us)", "MHz")
        stop = 1600 if k in (0, len(frames) - 1) else 110
        return fig, stop

    write("lesson_hop", (one(k) for k in range(len(frames))))


# ---------------------------------------------------------------- 8, stretching


def stretch():
    """Four columns moved together stay sharp; spread apart, each gets its own lens."""
    T, n = 60.0, 4
    index = np.arange(n) - (n - 1) / 2

    def pitch(t):
        return 15 + 9 * ease(np.asarray(t, float) / T)

    def centre(t):
        return -14 + 28 * ease(np.asarray(t, float) / T)

    plain = [ak.Tone(100.0)]

    def column(k, t):
        return 100 + index[k] * pitch(t) / K

    spread = [plain, [ak.Tone(partial(column, k), 1, k * (k - 1) / 8) for k in range(n)]]
    both = (
        ("The whole array slides: every focus stays put",
         [[ak.Tone(lambda t: 100 - centre(t) / K / 2)],
          [ak.Tone(lambda t, s=s: 100 + centre(t) / K / 2 + s * 15 / K, 1, k * (k - 1) / 8)
           for k, s in enumerate(index)]]),
        ("The array stretches: outer columns lose focus", spread),
    )  # fmt: skip
    frames = np.linspace(0, T, 37)
    u, z = np.linspace(-46, 46, 300), np.linspace(-14, 14, 43)
    glow = []
    for _, x in both:
        scope = Microscope(ak.from_tones([*x, plain, plain], T, C), C, average=0.13)
        glow.append(np.stack([scope.line(0, frames, u, h) for h in z], 1))

    def one(k):
        fig = plt.figure(figsize=(12, 6.2))
        head(fig, "Moving together, and moving apart",
             "Side view of the x focus of four columns. The dotted line is the atom plane.")  # fmt: skip
        for j, (name, _) in enumerate(both):
            ax = fig.add_axes((0.06, 0.50 - 0.42 * j, 0.92, 0.29))
            ax.imshow(np.sqrt(np.clip(glow[j][k], 0, 1)), origin="lower", cmap=CMAP, aspect="auto",
                      extent=(u[0], u[-1], z[0], z[-1]), vmin=0, vmax=1)  # fmt: skip
            ax.axhline(0, color="white", lw=1, ls=":")
            clean(ax, name, "x (um)" if j else "", "z (um)")
        fig.text(0.985, 0.945, f"{frames[k]:.0f} us", ha="right", fontsize=13, color=SOFT)
        return fig, 1200 if k in (0, len(frames) - 1) else 140

    write("lesson_stretch", (one(k) for k in range(len(frames))))


# ---------------------------------------------------------------- 9, atoms


def ride():
    """The same fast move with one deflector and with a pair, with atoms inside."""
    T, tail, far = 80.0, 25.0, 32.5
    path = ak.line((-far, 0, 0), (far, 0, 0), T) + ak.hold((far, 0, 0), tail)

    def lone(t):
        return 100, 100 + path(t)[0] / K, 100, 100

    looks = []
    frames = np.linspace(0, T + tail, 70)
    side, along = np.linspace(-6, 6, 97), np.linspace(-20, 20, 81)
    centre = path(frames)[0]
    for name, rf in (
        ("ordinary: one deflector", ak.from_frequencies(lone, T + tail, C)),
        ("AODL pair", ak.make_waveforms(path, C)),
    ):
        scope = Microscope(rf, C)
        flight = carry(scope, path, T + tail, atoms=60, start_energy=0.06, seed=3)
        glow = np.stack(
            [
                scope.line(0, frames, centre[:, None] + side, h) * scope.line(1, frames, [0.0], h)
                for h in along
            ],
            1,
        )
        looks.append((name, flight, glow))

    def one(k):
        now = frames[k]
        fig = plt.figure(figsize=(12, 5.4))
        head(fig, "65 um in 80 us, seen by the atoms",
             "Side view, riding along with the tweezer. White dots are atoms.")  # fmt: skip
        for j, (name, flight, glow) in enumerate(looks):
            ax = fig.add_axes((0.06 + 0.49 * j, 0.12, 0.43, 0.64))
            ax.imshow(np.sqrt(np.clip(glow[k].T, 0, 1)), origin="lower", cmap=CMAP, aspect="auto",
                      extent=(along[0], along[-1], side[0], side[-1]), vmin=0, vmax=1)  # fmt: skip
            row = int(np.abs(flight.t - now).argmin())
            x, _, h = flight.offset[row]
            ax.plot(h, x, "o", ms=4, color="white", mec="black", mew=0.4)
            held = np.mean(np.abs(flight.offset[: row + 1, 0]).max(0) < 3)
            ax.set(xlim=(-20, 20), ylim=(-6, 6))
            clean(ax, f"{name}: {100 * held:.0f}% still in the trap", "z (um)", "x (um)")
        fig.text(0.985, 0.945, f"{now:.0f} us", ha="right", fontsize=13, color=SOFT)
        return fig, 1500 if k in (0, len(frames) - 1) else 110

    write("lesson_ride", (one(k) for k in range(len(frames))))


LESSONS = (ladder, loudness, phase, cancel, hop, stretch, ride)

if __name__ == "__main__":
    for make in LESSONS:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
