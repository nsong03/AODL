"""Overview diagrams: ``python make_overview.py [name ...]``.

The arrows of the code map are read from the imports, so it cannot fall behind the code.
"""

import ast
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import aodlkit as ak
from aodlkit.optics import Microscope
from aodlkit.report import COLORS, INK, SOFT

HERE = Path(__file__).parent
PACKAGE = HERE.parents[1] / "src" / "aodlkit"
BLUE, ORANGE, GREEN, GOLD = COLORS
PALE = {BLUE: "#e9f2fd", ORANGE: "#fdeee6", GREEN: "#e3f7f2", GOLD: "#fdf4df", SOFT: "#f3f3f3"}


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, text="", color=BLUE, top=False):
    """A rounded box with its lower left corner at ``(x, y)``."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.12",
            fc=PALE[color],
            ec=color,
            lw=1.6,
        )
    )
    lines = text.count("\n") + 1 if text else 0
    middle = y + h - 0.27 if top else y + h / 2 + 0.11 * lines
    ax.text(
        x + w / 2, middle, title, ha="center", va="center", fontsize=12, weight="bold", color=INK
    )
    if text:
        ax.text(
            x + w / 2,
            middle - 0.2,
            text,
            ha="center",
            va="top",
            fontsize=9.5,
            color=INK,
            linespacing=1.35,
        )


def arrow(ax, start, end, color=INK, bend=0.0, width=2.0):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=17, color=color, lw=width,
            connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0,
        )
    )  # fmt: skip


def picture(fig, x, y, w, h):
    """Axes for a small picture, in the units of the canvas."""
    width, height = fig.get_size_inches()
    ax = fig.add_axes((x / width, y / height, w / width, h / height))
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_color("#cccccc")
    return ax


def save(fig, name):
    fig.savefig(HERE / f"{name}.png", dpi=130, facecolor="white")
    plt.close(fig)


def what():
    """What goes in, what comes out, and how calibration closes the loop."""
    fig, ax = canvas(13, 6.9)
    path = ak.line((-10, 5, 0), (10, -5, 15), 80)
    plan = ak.plan(path)
    t = np.linspace(0, 80, 120)

    ax.text(0.3, 6.5, "Moving a tweezer", fontsize=15, weight="bold", color=BLUE)
    y, h = 3.75, 2.45
    for x, w, title, color in (
        (0.3, 2.5, "Your path", BLUE),
        (3.45, 2.5, "make_waveforms", BLUE),
        (6.6, 2.5, "RF for four channels", BLUE),
        (9.75, 2.95, "AWG and AODL", SOFT),
    ):
        box(ax, x, y, w, h, title, color=color, top=True)
    for x in (2.8, 5.95, 9.1):
        arrow(ax, (x + 0.05, y + h / 2), (x + 0.6, y + h / 2))
    view = picture(fig, 0.6, 4.25, 1.9, 1.4)
    for k, name in enumerate("xyz"):
        view.plot(t, path(t)[k], color=COLORS[k], lw=2)
        view.text(83, float(path(t[-1:])[k, 0]), name, color=COLORS[k], fontsize=10, va="center")
    view.set_xlim(0, 95)
    ax.text(1.55, 3.98, "x, y, z against time", ha="center", fontsize=9.5, color=SOFT)
    ax.text(
        4.7, 4.75, "1. plan: choose notes that\nfit in the RF band\n2. correct them for\n"
        "your device\n3. render: turn them\ninto samples",
        ha="center", va="center", fontsize=9.5, linespacing=1.35, color=INK,
    )  # fmt: skip
    view = picture(fig, 6.9, 4.25, 1.9, 1.4)
    for ch in range(4):
        view.plot(t, plan.frequency(ch, plan.slots(ch)[0], t), color=COLORS[ch], lw=2)
    ax.text(7.85, 3.98, "saved as .npz, .csv or .bin", ha="center", fontsize=9.5, color=SOFT)
    scope = Microscope(plan.render(), plan.config)
    u = np.linspace(-5, 5, 81)
    at = path(np.array([60.0]))[:, 0]
    view = picture(fig, 10.4, 4.25, 1.65, 1.4)
    view.imshow(
        np.outer(scope.line(1, 60, at[1] + u, at[2]), scope.line(0, 60, at[0] + u, at[2])),
        cmap="inferno", aspect="auto",
    )  # fmt: skip
    ax.text(11.22, 3.98, "the tweezer follows the path", ha="center", fontsize=9.5, color=SOFT)

    ax.text(0.3, 0.35, "Calibrating the device", fontsize=15, weight="bold", color=ORANGE)
    box(ax, 9.75, 1.0, 2.95, 1.35, "Camera", "pictures of the tweezer\nduring test tunes", SOFT)
    box(
        ax,
        6.6,
        1.0,
        2.5,
        1.35,
        "auto_calibrate",
        "finds focus, centring,\nscale and timing",
        ORANGE,
    )
    box(
        ax,
        3.45,
        1.0,
        2.5,
        1.35,
        "calibration.json",
        "delays, scale factors,\ngain across the band",
        ORANGE,
    )
    arrow(ax, (11.22, y - 0.05), (11.22, 2.42))
    arrow(ax, (9.7, 1.67), (9.17, 1.67), ORANGE)
    arrow(ax, (6.55, 1.67), (6.02, 1.67), ORANGE)
    arrow(ax, (4.7, 2.4), (4.7, y - 0.07), ORANGE)
    ax.text(4.85, 3.05, "corrects every later waveform", fontsize=9.5, color=INK, va="center")
    arrow(ax, (8.6, 2.4), (9.9, y - 0.07), ORANGE)
    ax.text(8.85, 2.95, "test tunes", fontsize=9.5, color=INK, va="center", ha="right")
    box(
        ax,
        0.3,
        1.0,
        2.5,
        1.35,
        "Without a bench",
        "a simulated one stands in\nfor AWG, AODL and camera",
        SOFT,
    )
    save(fig, "overview_what")


# ---------------------------------------------------------------- the code


def imports():
    """Which part of the package imports which, leaving out what is implied by the rest."""
    parts = {
        p.stem if p.is_file() else p.name for p in PACKAGE.iterdir() if not p.name.startswith("_")
    }
    uses = {part: set() for part in parts}
    for file in PACKAGE.rglob("*.py"):
        inside = file.relative_to(PACKAGE).with_suffix("").parts
        if inside[0] not in uses:
            continue
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == len(inside):
                uses[inside[0]].add((node.module or "").split(".")[0])
    uses = {part: (found & parts) - {part} for part, found in uses.items()}

    def reach(part):
        return set().union(*({n} | reach(n) for n in uses[part])) if uses[part] else set()

    return {
        part: {n for n in found if not any(n in reach(other) for other in found - {n})}
        for part, found in uses.items()
    }


PLACES = {  # part: x, y, width, text, colour
    "cli": (3.55, 6.55, 3.2, "the aodlkit command", GOLD),
    "report": (3.55, 5.35, 3.2, "figures", GOLD),
    "calibrate": (3.55, 4.05, 3.2, "the four measurements,\nand the check afterwards", ORANGE),
    "optics": (7.5, 4.05, 2.7, "Microscope: the light\nany waveform makes", GREEN),
    "hardware": (3.55, 2.75, 3.2, "what an instrument must do,\nand a simulated bench", ORANGE),
    "atoms": (7.5, 5.35, 2.7, "atoms rolling in\nthat light", GREEN),
    "waveform": (3.55, 1.45, 3.2, "path to notes to samples", BLUE),
    "trajectory": (0.45, 0.2, 2.7, "paths", BLUE),
    "calibration": (3.8, 0.2, 2.7, "the measured corrections", BLUE),
    "config": (7.5, 0.2, 2.7, "the device, units and signs", BLUE),
    "limits": (7.5, 1.45, 2.7, "how high, how many", GREEN),
}


def code():
    """The package, bottom to top, and the folders around it."""
    uses = imports()
    assert set(uses) == set(PLACES), "place every part of the package on the map"
    fig, ax = canvas(14.2, 7.95)
    ax.text(0.45, 7.6, "Inside src/aodlkit", fontsize=15, weight="bold", color=INK)
    ax.text(0.45, 6.98, "An arrow points to what\na part is built on.", fontsize=10.5, color=SOFT)
    height = 0.88
    for part, (x, y, w, text, color) in PLACES.items():
        folder = (PACKAGE / part).is_dir()
        box(ax, x, y, w, height, part + ("/" if folder else ".py"), text, color)
    for part, found in uses.items():
        x, y, w = PLACES[part][:3]
        for other in found:
            x2, y2, w2 = PLACES[other][:3]
            near = np.clip(x2 + w2 / 2, x + 0.3, x + w - 0.3)
            far = np.clip(near, x2 + 0.3, x2 + w2 - 0.3)
            arrow(ax, (near, y - 0.02), (far, y2 + height + 0.04), SOFT, width=1.7)
    for x, y, name, color in (
        (0.45, 5.75, "run it", GOLD), (0.45, 4.05, "calibrate", ORANGE),
        (0.45, 1.75, "make RF", BLUE), (7.5, 6.85, "look and estimate", GREEN),
    ):  # fmt: skip
        ax.text(x, y, name, fontsize=13, color=INK, weight="bold", va="center")
        ax.plot([x, x + 0.5], [y - 0.22] * 2, color=color, lw=4)

    ax.plot([10.65, 10.65], [0.2, 7.7], color="#dddddd", lw=1.2)
    ax.text(10.95, 7.6, "Around it", fontsize=15, weight="bold", color=INK)
    for k, (name, text) in enumerate(
        (
            ("tutorials/", "learn the ideas (notebooks)"),
            ("experiments/", "ideas for better waveforms"),
            ("web/", "try it in a browser, offline"),
            ("examples/", "short scripts to copy, and\na template for your bench"),
            ("standalone/", "make_waveforms alone,\nin one numpy-only file"),
            ("docs/", "guide, theory, calibration, limits"),
            ("tests/", "checks for all of the above"),
            ("legacy/", "the earlier aodl package and\nAODL Studio, unchanged"),
        )
    ):
        y = 7.05 - 0.9 * k
        ax.text(10.95, y, name, fontsize=12, weight="bold", color=INK, va="center")
        ax.text(10.95, y - 0.2, text, fontsize=10, color=SOFT, va="top", linespacing=1.3)
    save(fig, "overview_code")


def calibration():
    """The four measurements, and the line between them and the equipment."""
    fig, ax = canvas(13, 6.6)
    ax.text(0.3, 6.2, "1. Measure", fontsize=15, weight="bold", color=ORANGE)
    ax.text(5.55, 6.2, "2. Through one interface", fontsize=15, weight="bold", color=BLUE)
    ax.text(9.3, 6.2, "3. On either bench", fontsize=15, weight="bold", color=GREEN)
    steps = (
        ("Focus", "move the camera along z;\nfind the smallest spot"),
        ("Centring (optional)", "carry each crystal across the beam;\nfind its two edges"),
        ("Frequency scale", "step each channel's note;\nmeasure how far the spot moves"),
        ("Timing", "collide pulses of sound;\nthe flash is brightest when they meet mid-beam"),
    )
    for k, (name, text) in enumerate(steps):
        y = 4.8 - 1.22 * k
        box(ax, 0.3, y, 4.2, 1.0, name, text, ORANGE)
        if k:
            arrow(ax, (2.4, y + 1.2), (2.4, y + 1.03), ORANGE)
    box(ax, 0.3, 0.12, 4.2, 0.72, "calibration.json", color=GOLD)
    arrow(ax, (2.4, 1.12), (2.4, 0.87), ORANGE)

    box(ax, 5.55, 1.14, 2.7, 4.66, "Rig", color=BLUE, top=True)
    parts = (
        ("AWG", "play(waveforms)"),
        ("Camera", "grab(), exposure"),
        ("Stage", "move_to(), position"),
        ("Shutter (optional)", "gate(start, width)"),
    )
    for k, (name, text) in enumerate(parts):
        y = 4.35 - 1.0 * k
        ax.add_patch(FancyBboxPatch((5.75, y), 2.3, 0.82, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="white", ec=BLUE, lw=1))  # fmt: skip
        ax.text(6.9, y + 0.55, name, ha="center", va="center", fontsize=10.5, weight="bold")
        ax.text(6.9, y + 0.24, text, ha="center", va="center", fontsize=9.5, family="monospace")
    arrow(ax, (4.55, 3.47), (5.48, 3.47))
    box(ax, 9.3, 3.75, 3.4, 2.05, "simulated_rig()",
        "computes the light from the RF samples\nadds hidden errors and camera noise\n"
        "knows the right answer, so the result\ncan be checked", GREEN)  # fmt: skip
    box(ax, 9.3, 1.14, 3.4, 2.05, "your build_rig()",
        "calls your instruments' drivers\nstart from\n"
        "examples/my_rig_template.py\n(not yet tried on hardware)", GREEN)  # fmt: skip
    arrow(ax, (8.3, 4.0), (9.23, 4.75))
    arrow(ax, (8.3, 2.95), (9.23, 2.2))
    ax.text(
        5.55, 0.48, "The measuring code sees only pictures and stage readings, "
        "so it runs unchanged on both.",
        fontsize=10.5, color=INK, va="center",
    )  # fmt: skip
    save(fig, "overview_calibration")


FIGURES = (what, code, calibration)

if __name__ == "__main__":
    for make in FIGURES:
        if len(sys.argv) == 1 or make.__name__ in sys.argv[1:]:
            make()
            print("done", make.__name__)
