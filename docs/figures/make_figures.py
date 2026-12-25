"""Regenerate the documentation figures: ``python make_figures.py [name ...]``."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, Rectangle

import aodlkit as ak
from aodlkit.report import COLORS, GRID, INK, SOFT, _style, plot_calibration, plot_plan

HERE = Path(__file__).parent
BEAM = "#c8102e"


def arrow(ax, start, end, color=INK, style="-|>", width=1.5):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12, color=color, lw=width)
    )


def layout():
    """The bench from above, with the sign conventions."""
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    z = np.array([-13, 0, 8, 16, 24, 32, 40, 56])
    r = np.array([1.5, 1.5, 1.5, 0.05, 1.5, 1.5, 1.5, 0.05])
    ax.fill_between(z, -r, r, color=BEAM, alpha=0.18, lw=0)
    for x, name in ((8, "relay lens"), (24, "relay lens"), (40, "final lens, F")):
        ax.add_patch(Ellipse((x, 0), 1.0, 7.4, fc="#dbe8f7", ec=COLORS[0]))
        ax.text(x, 4.2, name, ha="center", color=SOFT, fontsize=9)
    for x, pair, shift in ((0, "A", 0), (32, "B", 1)):
        ax.add_patch(Rectangle((x - 2.6, -5.2), 5.2, 0.7, fc=GRID, ec=SOFT))
        ax.text(
            x, -6.3, f"pair {pair} on an\nXY stage (optional)", ha="center", va="center", fontsize=9
        )
        for k, dx in ((0, -1.1), (2, 1.1)):
            color = COLORS[k + shift]
            ax.add_patch(Rectangle((x + dx - 0.8, -3.75), 1.6, 7.5, fc=color, ec=color, alpha=0.3))
            ax.text(x + dx, 4.2, f"{pair}{'xy'[k // 2]}", ha="center", fontsize=11)
        arrow(ax, (x - 1.1, 2.6), (x - 1.1, -2.6), COLORS[shift], width=2.5)
    ax.text(-3.0, -3.0, "sound", color=SOFT, fontsize=9, ha="right")
    ax.add_patch(Rectangle((56, -2.2), 1.2, 4.4, fc=SOFT, ec=INK))
    ax.text(56.6, 2.8, "camera", ha="center", fontsize=9)
    arrow(ax, (51.5, -4.2), (61.5, -4.2), style="<|-|>")
    ax.text(56.5, -5.4, "z stage", ha="center", fontsize=9)
    ax.text(
        16,
        -2.6,
        "the relay images A\nonto B, upside down",
        ha="center",
        va="center",
        fontsize=9,
        color=SOFT,
    )
    ax.text(-13, 1.9, "laser, gated\nby a shutter\n(optional)", fontsize=9, color=SOFT)
    ax.text(66, 2.6, "raise f_B: tweezer moves to +x", fontsize=10)
    ax.text(66, 1.0, "raise f_A: tweezer moves to -x", fontsize=10)
    ax.text(66, -0.6, "sweep both up: focus moves to +z", fontsize=10)
    ax.set(xlim=(-14, 86), ylim=(-7.4, 5.4))
    ax.axis("off")
    fig.savefig(HERE / "layout.png", dpi=150)


def timing():
    """Why pulse brightness reveals a delay."""
    c = ak.AODLConfig()
    q = np.linspace(-3750, 3750, 600)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.0), layout="constrained", sharey=True)
    for ax, shift, title in zip(
        axes,
        (-2.6, 0.0, 2.6),
        ("B arrives early: dim", "Together: brightest", "B arrives late: dim"),
        strict=True,
    ):
        meet = -shift * c.sound_speed / 2
        beam = np.exp(-2 * (q / c.beam_radius) ** 2)
        ax.fill_between(q / 1e3, beam, color=BEAM, alpha=0.18, lw=0)
        for side, color, width in ((1, COLORS[0], 5), (-1, COLORS[1], 2)):
            for gap, alpha in ((900, 0.35), (0, 1.0)):
                pulse = np.exp(-(((q - meet - side * gap) / 300) ** 2))
                ax.plot(q / 1e3, 0.9 * pulse, color=color, alpha=alpha, lw=width)
        _style(ax, title, "position across the beam (mm)", "")
        ax.set_yticks([])
        ax.set_ylim(-0.02, 1.45)
    axes[0].text(
        -3.7,
        1.42,
        "red: beam\nblue: pulse on A, moving left\n"
        "orange: pulse on B, moving right\nfaint: a moment earlier",
        va="top",
        fontsize=8,
    )
    fig.savefig(HERE / "timing.png", dpi=150)


def tones():
    """Tones for a lift, carry and set-down."""
    path = (
        ak.line((-15, 0, 0), (-15, 0, 8), 230)
        + ak.line((-15, 0, 8), (15, 0, 8), 230)
        + ak.line((15, 0, 8), (15, 0, 0), 230)
    )
    plot_plan(ak.plan(path), HERE / "tones.png")


def calibration():
    """A complete simulated calibration, and tweezers before and after it."""
    from aodlkit.calibrate import auto_calibrate, verify
    from aodlkit.hardware import simulated_rig

    config = ak.AODLConfig.camera_bench()
    rig = simulated_rig(config, seed=4)
    run = auto_calibrate(rig, config, log=print)
    fig = plot_calibration(run)
    fig.suptitle("Calibration of a simulated bench (seed 4)", x=0.01, ha="left", fontsize=13)
    fig.savefig(HERE / "calibration.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for name, cal, color in (
        ("uncalibrated", ak.Calibration(), COLORS[1]),
        ("calibrated", run.calibration, COLORS[0]),
    ):
        v = verify(rig, config, cal, run.calibration)
        miss = np.linalg.norm(v.moving_measured - v.moving_command, axis=1)
        print(name, v.lateral_rms, v.axial_rms, v.axial_drift_rms, v.moving_rms)
        ax.plot(np.linspace(0, 160, miss.size), miss, "o-", color=color, lw=2, label=name)
    ax.axhline(config.waist, color=SOFT, lw=1, ls=":")
    ax.text(0, config.waist, "tweezer radius", ha="left", va="bottom", color=SOFT, fontsize=8)
    ax.set_ylim(bottom=-0.5)
    ax.legend(frameon=False, loc="upper left")
    title = "Position error during a 3D move (simulated bench, 100 mm lens)"
    _style(ax, title, "time (us)", "sideways error (um)")
    fig.savefig(HERE / "before_after.png", dpi=150)


if __name__ == "__main__":
    figures = {f.__name__: f for f in (layout, timing, tones, calibration)}
    for name in sys.argv[1:] or figures:
        figures[name]()
        print("done", name)
