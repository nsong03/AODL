"""Figures. Needs matplotlib (``pip install aodlkit[plot]``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .calibrate.analysis import aperture_power, gaussian
from .calibrate.run import CalibrationRun
from .config import CHANNELS, SIGN
from .waveform import TonePlan

#: One colour per channel, used in every figure.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"


def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel(xlabel, color=SOFT)
    ax.set_ylabel(ylabel, color=SOFT)
    ax.tick_params(colors=SOFT, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_calibration(run: CalibrationRun, path=None):
    """One page with the raw data and fit of every calibration step."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
    ax = axes[0, 0]
    z, r = run.focus.z, run.focus.radius
    order = np.argsort(z)
    for k, name in enumerate(("columns", "rows")):
        ax.plot(z[order] / 1e3, r[order, k], "o-", ms=4, lw=1, color=COLORS[k], label=name)
    ax.axvline(run.focus.z0 / 1e3, color=INK, lw=1, ls=":")
    ax.legend(frameon=False, fontsize=8, title="radius along", title_fontsize=8)
    _style(ax, f"Focus at {run.focus.z0 / 1e3:.2f} mm", "camera stage z (mm)", "spot radius (um)")

    ax = axes[0, 1]
    for k, scan in enumerate(run.apertures):
        s = np.linspace(scan.position[0], scan.position[-1], 300)
        top = scan.fitted[0]
        ax.plot(s / 1e3, aperture_power(s, *scan.fitted) / top, color=COLORS[k], lw=1.5)
        ax.plot(
            scan.position / 1e3,
            scan.power / top,
            "o",
            ms=4,
            color=COLORS[k],
            label=f"{scan.label}: {scan.center:.0f} um",
        )
    if run.apertures:
        ax.legend(frameon=False, fontsize=8, loc="lower center")
    else:
        ax.text(0.5, 0.5, "no XY stages", transform=ax.transAxes, ha="center", color=SOFT)
    _style(ax, "Crystals centred on the beam", "XY stage position (mm)", "relative power")

    tones = run.tones
    ax = axes[0, 2]
    for ch, name in enumerate(CHANNELS):
        axis = np.array(tones.axes[ch // 2])
        moved = tones.position[ch] @ axis
        nominal = SIGN[ch] * run.config.lateral_scale * tones.detuning
        ax.plot(
            tones.detuning,
            moved - moved.mean() - nominal,
            "o-",
            ms=4,
            lw=1,
            color=COLORS[ch],
            label=f"{name}: v ratio {tones.velocity_ratio[ch]:.4f}",
        )
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Displacement beyond nominal", "tone detuning (MHz)", "excess (um)")

    ax = axes[1, 0]
    for ch, name in enumerate(CHANNELS):
        level = tones.power[ch] / tones.power[ch].max()
        ax.plot(tones.detuning, level, "o-", ms=4, lw=1, color=COLORS[ch], label=name)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Diffracted power across the band", "tone detuning (MHz)", "relative power")

    scans = run.timing.scans
    for ax, names, title in (
        (axes[1, 1], ("Bx - Ax", "By - Ay"), "Pulses meet at the beam centre"),
        (axes[1, 2], ("y - x", "common"), "x and y flash together; when they flash"),
    ):
        for k, name in enumerate(n for n in names if n in scans):
            scan = scans[name]
            x = np.linspace(scan.x[0], scan.x[-1], 500)
            top = scan.fitted[0]
            ax.plot(x, gaussian(x, *scan.fitted) / top, color=COLORS[k], lw=1.5)
            label = f"{name}: {scan.center:.3f} us"
            ax.plot(scan.x, scan.y / top, "o", ms=4, color=COLORS[k], label=label)
        ax.legend(frameon=False, fontsize=8)
        _style(ax, title, "applied time shift (us)", "relative power")

    fig.suptitle("AODL calibration", x=0.01, ha="left", fontsize=13, color=INK)
    if path is not None:
        fig.savefig(Path(path), dpi=150)
        plt.close(fig)
    return fig


def plot_plan(tone_plan: TonePlan, path=None):
    """The path, and the tones that produce it.

    Line opacity shows tone power. A is drawn wide under B so both show where they coincide.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgba

    fig, axes = plt.subplots(
        3, 1, figsize=(9, 7.5), sharex=True, layout="constrained", height_ratios=[1, 1.5, 1.5]
    )
    t = np.linspace(0, tone_plan.trajectory.duration, 1500)
    for row, name, color in zip(tone_plan.trajectory(t), "xyz", COLORS, strict=False):
        axes[0].plot(t, row, lw=2, color=color, label=name)
    axes[0].legend(frameon=False, fontsize=8, ncols=3)
    _style(axes[0], "Commanded path", "", "position (um)")

    c = tone_plan.config
    for ax, channels in ((axes[1], (0, 1)), (axes[2], (2, 3))):
        for ch in channels:
            width = 2 if ch % 2 else 5
            for slot in tone_plan.slots(ch):
                f, a = tone_plan.frequency(ch, slot, t), tone_plan.amplitude(ch, slot, t)
                points = np.column_stack([t, f])
                colors = np.tile(to_rgba(COLORS[ch]), (t.size - 1, 1))
                colors[:, 3] = a[:-1] ** 2
                ax.add_collection(
                    LineCollection(np.stack([points[:-1], points[1:]], 1), colors=colors, lw=width)
                )
            ax.plot([], [], color=COLORS[ch], lw=2, label=CHANNELS[ch])
        ax.set_ylim(c.band[0] - 0.5, c.band[1] + 0.5)
        ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper left")
        _style(ax, f"Tones on the {'xy'[channels[0] // 2]} pair", "", "frequency (MHz)")
    axes[2].set_xlabel("time (us)", color=SOFT)
    axes[2].set_xlim(t[0], t[-1])
    if path is not None:
        fig.savefig(Path(path), dpi=150)
        plt.close(fig)
    return fig
