"""CALIBRATION AID -- NOT FOR THE AGENT.

Builds the reference submission with the AODL repository's own synthesis (needs the
``aodl`` package: ``pip install -e .`` at the repository root) and writes

    reference_solution/submission/task1.npz
    reference_solution/submission/task2.npz

Task 1: the repository's four-channel synthesis (``synthesize(..., retard_compensate=True)``)
of the 10x10 array on the task path; per-channel drive levels chosen to trade intermodulation
on the multi-tone channels against power (A channels x3.5, B channels x0.5 of the repo default).

Task 2: the repository's fading-Shepard synthesis (``plan_motion(..., shepard="auto")``) of a
**12x12** array on the task path after a 150 us lift to z = +10 um.  The outermost ring of
that array is sacrificial: the repository's hand-overs dim the perimeter of whatever array
they are asked for, so the graded 10x10 block is its interior.  Drive levels: A x1.6, B x0.6.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context"))

import aodstack  # noqa: E402
from aodl.api import plan_motion  # noqa: E402
from aodl.params import default_1030  # noqa: E402
from aodl.trajectory.spec import ArraySpec, Hold, Lift, TrajectorySpec, Translate  # noqa: E402
from aodl.units import MHz, um, us  # noqa: E402
from aodl.waveform.export import render_samples  # noqa: E402
from aodl.waveform.synthesis import synthesize  # noqa: E402

CFG = aodstack.default_config()
PARAMS = default_1030()


def to_drive(wfs, t_end: float, gain_a: float = 1.0, gain_b: float = 1.0) -> aodstack.RFDrive:
    """Render a repo WaveformSet on the DAC clock and convert to playground sample units.

    The repo renders ``V`` normalised by its global peak; the phase modulation it stands for is
    ``drive_strength * scale * sample``.  The playground wants ``full_scale_index * sample``.
    """
    arrays, scale = render_samples(
        wfs, CFG.sample_rate, (0.0, t_end), dtype=np.float64, return_scale=True
    )
    strength = wfs.params.channels["Ax"].drive_strength
    k = strength * scale / CFG.full_scale_index
    return aodstack.RFDrive(
        {n: a * k * (gain_a if n.startswith("A") else gain_b) for n, a in arrays.items()}, CFG
    )


def task1(retard_compensate: bool = True, gain_a: float = 3.5, gain_b: float = 0.5):
    spec = TrajectorySpec(
        array=ArraySpec(10, 10, 1.0 * MHz, 1.3 * MHz),
        moves=(
            Hold(60 * us),
            Translate(36 * um, 12 * um, 100 * us),
            Translate(-12 * um, 24 * um, 100 * us),
            Hold(40 * us),
        ),
    )
    wfs = synthesize(spec, PARAMS, retard_compensate=retard_compensate, t_pad=40 * us)
    return to_drive(wfs, 330e-6, gain_a, gain_b)


def task2(m: int = 12, retard_compensate: bool = True, gain_a: float = 1.6, gain_b: float = 0.6,
          lift: float = 10 * um, shepard="auto"):
    moves = (
        Hold(230 * us) if lift == 0.0 else Lift(lift, 150 * us),
        *(() if lift == 0.0 else (Hold(80 * us),)),
        Translate(30 * um, 10 * um, 170 * us),
        Translate(-10 * um, 20 * um, 170 * us),
        Hold(40 * us),
    )
    spec = TrajectorySpec(array=ArraySpec(m, m, 1.0 * MHz, 1.3 * MHz), moves=moves)
    plan = plan_motion(spec, PARAMS, retard_compensate=retard_compensate, t_pad=40 * us,
                       check_band=False, shepard=shepard)
    return to_drive(plan.wfs, 640e-6, gain_a, gain_b)


def main() -> None:
    out = HERE / "submission"
    out.mkdir(exist_ok=True)
    for name, drive in (("task1", task1()), ("task2", task2())):
        drive.save(out / f"{name}.npz")
        print(name, {k: round(v, 3) for k, v in drive.peak().items()}, f"{drive.duration * 1e6:.1f} us")


if __name__ == "__main__":
    main()
