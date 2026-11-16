"""CALIBRATION AID -- NOT FOR THE AGENT.

Writes four deliberately imperfect submissions under ``reference_solution/baselines/``:

``naive_direct`` (numpy only)
    What one gets by treating the stack as a conventional 2-D deflector: the A channels sit
    at the centre frequency, the B channels carry the ten array tones and follow the target
    position with no allowance for acoustic propagation.  For Task 2 a common linear sweep is
    added to all four channels to shift the focus, and simply runs through the AOD band.
``split_no_lead`` (repo synthesis)
    The repository's four-channel synthesis with ``retard_compensate=False``: aberration-free
    but late by half the acoustic transit time.  Task 2: the 12x12 reference recipe, uncompensated.
``repo_default`` (repo synthesis)
    The repository's synthesis at its default drive levels and, for Task 2, a plain 10x10
    fading-Shepard array (no sacrificial ring).
``flat_task2`` (repo synthesis)
    Task 1 = reference; Task 2 = the same kind of in-plane solution, i.e. the array is moved
    along the Task 2 path but left in the nominal focal plane.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context"))

import aodstack  # noqa: E402
from task_spec import TASK1, TASK2, Task  # noqa: E402

CFG = aodstack.default_config()
SCALE = CFG.wavelength * CFG.focal_length / CFG.sound_speed  # metres per hertz


def naive(task: Task, duration: float, sweep_rate: float = 0.0, f_start: float = 0.0,
          amp_a: float = 0.7, amp_b: float = 0.1) -> aodstack.RFDrive:
    n = int(duration * CFG.sample_rate) + 1
    t = np.arange(n) / CFG.sample_rate
    cx, cy = task.center(t)
    common = f_start + sweep_rate * t
    out = {}
    for axis, pos, df in (("x", cx, 1.0e6), ("y", cy, 1.3e6)):
        def phase(freq_offset):
            return 2.0 * np.pi * np.cumsum(CFG.center_frequency + freq_offset) / CFG.sample_rate
        out[f"A{axis}"] = amp_a * np.cos(phase(common))
        total = np.zeros(n)
        for k in range(10):
            total += np.cos(phase(common + (k - 4.5) * df + pos / SCALE) - np.pi * k * (k - 1) / 10)
        out[f"B{axis}"] = amp_b * total
    return aodstack.RFDrive(out, CFG, clip=True)


def main() -> None:
    root = HERE / "baselines"
    sets: dict[str, tuple[aodstack.RFDrive, aodstack.RFDrive]] = {}
    rate = TASK2.z_target * CFG.sound_speed**2 / (2.0 * CFG.wavelength * CFG.focal_length**2)
    sets["naive_direct"] = (
        naive(TASK1, 330e-6),
        naive(TASK2, 640e-6, sweep_rate=rate, f_start=-rate * 400e-6, amp_a=0.3, amp_b=0.08),
    )
    try:
        import make_reference as ref
    except ImportError as exc:  # the aodl package is not installed
        print("skipping the repo-based baselines:", exc)
    else:
        sets["split_no_lead"] = (ref.task1(retard_compensate=False), ref.task2(retard_compensate=False))
        sets["repo_default"] = (ref.task1(gain_a=1.0, gain_b=1.0), ref.task2(m=10, gain_a=1.0, gain_b=1.0))
        sets["flat_task2"] = (ref.task1(), ref.task2(m=10, lift=0.0, shepard=None, gain_a=3.5, gain_b=0.5))
    for name, (d1, d2) in sets.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        d1.save(folder / "task1.npz")
        d2.save(folder / "task2.npz")
        print(name, {k: round(v, 3) for k, v in d1.peak().items()}, {k: round(v, 3) for k, v in d2.peak().items()})


if __name__ == "__main__":
    main()
