"""The two tasks in executable form: array geometry, target trajectories, graded windows.

This file restates the task description; if the two ever disagree, the task description
wins.  SI units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

um = 1.0e-6
us = 1.0e-6

N_X = 10
N_Y = 10
PITCH_X = 10.3 * um
PITCH_Y = 13.39 * um

#: Evaluation exposure [s] and number of instants averaged per exposure.  The intensity
#: is averaged in a frame that follows the target trajectory.
EXPOSURE = 10.0 * us
N_SUB = 64


def smooth_step(tau: np.ndarray) -> np.ndarray:
    """``s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5``, with ``s = 0`` below 0 and ``s = 1`` above 1."""
    tau = np.clip(np.asarray(tau, dtype=np.float64), 0.0, 1.0)
    return tau**3 * (10.0 + tau * (-15.0 + 6.0 * tau))


@dataclass(frozen=True)
class Task:
    """One task.

    Attributes
    ----------
    name, filename:
        Task label and the name of the submission file.
    z_target:
        Axial position of every site, constant over the graded window [m].
    knots:
        ``(time, x, y)`` triples.  The array centre is at the first knot's position until
        that knot's time, moves from knot ``i`` to knot ``i + 1`` along the straight
        segment joining them as ``r_i + (r_{i+1} - r_i) * smooth_step((t - t_i) / (t_{i+1} -
        t_i))``, and stays at the last knot's position afterwards.
    window:
        ``(t_start, t_end)`` of the graded window [s].  Time is counted from the first
        sample of the submitted waveforms.
    min_duration, max_duration:
        Allowed waveform length [s].
    """

    name: str
    filename: str
    z_target: float
    knots: tuple[tuple[float, float, float], ...]
    window: tuple[float, float]
    min_duration: float
    max_duration: float

    def center(self, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Target position ``(x_c, y_c)`` of the array centre at time(s) ``t`` [m]."""
        t_arr = np.asarray(t, dtype=np.float64)
        x = np.full(t_arr.shape, self.knots[0][1])
        y = np.full(t_arr.shape, self.knots[0][2])
        for (t0, x0, y0), (t1, x1, y1) in zip(self.knots[:-1], self.knots[1:]):
            s = smooth_step((t_arr - t0) / (t1 - t0))
            x = x + (x1 - x0) * s
            y = y + (y1 - y0) * s
        return x, y

    def site_offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """Offsets of the 10 columns (x) and the 10 rows (y) from the array centre [m]."""
        ox = (np.arange(N_X) - 0.5 * (N_X - 1)) * PITCH_X
        oy = (np.arange(N_Y) - 0.5 * (N_Y - 1)) * PITCH_Y
        return ox, oy

    def sites(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Target coordinates ``(x[j, i], y[j, i], z[j, i])`` of all sites at time ``t`` [m]."""
        cx, cy = self.center(float(t))
        ox, oy = self.site_offsets()
        x, y = np.meshgrid(cx + ox, cy + oy)
        return x, y, np.full(x.shape, self.z_target)

    def exposure_range(self) -> tuple[float, float]:
        """Earliest and latest exposure mid-times that fit inside the graded window [s]."""
        return self.window[0] + 0.5 * EXPOSURE, self.window[1] - 0.5 * EXPOSURE

    def uniform_times(self, n: int = 12) -> np.ndarray:
        """``n`` equally spaced exposure mid-times covering the graded window."""
        lo, hi = self.exposure_range()
        return np.linspace(lo, hi, int(n))


TASK1 = Task(
    name="task1",
    filename="task1.npz",
    z_target=0.0,
    knots=(
        (60 * us, 0.0, 0.0),
        (160 * us, 36 * um, 12 * um),
        (260 * us, 24 * um, 36 * um),
    ),
    window=(40 * us, 300 * us),
    min_duration=320 * us,
    max_duration=400 * us,
)

TASK2 = Task(
    name="task2",
    filename="task2.npz",
    z_target=10.0 * um,
    knots=(
        (230 * us, 0.0, 0.0),
        (400 * us, 30 * um, 10 * um),
        (570 * us, 20 * um, 30 * um),
    ),
    window=(200 * us, 600 * us),
    min_duration=620 * us,
    max_duration=700 * us,
)

TASKS = {"task1": TASK1, "task2": TASK2}

__all__ = ["EXPOSURE", "N_SUB", "N_X", "N_Y", "PITCH_X", "PITCH_Y", "TASK1", "TASK2", "TASKS",
           "Task", "smooth_step"]
