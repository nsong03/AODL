"""Motion requests: what the tweezer array is asked to do.

A request describes a rectangular array of optical tweezers whose centre follows a
piecewise path in the transverse plane while every tweezer stays at one fixed axial
position.  SI units throughout.

Reference frame of a request
----------------------------
``x = y = 0`` is the optical axis: the transverse position of the focus produced when all
four RF channels are driven at exactly the centre frequency.  ``z = 0`` is the focal plane
of the objective, i.e. the plane in which that focus is tightest, and ``z > 0`` points
toward the objective.  ``t = 0`` is the instant the first sample of the RF waveforms is
applied.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

#: Averaging time of one evaluation exposure [s] and the number of instants averaged.
#: The average is taken in a frame that follows the target path of the array centre.
EXPOSURE = 10.0e-6
N_SUB = 64


def smooth_step(q: np.ndarray) -> np.ndarray:
    """``s(q) = 10 q^3 - 15 q^4 + 6 q^5``, with ``s = 0`` below 0 and ``s = 1`` above 1."""
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    return q**3 * (10.0 + q * (-15.0 + 6.0 * q))


@dataclass(frozen=True)
class MotionRequest:
    """One transport request.

    Attributes
    ----------
    kind:
        ``"planar"`` (``z_target == 0``) or ``"displaced"`` (``z_target != 0``).
    n_x, n_y:
        Number of columns (along x) and rows (along y) of the array.
    pitch_x, pitch_y:
        Site spacing along x and y [m].
    z_target:
        Axial position of every site, constant in time [m].
    waypoints:
        ``(time, x, y)`` triples.  The array centre is at the first way-point's position
        until that way-point's time, moves from way-point ``i`` to way-point ``i + 1``
        along the straight segment joining them as ``r_i + (r_{i+1} - r_i) *
        smooth_step((t - t_i) / (t_{i+1} - t_i))`` and stays at the last way-point's
        position afterwards.
    window:
        ``(t_start, t_end)`` of the graded window [s].
    min_duration, max_duration:
        Allowed length of the final waveforms [s].
    """

    kind: str
    n_x: int
    n_y: int
    pitch_x: float
    pitch_y: float
    z_target: float
    waypoints: tuple[tuple[float, float, float], ...]
    window: tuple[float, float]
    min_duration: float
    max_duration: float

    def center(self, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """Target position ``(x_c, y_c)`` of the array centre at time(s) ``t`` [m]."""
        t_arr = np.asarray(t, dtype=np.float64)
        x = np.full(t_arr.shape, self.waypoints[0][1])
        y = np.full(t_arr.shape, self.waypoints[0][2])
        for (t0, x0, y0), (t1, x1, y1) in zip(self.waypoints[:-1], self.waypoints[1:]):
            s = smooth_step((t_arr - t0) / (t1 - t0))
            x = x + (x1 - x0) * s
            y = y + (y1 - y0) * s
        return x, y

    def site_offsets(self) -> tuple[np.ndarray, np.ndarray]:
        """Offsets of the columns (x) and the rows (y) from the array centre [m]."""
        ox = (np.arange(self.n_x) - 0.5 * (self.n_x - 1)) * self.pitch_x
        oy = (np.arange(self.n_y) - 0.5 * (self.n_y - 1)) * self.pitch_y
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

    def to_public(self) -> dict:
        """JSON-able form, as handed to a solver."""
        out = asdict(self)
        out["waypoints"] = [list(map(float, w)) for w in self.waypoints]
        out["window"] = [float(self.window[0]), float(self.window[1])]
        return out

    @classmethod
    def from_public(cls, data: dict) -> MotionRequest:
        return cls(
            kind=str(data["kind"]),
            n_x=int(data["n_x"]),
            n_y=int(data["n_y"]),
            pitch_x=float(data["pitch_x"]),
            pitch_y=float(data["pitch_y"]),
            z_target=float(data["z_target"]),
            waypoints=tuple(tuple(float(v) for v in w) for w in data["waypoints"]),
            window=(float(data["window"][0]), float(data["window"][1])),
            min_duration=float(data["min_duration"]),
            max_duration=float(data["max_duration"]),
        )


__all__ = ["EXPOSURE", "N_SUB", "MotionRequest", "smooth_step"]
