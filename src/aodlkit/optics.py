"""Look at the light a set of waveforms makes, without cameras or noise.

This is the simulated bench seen by a perfect microscope. Like the bench it starts from the
sampled RF, so it shows what the waveforms do and not what the planner meant them to do.
Light in x and y factorises, so everything here works on one axis at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import AODLConfig
from .hardware.simulated import HiddenErrors, simulated_rig
from .waveform import Waveforms


class Microscope:
    """Views the tweezers made by ``rf`` at any path time, position and depth.

    Parameters
    ----------
    rf
        The waveforms to look at.
    config
        The device. It must be the one the waveforms were made for.
    errors
        Imperfections of the device. Default: none.
    average
        Averaging time [us]. Tones that cross-fade beat at several MHz, far too fast for an
        atom to follow; averaging over a fraction of a microsecond removes the beat.

    """

    def __init__(
        self,
        rf: Waveforms,
        config: AODLConfig,
        errors: HiddenErrors | None = None,
        *,
        average: float = 0.0,
    ) -> None:
        self.rf, self.config, self.average = rf, config, average
        rig = simulated_rig(config, errors or HiddenErrors(), noise=False)
        rig.awg.play(rf)
        # Several tones share the AWG range, so each is weaker. Judge the light per tone.
        self._level = float(np.prod(np.square(rf.meta.get("tone_level", [1.0]))))
        self._axis_level = np.square(rf.meta.get("tone_level", [1.0] * 4)).reshape(2, 2).prod(1)
        self._bench = rig.camera._bench

    def pupil(self, axis: int, t, points: int = 640) -> tuple[np.ndarray, np.ndarray]:
        """Position across the beam [um], and the field there at each time ``t`` [us]."""
        return self._bench.pupil(axis, np.atleast_1d(np.asarray(t, float)) - self.rf.t0, points)

    def _moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Times around ``t`` to average over, and their weights (a smooth window).

        The steps must resolve the fastest beat, twice the RF bandwidth.
        """
        if not self.average:
            return np.zeros(1), np.ones(1)
        count = int(np.ceil(self.average * 6 * self.config.bandwidth))
        u = (np.arange(count) + 0.5) / count
        weights = np.sin(np.pi * u) ** 2
        return (u - 0.5) * self.average, weights / weights.sum()

    def line(self, axis: int, t, position, z=0.0) -> np.ndarray:
        """Intensity along x (``axis=0``) or y (``1``); 1 is a perfect tweezer from full tones.

        ``position`` [um] is one list of points for all times, or one row per time. ``z`` [um]
        is a number or one value per time. Returns shape ``(times, positions)``.
        """
        t = np.atleast_1d(np.asarray(t, float))
        position = np.asarray(position, float)
        rows = position.ndim == 2
        z = np.broadcast_to(np.asarray(z, float), t.shape)[:, None]
        total = 0.0
        scale = self.config.wavelength * self.config.focal_length
        for shift, weight in zip(*self._moments(), strict=True):
            q, field = self.pupil(axis, t + shift)
            field = field * np.exp(1j * np.pi * z * q**2 / (scale * self.config.focal_length))
            if rows:
                kernel = np.exp(-2j * np.pi * position[:, :, None] * q / scale)
                amplitude = np.einsum("tpq,tq->tp", kernel, field)
            else:
                amplitude = field @ np.exp(-2j * np.pi * np.outer(q, position) / scale)
            total = total + weight * np.abs(amplitude) ** 2
        norm = np.exp(-((q / self.config.beam_radius) ** 2)).sum() ** 2
        return total / (norm * self._axis_level[axis])

    def track(self, t, near, *, reach: float = 3.0, depth: float = 6.0) -> Track:
        """Find one tweezer at each time: where it is, and where each axis comes to focus.

        ``near`` is where to look: an ``(x, y, z)`` point, or shape ``(3, times)`` such as
        ``path(t)``. The search covers ``reach`` waists sideways and ``depth`` Rayleigh
        ranges along z.
        """
        t = np.atleast_1d(np.asarray(t, float))
        near = np.asarray(near, float)
        near = np.repeat(near[:, None], t.size, 1) if near.ndim == 1 else near
        c, scale = self.config, self.config.wavelength * self.config.focal_length
        side = np.linspace(-reach, reach, 25) * c.waist
        along = np.linspace(-depth, depth, 41) * c.rayleigh_range
        place, focus, power = np.zeros((2, t.size)), np.zeros((2, t.size)), np.ones(t.size)
        shifts, weights = self._moments()
        count = shifts.size
        every = (t + shifts[:, None]).ravel()
        for axis in (0, 1):
            q, field = self.pupil(axis, every)
            u, z = near[axis].copy(), near[2].copy()

            def look(du, dz, u, z, q=q, field=field):
                """Mean intensity at offsets (dz, du) from (u, z): shape (dz, times, du)."""
                centre = np.tile(z, count)[:, None] * q**2 / (2 * c.focal_length)
                centre = field * np.exp(
                    2j * np.pi / scale * (centre - np.tile(u, count)[:, None] * q)
                ).astype(np.complex64)
                kernel = np.exp(-2j * np.pi / scale * np.outer(q, du)).astype(np.complex64)
                lens = np.exp(1j * np.pi / (scale * c.focal_length) * np.outer(dz, q**2))
                out = [np.abs((centre * row.astype(np.complex64)) @ kernel) ** 2 for row in lens]
                out = np.reshape(out, (dz.size, count, t.size, du.size))
                return np.einsum("k,zktu->ztu", weights, out)

            power *= look(np.zeros(1), np.zeros(1), u, z)[0, :, 0]
            du, dz = side, along
            for _ in range(3):
                seen = look(du, dz, u, z)
                best = seen.max(axis=2).argmax(axis=0)
                spot = seen[best, np.arange(t.size)].argmax(axis=1)
                u, z = u + du[spot], z + dz[best]
                du, dz = np.linspace(-1, 1, 13) * du[-1] / 12, np.linspace(-1, 1, 13) * dz[-1] / 20
            place[axis], focus[axis] = u, z
        norm = np.exp(-((q / c.beam_radius) ** 2)).sum() ** 4
        return Track(t, place, focus, power / (norm * self._level))


@dataclass(frozen=True)
class Track:
    """What :meth:`Microscope.track` measured, one column per time."""

    t: np.ndarray  #: path time [us]
    position: np.ndarray  #: x and y of the tweezer [um], shape (2, times)
    focus: np.ndarray  #: z at which the x and the y profile are sharpest [um]
    depth: np.ndarray  #: intensity at the place that was asked for; 1 = perfect tweezer

    @property
    def astigmatism(self) -> np.ndarray:
        """Distance between the x focus and the y focus [um]. Zero for a round tweezer."""
        return self.focus[0] - self.focus[1]
