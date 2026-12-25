"""An independent end-to-end check: command tweezers, and see where they really are."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..calibration import Calibration
from ..config import AODLConfig
from ..hardware.interfaces import Rig
from ..trajectory import hold, line
from ..waveform import make_waveforms
from .analysis import find_spot, fit


@dataclass(frozen=True)
class Verification:
    """Commanded and measured positions [um]."""

    lateral_command: np.ndarray  #: static grid, shape (N, 2)
    lateral_measured: np.ndarray
    axial_command: np.ndarray  #: tweezers held out of plane, shape (M,)
    axial_measured: np.ndarray
    axial_drift: np.ndarray  #: sideways error of each held tweezer, shape (M, 2)
    moving_command: np.ndarray  #: strobed diagonal climb, shape (K, 2); empty with no shutter
    moving_measured: np.ndarray

    @property
    def lateral_rms(self) -> float:
        """RMS error of the static grid [um]."""
        return _rms(self.lateral_measured - self.lateral_command)

    @property
    def axial_rms(self) -> float:
        """RMS focus error of the held tweezers [um]."""
        return float(np.sqrt(np.mean((self.axial_measured - self.axial_command) ** 2)))

    @property
    def axial_drift_rms(self) -> float:
        """RMS sideways error of the held tweezers [um]."""
        return _rms(self.axial_drift)

    @property
    def moving_rms(self) -> float:
        """RMS sideways error during the 3D move [um]; NaN if it was not measured."""
        return _rms(self.moving_measured - self.moving_command)


def verify(
    rig: Rig, config: AODLConfig, calibration: Calibration, frame: Calibration | None = None
) -> Verification:
    """Play ordinary waveforms made with ``calibration`` and measure the tweezers.

    ``frame`` supplies the camera coordinates. Pass a finished calibration here to judge a
    different one (for example ``Calibration()``, the uncalibrated device) on equal terms.
    """
    frame = frame or calibration
    pixel, z_r = rig.camera.pixel_size, config.rayleigh_range
    gated = rig.shutter is not None

    def locate(record, z, gate):
        rig.move(rig.z_stage, frame.focus_z + z)
        spot = find_spot(rig.image(record, gate if gated else None))
        size = float(np.sqrt(spot.radius[0] * spot.radius[1])) * pixel
        return frame.to_position(spot.column, spot.row, pixel), size

    reach = 0.3 * config.bandwidth * config.lateral_scale
    grid = np.array([(x, y) for x in (-reach, 0, reach) for y in (-reach, 0, reach)])
    lateral = []
    for x, y in grid:
        record = make_waveforms(hold((x, y, 0), 20), config, calibration)
        lateral.append(locate(record, 0.0, (5.0, 1.0))[0])

    heights, focus, drift = np.array([-3.0, -1.5, 1.5, 3.0]) * z_r, [], []
    for height in heights:
        # Fading is forced so that the test exercises every tone hand-over.
        record = make_waveforms(hold((0, 0, height), 160), config, calibration, fading=True)
        zs = height + np.linspace(-1.2, 1.2, 7) * z_r
        found = [locate(record, z, (0.0, 160.0)) for z in zs]
        size = np.array([f[1] for f in found])

        def beam(z, waist, z0):
            return waist * np.sqrt(1 + ((z - z0) / z_r) ** 2)

        focus.append(fit(beam, zs, size, (size.min(), zs[int(np.argmin(size))]))[0][1])
        drift.append(found[3][0])

    moving_command, moving = np.empty((0, 2)), np.empty((0, 2))
    if gated:
        side = 0.15 * config.bandwidth * config.lateral_scale
        path = line((-side, side, 0), (side, -side, 2 * z_r), 160.0)
        record = make_waveforms(path, config, calibration, fading=True)
        times = np.linspace(0, 160, 9)
        moving_command = path(times)[:2].T
        moving = np.array([locate(record, path(t)[2, 0], (t - 0.15, 0.3))[0] for t in times])
    return Verification(
        grid, np.array(lateral), heights, np.array(focus), np.array(drift), moving_command, moving
    )


def _rms(error: np.ndarray) -> float:
    return float(np.sqrt((error**2).sum(axis=1).mean())) if len(error) else float("nan")
