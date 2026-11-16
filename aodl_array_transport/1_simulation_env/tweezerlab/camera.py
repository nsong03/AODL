"""The diagnostic camera that images the focal region.

What the instrument is
----------------------
A microscope relays one plane of the focal region onto a 12-bit sensor.  Which plane is
set by a motorised focus stage.  The sensor is gated: it integrates the light that
arrives between ``t_start`` and ``t_start + duration`` after the first RF sample and is
blind otherwise.  Every exposure is a separate shot of the same (exactly repeatable) RF
waveforms, so a stack of exposures at different planes or gate times is recorded shot
after shot.  A neutral-density filter of selectable optical density sits in front of the
sensor.

Signal chain of one exposure (the model)
----------------------------------------
1. **Irradiance.**  ``I(x, y, t)`` in the imaged plane, from
   :class:`~tweezerlab.simulator.Simulator`, in units of (input beam power) / m^2.
2. **Pixel and gate integration.**  The energy collected by pixel ``(j, i)`` is the
   integral of ``I`` over the pixel area and over the gate.  The area integral uses
   ``SUBSAMPLES`` mid-point samples per pixel and axis; the time integral is a mid-point
   average over ``max(MIN_INSTANTS, ceil(duration * INSTANT_RATE))`` equally spaced
   instants.
3. **Photo-electrons.**  ``mean electrons = sensitivity * 10**(-nd) * energy``, multiplied
   by one factor per exposure drawn from a normal distribution of relative width
   ``shot_jitter`` (pulse-to-pulse fluctuation of the laser).  The electron number is
   Poisson distributed around that mean (photon shot noise) and capped at ``full_well``.
4. **Read-out.**  Gaussian read noise of ``read_noise`` electrons rms is added, the result
   is divided by ``gain`` (electrons per count), the constant ``offset_level`` is added,
   and the value is rounded and clipped to ``[0, 2**adc_bits - 1]``.

Camera coordinates are metres in the object plane, with the origin at the centre of the
sensor; pixel ``i`` of a row is centred on ``x = (i - (n_x - 1) / 2) * pixel_pitch`` and
likewise for ``y``.  The magnification (hence ``pixel_pitch``) and the travel of the focus
stage are calibrated; where the sensor centre and the stage zero sit relative to the
optical axis and the focal plane is not (:class:`~tweezerlab.device.DeviceState`).

The noise model follows the usual photon-transfer description of a scientific CMOS/CCD
sensor (Janesick, *Photon Transfer*, SPIE Press 2007).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .device import DeviceState
from .optics import propagate_axis
from .simulator import Simulator

#: Mid-point samples per pixel and axis used for the area integral.
SUBSAMPLES = 2
#: Instants per second of gate used for the time integral, and their minimum number.
INSTANT_RATE = 6.4e6
MIN_INSTANTS = 8


@dataclass(frozen=True)
class CameraSpec:
    """Datasheet of the camera.  All of it is known to the user of the instrument."""

    n_x: int = 512
    n_y: int = 512
    pixel_pitch: float = 0.5e-6  # object-plane size of one pixel [m]
    adc_bits: int = 12
    gain: float = 4.0  # electrons per count
    offset_level: float = 100.0  # counts added by the read-out electronics
    read_noise: float = 6.0  # electrons rms
    full_well: float = 16000.0  # electrons
    #: Photo-electrons per unit of (input beam power x second) reaching a pixel at nd = 0.
    sensitivity: float = 6.0e17
    shot_jitter: float = 0.003  # relative rms pulse-to-pulse fluctuation
    nd_values: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    gate_min: float = 0.5e-6  # shortest gate [s]
    gate_max: float = 20.0e-6  # longest gate [s]
    z_range: float = 40.0e-6  # focus stage travel: |z_stage| <= z_range [m]

    @property
    def max_count(self) -> int:
        return (1 << self.adc_bits) - 1

    def axis(self, n: int) -> np.ndarray:
        """Pixel-centre coordinates of an axis with ``n`` pixels [m] (camera frame)."""
        return (np.arange(n, dtype=np.float64) - 0.5 * (n - 1)) * self.pixel_pitch

    def to_public(self) -> dict:
        out = asdict(self)
        out["nd_values"] = list(self.nd_values)
        return out


def n_instants(duration: float) -> int:
    """Number of instants used to integrate a gate of the given length."""
    return max(MIN_INSTANTS, int(math.ceil(float(duration) * INSTANT_RATE - 1e-9)))


def _binned_axis(
    pupil: np.ndarray,
    sim: Simulator,
    centres: np.ndarray,
    pitch: float,
    z: float,
) -> np.ndarray:
    """Per-instant line integral of one transverse factor over each pixel; shape ``(K, n)``."""
    step = pitch / SUBSAMPLES
    sub = (np.arange(SUBSAMPLES, dtype=np.float64) - 0.5 * (SUBSAMPLES - 1)) * step
    coords = (centres[:, None] + sub[None, :]).ravel()
    amp = propagate_axis(pupil, sim.u, coords, np.array([z]), sim.config)[:, 0, :]
    power = (amp.real**2 + amp.imag**2).reshape(amp.shape[0], centres.size, SUBSAMPLES)
    return power.sum(axis=2) * step


def collected_energy(
    sim: Simulator,
    device: DeviceState,
    camera: CameraSpec,
    z_stage: float,
    t_start: float,
    duration: float,
    roi: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Noise-free energy per pixel of one exposure, in units of (input power) x second.

    ``roi = (ix0, iy0, nx, ny)`` restricts the read-out to a rectangle of pixels; the
    result has shape ``(ny, nx)``.  Steps 1 and 2 of the module docstring.
    """
    ix0, iy0, nx, ny = (0, 0, camera.n_x, camera.n_y) if roi is None else roi
    x_cam = camera.axis(camera.n_x)[ix0 : ix0 + nx]
    y_cam = camera.axis(camera.n_y)[iy0 : iy0 + ny]
    x_true = x_cam + device.camera_offset[0]
    y_true = y_cam + device.camera_offset[1]
    z_true = float(z_stage) + device.stage_offset
    k = n_instants(duration)
    times = float(t_start) + float(duration) * ((np.arange(k, dtype=np.float64) + 0.5) / k)
    px, py = sim.pupil(times)
    ax = _binned_axis(px, sim, x_true, camera.pixel_pitch, z_true)  # (K, nx)
    ay = _binned_axis(py, sim, y_true, camera.pixel_pitch, z_true)  # (K, ny)
    return (ay.T @ ax) * (float(duration) / k)


def digitize(
    energy: np.ndarray, camera: CameraSpec, nd: float, rng: np.random.Generator
) -> np.ndarray:
    """Turn collected energy into sensor counts (``uint16``).  Steps 3 and 4."""
    mean = camera.sensitivity * 10.0 ** (-float(nd)) * np.asarray(energy, dtype=np.float64)
    mean = mean * max(1.0 + camera.shot_jitter * rng.standard_normal(), 0.0)
    electrons = rng.poisson(np.minimum(mean, 1.0e12)).astype(np.float64)
    electrons = np.minimum(electrons, camera.full_well)
    electrons = electrons + camera.read_noise * rng.standard_normal(electrons.shape)
    counts = np.rint(electrons / camera.gain + camera.offset_level)
    return np.clip(counts, 0, camera.max_count).astype(np.uint16)


__all__ = [
    "INSTANT_RATE",
    "MIN_INSTANTS",
    "SUBSAMPLES",
    "CameraSpec",
    "collected_energy",
    "digitize",
    "n_instants",
]
