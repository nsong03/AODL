"""The four measurements. Each one takes a :class:`Rig` and returns numbers plus raw data.

Every function sees only camera images and stage readings, so the same code runs on the
simulated bench and on a real one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import AXIS, CHANNELS, SIGN, AODLConfig
from ..hardware.interfaces import Rig
from .analysis import (
    CalibrationError,
    PeakScan,
    Spot,
    aperture_power,
    box_power,
    find_spot,
    fit,
    scan_peak,
)
from .stimuli import pulses, steady_tones

__all__ = [
    "CalibrationError",
    "center_apertures",
    "find_focus",
    "measure_timing",
    "scan_tones",
]

AT_REST = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class FocusResult:
    """Focal plane found by scanning the camera."""

    z: np.ndarray  #: stage positions [um]
    radius: np.ndarray  #: 1/e^2 radii on (column, row) [um], shape (N, 2)
    focus: tuple[float, float]  #: focus seen in each direction [um]
    sigma: float  #: uncertainty of the mean focus [um]
    waist: tuple[float, float]  #: smallest radius [um]
    spot: Spot  #: undeflected tweezer at focus

    @property
    def z0(self) -> float:
        """Mean focal plane [um]."""
        return 0.5 * (self.focus[0] + self.focus[1])


def find_focus(rig: Rig, config: AODLConfig, search: float | None = None) -> FocusResult:
    """Step 1. Scan the camera through focus with all channels at the band centre."""
    record = steady_tones(config, AT_REST)
    gate = _steady_gate(rig)
    z_r = config.rayleigh_range
    lo, hi = rig.z_stage.limits
    start = float(np.clip(rig.z_stage.position, lo, hi))
    reach = 6 * z_r if search is None else search

    def radii(positions):
        out, spots = [], []
        for z in positions:
            rig.move(rig.z_stage, z)
            spots.append(find_spot(rig.image(record, gate)))
            out.append(np.multiply(spots[-1].radius, rig.camera.pixel_size))
        return np.array(out), spots

    coarse = np.linspace(max(start - reach, lo), min(start + reach, hi), 13)
    r_coarse, _ = radii(coarse)
    size = np.hypot(r_coarse[:, 0], r_coarse[:, 1])
    guess = float(coarse[int(np.argmin(size))])
    fine = np.linspace(max(guess - 2 * z_r, lo), min(guess + 2 * z_r, hi), 13)
    r_fine, _ = radii(fine)

    def beam(z, waist, z0, length):
        return waist * np.sqrt(1 + ((z - z0) / length) ** 2)

    fits = [fit(beam, fine, r_fine[:, k], (r_fine[:, k].min(), guess, z_r)) for k in (0, 1)]
    focus = tuple(float(f[0][1]) for f in fits)
    if not all(fine[0] < f < fine[-1] for f in focus):
        raise CalibrationError("no focus within reach of the z stage; move the camera closer")
    _, spots = radii([0.5 * (focus[0] + focus[1])])
    return FocusResult(
        np.concatenate([coarse, fine]),
        np.concatenate([r_coarse, r_fine]),
        focus,
        0.5 * float(np.hypot(fits[0][1][1], fits[1][1][1])),
        tuple(abs(float(f[0][0])) for f in fits),
        spots[0],
    )


@dataclass(frozen=True)
class ApertureScan:
    """Diffracted power while one crystal is carried across the beam."""

    label: str
    position: np.ndarray  #: [um]
    power: np.ndarray
    center: float
    sigma: float
    fitted: tuple[float, ...]


def center_apertures(rig: Rig, config: AODLConfig, spot: Spot) -> list[ApertureScan]:
    """Step 2 (optional). Centre each AOD pair on the beam with its XY stage.

    The power against stage position is a plateau bounded by the crystal edges; its midpoint
    is the centre. The stages are left there. On any failure they return to where they were.
    """
    record, gate = steady_tones(config, AT_REST), _steady_gate(rig)
    half = _box(rig, config, 8)
    scans: list[ApertureScan] = []
    # The second pair goes first: it limits the light least once the first is centred.
    for name, stages in (("B", rig.stage_b), ("A", rig.stage_a)):
        if stages is None:
            continue
        for axis, stage in enumerate(stages):
            before = stage.position
            reach = 0.5 * config.aperture + 1.5 * config.beam_radius
            lo, hi = max(stage.limits[0], -reach), min(stage.limits[1], reach)
            try:
                x = np.linspace(lo, hi, 25)
                y = []
                for position in x:
                    rig.move(stage, position)
                    y.append(box_power(rig.image(record, gate), spot.column, spot.row, half))
                y = np.array(y)
                if y[0] > 0.8 * y.max() and y[-1] > 0.8 * y.max():
                    raise CalibrationError(
                        f"stage {name}{'xy'[axis]} cannot reach the edges of the crystal"
                    )
                guess = (y.max(), 0.0, 0.5 * config.aperture, 0.5 * config.beam_radius)
                best, error = fit(aperture_power, x, y, guess)
                rig.move(stage, float(best[1]))
            except Exception:
                rig.move(stage, before)
                raise
            label = f"pair {name}, {'xy'[axis]}"
            scans.append(ApertureScan(label, x, y, float(best[1]), float(error[1]), tuple(best)))
    return scans


@dataclass(frozen=True)
class ToneScan:
    """Spot position and power while one channel is stepped across the band."""

    detuning: np.ndarray  #: [MHz], shape (N,)
    position: np.ndarray  #: (column, row) [um], shape (4, N, 2)
    power: np.ndarray  #: shape (4, N)
    slope: np.ndarray  #: [um/MHz] on (column, row), shape (4, 2)
    slope_sigma: np.ndarray  #: shape (4,)
    velocity_ratio: tuple[float, ...] = field(default=())
    velocity_ratio_sigma: tuple[float, ...] = field(default=())
    axes: tuple = field(default=())  #: unit vectors of +x and +y on the sensor
    origin: tuple[float, float] = (0.0, 0.0)  #: undeflected spot [px]
    gain_freq: tuple[float, ...] = field(default=())
    gain: tuple[tuple[float, ...], ...] = field(default=())


def scan_tones(rig: Rig, config: AODLConfig, points: int = 9) -> ToneScan:
    """Step 3. Measure how far each channel moves the tweezer per MHz, and how brightly.

    The displacement per MHz is K = lambda F / v_eff. Because the lens strength of a chirp is
    K^2 / lambda, this single static measurement fixes the axial scale as well.
    """
    gate, half = _steady_gate(rig), _box(rig, config, 5)
    detuning = np.linspace(-0.425, 0.425, points) * config.bandwidth
    position, power = np.empty((4, points, 2)), np.empty((4, points))
    for ch in range(4):
        for i, df in enumerate(detuning):
            tones = [df if k == ch else 0.0 for k in range(4)]
            image = rig.image(steady_tones(config, tones), gate)
            spot = find_spot(image)
            position[ch, i] = spot.column, spot.row
            power[ch, i] = box_power(image, spot.column, spot.row, half)
    origin = position[:, points // 2].mean(axis=0) if points % 2 else position.mean(axis=(0, 1))
    position = position * rig.camera.pixel_size

    slope, sigma = np.empty((4, 2)), np.empty(4)
    for ch in range(4):
        line, cov = np.polyfit(detuning, position[ch], 1, cov=True)
        slope[ch], sigma[ch] = line[0], np.sqrt(cov[0, 0].max())
    size = np.linalg.norm(slope, axis=1)
    toward = slope * np.array(SIGN)[:, None] / size[:, None]
    for a, b in ((0, 1), (2, 3)):
        if toward[a] @ toward[b] < 0.9:
            raise CalibrationError(
                f"{CHANNELS[a]} and {CHANNELS[b]} do not deflect in opposite directions along one "
                "axis; check the RF wiring and the diffraction orders"
            )
    axes = [toward[k] + toward[k + 1] for k in (0, 2)]
    axes = [u / np.linalg.norm(u) for u in axes]
    if abs(axes[0] @ axes[1]) > 0.2:
        raise CalibrationError("the x and y pairs do not deflect at right angles")

    ratio = config.lateral_scale / size
    if np.abs(ratio - 1).max() > 0.2:
        raise CalibrationError(
            f"displacements of {np.round(size, 1)} um/MHz are far from the expected "
            f"{config.lateral_scale:.1f}; check focal_length, sound_speed and pixel_size"
        )
    table = np.linspace(-0.5, 0.5, 11) * config.bandwidth
    gain = []
    for ch in range(4):
        level = np.polyval(np.polyfit(detuning, power[ch], 2), table)
        level = np.maximum(level, 0.05 * power[ch].max())
        gain.append(tuple(float(g) for g in np.sqrt(level.min() / level)))
    return ToneScan(
        detuning=detuning,
        position=position,
        power=power,
        slope=slope,
        slope_sigma=sigma,
        velocity_ratio=tuple(float(r) for r in ratio),
        velocity_ratio_sigma=tuple(float(s) for s in ratio * sigma / size),
        axes=tuple(tuple(float(c) for c in u) for u in axes),
        origin=(float(origin[0]), float(origin[1])),
        gain_freq=tuple(float(f) for f in config.f_center + table),
        gain=tuple(gain),
    )


@dataclass(frozen=True)
class TimingResult:
    """Delays found from pulses of sound meeting in the beam."""

    delay: tuple[float, ...]  #: Ax, Bx, Ay, By [us]
    sigma: tuple[float, ...]
    common_known: bool
    scans: dict[str, PeakScan]


def measure_timing(rig: Rig, config: AODLConfig, spot: Spot, *, reach: float = 6.0) -> TimingResult:
    """Step 4. Measure the delay of every channel with pulses of sound.

    a. Pulse Ax and Bx. The two pulses always meet somewhere; the tweezer is brightest when
       they meet at the centre of the beam, which happens when their delays are equalised.
    b. The same for Ay and By.
    c. Pulse both pairs. The tweezer is brightest when x and y are bright simultaneously.
    d. With a shutter, slide the gate over the flash to time it against the AWG trigger.
       Without one, the delay common to all four channels stays unknown.
    """
    half = _box(rig, config, 10)
    scans: dict[str, PeakScan] = {}

    def brightness(centers, fwhm, gate=None):
        image = rig.image(pulses(config, centers, fwhm), gate)
        return box_power(image, spot.column, spot.row, half)

    def within_pair(axis):
        def measure(shift):  # A early and B late by half of `shift` each
            centers: list[float | None] = [None] * 4
            centers[2 * axis], centers[2 * axis + 1] = -shift / 2, shift / 2
            return brightness(centers, 1.0)

        return measure

    for axis in (0, 1):
        name = f"{CHANNELS[2 * axis + 1]} - {CHANNELS[2 * axis]}"
        scans[name] = scan_peak(within_pair(axis), -reach, reach, 0.5)
    # B lags A by `lag`, so advancing B by the same amount restores the overlap.
    lag = [-scans["Bx - Ax"].center, -scans["By - Ay"].center]

    def synchronised(x_time, y_time):
        times = (x_time, y_time)
        return [times[AXIS[ch]] - SIGN[ch] * lag[AXIS[ch]] / 2 for ch in range(4)]

    scans["y - x"] = scan_peak(
        lambda s: brightness(synchronised(-s / 2, s / 2), 2.0), -reach, reach, 0.4
    )
    between = -scans["y - x"].center

    common, common_sigma = 0.0, 0.0
    if rig.shutter is not None:
        width = 0.3
        flash = synchronised(between / 2, -between / 2)
        scans["common"] = scan_peak(
            lambda t: brightness(flash, 2.0, (t - width / 2, width)), -reach, reach, 0.4
        )
        common, common_sigma = scans["common"].center, scans["common"].sigma

    mean = (common - between / 2, common + between / 2)
    delay = [mean[AXIS[ch]] + SIGN[ch] * lag[AXIS[ch]] / 2 for ch in range(4)]
    sigma = [
        float(
            np.hypot(
                common_sigma,
                0.5 * np.hypot(scans["y - x"].sigma, scans[("Bx - Ax", "By - Ay")[AXIS[ch]]].sigma),
            )
        )
        for ch in range(4)
    ]
    return TimingResult(
        tuple(float(d) for d in delay), tuple(sigma), rig.shutter is not None, scans
    )


def _steady_gate(rig: Rig) -> tuple[float, float] | None:
    return (5.0, 1.0) if rig.shutter is not None else None


def _box(rig: Rig, config: AODLConfig, waists: float) -> int:
    return max(12, int(np.ceil(waists * config.waist / rig.camera.pixel_size)))
