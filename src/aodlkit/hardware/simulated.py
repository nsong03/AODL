"""A simulated bench with hidden misalignments.

The simulation starts from the **sampled RF** that an AWG would output, exactly as real
hardware does. It knows nothing about tones, paths or calibrations: each record is
demodulated, launched as sound across each aperture, and the light in the pupil is
propagated to the camera plane by a Fourier integral.

Intermodulation between tones is included when ``HiddenErrors.saturation`` is set. Not
modelled: polarisation, lens aberrations, and roll of one AOD pair about the optical axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.ndimage import map_coordinates
from scipy.special import j1

from ..config import AXIS, SIGN, AODLConfig
from ..waveform import Waveforms
from .interfaces import Rig

_PUPIL_POINTS = 640
_CELL = 0.05  # us; exposures are divided into cells this long to find when there is light
_GATED_CELL = 0.01  # us; short gates resolve the beat between cross-fading tones
_MAX_SAMPLES = 400  # moments of light rendered per frame


@dataclass(frozen=True)
class HiddenErrors:
    """What is wrong with the simulated bench. Calibration code must never read this."""

    delay: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  #: Ax Bx Ay By [us]
    magnification: tuple[float, float] = (1.0, 1.0)  #: relay |M| seen by x and by y
    offset_a: tuple[float, float] = (0.0, 0.0)  #: first pair, off the beam axis [um]
    offset_b: tuple[float, float] = (0.0, 0.0)  #: second pair, off the beam axis [um]
    sound_speed: float = 1.0  #: true / nominal
    focal_length: float = 1.0  #: true / nominal
    camera_angle: float = 0.0  #: [rad]
    camera_shift: tuple[float, float] = (0.0, 0.0)  #: [um]
    focus_z: float = 0.0  #: focal plane on the z stage [um]
    rolloff: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    """Fraction of diffracted power lost at the band edges."""
    saturation: float = 0.0
    """Phase modulation at full RF scale [rad]. Zero is an ideal, linear deflector; at 1.84 a
    single tone diffracts as much as it can. Tones sharing a crystal then mix."""

    @classmethod
    def random(cls, seed: int | None = None) -> HiddenErrors:
        """Errors of the size expected after careful hand alignment."""
        r = np.random.default_rng(seed)

        def pick(limit, n):
            return tuple(float(v) for v in r.uniform(-limit, limit, n))

        return cls(
            delay=pick(1.5, 4),
            magnification=tuple(1 + m for m in pick(0.03, 2)),
            offset_a=pick(800, 2),
            offset_b=pick(800, 2),
            sound_speed=1 + pick(0.01, 1)[0],
            focal_length=1 + pick(0.01, 1)[0],
            camera_angle=pick(0.03, 1)[0],
            camera_shift=pick(150, 2),
            focus_z=pick(3000, 1)[0],
            rolloff=tuple(float(v) for v in r.uniform(0.05, 0.4, 4)),
        )

    def equivalent_delay(self, config: AODLConfig, stage_a=(0.0, 0.0), stage_b=(0.0, 0.0)):
        """Delay a perfect calibration should report, given the stage positions [us].

        Sideways offsets of a crystal along its sound axis act as delays; so does any error
        in the assumed sound speed, through the half-aperture transit.
        """
        v = config.sound_speed * self.sound_speed
        transit = 0.5 * config.aperture / v - 0.5 * config.fill_time
        out = []
        for ch in range(4):
            mount, stage = (self.offset_a, stage_a) if ch % 2 == 0 else (self.offset_b, stage_b)
            shift = mount[AXIS[ch]] + stage[AXIS[ch]]
            out.append(self.delay[ch] + transit - SIGN[ch] * shift / v)
        return tuple(out)

    def equivalent_velocity_ratio(self) -> tuple[float, ...]:
        """Velocity ratios a perfect calibration should report."""
        base = self.sound_speed / self.focal_length
        mx, my = self.magnification
        return (base, base * mx, base, base * my)


class SimStage:
    """An ideal motorised axis."""

    def __init__(self, travel: float, position: float = 0.0) -> None:
        self.limits = (-travel, travel)
        self.position = position

    def move_to(self, position: float) -> None:
        """Move instantly."""
        self.position = float(position)


class SimAWG:
    """Remembers the record that is playing."""

    def __init__(self) -> None:
        self.record: Waveforms | None = None

    def play(self, waveforms: Waveforms) -> None:
        """Start replaying ``waveforms``."""
        if np.abs(waveforms.samples).max() > 1:
            raise ValueError("samples exceed the AWG range of +/-1")
        self.record = waveforms


class SimShutter:
    """An ideal optical gate."""

    def __init__(self) -> None:
        self.window: tuple[float, float] | None = None

    def gate(self, start: float, width: float) -> None:
        """Pass light for ``width`` us, ``start`` us after sample 0."""
        self.window = (float(start), float(width))

    def open(self) -> None:
        """Pass light all the time."""
        self.window = None


class SimCamera:
    """Renders what the sensor would see, with shot noise, read noise and saturation."""

    pixel_size = 3.45
    full_scale = 1023.0
    #: Peak counts per us of light from a steady, focused, centred tweezer.
    brightness = 5.0
    exposure_limits = (40.0, 2_000_000.0)

    def __init__(self, bench: _Bench, shape=(1080, 1440), noise=True, seed=None) -> None:
        self.exposure = 1000.0
        self.shape = shape
        self._bench = bench
        self._noise = noise
        self._rng = np.random.default_rng(seed)

    def grab(self) -> np.ndarray:
        """Expose one frame."""
        rows, cols, light = self._bench.light(self.shape, self.pixel_size)
        light = self.brightness * self.exposure * light
        frame = np.zeros(self.shape, np.float32)
        if self._noise:
            electrons = 10.0  # per count
            frame += 20.0 + 1.5 * self._rng.standard_normal(self.shape, np.float32)
            light = self._rng.poisson(light * electrons) / electrons
        frame[rows, cols] += light
        return np.clip(np.round(frame), 0, self.full_scale)


class _Bench:
    """The optics between the simulated instruments."""

    def __init__(self, config, errors, awg, shutter, z_stage, stage_a, stage_b, seed) -> None:
        self.config, self.errors = config, errors
        self.awg, self.shutter, self.z_stage = awg, shutter, z_stage
        self.stages = (stage_a, stage_b)
        self._rng = np.random.default_rng(seed)
        self._cache: tuple[Waveforms | None, np.ndarray | None] = (None, None)

    def _envelopes(self) -> np.ndarray:
        """Complex drive envelope of the loaded record, relative to the band centre."""
        record = self.awg.record
        if record is None:
            raise RuntimeError("nothing is playing")
        if self._cache[0] is not record:
            count = record.samples.shape[1]
            size = next_fast_len(count + 4096)
            spectrum = fft(record.samples, size, axis=1, workers=4)
            freq = np.arange(size) * record.sample_rate / size
            f0 = self.config.f_center
            detuning = np.clip((freq - f0) / (0.5 * self.config.bandwidth), -1.5, 1.5)
            # Reading between samples in a straight line dims a tone by sinc^2; undo that here.
            brighten = 1 / np.sinc((freq - f0) / record.sample_rate) ** 2
            for ch in range(4):
                response = np.sqrt(1 - self.errors.rolloff[ch] * detuning**2)
                spectrum[ch] *= np.where(freq < record.sample_rate / 2, 2 * response * brighten, 0)
            t = np.arange(count) / record.sample_rate
            z = ifft(spectrum, axis=1, workers=4)[:, :count] * np.exp(-2j * np.pi * f0 * t)
            if self.errors.saturation:
                # A thin phase grating diffracts J1(depth), not depth, into the first order.
                depth = np.maximum(self.errors.saturation * np.abs(z), 1e-9)
                z *= 2 * j1(depth) / depth
            # First-order light picks up the conjugate of the acoustic phase.
            self._cache = (record, np.conj(z).astype(np.complex64))
        return self._cache[1]

    def _lit_moments(self, start: float, width: float) -> tuple[np.ndarray, float]:
        """Random moments spread evenly over the lit part of an exposure, and their weight."""
        cell = _GATED_CELL if width <= 4 else _CELL
        count = max(24, int(np.ceil(width / cell)))
        cell = width / count
        t = start + cell * (np.arange(count) + 0.5)
        level = [np.abs(self.pupil(axis, t, points=48)[1]).max(axis=1) for axis in (0, 1)]
        lit = np.flatnonzero(level[0] * level[1] > 1e-3)
        n = min(lit.size, _MAX_SAMPLES)
        if not n:
            return lit, 0.0
        # Randomising within equal strata averages the MHz beat notes between tones.
        pick = lit[((np.arange(n) + self._rng.random(n)) * lit.size / n).astype(int)]
        return start + cell * (pick + self._rng.random(n)), cell * lit.size / n

    def pupil(self, axis: int, t: np.ndarray, points: int = _PUPIL_POINTS):
        """Pupil coordinate and field along ``axis`` at times ``t`` after sample 0."""
        c, e = self.config, self.errors
        env, rate = self._envelopes(), self.awg.record.sample_rate
        v, half = c.sound_speed * e.sound_speed, 0.5 * c.aperture
        q = np.linspace(-1.1 * half, 1.1 * half, points)
        field = np.repeat(np.exp(-((q / c.beam_radius) ** 2))[None], t.size, 0).astype(complex)
        for pair in range(2):
            ch = 2 * axis + pair
            mount = (e.offset_a, e.offset_b)[pair][axis]
            stage = self.stages[pair][axis].position if self.stages[pair] else 0.0
            local = (q / e.magnification[axis] if pair else q) - mount - stage
            travelled = half + SIGN[ch] * local  # distance from the transducer
            index = (t[:, None] - e.delay[ch] - travelled / v) * rate
            field *= _lookup(env[ch], index) * (np.abs(local) < half)
        return q, field

    def light(self, shape, pixel) -> tuple[slice, slice, np.ndarray]:
        """Lit rows and columns of the sensor, and the mean light there.

        The unit is the peak of a steady, focused, centred tweezer.
        """
        dark = (slice(0), slice(0), np.zeros((0, 0)))
        record, c, e = self.awg.record, self.config, self.errors
        if record is None:
            return dark
        window = self.shutter.window if self.shutter else None
        start, width = window or (0.0, record.duration + c.fill_time)
        t, time_each = self._lit_moments(start, width)
        if not t.size:
            return dark
        period = max(100.0, record.duration + 2 * c.fill_time)

        focal = c.focal_length * e.focal_length
        z = self.z_stage.position - e.focus_z
        reach = 0.5 * pixel * np.hypot(*shape) + max(map(abs, e.camera_shift))
        profiles = []
        for axis in (0, 1):
            q, field = self.pupil(axis, t)
            lens = np.exp(1j * np.pi * z * q**2 / (c.wavelength * focal**2))
            norm = np.exp(-((q / c.beam_radius) ** 2)).sum()
            # The final lens takes a Fourier transform. Zero padding sets the step on the camera.
            extent = c.wavelength * focal / (q[1] - q[0])
            size = next_fast_len(int(np.ceil(extent / min(pixel, 0.25 * c.waist))))
            step = extent / size
            edge = min(int(np.ceil(reach / step)), (size - 1) // 2)
            axis_um = step * np.arange(-edge, edge + 1)
            amplitude = fft((field * lens).astype(np.complex64), size, axis=1, workers=4)
            profiles.append(np.abs(amplitude[:, np.arange(-edge, edge + 1)] / norm) ** 2)

        lit = [_bright(p.sum(0)) for p in profiles]
        if None in lit:
            return dark
        (x0, x1), (y0, y1) = lit
        patch = profiles[1][:, y0:y1].T @ profiles[0][:, x0:x1] * (time_each / period)

        # Resample the lit patch onto the rotated, shifted sensor.
        cos, sin = np.cos(e.camera_angle), np.sin(e.camera_angle)
        corners = np.array([[axis_um[i], axis_um[j]] for i in (x0, x1 - 1) for j in (y0, y1 - 1)])
        col = (corners @ [cos, -sin] + e.camera_shift[0]) / pixel + 0.5 * shape[1]
        row = (corners @ [sin, cos] + e.camera_shift[1]) / pixel + 0.5 * shape[0]
        c0, c1 = np.clip([np.floor(col.min()), np.ceil(col.max()) + 1], 0, shape[1]).astype(int)
        r0, r1 = np.clip([np.floor(row.min()), np.ceil(row.max()) + 1], 0, shape[0]).astype(int)
        if c0 == c1 or r0 == r1:
            return dark
        u = (np.arange(c0, c1) - 0.5 * shape[1]) * pixel - e.camera_shift[0]
        w = ((np.arange(r0, r1) - 0.5 * shape[0]) * pixel - e.camera_shift[1])[:, None]
        at = [
            (cos * w - sin * u) / step + edge - y0,
            (cos * u + sin * w) / step + edge - x0,
        ]
        lit_patch = np.maximum(map_coordinates(patch, at, order=3), 0)
        return slice(r0, r1), slice(c0, c1), lit_patch


def _lookup(signal: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Linear interpolation of ``signal``; silence outside the record."""
    i = np.floor(index).astype(np.int64)
    inside = (i >= 0) & (i < signal.size - 1)
    i = np.where(inside, i, 0)
    frac = (index - i).astype(np.float32)
    return np.where(inside, signal[i] * (1 - frac) + signal[i + 1] * frac, 0)


def _bright(profile: np.ndarray, floor: float = 1e-5) -> tuple[int, int] | None:
    hit = np.flatnonzero(profile > max(floor * profile.max(), 1e-12))
    if not hit.size:
        return None
    return max(int(hit[0]) - 3, 0), min(int(hit[-1]) + 4, profile.size)


def simulated_rig(
    config: AODLConfig | None = None,
    errors: HiddenErrors | None = None,
    *,
    seed: int | None = 0,
    noise: bool = True,
    shutter: bool = True,
    stages: bool = True,
    sensor: tuple[int, int] = (1080, 1440),
) -> Rig:
    """A complete simulated bench. By default its errors are random (``seed``).

    ``shutter=False`` and ``stages=False`` remove the optional equipment.
    """
    config = config or AODLConfig.camera_bench()
    errors = HiddenErrors.random(seed) if errors is None else errors
    awg, gate, z_stage = SimAWG(), SimShutter() if shutter else None, SimStage(24_500.0)
    stage_a = (SimStage(6500.0), SimStage(6500.0)) if stages else None
    stage_b = (SimStage(6500.0), SimStage(6500.0)) if stages else None
    bench = _Bench(config, errors, awg, gate, z_stage, stage_a, stage_b, seed)
    camera = SimCamera(bench, sensor, noise, seed)
    return Rig(awg, camera, z_stage, gate, stage_a, stage_b)
