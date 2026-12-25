"""Turn a tweezer path into RF for the four deflectors.

The two steps are separate so the plan can be inspected before anything is played:

``plan(path, config)``   -> :class:`TonePlan` (which tones, when, how strong)
``TonePlan.render()``    -> :class:`Waveforms` (samples for the AWG)

:func:`make_waveforms` does both. The physics is derived in ``docs/theory.md``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calibration import Calibration
from .config import AXIS, CHANNELS, SIGN, AODLConfig
from .trajectory import Trajectory

_GRID_STEP = 0.005  # us; the path and its time integrals are tabulated on this grid

#: Fade shapes: progress through the crossfade against position in the fade zone, and slope.
TAPERS = {
    "linear": (lambda u: u, lambda u: np.ones_like(u)),
    "minjerk": (
        lambda u: u**3 * (10 - 15 * u + 6 * u**2),
        lambda u: 30 * u**2 * (1 - u) ** 2,
    ),
}


class RangeError(ValueError):
    """The requested motion does not fit in the RF band."""


@dataclass(frozen=True)
class Waveforms:
    """Sampled drive for ``Ax, Bx, Ay, By``, scaled to a full range of +/-1."""

    samples: np.ndarray  #: float32, shape (4, N)
    sample_rate: float  #: [MS/s]
    t0: float  #: path time at which sample 0 is emitted [us] (negative: before the move)
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        """Length of the record [us]."""
        return self.samples.shape[1] / self.sample_rate

    @property
    def time(self) -> np.ndarray:
        """Emission time of each sample, on the clock of the path [us]."""
        return self.t0 + np.arange(self.samples.shape[1]) / self.sample_rate

    def to_int16(self) -> np.ndarray:
        """Samples as int16, interleaved ``(N, 4)`` as multi-channel AWG cards expect."""
        return np.round(np.clip(self.samples.T, -1, 1) * 32767).astype("<i2")

    def save(self, path) -> Path:
        """Write ``.npz`` (float), ``.csv`` (text) or ``.bin`` (int16 + ``.json`` sidecar)."""
        path = Path(path)
        header = {
            "channels": list(CHANNELS),
            "sample_rate_MSps": self.sample_rate,
            "t0_us": self.t0,
            **self.meta,
        }
        if path.suffix == ".npz":
            np.savez_compressed(path, samples=self.samples, header=json.dumps(header))
        elif path.suffix == ".csv":
            table = np.column_stack([self.time, self.samples.T])
            np.savetxt(path, table, "%.7g", ",", header="t_us," + ",".join(CHANNELS), comments="")
        elif path.suffix == ".bin":
            self.to_int16().tofile(path)
            sidecar = {**header, "dtype": "int16 little-endian", "layout": "interleaved"}
            path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        else:
            raise ValueError("use a .npz, .csv or .bin file name")
        return path

    @classmethod
    def load(cls, path) -> Waveforms:
        """Read a ``.npz`` written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            samples = data["samples"]
        header.pop("channels")
        return cls(samples, header.pop("sample_rate_MSps"), header.pop("t0_us"), header)


@dataclass(frozen=True)
class TonePlan:
    """Tones of every channel as functions of path time.

    In reduced units each channel plays, for every ladder slot ``n``,

    ``f = f_c + r * (sign * Q / (2 K0) + G(t) + (n + xi) * spacing)``

    where ``Q`` is the lateral position, ``G`` the running integral of Z that makes the lens,
    ``r`` the calibrated velocity ratio and ``xi`` the ladder offset.
    """

    config: AODLConfig
    calibration: Calibration
    trajectory: Trajectory
    n_tones: tuple[int, int]  #: simultaneous tones on (A, B)
    spacing: float  #: ladder spacing [MHz]
    fading: bool  #: whether tones are cross-faded (fading-Shepard) or simply chirped
    eta: float  #: fraction of a ladder step spent fading
    taper: str
    offsets: tuple[float, ...]  #: ladder offset xi of each channel, in steps
    flatten: bool
    pad: float  #: RF played before and after the path [us]
    grid: np.ndarray  #: path time grid [us]
    lateral: np.ndarray  #: Q / (2 K0) for x, y on the grid [MHz]
    ladder: np.ndarray  #: G for x, y on the grid [MHz]
    lateral_phase: np.ndarray  #: integral of ``lateral`` [cycles]
    ladder_phase: np.ndarray  #: integral of ``ladder`` [cycles]
    warnings: tuple[str, ...] = ()

    def slots(self, channel: int) -> range:
        """Ladder slots that are ever audible on ``channel``."""
        n, xi = self.n_tones[channel % 2], self.offsets[channel]
        if not self.fading:
            first = round(-(n - 1) / 2 - xi + self._rest(channel))
            return range(first, first + n)
        g = self.ladder[AXIS[channel]] / self.spacing
        half = 0.5 * (n + self.eta)
        return range(int(np.ceil(-half - xi - g.max())), int(np.floor(half - xi - g.min())) + 1)

    def _rest(self, channel: int) -> float:
        # Without fading the offsets centre the whole excursion in the band.
        g = self.ladder[AXIS[channel]] / self.spacing
        return -0.5 * float(g.max() + g.min())

    def _at(self, table: np.ndarray, channel: int, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.grid, table[AXIS[channel]])

    def frequency(self, channel: int, slot: int, t) -> np.ndarray:
        """RF frequency of one tone [MHz] when it acts at the beam centre."""
        t = np.asarray(t, float)
        reduced = (
            SIGN[channel] * self._at(self.lateral, channel, t)
            + self._at(self.ladder, channel, t)
            + (slot + self.offsets[channel]) * self.spacing
        )
        return self.config.f_center + self.calibration.velocity_ratio[channel] * reduced

    def amplitude(self, channel: int, slot: int, t) -> np.ndarray:
        """Fade amplitude of one tone (0 to 1), before gain correction."""
        t = np.asarray(t, float)
        if not self.fading:
            return np.ones_like(t)
        position = np.abs(
            self._at(self.ladder, channel, t) / self.spacing + slot + self.offsets[channel]
        )
        n = self.n_tones[channel % 2]
        u = np.clip((position - 0.5 * (n - self.eta)) / self.eta, 0.0, 1.0)
        power = self._fade_power(channel)
        if power == 0:
            # An abrupt edge crossing the beam scatters light onto the neighbouring sites, so
            # ramp over two beats of the tones. The A tone it serves is still dark by then.
            step = np.abs(np.gradient(self.ladder[AXIS[channel]], self.grid)) / self.spacing
            width = np.minimum(2 * np.interp(t, self.grid, step) / self.spacing, 0.25 * self.eta)
            inside = 0.5 * (n + self.eta) - position
            ramp = np.clip(inside / np.maximum(width, 1e-9), 0.0, 1.0)
            return np.sin(0.5 * np.pi * ramp) ** 2
        return np.maximum(np.cos(0.5 * np.pi * TAPERS[self.taper][0](u)), 0.0) ** power

    def _fade_power(self, channel: int) -> float:
        # The A and B powers of an axis add to one, so the summed trap depth is constant:
        # one tweezer shares the fade, an array fades only the single-tone A channel.
        if max(self.n_tones) == 1:
            return 0.5
        return 1.0 if channel % 2 == 0 else 0.0

    def predicted_depth(self, t) -> np.ndarray:
        """Trap depth relative to a static tweezer.

        During a crossfade the two halves of the beam are at different fade stages because
        sound takes time to cross it: depth = 1 - kappa (w/v)^2 (theta_x'^2 + theta_y'^2).
        """
        t = np.asarray(t, float)
        if not self.fading:
            return np.ones_like(t)
        kappa = 1.0 if max(self.n_tones) == 1 else 0.5
        rate = np.zeros_like(t)
        for channel in (0, 2):
            axis = AXIS[channel]
            step = np.interp(t, self.grid, np.gradient(self.ladder[axis], self.grid))
            phase = self._at(self.ladder, channel, t) / self.spacing + self.offsets[channel]
            position = np.abs(phase - np.round(phase))  # single-tone ladder: fades at one half
            u = np.clip((position - 0.5 * (1 - self.eta)) / self.eta, 0.0, 0.5)
            fading = position > 0.5 * (1 - self.eta)
            slope = TAPERS[self.taper][1](u) * fading
            rate += (0.5 * np.pi * slope * step / (self.eta * self.spacing)) ** 2
        c = self.config
        return 1 - kappa * (c.beam_radius / c.sound_speed) ** 2 * rate

    def render(self, amplitude: float = 1.0) -> Waveforms:
        """Synthesise the AWG samples, scaled so that no channel exceeds ``amplitude``."""
        if not 0 < amplitude <= 1:
            raise ValueError("amplitude must be in (0, 1]")
        c, cal = self.config, self.calibration
        count = int(np.ceil((self.trajectory.duration + 2 * self.pad) * c.sample_rate))
        emitted = -self.pad + np.arange(count) / c.sample_rate
        out = np.zeros((4, count))
        for ch in range(4):
            # A sample emitted now acts at the beam centre tau/2 + delay later.
            t = emitted + 0.5 * c.fill_time + cal.delay[ch]
            shared = SIGN[ch] * self._at(self.lateral_phase, ch, t) + self._at(
                self.ladder_phase, ch, t
            )
            n = self.n_tones[ch % 2]
            for slot in self.slots(ch):
                offset = (slot + self.offsets[ch]) * self.spacing
                cycles = c.f_center * t + cal.velocity_ratio[ch] * (shared + offset * t)
                # Quadratic phases keep the crest factor of a multi-tone channel low.
                cycles = cycles + (slot * (slot - 1) / (2 * n) if n > 1 else 0.0)
                level = self.amplitude(ch, slot, t) * cal.gain_at(ch, self.frequency(ch, slot, t))
                out[ch] += level * np.cos(2 * np.pi * cycles)
        if self.flatten and self.fading:
            t = emitted + 0.5 * c.fill_time + cal.delay[0]
            depth = np.maximum(self.predicted_depth(t), 0.25)
            out[0] *= np.sqrt(depth.min() / depth)
        # Per-channel scaling is constant in time, so it does not disturb the trap.
        peak = np.abs(out).max(axis=1, keepdims=True)
        meta = {
            "config": c.to_dict(),
            "tone_spacing_MHz": self.spacing,
            "fading": self.fading,
            "eta": self.eta,
            "tone_level": [float(amplitude / p) for p in peak[:, 0]],
            "warnings": list(self.warnings),
        }
        return Waveforms(
            (amplitude * out / peak).astype(np.float32), c.sample_rate, -self.pad, meta
        )


def plan(
    path: Trajectory,
    config: AODLConfig | None = None,
    calibration: Calibration | None = None,
    *,
    array: int = 1,
    site_spacing: float | None = None,
    fading: bool | None = None,
    tone_spacing: float | None = None,
    eta: float = 0.25,
    taper: str = "linear",
    ladder_offset: float | None = None,
    flatten: bool = True,
) -> TonePlan:
    """Choose the tones that move one tweezer, or an ``array`` x ``array`` grid, along ``path``.

    Parameters
    ----------
    path
        Position of the tweezer (or array centre) in um against us.
    config, calibration
        The device, and the corrections measured for it. Default: the paper's, perfectly aligned.
    array, site_spacing
        Sites per side, and their separation [um] (required when ``array > 1``).
    fading
        ``None`` picks a plain chirp when it fits in the band and fading-Shepard otherwise.
    tone_spacing
        Ladder spacing [MHz] for a single tweezer. Default: the widest that fits.
    eta
        Fraction of each ladder step spent cross-fading, ``0 < eta <= 0.5``.
    taper
        ``"linear"`` (the paper's choice) or ``"minjerk"`` (use only with ``flatten``).
    ladder_offset
        Starting position on the x ladder, in steps. Default: chosen so that no pause at
        Z = 0 falls inside a fade.
    flatten
        Pre-compensate the predicted depth dip during fades on channel Ax.

    """
    config = config or AODLConfig()
    cal = calibration or Calibration()
    if array < 1:
        raise ValueError("array must be at least 1")
    if array > 1 and not (site_spacing and site_spacing > 0):
        raise ValueError("an array needs a positive site_spacing in um")
    if array > 1 and tone_spacing is not None:
        raise ValueError("site_spacing sets the tone spacing of an array; drop tone_spacing")
    if not 0 < eta <= 0.5:
        raise ValueError("eta must be in (0, 0.5]")
    if taper not in TAPERS:
        raise ValueError(f"unknown taper {taper!r}; choose from {sorted(TAPERS)}")

    k0, ratio = config.lateral_scale, np.asarray(cal.velocity_ratio)
    pad = 1.25 * config.fill_time + max(abs(d) for d in cal.delay)
    margin = pad + config.fill_time
    steps = int(np.ceil((path.duration + 2 * margin) / _GRID_STEP))
    grid = np.linspace(-margin, path.duration + margin, steps + 1)
    xyz = path(grid)

    # Both deflectors of an axis are chirped in proportion to their velocity ratio, which
    # cancels sideways drift. Z = (K_A^2 f_A' + K_B^2 f_B') / lambda then fixes the rate.
    lens = 1 / ratio[0::2] + 1 / ratio[1::2]
    ladder = _integrate(xyz[2], grid)[None] / (config.axial_scale * lens[:, None])
    lateral = xyz[:2] / (2 * k0)
    # Unequal ratios would also turn sideways velocity into a weak lens; cancel that too.
    skew = (1 / ratio[1::2] - 1 / ratio[0::2]) / lens
    ladder = ladder - skew[:, None] * (lateral - (path.start[:2] / (2 * k0))[:, None])

    budget = config.bandwidth / ratio.max()
    side = 2 * float(np.abs(lateral).max())
    span = float(np.ptp(ladder, axis=1).max())
    step = site_spacing / k0 if array > 1 else tone_spacing

    plain_width = side + span + (array - 1) * (step or 0.0)
    if fading is None:
        fading = plain_width > budget
    notes: list[str] = []
    if not fading:
        if plain_width > budget:
            raise RangeError(
                f"without fading this needs {plain_width:.1f} MHz of the {budget:.1f} MHz band"
            )
        step = step or budget
        rest = -0.5 * (ladder.max(axis=1) + ladder.min(axis=1)) / step
        odd = 0.5 * ((array - 1) % 2)
        offsets = tuple(float(rest[AXIS[ch]] + (odd if ch % 2 else 0.0)) for ch in range(4))
    else:
        widest = (budget - side) / (array + eta)
        if step is None:
            step = widest
        if step <= 0 or step > widest * (1 + 1e-9):
            raise RangeError(
                f"{array} fading tone(s) {step:.2f} MHz apart plus {side:.1f} MHz of sideways "
                f"travel need {(array + eta) * step + side:.1f} MHz; the band has {budget:.1f} MHz"
            )
        pauses = ladder[:, np.abs(xyz[2]) < 1e-9]
        xi, step, clear = _choose_ladder(
            pauses, step, eta, ladder_offset, free=array == 1 and tone_spacing is None
        )
        if not clear:
            notes.append("the tweezer rests at Z = 0 in the middle of a fade; expect a shadow")
        # B carries `array` tones; its window edge must coincide with the A crossfade.
        odd = 0.5 * ((array - 1) % 2)
        offsets = (xi, xi + odd, xi + 0.5, xi + 0.5 + odd)
        rate = float(np.abs(np.gradient(ladder, grid, axis=1)).max())
        fade = eta * step / rate if rate else np.inf
        if fade < 2 * config.fill_time:
            notes.append(
                f"fades last {fade:.1f} us, under twice the {config.fill_time:.1f} us aperture "
                "fill time; the trap depth will dip. Reduce |Z|, or raise eta or tone_spacing"
            )

    return TonePlan(
        config=config,
        calibration=cal,
        trajectory=path,
        n_tones=(1, array),
        spacing=float(step),
        fading=bool(fading),
        eta=eta,
        taper=taper,
        offsets=offsets,
        flatten=flatten,
        pad=pad,
        grid=grid,
        lateral=lateral,
        ladder=ladder,
        lateral_phase=np.stack([_integrate(row, grid) for row in lateral]),
        ladder_phase=np.stack([_integrate(row, grid) for row in ladder]),
        warnings=tuple(notes),
    )


def make_waveforms(
    path: Trajectory,
    config: AODLConfig | None = None,
    calibration: Calibration | None = None,
    *,
    amplitude: float = 1.0,
    **options,
) -> Waveforms:
    """Path in, AWG samples out. ``options`` are those of :func:`plan`."""
    return plan(path, config, calibration, **options).render(amplitude)


def from_frequencies(
    curves: Callable, duration: float, config: AODLConfig | None = None
) -> Waveforms:
    """Play one tone per channel, following four frequency curves you choose yourself.

    ``curves(t)`` takes times in us and returns the frequencies of ``Ax, Bx, Ay, By`` in MHz,
    each a number or an array like ``t``. They hold their end values before and after the move.
    This is the tool for experiments; :func:`make_waveforms` works out the curves for you.
    """
    config = config or AODLConfig()
    pad = 1.25 * config.fill_time
    count = int(np.ceil((duration + 2 * pad) * config.sample_rate))
    emitted = -pad + np.arange(count) / config.sample_rate
    acts = np.clip(emitted + 0.5 * config.fill_time, 0.0, duration)
    f = np.stack([np.broadcast_to(np.asarray(c, float), acts.shape) for c in curves(acts)])
    if f.shape[0] != 4:
        raise ValueError("curves(t) must return four frequencies: Ax, Bx, Ay, By")
    turns = np.stack([_integrate(row, emitted) for row in f])
    samples = np.cos(2 * np.pi * turns).astype(np.float32)
    return Waveforms(samples, config.sample_rate, -pad, {"config": config.to_dict()})


@dataclass(frozen=True)
class Tone:
    """One note for :func:`from_tones`. Each part is a number, or a function of time [us]."""

    frequency: Callable | float  #: [MHz]
    amplitude: Callable | float = 1.0
    phase: float = 0.0  #: at t = 0, in turns (1 is a full cycle)


def from_tones(
    channels: Sequence[Sequence[Tone]], duration: float, config: AODLConfig | None = None
) -> Waveforms:
    """Play any set of tones, each with its own frequency and loudness against time.

    ``channels`` lists the tones of ``Ax, Bx, Ay, By``. Like :func:`from_frequencies` this is a
    tool for experiments: nothing checks that the tones fit in the band or add up to a steady
    trap. Times are those at which a tone acts at the beam centre; before and after the move
    every tone holds its end values.
    """
    if len(channels) != 4:
        raise ValueError("channels must list the tones of Ax, Bx, Ay and By")
    config = config or AODLConfig()
    pad = 1.25 * config.fill_time
    count = int(np.ceil((duration + 2 * pad) * config.sample_rate))
    emitted = -pad + np.arange(count) / config.sample_rate
    moment = emitted + 0.5 * config.fill_time
    acts = np.clip(moment, 0.0, duration)

    def curve(value):
        value = value(acts) if callable(value) else value
        return np.broadcast_to(np.asarray(value, float), acts.shape)

    out = np.zeros((4, count))
    for ch, tones in enumerate(channels):
        for tone in tones:
            turns = _integrate(curve(tone.frequency), moment) + tone.phase
            out[ch] += curve(tone.amplitude) * np.cos(2 * np.pi * turns)
    peak = np.maximum(np.abs(out).max(axis=1, keepdims=True), 1e-12)
    meta = {"config": config.to_dict(), "tone_level": [float(1 / p) for p in peak[:, 0]]}
    return Waveforms((out / peak).astype(np.float32), config.sample_rate, -pad, meta)


def _integrate(y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Running trapezoid integral that is zero at t = 0."""
    total = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])
    return total - np.interp(0.0, t, total)


def _clearance(g: np.ndarray, step: float, xi: float) -> float:
    """Smallest distance, in ladder steps, from any pause to the centre of an x or y fade."""
    if not g.size:
        return 0.5
    x = np.abs((g[0] / step + xi) % 1.0 - 0.5)
    y = np.abs((g[1] / step + xi + 0.5) % 1.0 - 0.5)
    return float(min(x.min(), y.min()))


def _choose_ladder(
    pauses: np.ndarray, step: float, eta: float, xi: float | None, free: bool
) -> tuple[float, float, bool]:
    """Pick the ladder offset (and, if ``free``, a slightly smaller step) that avoids fades."""
    pauses = np.unique(np.round(pauses, 6), axis=1)
    candidates: Sequence[float] = np.arange(-0.5, 0.5, 0.0125) if xi is None else [xi]
    best = (-1.0, -0.25 if xi is None else xi, step)
    for shrink in np.arange(1.0, 0.7, -0.01) if free else [1.0]:
        for offset in candidates:
            margin = _clearance(pauses, step * shrink, offset)
            if margin > best[0] + 1e-9:
                best = (margin, float(offset), float(step * shrink))
        if best[0] >= 0.5 * eta + 0.02:
            break
    return best[1], best[2], best[0] >= 0.5 * eta - 1e-9
