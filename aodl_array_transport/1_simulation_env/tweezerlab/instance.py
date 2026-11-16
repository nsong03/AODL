"""One experimental session: a motion request, one physical unit, a camera and budgets.

An :class:`Instance` is "the apparatus" for one transport request.  It owns

* the public part -- datasheet, camera specification, the :class:`~tweezerlab.motion.
  MotionRequest` and the budgets -- which :meth:`Instance.public_info` hands out, and
* the private part -- the :class:`~tweezerlab.device.DeviceState` of the unit actually
  installed, the camera noise stream and the log of everything that was requested --
  which never leaves the process that created the instance.

THE ONE RULE.  A solver only ever learns about the installed unit through
:meth:`Instance.probe`: it plays RF waveforms of its choice and receives camera frames.
The frames are the counts a real sensor would report (finite pixels, gate integration,
photon shot noise, read noise, 12-bit saturation).  No method returns a property of the
unit directly.

Budgets are enforced here, in the environment: a request that would exceed one raises
:class:`BudgetExceeded`, consumes nothing and is counted in ``log["over_budget"]``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import device as _device
from .camera import CameraSpec, collected_energy, digitize
from .config import CHANNELS, GEOMETRY, SystemConfig, default_config
from .device import DeviceState
from .motion import MotionRequest
from .rf import RFDrive
from .simulator import Simulator


class ContractError(ValueError):
    """A request does not have the documented form."""


class BudgetExceeded(RuntimeError):
    """A request would exceed one of the session budgets."""


@dataclass(frozen=True)
class Budget:
    """Session budgets.  See :meth:`Instance.probe`."""

    max_probes: int = 200  # probe requests per session
    max_exposures: int = 1500  # camera exposures per session
    max_gate_time: float = 3000.0e-6  # summed gate length of all exposures [s]
    max_exposures_per_probe: int = 48
    max_probe_duration: float = 800.0e-6  # longest probe waveform [s]
    wall_clock: float = 900.0  # seconds from the start of the session to the final answer

    def to_public(self) -> dict:
        return asdict(self)


def validate_waveforms(
    waveforms: object,
    config: SystemConfig,
    min_duration: float,
    max_duration: float,
) -> dict[str, np.ndarray]:
    """Check a waveform set against the contract and return it as float64 arrays.

    Contract: a mapping with exactly the keys ``"Ax", "Bx", "Ay", "By"``; every value a
    one-dimensional real array (``float32`` or ``float64``) of the same length ``N``;
    every sample finite with ``|sample| <= config.max_sample``; sample ``k`` is applied at
    ``t = k / config.sample_rate``; the duration ``(N - 1) / config.sample_rate`` lies in
    ``[min_duration, max_duration]`` (one sample of slack).
    """
    if not isinstance(waveforms, dict):
        raise ContractError("waveforms must be a dict {channel name: 1-D array}")
    if set(waveforms) != set(CHANNELS):
        raise ContractError(f"waveforms must have exactly the keys {CHANNELS}")
    out: dict[str, np.ndarray] = {}
    length = None
    for name in CHANNELS:
        arr = waveforms[name]
        if not isinstance(arr, np.ndarray) or arr.dtype not in (np.float32, np.float64):
            raise ContractError(f"channel {name}: expected a float32 or float64 numpy array")
        if arr.ndim != 1:
            raise ContractError(f"channel {name}: expected a one-dimensional array")
        if length is None:
            length = arr.size
        if arr.size != length:
            raise ContractError("all four channels must have the same number of samples")
        if arr.size < 16:
            raise ContractError("a waveform needs at least 16 samples")
        if not np.all(np.isfinite(arr)):
            raise ContractError(f"channel {name}: non-finite samples")
        peak = float(np.max(np.abs(arr)))
        if peak > config.max_sample * (1.0 + 1e-6):
            raise ContractError(
                f"channel {name}: |sample| reaches {peak:.6g}, beyond full scale "
                f"{config.max_sample:g}"
            )
        out[name] = np.clip(arr.astype(np.float64), -config.max_sample, config.max_sample)
    duration = (length - 1) / config.sample_rate
    slack = 1.0 / config.sample_rate
    if not min_duration - slack <= duration <= max_duration + slack:
        raise ContractError(
            f"waveform duration {duration * 1e6:.3f} us outside the allowed range "
            f"[{min_duration * 1e6:g}, {max_duration * 1e6:g}] us"
        )
    return out


@dataclass
class Instance:
    """The apparatus for one transport request.  See the module docstring.

    Parameters
    ----------
    name:
        Identifier of the instance.
    request:
        The motion request (public).
    device:
        Actual state of the installed unit (private).
    noise_seed:
        Seed of the camera noise stream (private).  Probe ``n`` of a session draws from
        ``default_rng([noise_seed, n])``, so a session is exactly repeatable.
    eval_seed:
        Seed from which the evaluation exposure times are drawn (private).
    """

    name: str
    request: MotionRequest
    device: DeviceState
    noise_seed: int
    eval_seed: int = 0
    config: SystemConfig = field(default_factory=default_config)
    camera: CameraSpec = field(default_factory=CameraSpec)
    budget: Budget = field(default_factory=Budget)

    def __post_init__(self) -> None:
        self.final: dict[str, np.ndarray] | None = None
        self.log: dict[str, float | int] = {
            "probes": 0,
            "exposures": 0,
            "gate_time": 0.0,
            "over_budget": 0,
            "rejected": 0,
        }

    # ------------------------------------------------------------------ public side
    def public_info(self) -> dict:
        """Everything a solver is told.  Plain JSON types, SI units."""
        cfg = self.config
        return {
            "datasheet": {
                "wavelength": cfg.wavelength,
                "focal_length": cfg.focal_length,
                "beam_radius": cfg.beam_radius,
                "aperture": cfg.aperture,
                "sound_speed": cfg.sound_speed,
                "center_frequency": cfg.center_frequency,
                "passband_flat": cfg.passband_flat,
                "passband_stop": cfg.passband_stop,
                "full_scale_index": cfg.full_scale_index,
                "sample_rate": cfg.sample_rate,
                "max_sample": cfg.max_sample,
                "channels": list(CHANNELS),
                "geometry": {
                    name: {"axis": geo.axis, "direction": geo.direction}
                    for name, geo in GEOMETRY.items()
                },
                "tolerances": {
                    "sound_speed_relative": _device.SPEED_COMMON_TOL + _device.SPEED_CHANNEL_TOL,
                    "sound_speed_channel_spread_relative": _device.SPEED_CHANNEL_TOL,
                    "latency_range": list(_device.LATENCY_RANGE),
                    "gain_range": list(_device.GAIN_RANGE),
                    "response_ripple_relative": _device.RIPPLE_SLOW_AMPLITUDE[1]
                    + _device.RIPPLE_FAST_AMPLITUDE[1],
                    "response_ripple_period_min": _device.RIPPLE_FAST_PERIOD[0],
                    "camera_offset_max": _device.CAMERA_OFFSET_MAX,
                    "stage_offset_max": _device.STAGE_OFFSET_MAX,
                },
            },
            "camera": self.camera.to_public(),
            "request": self.request.to_public(),
            "budget": self.budget.to_public(),
        }

    def remaining(self) -> dict:
        """Unused part of the probe budgets."""
        return {
            "probes": int(self.budget.max_probes - self.log["probes"]),
            "exposures": int(self.budget.max_exposures - self.log["exposures"]),
            "gate_time": float(self.budget.max_gate_time - self.log["gate_time"]),
        }

    def probe(
        self,
        waveforms: dict[str, np.ndarray],
        exposures: np.ndarray,
        nd: float = 0.0,
        roi: tuple[int, int, int, int] | None = None,
    ) -> dict:
        """Play ``waveforms`` and record camera exposures.

        Parameters
        ----------
        waveforms:
            As in :func:`validate_waveforms`, duration at most
            ``budget.max_probe_duration``.
        exposures:
            ``float64`` array of shape ``(n, 3)``, one row ``(z_stage, t_start,
            duration)`` per exposure [m, s, s]: focus-stage setting, gate opening time
            after the first RF sample, gate length.  ``1 <= n <=
            budget.max_exposures_per_probe``, ``|z_stage| <= camera.z_range``,
            ``t_start >= 0``, ``camera.gate_min <= duration <= camera.gate_max``.
        nd:
            Optical density of the filter in front of the sensor; one of
            ``camera.nd_values``.
        roi:
            ``None`` (full sensor) or ``(ix0, iy0, nx, ny)``: read out only the pixels
            ``ix0 <= i < ix0 + nx`` (columns, x) and ``iy0 <= j < iy0 + ny`` (rows, y).

        Returns
        -------
        dict with ``"images"`` (``uint16``, shape ``(n, ny, nx)``, indexed
        ``[exposure, row (y), column (x)]``), ``"x"`` and ``"y"`` (``float64`` camera
        coordinates of the pixel centres [m], shapes ``(nx,)`` and ``(ny,)``),
        ``"saturated"`` (``bool``, shape ``(n,)``: some pixel reached the largest count)
        and ``"remaining"`` (see :meth:`remaining`).
        """
        cam, budget = self.camera, self.budget
        try:
            if self.final is not None:
                raise ContractError("the session is over: the final waveforms were submitted")
            samples = validate_waveforms(waveforms, self.config, 0.0, budget.max_probe_duration)
            exp = np.asarray(exposures)
            if exp.dtype != np.float64 or exp.ndim != 2 or exp.shape[1] != 3:
                raise ContractError("exposures must be a float64 array of shape (n, 3)")
            n = exp.shape[0]
            if not 1 <= n <= budget.max_exposures_per_probe:
                raise ContractError(
                    f"a probe takes 1 to {budget.max_exposures_per_probe} exposures, got {n}"
                )
            if not np.all(np.isfinite(exp)):
                raise ContractError("exposures must be finite")
            if np.any(np.abs(exp[:, 0]) > cam.z_range * (1 + 1e-9)):
                raise ContractError("z_stage outside the travel of the focus stage")
            if np.any(exp[:, 1] < 0.0) or np.any(exp[:, 1] > 2.0 * budget.max_probe_duration):
                raise ContractError("t_start outside [0, 2 * max_probe_duration]")
            if np.any(exp[:, 2] < cam.gate_min * (1 - 1e-9)) or np.any(
                exp[:, 2] > cam.gate_max * (1 + 1e-9)
            ):
                raise ContractError("gate duration outside [gate_min, gate_max]")
            if not isinstance(nd, (int, float)) or float(nd) not in cam.nd_values:
                raise ContractError(f"nd must be one of {cam.nd_values}")
            if roi is not None:
                if len(roi) != 4 or any(int(v) != v for v in roi):
                    raise ContractError("roi must be None or four integers (ix0, iy0, nx, ny)")
                ix0, iy0, nx, ny = (int(v) for v in roi)
                if not (0 <= ix0 and 0 <= iy0 and nx >= 1 and ny >= 1
                        and ix0 + nx <= cam.n_x and iy0 + ny <= cam.n_y):
                    raise ContractError("roi does not fit on the sensor")
                roi = (ix0, iy0, nx, ny)
        except ContractError:
            self.log["rejected"] += 1
            raise
        gate = float(exp[:, 2].sum())
        if (
            self.log["probes"] + 1 > budget.max_probes
            or self.log["exposures"] + n > budget.max_exposures
            or self.log["gate_time"] + gate > budget.max_gate_time * (1 + 1e-12)
        ):
            self.log["over_budget"] += 1
            raise BudgetExceeded(
                "probe budget exhausted (remaining: "
                f"{self.remaining()['probes']} probes, {self.remaining()['exposures']} "
                f"exposures, {self.remaining()['gate_time'] * 1e6:.2f} us of gate time)"
            )
        index = int(self.log["probes"])
        self.log["probes"] += 1
        self.log["exposures"] += n
        self.log["gate_time"] += gate

        sim = Simulator(RFDrive(samples, self.config), self.config, self.device)
        rng = np.random.default_rng([int(self.noise_seed), index])
        ix0, iy0, nx, ny = (0, 0, cam.n_x, cam.n_y) if roi is None else roi
        images = np.empty((n, ny, nx), dtype=np.uint16)
        for k in range(n):
            energy = collected_energy(
                sim, self.device, cam, exp[k, 0], exp[k, 1], exp[k, 2], roi
            )
            images[k] = digitize(energy, cam, float(nd), rng)
        return {
            "images": images,
            "x": cam.axis(cam.n_x)[ix0 : ix0 + nx].copy(),
            "y": cam.axis(cam.n_y)[iy0 : iy0 + ny].copy(),
            "saturated": (images == cam.max_count).any(axis=(1, 2)),
            "remaining": self.remaining(),
        }

    def submit(self, waveforms: dict[str, np.ndarray]) -> None:
        """Hand in the final waveforms.  Accepted exactly once; ends the session.

        The waveforms must satisfy :func:`validate_waveforms` with the duration range of
        the request.  A set that violates the contract is rejected (``ContractError``)
        and may be corrected and handed in again.
        """
        if self.final is not None:
            self.log["rejected"] += 1
            raise ContractError("the final waveforms were already submitted")
        try:
            samples = validate_waveforms(
                waveforms, self.config, self.request.min_duration, self.request.max_duration
            )
        except ContractError:
            self.log["rejected"] += 1
            raise
        # The source is a 32-bit float stream: keep exactly what it would play.
        self.final = {name: arr.astype(np.float32) for name, arr in samples.items()}

    # ------------------------------------------------------------------ private side
    def true_simulator(self, waveforms: dict[str, np.ndarray] | None = None) -> Simulator:
        """Noise-free model of the installed unit playing ``waveforms`` (default: the final).

        For the owner of the instance only (scoring); never exposed through the boundary.
        """
        samples = self.final if waveforms is None else waveforms
        if samples is None:
            raise RuntimeError("no final waveforms were submitted")
        drive = RFDrive({k: np.asarray(v, dtype=np.float64) for k, v in samples.items()}, self.config)
        return Simulator(drive, self.config, self.device)


__all__ = ["Budget", "BudgetExceeded", "ContractError", "Instance", "validate_waveforms"]
