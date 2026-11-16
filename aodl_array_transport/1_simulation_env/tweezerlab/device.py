"""The actual state of one physical unit, as opposed to its datasheet.

:class:`~tweezerlab.config.SystemConfig` holds the *datasheet* of the four-channel
acousto-optic stack.  A real unit differs from its datasheet in ways that cannot be read
off any label and that have to be found by experiment.  :class:`DeviceState` collects the
ones this package models; :func:`draw_device` is the (public) recipe from which the state
of every unit is drawn.  The *values* drawn for a particular unit are known only to the
process that owns the :class:`~tweezerlab.instance.Instance`.

Modelled deviations, with their physical origin
-----------------------------------------------
Acoustic velocity (per crystal)
    The slow shear wave of TeO2 used in these deflectors propagates slightly off the
    [110] axis, and its phase velocity depends steeply on that angle,
    ``v^2 = v_110^2 cos^2(a) + v_001^2 sin^2(a)`` with ``v_110 = 617 m/s`` and
    ``v_001 = 2104 m/s`` (Uchida & Ohmachi, J. Appl. Phys. 40, 4692 (1969); Xu & Stroud,
    *Acousto-Optic Devices*, Wiley 1992, ch. 2).  A cut tolerance of a few tenths of a
    degree, together with the temperature coefficient of the velocity (about
    ``+2e-4 / K``) under RF heating, moves the velocity by up to about one percent from
    the datasheet value, with a smaller crystal-to-crystal spread.

RF-to-acoustic latency (per channel)
    The transducer is bonded some distance outside the optical aperture, and the RF
    reaches it through cables, an amplifier and a matching network.  The acoustic wave
    therefore enters the aperture later than the nominal geometry says.  At 650 m/s a
    stand-off of 0.3 ... 1.5 mm alone is 0.4 ... 2.3 microseconds.

Drive response (per channel)
    The acoustic amplitude launched per volt depends on the RF frequency: the electrical
    matching network and the acoustic resonances of the bond and electrode layers give a
    smooth ripple of about +-1 dB across the band on top of an overall gain that differs
    from unit to unit (Goutzoulis & Pape, *Design and Fabrication of Acousto-Optic
    Devices*, Dekker 1994, ch. 4).  It is modelled as a real, positive, frequency-
    dependent factor applied to the RF spectrum.  The (much smaller, nanosecond-scale)
    group-latency ripple that accompanies it in a real network is absorbed in the latency.

Camera registration
    The diagnostic camera is not centred on the optical axis and the zero of its focus
    stage is not the focal plane of the objective.

Nothing here changes the physics in :mod:`tweezerlab.acoustics`; it only changes the
numbers that enter it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .config import CHANNELS, SystemConfig, default_config

#: Tolerances of the recipe below.  They are also what the datasheet quotes
#: (see :func:`tweezerlab.instance.Instance.public_info`).
SPEED_COMMON_TOL = 0.012  # common fractional deviation of the acoustic velocity
SPEED_CHANNEL_TOL = 0.003  # additional per-crystal fractional deviation
LATENCY_RANGE = (0.4e-6, 2.4e-6)  # RF-to-aperture latency [s]
GAIN_RANGE = (0.85, 1.15)  # overall drive gain relative to the datasheet
RIPPLE_SLOW_AMPLITUDE = (0.03, 0.08)  # fractional amplitude ripple, slow component
RIPPLE_SLOW_PERIOD = (18.0e6, 30.0e6)  # its period in RF frequency [Hz]
RIPPLE_FAST_AMPLITUDE = (0.01, 0.03)  # fast component
RIPPLE_FAST_PERIOD = (7.0e6, 11.0e6)
CAMERA_OFFSET_MAX = 4.0e-6  # lateral offset of the camera centre from the axis [m]
STAGE_OFFSET_MAX = 3.0e-6  # offset of the focus-stage zero from the focal plane [m]


@dataclass(frozen=True)
class ChannelState:
    """Actual properties of one deflector and its RF chain.

    Attributes
    ----------
    sound_speed:
        Acoustic phase velocity in this crystal [m/s].
    latency:
        Time between an RF sample leaving the source and the acoustic wave it produces
        arriving at the edge of the optical aperture nearest the transducer [s].
    gain:
        Acoustic amplitude per unit RF sample at the centre of the ripple, relative to
        the datasheet (``full_scale_index`` is the datasheet value for gain 1).
    ripple:
        ``((amplitude, period_hz, phase_rad), ...)``.  The drive response at RF frequency
        ``f`` is ``gain * (1 + sum_k amplitude_k * cos(2 pi (f - f_c) / period_k +
        phase_k))`` with ``f_c`` the datasheet centre frequency.
    """

    sound_speed: float
    latency: float = 0.0
    gain: float = 1.0
    ripple: tuple[tuple[float, float, float], ...] = ()

    def response(self, frequency: np.ndarray | float, center_frequency: float) -> np.ndarray:
        """Drive response (real, positive) at the RF frequency ``frequency`` [Hz]."""
        f = np.asarray(frequency, dtype=np.float64) - center_frequency
        out = np.ones_like(f)
        for amplitude, period, phase in self.ripple:
            out = out + amplitude * np.cos(2.0 * math.pi * f / period + phase)
        return self.gain * out

    @property
    def is_flat(self) -> bool:
        """True when the response is identically 1 (no filtering needed)."""
        return self.gain == 1.0 and not self.ripple


@dataclass(frozen=True)
class DeviceState:
    """Actual state of one unit.  See the module docstring.

    Attributes
    ----------
    channels:
        ``{channel name: ChannelState}`` for ``Ax, Bx, Ay, By``.
    camera_offset:
        ``(dx, dy)`` [m]: a point at true transverse position ``(x, y)`` (measured from
        the optical axis) appears at camera coordinates ``(x - dx, y - dy)``.
    stage_offset:
        [m]: with the focus stage set to ``z_stage`` the camera images the plane
        ``z = z_stage + stage_offset`` (true axial coordinate, measured from the focal
        plane of the objective).
    """

    channels: dict[str, ChannelState] = field(default_factory=dict)
    camera_offset: tuple[float, float] = (0.0, 0.0)
    stage_offset: float = 0.0

    def channel(self, name: str) -> ChannelState:
        return self.channels[name]


def nominal_device(config: SystemConfig | None = None) -> DeviceState:
    """The unit the datasheet describes: nominal velocity, no latency, flat unit response."""
    cfg = default_config() if config is None else config
    return DeviceState(
        channels={name: ChannelState(sound_speed=cfg.sound_speed) for name in CHANNELS}
    )


def draw_device(rng: np.random.Generator, config: SystemConfig | None = None) -> DeviceState:
    """Draw the actual state of one unit.  This is the public recipe.

    Every quantity is uniform on the interval named by the module constants; the velocity
    deviation is the sum of one draw common to the four crystals and one per crystal.
    """
    cfg = default_config() if config is None else config
    common = rng.uniform(-SPEED_COMMON_TOL, SPEED_COMMON_TOL)
    channels: dict[str, ChannelState] = {}
    for name in CHANNELS:
        own = rng.uniform(-SPEED_CHANNEL_TOL, SPEED_CHANNEL_TOL)
        ripple = (
            (
                float(rng.uniform(*RIPPLE_SLOW_AMPLITUDE)),
                float(rng.uniform(*RIPPLE_SLOW_PERIOD)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
            ),
            (
                float(rng.uniform(*RIPPLE_FAST_AMPLITUDE)),
                float(rng.uniform(*RIPPLE_FAST_PERIOD)),
                float(rng.uniform(0.0, 2.0 * math.pi)),
            ),
        )
        channels[name] = ChannelState(
            sound_speed=float(cfg.sound_speed * (1.0 + common + own)),
            latency=float(rng.uniform(*LATENCY_RANGE)),
            gain=float(rng.uniform(*GAIN_RANGE)),
            ripple=ripple,
        )
    offset = rng.uniform(-CAMERA_OFFSET_MAX, CAMERA_OFFSET_MAX, size=2)
    stage = rng.uniform(-STAGE_OFFSET_MAX, STAGE_OFFSET_MAX)
    return DeviceState(
        channels=channels,
        camera_offset=(float(offset[0]), float(offset[1])),
        stage_offset=float(stage),
    )


__all__ = [
    "CAMERA_OFFSET_MAX",
    "GAIN_RANGE",
    "LATENCY_RANGE",
    "RIPPLE_FAST_AMPLITUDE",
    "RIPPLE_FAST_PERIOD",
    "RIPPLE_SLOW_AMPLITUDE",
    "RIPPLE_SLOW_PERIOD",
    "SPEED_CHANNEL_TOL",
    "SPEED_COMMON_TOL",
    "STAGE_OFFSET_MAX",
    "ChannelState",
    "DeviceState",
    "draw_device",
    "nominal_device",
]
