"""What an AODL cannot do: closed-form limits for a given device.

Each function is one line of physics, explained in ``docs/limits.md``.
"""

from __future__ import annotations

import math

from .config import AODLConfig


def hold_time(config: AODLConfig, z: float) -> float:
    """Longest time a single chirp can hold height ``z`` [us], sweeping the whole band."""
    return math.inf if z == 0 else 2 * config.axial_scale * config.bandwidth / abs(z)


def sustained_height(
    config: AODLConfig,
    *,
    array: int = 1,
    site_spacing: float | None = None,
    lateral: float = 0.0,
    eta: float = 0.25,
    fills: float = 2.0,
) -> float:
    """Largest |Z| that fading-Shepard can hold for ever [um]; 0 if the tones do not fit.

    A fade may not be shorter than ``fills`` aperture fill times. ``lateral`` is the largest
    sideways distance from the axis during the move [um]. ``site_spacing`` defaults to the
    widest that fits, which gives the greatest height.
    """
    widest = (config.bandwidth - abs(lateral) / config.lateral_scale) / (array + eta)
    step = widest if site_spacing is None else site_spacing / config.lateral_scale
    if step <= 0 or step > widest * (1 + 1e-9):
        return 0.0
    return 2 * config.axial_scale * eta * step / (fills * config.fill_time)


def lateral_reach(config: AODLConfig) -> float:
    """Greatest sideways distance from the axis of one tweezer that is not lifted [um]."""
    return config.lateral_scale * config.bandwidth


def sites_per_side(
    config: AODLConfig, site_spacing: float, *, lateral: float = 0.0, z: float = 0.0,
    eta: float = 0.25, fills: float = 2.0,
) -> int:  # fmt: skip
    """Largest array side that can move ``lateral`` um off axis and stay at height ``z`` [um]."""
    step = site_spacing / config.lateral_scale
    free = config.bandwidth - abs(lateral) / config.lateral_scale
    if free < 0:
        return 0
    if z == 0:
        return math.floor(free / step + 1e-9) + 1
    if abs(z) > 2 * config.axial_scale * eta * step / (fills * config.fill_time):
        return 0  # the fades would be too short whatever the number of tones
    return max(0, math.floor(free / step - eta + 1e-9))


def acceleration_for_coma(config: AODLConfig, waves: float = 0.05) -> float:
    """Sideways acceleration that bends the wavefront by ``waves`` at the beam edge [um/us^2].

    One um/us^2 is 1e6 m/s^2.
    """
    c = config
    return 6 * waves * c.wavelength * c.focal_length * c.sound_speed**2 / c.beam_radius**3


def column_lens(config: AODLConfig, relative_velocity: float) -> float:
    """Focus shift of a column that moves relative to the rest of the array [um].

    ``relative_velocity`` [um/us] is measured from the motion the A tone compensates.
    """
    return config.focal_length / config.sound_speed * relative_velocity
