"""Device description and the one place where signs and units are defined.

Units
-----
Everything in this package is in **micrometres, microseconds and megahertz**.
They form a consistent set (1 um/us = 1 m/s, 1 MHz x 1 us = 1 cycle), so no
conversion factors appear anywhere in the code.

Channels
--------
Arrays with a "channel" axis are always ordered ``Ax, Bx, Ay, By``. ``A`` and
``B`` are the two counter-propagating deflectors of an axis. Raising ``f_B``
moves the tweezer towards +x; raising ``f_A`` moves it towards -x.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

CHANNELS: tuple[str, ...] = ("Ax", "Bx", "Ay", "By")
#: Deflection sign of each channel.
SIGN: tuple[int, ...] = (-1, +1, -1, +1)
#: Axis (0 = x, 1 = y) each channel acts on.
AXIS: tuple[int, ...] = (0, 0, 1, 1)


@dataclass(frozen=True)
class AODLConfig:
    """Nominal parameters of a four-deflector AODL.

    Defaults are the values of Lu et al., arXiv:2510.11451, with the effective
    objective focal length of 6.5 mm.
    """

    wavelength: float = 0.808  #: optical wavelength [um]
    focal_length: float = 6500.0  #: focal length of the final lens [um]
    sound_speed: float = 650.0  #: acoustic velocity [um/us]
    aperture: float = 7500.0  #: clear aperture along the sound [um]
    beam_radius: float = 1520.0  #: 1/e^2 intensity radius at the AODs [um]
    band: tuple[float, float] = (90.0, 110.0)  #: usable RF band [MHz]
    sample_rate: float = 625.0  #: AWG sample rate [MS/s]

    def __post_init__(self) -> None:
        for name in ("wavelength", "focal_length", "sound_speed", "aperture", "beam_radius"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        lo, hi = self.band
        if not 0 < lo < hi:
            raise ValueError("band must be (low, high) in MHz with 0 < low < high")
        if self.sample_rate <= 2 * hi:
            raise ValueError(f"sample_rate must exceed twice the top of the band ({2 * hi} MS/s)")
        object.__setattr__(self, "band", (float(lo), float(hi)))

    @classmethod
    def camera_bench(cls, **overrides) -> AODLConfig:
        """The paper's characterisation rig: a 100 mm lens focusing onto a bare camera."""
        return cls(**{"focal_length": 100_000.0, **overrides})

    @property
    def f_center(self) -> float:
        """Centre of the RF band [MHz]."""
        return 0.5 * (self.band[0] + self.band[1])

    @property
    def bandwidth(self) -> float:
        """Usable RF bandwidth [MHz]."""
        return self.band[1] - self.band[0]

    @property
    def fill_time(self) -> float:
        """Time for sound to cross the aperture, tau = L/v [us]."""
        return self.aperture / self.sound_speed

    @property
    def lateral_scale(self) -> float:
        """K0 = lambda F / v: tweezer displacement per MHz on one channel [um/MHz]."""
        return self.wavelength * self.focal_length / self.sound_speed

    @property
    def axial_scale(self) -> float:
        """K0^2 / lambda = lambda F^2 / v^2: focus shift per chirp rate [um/(MHz/us)]."""
        return self.lateral_scale**2 / self.wavelength

    @property
    def waist(self) -> float:
        """Focal 1/e^2 radius of the unclipped Gaussian tweezer [um]."""
        return self.wavelength * self.focal_length / (math.pi * self.beam_radius)

    @property
    def rayleigh_range(self) -> float:
        """Rayleigh range of the tweezer [um]."""
        return math.pi * self.waist**2 / self.wavelength

    def to_dict(self) -> dict:
        """Plain-type dictionary, suitable for JSON."""
        return {**asdict(self), "band": list(self.band)}

    @classmethod
    def from_dict(cls, data: dict) -> AODLConfig:
        """Inverse of :meth:`to_dict`."""
        return cls(**{**data, "band": tuple(data["band"])})
