"""Hardware description of the four-channel acousto-optic beam-steering stack.

All quantities are SI (Hz, m, s, rad).  The unit constants at the bottom exist only so
that calling code can be written ``100 * MHz`` or ``5 * um``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MHz = 1.0e6
kHz = 1.0e3
mm = 1.0e-3
um = 1.0e-6
nm = 1.0e-9
ms = 1.0e-3
us = 1.0e-6
ns = 1.0e-9

#: The four RF channels, in the order used everywhere in this package.
CHANNELS: tuple[str, str, str, str] = ("Ax", "Bx", "Ay", "By")


@dataclass(frozen=True)
class ChannelGeometry:
    """Orientation of one acousto-optic deflector (AOD).

    Attributes
    ----------
    axis:
        ``"x"`` or ``"y"`` -- the transverse axis along which the acoustic wave of this
        AOD travels (and therefore along which it diffracts the light).
    direction:
        ``+1`` if the acoustic wave travels toward ``+axis`` (its transducer sits at the
        ``-aperture/2`` face of the crystal), ``-1`` if it travels toward ``-axis``
        (transducer at the ``+aperture/2`` face).
    """

    axis: str
    direction: int


#: Geometry of the stack.  The four crystals are imaged onto one another (their
#: apertures coincide), so one transverse coordinate system ``(x, y)`` centred on the
#: optical axis serves all of them.  The two AODs of an axis carry counter-propagating
#: acoustic waves.
GEOMETRY: dict[str, ChannelGeometry] = {
    "Ax": ChannelGeometry(axis="x", direction=-1),
    "Bx": ChannelGeometry(axis="x", direction=+1),
    "Ay": ChannelGeometry(axis="y", direction=-1),
    "By": ChannelGeometry(axis="y", direction=+1),
}

#: Diffraction order kept behind every AOD.  ``+1``: the diffracted photon has absorbed
#: one phonon, i.e. the light is up-shifted by the acoustic frequency and deflected
#: toward the direction in which the acoustic wave travels.
DIFFRACTION_ORDER: int = +1


@dataclass(frozen=True)
class SystemConfig:
    """Every physical parameter of the simulated apparatus.

    Optics
    ------
    wavelength:
        Optical wavelength [m].
    focal_length:
        Effective focal length of the objective that focuses the beam leaving the AOD
        stack [m].  The AOD plane is the back focal plane of the objective.
    beam_radius:
        1/e^2 *intensity* radius of the Gaussian input beam at the AOD plane [m].  The
        beam is centred on the crystals and carries unit power.

    Crystals (identical for the four AODs)
    --------------------------------------
    sound_speed:
        Acoustic phase velocity in the crystal [m/s].
    aperture:
        Length of the crystal along the acoustic propagation axis [m].  The crystal
        spans ``[-aperture/2, +aperture/2]``; light outside it is blocked.
    center_frequency:
        RF frequency for which the optics behind each AOD are aligned [Hz]: light
        diffracted by an acoustic wave of exactly this frequency leaves the stack along
        the optical axis.
    passband_flat, passband_stop:
        Behind every AOD only the first diffraction order is passed on.  The order is
        selected by its propagation angle: light diffracted by acoustic frequencies
        within ``center_frequency +- passband_flat`` is transmitted with unit
        amplitude, the transmission rolls off as a raised cosine beyond that and is
        zero beyond ``center_frequency +- passband_stop`` [Hz].
    full_scale_index:
        Peak optical phase modulation [rad] that the acoustic wave of a full-scale RF
        sample (value 1.0) imprints on the light.

    RF source
    ---------
    sample_rate:
        DAC sample rate [samples/s].  Fixed.
    max_sample:
        Largest allowed ``|sample|`` (DAC full scale).

    Numerical grid
    --------------
    cells_per_period:
        Aperture grid cells per acoustic wavelength at ``center_frequency``.
    grid_cells:
        Number of aperture grid cells of the internal transform.
    stride:
        After the diffraction order has been selected the pupil is kept on every
        ``stride``-th aperture cell.
    confined:
        ``True`` (the physical setting): the acoustic wave exists only inside the
        crystal and the crystal edge stops the beam.  ``False`` treats the medium and
        the beam as unbounded -- for numerical cross-checks only.
    """

    wavelength: float = 1030.0 * nm
    focal_length: float = 6.5 * mm
    beam_radius: float = 2.0 * mm

    sound_speed: float = 650.0
    aperture: float = 7.5 * mm
    center_frequency: float = 100.0 * MHz
    passband_flat: float = 11.5 * MHz
    passband_stop: float = 14.375 * MHz
    full_scale_index: float = 1.5

    sample_rate: float = 625.0 * MHz
    max_sample: float = 1.0

    cells_per_period: int = 8
    grid_cells: int = 12288
    stride: int = 4
    confined: bool = True

    # ------------------------------------------------------------------ derived
    @property
    def wavenumber(self) -> float:
        """Optical wavenumber ``2 pi / wavelength`` [rad/m]."""
        return 2.0 * math.pi / self.wavelength

    @property
    def focal_waist(self) -> float:
        """1/e^2 intensity radius of the focus of the unperturbed input beam [m]."""
        return self.wavelength * self.focal_length / (math.pi * self.beam_radius)

    @property
    def rayleigh_range(self) -> float:
        """Rayleigh range of that focus, ``pi w0^2 / wavelength`` [m]."""
        return math.pi * self.focal_waist**2 / self.wavelength

    @property
    def beam_na(self) -> float:
        """Numerical aperture filled by the input beam, ``beam_radius / focal_length``."""
        return self.beam_radius / self.focal_length

    @property
    def acoustic_wavelength(self) -> float:
        """Acoustic wavelength at the center frequency [m]."""
        return self.sound_speed / self.center_frequency

    @property
    def cell(self) -> float:
        """Aperture grid cell [m]."""
        return self.acoustic_wavelength / self.cells_per_period


def default_config() -> SystemConfig:
    """The apparatus used throughout: TeO2 slow-shear AODs behind a 1030 nm beam."""
    return SystemConfig()


__all__ = [
    "CHANNELS",
    "DIFFRACTION_ORDER",
    "GEOMETRY",
    "ChannelGeometry",
    "SystemConfig",
    "default_config",
    "MHz",
    "kHz",
    "mm",
    "um",
    "nm",
    "ms",
    "us",
    "ns",
]
