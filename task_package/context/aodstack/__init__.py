"""aodstack -- optical simulator of a four-channel acousto-optic beam-steering stack.

See ``README.md`` for an overview and ``examples/quickstart.py`` for a first run.
"""

from .acoustics import Reconstruction, acoustic_amplitude, emission_time, first_order, passband
from .config import (
    CHANNELS,
    DIFFRACTION_ORDER,
    GEOMETRY,
    ChannelGeometry,
    MHz,
    SystemConfig,
    default_config,
    kHz,
    mm,
    ms,
    nm,
    ns,
    um,
    us,
)
from .optics import input_beam, propagate_axis
from .rf import RFDrive
from .simulator import Simulator

__all__ = [
    "CHANNELS",
    "DIFFRACTION_ORDER",
    "GEOMETRY",
    "ChannelGeometry",
    "MHz",
    "RFDrive",
    "Reconstruction",
    "Simulator",
    "SystemConfig",
    "acoustic_amplitude",
    "default_config",
    "emission_time",
    "first_order",
    "input_beam",
    "kHz",
    "mm",
    "ms",
    "nm",
    "ns",
    "passband",
    "propagate_axis",
    "um",
    "us",
]
