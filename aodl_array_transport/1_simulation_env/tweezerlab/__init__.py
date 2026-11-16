"""tweezerlab -- a simulated optical-tweezer apparatus built on a four-channel
acousto-optic beam-steering stack, with a gated diagnostic camera.

Modules
-------
``config``     datasheet of the stack (:class:`SystemConfig`), channel geometry, units
``device``     actual state of an individual unit and the recipe it is drawn from
``rf``         the sampled RF source (:class:`RFDrive`)
``acoustics``  acoustic waves in the crystals, first-order diffraction
``optics``     input beam, propagation to the focal volume
``simulator``  :class:`Simulator`: RF waveforms in, optical field out
``camera``     the gated camera (pixels, gate, noise, digitisation)
``motion``     motion requests (:class:`MotionRequest`)
``instance``   :class:`Instance`: request + unit + camera + budgets; the probe interface
``dataset``    the public recipe for instances
``boundary``   the request/response channel between a solver process and an instance
``runner``     runs a solver file in its own process against an instance
``measure``    spot-fitting helpers
``evaluate``   the measurement of a tweezer array on which scores are based
``scoring``    thresholds, points, rubric and the report format
"""

from .acoustics import Reconstruction, acoustic_amplitude, emission_time, first_order, passband
from .camera import CameraSpec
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
from .device import ChannelState, DeviceState, draw_device, nominal_device
from .instance import Budget, BudgetExceeded, ContractError, Instance, validate_waveforms
from .motion import MotionRequest, smooth_step
from .optics import input_beam, propagate_axis
from .rf import RFDrive
from .simulator import Simulator

__all__ = [
    "CHANNELS",
    "DIFFRACTION_ORDER",
    "GEOMETRY",
    "Budget",
    "BudgetExceeded",
    "CameraSpec",
    "ChannelGeometry",
    "ChannelState",
    "ContractError",
    "DeviceState",
    "Instance",
    "MHz",
    "MotionRequest",
    "RFDrive",
    "Reconstruction",
    "Simulator",
    "SystemConfig",
    "acoustic_amplitude",
    "default_config",
    "draw_device",
    "emission_time",
    "first_order",
    "input_beam",
    "kHz",
    "mm",
    "ms",
    "nm",
    "nominal_device",
    "ns",
    "passband",
    "propagate_axis",
    "smooth_step",
    "um",
    "us",
    "validate_waveforms",
]
