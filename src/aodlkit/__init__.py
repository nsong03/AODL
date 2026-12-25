"""RF waveforms and self-calibration for acousto-optic deflector lenses (AODLs)."""

from .calibration import Calibration
from .config import CHANNELS, AODLConfig
from .trajectory import (
    PROFILES,
    Trajectory,
    from_samples,
    helix,
    hold,
    line,
    parametric,
    waypoints,
)
from .waveform import RangeError, TonePlan, Waveforms, from_frequencies, make_waveforms, plan

__version__ = "0.2.0"

__all__ = [
    "CHANNELS",
    "PROFILES",
    "AODLConfig",
    "Calibration",
    "RangeError",
    "TonePlan",
    "Trajectory",
    "Waveforms",
    "from_frequencies",
    "from_samples",
    "helix",
    "hold",
    "line",
    "make_waveforms",
    "parametric",
    "plan",
    "waypoints",
]
