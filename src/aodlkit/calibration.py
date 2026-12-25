"""What a calibration knows, and how it is stored."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

FORMAT = "aodlkit-calibration/1"


@dataclass(frozen=True)
class Calibration:
    """Per-channel corrections, in channel order ``Ax, Bx, Ay, By``.

    The default is a perfectly aligned, nominal device.
    """

    #: Delay beyond the nominal tau/2 before a drive sample acts at the beam centre [us].
    delay: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    #: Effective over nominal acoustic velocity. The RF range of each channel is stretched
    #: about the band centre by this factor; relay magnification shows up as B/A != 1.
    velocity_ratio: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    #: Frequencies [MHz] at which ``gain`` is tabulated (empty: flat response).
    gain_freq: tuple[float, ...] = ()
    #: Drive amplitude multiplier (<= 1) per channel that flattens the diffracted power.
    gain: tuple[tuple[float, ...], ...] = ()
    #: One-sigma fit uncertainties of ``delay`` and ``velocity_ratio``.
    delay_sigma: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    velocity_ratio_sigma: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    #: False when no shutter was available, so the delay common to all channels is unknown.
    common_delay_known: bool = True
    #: Where the undeflected tweezer sits, for turning images into positions.
    camera_origin: tuple[float, float] = (0.0, 0.0)  #: [px], (column, row)
    #: Unit vectors (column, row) along which +x and +y deflections move on the sensor.
    camera_axes: tuple[tuple[float, float], tuple[float, float]] = ((1.0, 0.0), (0.0, 1.0))
    focus_z: float = 0.0  #: camera z-stage reading at the focal plane [um]
    #: Stage positions that centre each AOD pair on the beam [um]; None if there is no stage.
    stage_a: tuple[float, float] | None = None
    stage_b: tuple[float, float] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        for name in ("delay", "velocity_ratio", "delay_sigma", "velocity_ratio_sigma"):
            value = tuple(float(v) for v in getattr(self, name))
            if len(value) != 4 or not np.isfinite(value).all():
                raise ValueError(f"{name} needs four finite numbers (Ax, Bx, Ay, By)")
            object.__setattr__(self, name, value)
        if min(self.velocity_ratio) <= 0:
            raise ValueError("velocity_ratio must be positive")
        if self.gain and (
            len(self.gain) != 4 or any(len(g) != len(self.gain_freq) for g in self.gain)
        ):
            raise ValueError("gain needs four rows, each as long as gain_freq")

    @property
    def dilation(self) -> tuple[float, float]:
        """Stretch of the B range relative to A for x and y (the paper's 90.2-109.8 MHz fix)."""
        r = self.velocity_ratio
        return r[1] / r[0], r[3] / r[2]

    def gain_at(self, channel: int, freq: np.ndarray) -> np.ndarray | float:
        """Drive amplitude multiplier for ``channel`` at ``freq`` [MHz]."""
        if not self.gain:
            return 1.0
        return np.interp(freq, self.gain_freq, self.gain[channel])

    def to_position(self, column: float, row: float, pixel_size: float) -> np.ndarray:
        """Convert a sensor position [px] to tweezer coordinates (x, y) [um]."""
        shift = np.array([column, row]) - self.camera_origin
        return np.linalg.solve(np.array(self.camera_axes).T, shift) * pixel_size

    def for_new_lens(self) -> Calibration:
        """Keep what survives a change of final lens.

        Delays, gains and the *relative* velocity ratios belong to the AODs and relay. The
        average ratio also absorbs any error in the focal length, so it is reset to one.
        """
        r = np.asarray(self.velocity_ratio)
        return replace(self, velocity_ratio=tuple(r / r.mean()))

    def save(self, path) -> Path:
        """Write human-readable JSON."""
        path = Path(path)
        path.write_text(json.dumps({"format": FORMAT, **asdict(self)}, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> Calibration:
        """Read a file written by :meth:`save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.pop("format", None) != FORMAT:
            raise ValueError(f"{path} is not an {FORMAT} file")
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"{path} has unknown fields {sorted(unknown)}")
        for key, value in data.items():
            if isinstance(value, list):
                data[key] = tuple(tuple(v) if isinstance(v, list) else v for v in value)
        return cls(**data)
