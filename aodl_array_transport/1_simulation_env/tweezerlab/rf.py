"""The RF source: four sampled, real-valued waveforms clocked out at a fixed DAC rate.

Sample ``k`` of every channel is emitted at ``t = k / sample_rate``; the source is
silent before sample 0 and after the last sample.  Between samples the output is the
band-limited (Nyquist) reconstruction of the sample sequence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from .config import CHANNELS, SystemConfig, default_config


class RFDrive:
    """Four equal-length sample arrays, one per channel.

    Parameters
    ----------
    samples:
        ``{channel: 1-D real array}`` for the channels ``"Ax", "Bx", "Ay", "By"``.  A
        missing channel is silent (all zeros).  Values are in DAC full-scale units and
        must satisfy ``|sample| <= config.max_sample``.
    config:
        Hardware description; supplies the (fixed) sample rate.
    clip:
        ``False`` (default) raises ``ValueError`` when a sample exceeds full scale;
        ``True`` clips instead, as a real DAC would.
    """

    def __init__(
        self,
        samples: Mapping[str, np.ndarray],
        config: SystemConfig | None = None,
        *,
        clip: bool = False,
    ) -> None:
        self.config = default_config() if config is None else config
        unknown = [name for name in samples if name not in CHANNELS]
        if unknown:
            raise ValueError(f"unknown channel name(s) {unknown}; valid names are {CHANNELS}")
        lengths = {int(np.size(arr)) for arr in samples.values()}
        if len(lengths) != 1:
            raise ValueError("all channels must carry the same number of samples")
        n = lengths.pop()
        if n < 16:
            raise ValueError("a drive needs at least 16 samples per channel")
        limit = self.config.max_sample
        data: dict[str, np.ndarray] = {}
        self.clipped = False
        for name in CHANNELS:
            if name in samples:
                arr = np.array(samples[name], dtype=np.float64).ravel()
                if arr.size != n:
                    raise ValueError(f"channel {name!r} must be one-dimensional")
                if not np.all(np.isfinite(arr)):
                    raise ValueError(f"channel {name!r} contains non-finite samples")
                peak = float(np.max(np.abs(arr)))
                if peak > limit * (1.0 + 1e-9):
                    if not clip:
                        raise ValueError(
                            f"channel {name!r} peaks at {peak:.4g}, beyond the DAC full "
                            f"scale of {limit:g}"
                        )
                    arr = np.clip(arr, -limit, limit)
                    self.clipped = True
            else:
                arr = np.zeros(n, dtype=np.float64)
            arr.flags.writeable = False
            data[name] = arr
        self.samples = data
        self.n_samples = n

    # ------------------------------------------------------------------ properties
    @property
    def sample_rate(self) -> float:
        """DAC rate [samples/s]."""
        return self.config.sample_rate

    @property
    def duration(self) -> float:
        """Time of the last sample [s]."""
        return (self.n_samples - 1) / self.sample_rate

    def times(self) -> np.ndarray:
        """Sample times ``k / sample_rate`` [s]."""
        return np.arange(self.n_samples, dtype=np.float64) / self.sample_rate

    def peak(self) -> dict[str, float]:
        """Largest ``|sample|`` of every channel."""
        return {name: float(np.max(np.abs(arr))) for name, arr in self.samples.items()}

    def spectrum(self, channel: str) -> tuple[np.ndarray, np.ndarray]:
        """``(frequencies [Hz], power spectrum)`` of one channel (Hann-windowed periodogram)."""
        arr = self.samples[channel]
        n = arr.size
        taper = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)
        power = np.abs(np.fft.rfft(arr * taper)) ** 2
        return np.fft.rfftfreq(n, 1.0 / self.sample_rate), power

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_functions(
        cls,
        functions: Mapping[str, Callable[[np.ndarray], np.ndarray]],
        duration: float,
        config: SystemConfig | None = None,
        *,
        clip: bool = False,
    ) -> RFDrive:
        """Sample ``{channel: V(t)}`` callables on the DAC clock over ``[0, duration]``.

        Each callable receives a 1-D array of times [s] and returns the waveform value
        (DAC full-scale units) at those times.
        """
        cfg = default_config() if config is None else config
        n = int(np.floor(float(duration) * cfg.sample_rate)) + 1
        t = np.arange(n, dtype=np.float64) / cfg.sample_rate
        samples = {name: np.asarray(fn(t), dtype=np.float64) for name, fn in functions.items()}
        return cls(samples, cfg, clip=clip)

    # ------------------------------------------------------------------ file format
    def save(self, path: str | Path) -> Path:
        """Write ``path`` (.npz) with arrays ``Ax, Bx, Ay, By`` (float32) and ``sample_rate``."""
        path = Path(path)
        np.savez_compressed(
            path,
            sample_rate=np.float64(self.sample_rate),
            **{name: arr.astype(np.float32) for name, arr in self.samples.items()},
        )
        return path

    @classmethod
    def load(
        cls, path: str | Path, config: SystemConfig | None = None, *, clip: bool = False
    ) -> RFDrive:
        """Read a file written by :meth:`save`."""
        cfg = default_config() if config is None else config
        with np.load(Path(path), allow_pickle=False) as data:
            if "sample_rate" in data.files:
                rate = float(data["sample_rate"])
                if abs(rate - cfg.sample_rate) > 1e-6 * cfg.sample_rate:
                    raise ValueError(
                        f"file was sampled at {rate:g} S/s but the DAC runs at "
                        f"{cfg.sample_rate:g} S/s"
                    )
            samples = {name: np.asarray(data[name]) for name in CHANNELS if name in data.files}
        if not samples:
            raise ValueError(f"{path} contains none of the channel arrays {CHANNELS}")
        return cls(samples, cfg, clip=clip)


__all__ = ["RFDrive"]
