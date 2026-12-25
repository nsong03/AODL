"""Test signals. These are deliberately *uncalibrated*: they probe the raw device."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..config import AODLConfig
from ..waveform import Waveforms


def steady_tones(config: AODLConfig, detuning: Sequence[float], light_time=20.0) -> Waveforms:
    """One constant tone per channel at ``f_center + detuning`` [MHz].

    The aperture is filled from path time 0 to ``light_time``.
    """
    pad = 1.5 * config.fill_time
    count = int((light_time + 2 * pad) * config.sample_rate)
    t = -pad + np.arange(count) / config.sample_rate
    freq = config.f_center + np.asarray(detuning, float)[:, None]
    return Waveforms(np.cos(2 * np.pi * freq * t).astype(np.float32), config.sample_rate, -pad)


def pulses(config: AODLConfig, centers: Sequence[float | None], fwhm: float) -> Waveforms:
    """Centre-frequency pulses; ``None`` leaves a channel on throughout.

    ``centers`` are the path times [us] at which each pulse would cross the beam centre if
    the device had no delay errors. ``fwhm`` refers to the RF amplitude.
    """
    timed = [c for c in centers if c is not None]
    pad = 1.6 * config.fill_time + 2 * fwhm + max(map(abs, timed), default=0.0)
    t = -pad + np.arange(int(2 * pad * config.sample_rate)) / config.sample_rate
    carrier = np.cos(2 * np.pi * config.f_center * t)
    out = np.empty((4, t.size), np.float32)
    for ch, center in enumerate(centers):
        if center is None:
            out[ch] = carrier
        else:
            late = t + 0.5 * config.fill_time - center
            out[ch] = carrier * np.exp(-4 * np.log(2) * (late / fwhm) ** 2)
    return Waveforms(out, config.sample_rate, -pad)
