"""Acoustic waves in the four crystals and the light each one diffracts.

Physical model of one AOD
-------------------------
The RF voltage ``V(t)`` applied to the transducer launches an acoustic travelling wave
that crosses the crystal at the sound speed ``v`` without dispersion or attenuation.
With ``u`` the transverse coordinate along the acoustic axis (``u = 0`` on the optical
axis) and ``d = +-1`` the propagation direction, the wave enters the optical aperture at
``u = -d * aperture / 2`` and the acoustic amplitude found at position ``u`` at time
``t`` is the voltage that was applied at the earlier *emission time*

    t_em(u, t) = t - latency - (d * u + aperture / 2) / v ,

where ``latency`` is the time the signal needs to get from the RF source to the edge of
the aperture.  The voltage that counts is the source voltage after the drive response of
the channel, a real positive factor ``H(f)`` applied to its spectrum.  ``v``, ``latency``
and ``H`` are properties of the individual unit (:class:`~tweezerlab.device.ChannelState`);
for the unit of the datasheet ``v`` is ``config.sound_speed``, ``latency = 0`` and
``H = 1``.

The acoustic wave modulates the refractive index, so the crystal acts on the light as a
thin travelling phase grating with amplitude transmission

    T(u, t) = exp( i * full_scale_index * V(t_em(u, t)) ) .

``T`` contains every diffraction order.  Only the first order (see
``config.DIFFRACTION_ORDER``) is passed on to the next element; it is separated from
the others by its propagation angle, i.e. by a band-pass filter in the spatial-frequency
domain of ``u`` centred on ``d * center_frequency / v`` (``passband_flat`` /
``passband_stop`` in :class:`~tweezerlab.config.SystemConfig`).  The optics behind each
AOD are aligned to the first order of the center frequency, which is accounted for by
referring the transmitted field to that direction.

Nothing else is assumed about the waveform: any sampled voltage can be supplied, and
all consequences of the finite sound speed are contained in ``t_em`` above.
"""

from __future__ import annotations

import math

import numpy as np

from .config import GEOMETRY, SystemConfig
from .device import DeviceState, nominal_device
from .rf import RFDrive

_TWO_PI = 2.0 * math.pi


def emission_time(
    u: np.ndarray,
    t: np.ndarray | float,
    channel: str,
    config: SystemConfig,
    device: DeviceState | None = None,
) -> np.ndarray:
    """Time at which the acoustic amplitude now at ``u`` left the RF source [s].

    ``t_em = t - latency - (d u + aperture/2) / v`` with ``d`` the channel's propagation
    direction.  ``device = None`` means the unit of the datasheet.  Broadcasts over ``u``
    and ``t``.
    """
    d = GEOMETRY[channel].direction
    u_arr = np.asarray(u, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)
    if device is None:
        return t_arr - (d * u_arr + 0.5 * config.aperture) / config.sound_speed
    state = device.channel(channel)
    return t_arr - state.latency - (d * u_arr + 0.5 * config.aperture) / state.sound_speed


class Reconstruction:
    """Band-limited continuous-time reconstruction of the sampled RF waveforms.

    The voltage is represented as ``V(t) = Re[ z(t) exp(2 pi i f_c t) ]`` with ``z`` the
    complex envelope relative to the center frequency ``f_c`` (obtained from the samples
    by an FFT), which is then interpolated to arbitrary times.  ``V`` is zero before the
    first and after the last sample.  When a ``device`` is given, the spectrum of every
    channel is multiplied by that channel's drive response before the envelope is formed.
    """

    #: The envelope is tabulated on a grid this many times finer than the DAC clock.
    OVERSAMPLE = 2

    def __init__(self, drive: RFDrive, device: DeviceState | None = None) -> None:
        cfg = drive.config
        self.config = cfg
        self.device = nominal_device(cfg) if device is None else device
        self.rate = cfg.sample_rate * self.OVERSAMPLE
        n = drive.n_samples
        pad = 4096
        m = int(2 ** math.ceil(math.log2(n + 2 * pad)))
        self._offset = (m - n) // 2
        self.t_first = 0.0
        self.t_last = drive.duration
        t_grid = (np.arange(m * self.OVERSAMPLE) / self.rate) - self._offset / cfg.sample_rate
        down = np.exp(-1j * _TWO_PI * cfg.center_frequency * t_grid)
        self._t0 = -self._offset / cfg.sample_rate
        self.envelope: dict[str, np.ndarray] = {}
        for name, arr in drive.samples.items():
            if not np.any(arr):
                self.envelope[name] = np.zeros(1, dtype=np.complex128)
                continue
            padded = np.zeros(m, dtype=np.float64)
            padded[self._offset : self._offset + n] = arr
            spectrum = np.fft.fft(padded)
            keep = m // 2 + 1
            analytic = np.zeros(m * self.OVERSAMPLE, dtype=np.complex128)
            analytic[:keep] = spectrum[:keep]
            analytic[1 : m // 2] *= 2.0
            state = self.device.channel(name)
            if not state.is_flat:
                freqs = np.arange(keep, dtype=np.float64) * (cfg.sample_rate / m)
                analytic[:keep] *= state.response(freqs, cfg.center_frequency)
            self.envelope[name] = np.fft.ifft(analytic) * self.OVERSAMPLE * down

    def envelope_at(self, channel: str, t: np.ndarray) -> np.ndarray:
        """Complex envelope ``z`` of ``channel`` at times ``t`` (four-point polynomial interpolation)."""
        z = self.envelope[channel]
        t_arr = np.asarray(t, dtype=np.float64)
        if z.size == 1:
            return np.zeros(t_arr.shape, dtype=np.complex128)
        x = (t_arr - self._t0) * self.rate
        i = np.floor(x).astype(np.intp)
        s = x - i
        last = z.size - 1
        y0 = z[np.clip(i - 1, 0, last)]
        y1 = z[np.clip(i, 0, last)]
        y2 = z[np.clip(i + 1, 0, last)]
        y3 = z[np.clip(i + 2, 0, last)]
        sq = s * s
        cu = sq * s
        out = (
            (2.0 * cu - 3.0 * sq + 1.0) * y1
            + (cu - 2.0 * sq + s) * (0.5 * (y2 - y0))
            + (-2.0 * cu + 3.0 * sq) * y2
            + (cu - sq) * (0.5 * (y3 - y1))
        )
        silent = (t_arr < self.t_first) | (t_arr > self.t_last)
        return np.where(silent, 0.0, out)

    def voltage(self, channel: str, t: np.ndarray) -> np.ndarray:
        """Reconstructed RF voltage of ``channel`` at times ``t`` (DAC full-scale units)."""
        t_arr = np.asarray(t, dtype=np.float64)
        z = self.envelope_at(channel, t_arr)
        phase = _TWO_PI * self.config.center_frequency * t_arr
        return z.real * np.cos(phase) - z.imag * np.sin(phase)


def acoustic_amplitude(
    recon: Reconstruction, channel: str, u: np.ndarray, t: np.ndarray | float
) -> np.ndarray:
    """Acoustic amplitude (in units of the RF voltage) at position ``u`` and time ``t``.

    Equal to the RF voltage at the emission time inside the crystal and to zero outside
    it (when ``config.confined``).  Broadcasts over ``u`` and ``t``.
    """
    cfg = recon.config
    u_arr = np.asarray(u, dtype=np.float64)
    wave = recon.voltage(channel, emission_time(u_arr, t, channel, cfg, recon.device))
    if cfg.confined:
        wave = np.where(np.abs(u_arr) <= 0.5 * cfg.aperture, wave, 0.0)
    return wave


def passband(
    nu: np.ndarray, channel: str, config: SystemConfig, device: DeviceState | None = None
) -> np.ndarray:
    """Transmission of the order-selecting angular filter versus spatial frequency [1/m].

    The filter is centred on the direction of the first order at the centre frequency
    and its width is fixed in acoustic frequency, so it follows the crystal's actual
    acoustic velocity.
    """
    d = GEOMETRY[channel].direction
    v = config.sound_speed if device is None else device.channel(channel).sound_speed
    offset = np.abs(np.asarray(nu, dtype=np.float64) - d * config.center_frequency / v) * v
    flat, stop = config.passband_flat, config.passband_stop
    x = np.clip((offset - flat) / (stop - flat), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(math.pi * x))


def first_order(
    recon: Reconstruction, channel: str, t: np.ndarray, u_grid: np.ndarray
) -> np.ndarray:
    """First-order amplitude transmission of one AOD on the aperture grid.

    Parameters
    ----------
    t:
        Observation times [s], shape ``(K,)``.
    u_grid:
        Uniform aperture grid [m], shape ``(N,)``, resolving the acoustic carrier.

    Returns
    -------
    Complex array of shape ``(K, N)``: the factor by which this AOD multiplies the
    optical field, referred to the propagation direction of the first order at the
    center frequency.
    """
    cfg = recon.config
    t_col = np.atleast_1d(np.asarray(t, dtype=np.float64))[:, None]
    u = np.asarray(u_grid, dtype=np.float64)[None, :]
    t_em = emission_time(u, t_col, channel, cfg, recon.device)
    z = recon.envelope_at(channel, t_em)
    phase = _TWO_PI * cfg.center_frequency * t_em
    cos, sin = np.cos(phase), np.sin(phase)
    wave = z.real * cos - z.imag * sin
    if cfg.confined:
        wave = np.where(np.abs(u) <= 0.5 * cfg.aperture, wave, 0.0)
    transmission = np.exp(1j * cfg.full_scale_index * wave)
    # A smooth taper keeps the periodic transform free of edge artefacts; it is
    # divided out again below.
    taper = np.exp(-((u / cfg.beam_radius) ** 2))
    spectrum = np.fft.fft(taper * transmission, axis=-1)
    du = float(u_grid[1] - u_grid[0])
    spectrum *= passband(np.fft.fftfreq(u_grid.size, du), channel, cfg, recon.device)[
        None, :
    ]
    selected = np.fft.ifft(spectrum, axis=-1)
    selected *= cos + 1j * sin
    return selected / taper


__all__ = ["Reconstruction", "acoustic_amplitude", "emission_time", "first_order", "passband"]
