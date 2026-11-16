"""Front door: RF waveforms in, optical field near the focus out."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .acoustics import Reconstruction, first_order
from .config import CHANNELS, GEOMETRY, SystemConfig
from .device import DeviceState, nominal_device
from .optics import input_beam, propagate_axis
from .rf import RFDrive

Offset = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


class Simulator:
    """Optical response of the AOD stack to one :class:`~tweezerlab.rf.RFDrive`.

    Time ``t = 0`` is the instant the first RF sample is applied to the transducers.
    All coordinates are SI: ``x, y`` transverse and ``z`` axial positions in the focal
    region of the objective [m] (``z = 0``: nominal focal plane, ``z > 0``: toward the
    objective).

    Because the pupil factorises (see :mod:`tweezerlab.optics`), fields are evaluated on
    tensor grids: 1-D arrays ``x``, ``y``, ``z`` in, arrays indexed ``[z, y, x]`` out.
    """

    def __init__(
        self,
        drive: RFDrive,
        config: SystemConfig | None = None,
        device: DeviceState | None = None,
    ) -> None:
        self.config = drive.config if config is None else config
        self.drive = drive
        #: Actual state of the unit; ``None`` selects the unit of the datasheet.
        self.device = nominal_device(self.config) if device is None else device
        self.recon = Reconstruction(drive, self.device)
        cfg = self.config
        n = cfg.grid_cells
        self._u_full = (np.arange(n, dtype=np.float64) - n // 2) * cfg.cell
        keep = np.arange(n // 2 % cfg.stride, n, cfg.stride)
        if cfg.confined:
            keep = keep[np.abs(self._u_full[keep]) <= 0.5 * cfg.aperture]
        self._keep = keep
        #: Aperture grid on which pupils are returned [m].
        self.u = self._u_full[keep]
        self._beam = input_beam(self.u, cfg)

    # ------------------------------------------------------------------ AOD plane
    def channel_transmission(self, channel: str, t: np.ndarray | float) -> np.ndarray:
        """First-order transmission of one AOD on :attr:`u`; shape ``(K, len(u))``."""
        return first_order(self.recon, channel, np.atleast_1d(t), self._u_full)[:, self._keep]

    def pupil(self, t: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
        """The two transverse factors ``(P_x(u, t), P_y(u, t))`` of the field behind the stack.

        Each has shape ``(K, len(u))`` for ``K`` observation times and includes one
        factor of the input beam, so that ``P(x, y, t) = P_x(x, t) * P_y(y, t)``.
        """
        times = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = []
        for axis in ("x", "y"):
            factor = self._beam[None, :].astype(np.complex128)
            for name in CHANNELS:
                if GEOMETRY[name].axis == axis:
                    factor = factor * self.channel_transmission(name, times)
            out.append(factor)
        return out[0], out[1]

    def diffracted_power(self, t: np.ndarray | float) -> np.ndarray:
        """Fraction of the input power behind the stack at each time; shape ``(K,)``."""
        px, py = self.pupil(t)
        du = float(self.u[1] - self.u[0])
        return (np.sum(np.abs(px) ** 2, axis=1) * du) * (np.sum(np.abs(py) ** 2, axis=1) * du)

    # ------------------------------------------------------------------ focal volume
    def field(self, t: float, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Complex field ``U[z, y, x]`` at the single instant ``t``."""
        px, py = self.pupil(float(t))
        ux = propagate_axis(px, self.u, x, z, self.config)[0]
        uy = propagate_axis(py, self.u, y, z, self.config)[0]
        return uy[:, :, None] * ux[:, None, :]

    def intensity(
        self,
        t: float,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        *,
        exposure: float = 0.0,
        n_sub: int = 64,
        offset: Offset | None = None,
    ) -> np.ndarray:
        """Intensity ``I[z, y, x]`` around time ``t`` in units of (input power) / m^2.

        ``exposure = 0`` returns the instantaneous ``|U|^2``.  Light that reaches the same
        point through different combinations of acoustic frequencies has different optical
        frequencies, so the instantaneous intensity generally oscillates at RF difference
        frequencies; a slow detector (or an atom) responds to the average.  With
        ``exposure > 0`` the result is the mean of ``|U|^2`` over ``n_sub`` instants
        ``t_k = t + exposure * ((k + 1/2) / n_sub - 1/2)`` that uniformly cover the
        interval ``[t - exposure/2, t + exposure/2]``.

        ``offset`` makes the detector move during the exposure: a callable
        ``offset(t_k) -> (dx, dy)`` (arrays, metres); sub-frame ``k`` is evaluated at
        ``(x + dx_k, y + dy_k)``.  Use it to average in a frame that follows a moving
        object.
        """
        times = self.subframe_times(t, exposure, n_sub)
        return self.intensity_at(times, x, y, z, offset=offset)

    @staticmethod
    def subframe_times(t: float, exposure: float, n_sub: int) -> np.ndarray:
        """The sampling instants used by :meth:`intensity`."""
        if exposure <= 0.0:
            return np.array([float(t)])
        k = np.arange(int(n_sub), dtype=np.float64)
        return float(t) + float(exposure) * ((k + 0.5) / int(n_sub) - 0.5)

    def intensity_at(
        self,
        times: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        *,
        offset: Offset | None = None,
    ) -> np.ndarray:
        """Mean of ``|U|^2`` over the given instants; ``I[z, y, x]``."""
        times = np.atleast_1d(np.asarray(times, dtype=np.float64))
        px, py = self.pupil(times)
        dx = dy = None
        if offset is not None:
            dx, dy = (np.broadcast_to(np.asarray(d, dtype=np.float64), times.shape)
                      for d in offset(times))
        ax = np.abs(propagate_axis(px, self.u, x, z, self.config, dx)) ** 2
        ay = np.abs(propagate_axis(py, self.u, y, z, self.config, dy)) ** 2
        out = np.empty((ax.shape[1], ay.shape[2], ax.shape[2]), dtype=np.float64)
        for j in range(ax.shape[1]):
            out[j] = ay[:, j, :].T @ ax[:, j, :]
        return out / times.size


__all__ = ["Simulator"]
