"""Input beam and propagation from the AOD plane to the focal volume of the objective.

Scalar, paraxial model.  The field just behind the stack is

    P(x, y, t) = E_in(x, y) * a_Ax(x, t) * a_Bx(x, t) * a_Ay(y, t) * a_By(y, t)

(``a`` = first-order transmission of each AOD, see :mod:`tweezerlab.acoustics`), which
factorises into an x part and a y part.  The AOD plane is the back focal plane of an
ideal objective of focal length ``F``, so the field in the focal volume is

    U(X, Y, Z, t) = (1 / (lambda F)) * Int Int P(x, y, t)
                      * exp( -i k (x X + y Y) / F )
                      * exp( +i k Z (x^2 + y^2) / (2 F^2) ) dx dy

with ``k = 2 pi / lambda``.  Constant phase factors common to the whole field are
dropped.  ``(X, Y)`` are transverse coordinates in the focal region (same orientation as
the aperture coordinates), ``Z`` is the axial coordinate measured from the nominal focal
plane, **positive toward the objective**.  The propagation time of the light is
neglected.  With a unit-power input beam, ``|U|^2`` integrates over any plane
``Z = const`` to the fraction of the input power that reaches the focal volume, so
intensities are in units of (input power) / m^2.
"""

from __future__ import annotations

import math

import numpy as np

from .config import SystemConfig


def input_beam(u: np.ndarray, config: SystemConfig) -> np.ndarray:
    """One transverse factor of the unit-power Gaussian input field at the AOD plane.

    ``E_in(x, y) = input_beam(x) * input_beam(y)`` and ``Int |input_beam|^2 du = 1``.
    """
    w = config.beam_radius
    u_arr = np.asarray(u, dtype=np.float64)
    return (2.0 / (math.pi * w * w)) ** 0.25 * np.exp(-((u_arr / w) ** 2))


def propagate_axis(
    pupil: np.ndarray,
    u: np.ndarray,
    coords: np.ndarray,
    z: np.ndarray,
    config: SystemConfig,
    shift: np.ndarray | None = None,
) -> np.ndarray:
    """One transverse factor of the focal field.

    Parameters
    ----------
    pupil:
        Complex pupil factor of one axis on the grid ``u``, shape ``(K, N)``.
    u:
        Uniform aperture grid [m], shape ``(N,)``.
    coords:
        Transverse focal coordinates [m], shape ``(M,)`` (any spacing).
    z:
        Axial coordinates [m], shape ``(L,)``.
    shift:
        Optional per-row displacement [m], shape ``(K,)``: row ``k`` is evaluated at
        ``coords + shift[k]``.

    Returns
    -------
    Complex array of shape ``(K, L, M)``.
    """
    p = np.atleast_2d(np.asarray(pupil, dtype=np.complex128))
    u_arr = np.asarray(u, dtype=np.float64)
    x = np.atleast_1d(np.asarray(coords, dtype=np.float64))
    z_arr = np.atleast_1d(np.asarray(z, dtype=np.float64))
    lam, focal = config.wavelength, config.focal_length
    kappa = config.wavenumber / focal
    du = float(u_arr[1] - u_arr[0])
    if shift is not None:
        s = np.asarray(shift, dtype=np.float64).reshape(-1, 1)
        p = p * np.exp(-1j * kappa * s * u_arr[None, :])
    kernel = np.exp(-1j * kappa * np.outer(u_arr, x)) * (du / math.sqrt(lam * focal))
    axial_phase = config.wavenumber / (2.0 * focal * focal) * u_arr * u_arr
    out = np.empty((p.shape[0], z_arr.size, x.size), dtype=np.complex128)
    for j, zj in enumerate(z_arr):
        out[:, j, :] = (p * np.exp(1j * zj * axial_phase)[None, :]) @ kernel
    return out


__all__ = ["input_beam", "propagate_axis"]
