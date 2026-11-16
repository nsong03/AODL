"""Small measurement helpers for intensity data returned by the simulator."""

from __future__ import annotations

import numpy as np


def fit_gaussian_1d(coords: np.ndarray, profile: np.ndarray) -> tuple[np.ndarray, ...]:
    """Fit ``A exp(-2 (x - c)^2 / w^2)`` to non-negative profiles along the last axis.

    Weighted least squares on ``log(profile)`` (weights ``profile^2``), so the bright
    core dominates and no iteration is needed.  ``profile`` may have extra batch
    axes in front.  Returns ``(c, w, A)``; entries are ``nan`` where the data have no maximum.
    """
    x = np.asarray(coords, dtype=np.float64)
    p = np.asarray(profile, dtype=np.float64)
    x0 = 0.5 * (x[0] + x[-1])
    scale = 0.5 * (x[-1] - x[0])
    s = (x - x0) / scale
    floor = np.max(p, axis=-1, keepdims=True) * 1e-12 + 1e-300
    q = np.maximum(p, floor)
    w = q * q
    logq = np.log(q)
    m = [np.sum(w * s**n, axis=-1) for n in range(5)]
    r = [np.sum(w * logq * s**n, axis=-1) for n in range(3)]
    mat = np.stack(
        [
            np.stack([m[0], m[1], m[2]], axis=-1),
            np.stack([m[1], m[2], m[3]], axis=-1),
            np.stack([m[2], m[3], m[4]], axis=-1),
        ],
        axis=-2,
    )
    rhs = np.stack(r, axis=-1)[..., None]
    try:
        sol = np.linalg.solve(mat, rhs)[..., 0]
    except np.linalg.LinAlgError:
        sol = np.full(rhs.shape[:-1], np.nan)
    a, b, c = sol[..., 0], sol[..., 1], sol[..., 2]
    good = c < 0.0
    c_safe = np.where(good, c, -1.0)
    centre = np.where(good, x0 - scale * b / (2.0 * c_safe), np.nan)
    radius = np.where(good, scale * np.sqrt(-2.0 / c_safe), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        amplitude = np.where(good, np.exp(a - b * b / (4.0 * c_safe)), np.nan)
    return centre, radius, amplitude


def _vertex(y0: float, y1: float, y2: float) -> tuple[float, float]:
    """Offset (in grid steps) and value of the vertex of a parabola through three points."""
    denom = y0 - 2.0 * y1 + y2
    if denom >= 0.0:
        return 0.0, y1
    shift = 0.5 * (y0 - y2) / denom
    shift = float(np.clip(shift, -1.0, 1.0))
    return shift, y1 - 0.25 * (y0 - y2) * shift


def refine_peak(volume: np.ndarray, index: tuple[int, int, int]) -> tuple[float, np.ndarray]:
    """Sub-grid estimate of a local maximum of ``volume[z, y, x]`` near ``index``.

    Fits a parabola to ``log(volume)`` through the three points around ``index`` along
    every axis.  Returns ``(peak value, fractional index offsets (dz, dy, dx))``.
    """
    logv = np.log(np.maximum(volume, 1e-300))
    centre = logv[index]
    total = centre
    shifts = np.zeros(3)
    for axis in range(3):
        n = volume.shape[axis]
        i = index[axis]
        if i == 0 or i == n - 1:
            continue
        lo = list(index)
        hi = list(index)
        lo[axis] -= 1
        hi[axis] += 1
        shift, value = _vertex(logv[tuple(lo)], centre, logv[tuple(hi)])
        shifts[axis] = shift
        total += value - centre
    return float(np.exp(total)), shifts


def locate_spot(
    volume: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    half_width: float | None = None,
) -> dict[str, float]:
    """Characterise the brightest spot inside ``volume[z, y, x]``.

    Parameters
    ----------
    volume, x, y, z:
        Intensity on a tensor grid (uniform spacing along each axis).
    half_width:
        Half-width [m] of the transverse window, centred on the brightest voxel, used for
        the profile fits.  ``None`` uses the whole transverse extent.

    Returns
    -------
    Dictionary with

    ``peak``
        peak intensity (sub-grid refined),
    ``x, y, z``
        position of the spot: ``z`` is the mean of the two axial positions ``zx, zy`` at
        which the fitted transverse radii along x and along y are smallest, and ``x, y`` are
        the fitted profile centres interpolated to that plane,
    ``zx, zy``
        those two axial positions,
    ``wx, wy``
        the minimum fitted 1/e^2 radii along x and y,
    ``power``
        intensity integrated over the transverse window in the plane nearest ``z``,
    ``edge``
        ``1.0`` if the brightest voxel lies on the boundary of the volume, else ``0.0``.
    """
    vol = np.asarray(volume, dtype=np.float64)
    iz, iy, ix = np.unravel_index(int(np.argmax(vol)), vol.shape)
    edge = float(
        iz in (0, vol.shape[0] - 1) or iy in (0, vol.shape[1] - 1) or ix in (0, vol.shape[2] - 1)
    )
    peak, _ = refine_peak(vol, (iz, iy, ix))
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    if half_width is None:
        sx = slice(0, x.size)
        sy = slice(0, y.size)
    else:
        nx = max(int(round(half_width / dx)), 2)
        ny = max(int(round(half_width / dy)), 2)
        sx = slice(max(ix - nx, 0), min(ix + nx + 1, x.size))
        sy = slice(max(iy - ny, 0), min(iy + ny + 1, y.size))
    sub = vol[:, sy, sx]
    xs, ys = x[sx], y[sy]
    cx, wx, _ = fit_gaussian_1d(xs, sub.sum(axis=1) * dy)
    cy, wy, _ = fit_gaussian_1d(ys, sub.sum(axis=2) * dx)
    zx, w0x = _axial_minimum(z, wx)
    zy, w0y = _axial_minimum(z, wy)
    zc = 0.5 * (zx + zy)
    out = {
        "peak": peak,
        "x": _interp(z, cx, zc),
        "y": _interp(z, cy, zc),
        "z": zc,
        "zx": zx,
        "zy": zy,
        "wx": w0x,
        "wy": w0y,
        "power": float("nan"),
        "edge": edge,
    }
    if np.isfinite(zc):
        plane = int(np.argmin(np.abs(z - zc)))
        out["power"] = float(sub[plane].sum() * dx * dy)
    return out


def _interp(z: np.ndarray, values: np.ndarray, at: float) -> float:
    good = np.isfinite(values)
    if not np.isfinite(at) or good.sum() < 2:
        return float("nan")
    return float(np.interp(at, z[good], values[good]))


def _axial_minimum(z: np.ndarray, radius: np.ndarray) -> tuple[float, float]:
    """Vertex of the parabola fitted to ``radius^2`` versus ``z`` around its minimum."""
    w2 = np.asarray(radius, dtype=np.float64) ** 2
    good = np.isfinite(w2)
    if good.sum() < 5:
        return float("nan"), float("nan")
    zg, wg = z[good], w2[good]
    i0 = int(np.argmin(wg))
    lo, hi = max(i0 - 4, 0), min(i0 + 5, zg.size)
    if hi - lo < 5:
        lo, hi = (0, min(5, zg.size)) if lo == 0 else (max(zg.size - 5, 0), zg.size)
    zz, ww = zg[lo:hi], wg[lo:hi]
    zm = zz.mean()
    c2, c1, c0 = np.polyfit(zz - zm, ww, 2)
    if c2 <= 0.0:
        return float(zg[i0]), float(np.sqrt(wg[i0]))
    vertex = -c1 / (2.0 * c2)
    vertex = float(np.clip(vertex, zg[0] - zm, zg[-1] - zm))
    w0sq = c0 + c1 * vertex + c2 * vertex * vertex
    return float(zm + vertex), float(np.sqrt(max(w0sq, 0.0)))


__all__ = ["fit_gaussian_1d", "locate_spot", "refine_peak"]
