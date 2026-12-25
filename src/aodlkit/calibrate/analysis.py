"""Spot photometry and the few fits the calibration needs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import curve_fit
from scipy.special import erf


class CalibrationError(RuntimeError):
    """A measurement did not look the way a working device would."""


@dataclass(frozen=True)
class Spot:
    """A tweezer on the sensor. Positions and radii in pixels."""

    column: float
    row: float
    radius: tuple[float, float]  #: 1/e^2 radius along (column, row)


def find_spot(image: np.ndarray) -> Spot:
    """Locate the brightest spot with an iterated Gaussian-weighted centroid.

    The weight converges to the size of the spot, which makes the result insensitive to
    noise and stray light far from it. For a Gaussian spot the radius is unbiased.
    """
    smooth = uniform_filter(image, 5)
    row, col = np.unravel_index(np.argmax(smooth), image.shape)
    if smooth[row, col] < 6 * _noise(image) / 5:
        raise CalibrationError("no tweezer visible on the camera")
    center, sigma = np.array([col, row], float), np.array([4.0, 4.0])
    for _ in range(60):
        half = np.maximum(4 * sigma, 8).astype(int)
        lo = np.maximum((center - half).astype(int), 0)
        hi = np.minimum((center + half).astype(int) + 1, image.shape[::-1])
        patch = image[lo[1] : hi[1], lo[0] : hi[0]]
        axes = [np.arange(lo[k], hi[k]) for k in (0, 1)]
        weights = [np.exp(-0.5 * ((axes[k] - center[k]) / sigma[k]) ** 2) for k in (0, 1)]
        marginal = [weights[0] * (weights[1] @ patch), weights[1] * (patch @ weights[0])]
        total = marginal[0].sum()
        if total <= 0:
            raise CalibrationError("lost the tweezer while centring on it")
        new = np.array([(m * a).sum() / total for m, a in zip(marginal, axes, strict=True)])
        var = np.array(
            [(m * (a - c) ** 2).sum() / total for m, a, c in zip(marginal, axes, new, strict=True)]
        )
        # A matched Gaussian weight halves the variance.
        updated = np.sqrt(np.clip(2 * var, 0.5, (0.25 * max(image.shape)) ** 2))
        done = np.abs(new - center).max() < 1e-3 and np.abs(updated / sigma - 1).max() < 1e-3
        center, sigma = new, updated
        if done:
            break
    return Spot(float(center[0]), float(center[1]), (float(2 * sigma[0]), float(2 * sigma[1])))


def box_power(image: np.ndarray, column: float, row: float, half: int) -> float:
    """Total counts in a square of half-width ``half`` pixels, less the local background."""
    r, c = round(row), round(column)
    rows = slice(max(r - half, 0), r + half + 1)
    cols = slice(max(c - half, 0), c + half + 1)
    patch = image[rows, cols]
    edge = np.concatenate([patch[:3].ravel(), patch[-3:].ravel()])
    return float(patch.sum() - edge.mean() * patch.size)


def _noise(image: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(image - np.median(image)))) + 1e-12


def fit(model: Callable, x, y, guess) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit returning parameters and one-sigma errors."""
    try:
        # "trf" keeps a sensible derivative step even when a guess is almost zero.
        best, cov = curve_fit(model, x, y, p0=guess, method="trf", x_scale="jac")
    except RuntimeError as error:
        raise CalibrationError(f"fit failed: {error}") from None
    sigma = np.sqrt(np.diag(cov))
    if not (np.isfinite(best).all() and np.isfinite(sigma).all()):
        raise CalibrationError(f"the {model.__name__} fit is not constrained by the data")
    return best, sigma


def gaussian(x, height, center, sigma):
    """Gaussian peak."""
    return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)


def aperture_power(s, height, center, half_width, sigma):
    """Power of a Gaussian beam through a slot, against slot position."""
    root = np.sqrt(2) * abs(sigma)
    return (
        0.5
        * height
        * (erf((s - center + half_width) / root) - erf((s - center - half_width) / root))
    )


@dataclass(frozen=True)
class PeakScan:
    """A one-dimensional scan with a Gaussian fitted to its peak."""

    x: np.ndarray
    y: np.ndarray
    center: float
    sigma: float  #: uncertainty of ``center``
    fitted: tuple[float, float, float]  #: height, centre, width


def scan_peak(measure: Callable[[float], float], lo: float, hi: float, step: float) -> PeakScan:
    """Find the peak of ``measure`` with a coarse scan, then a fine one around it."""
    coarse = np.arange(lo, hi + 0.5 * step, step)
    y = np.array([measure(v) for v in coarse])
    top = int(np.argmax(y))
    noise = _noise(y[y < 0.2 * y[top]]) if (y < 0.2 * y[top]).sum() > 3 else 0.0
    if y[top] <= 0 or y[top] < 5 * noise:
        raise CalibrationError("no peak found in the scan")
    if top in (0, coarse.size - 1):
        raise CalibrationError(
            f"the peak lies outside the scan ({lo:g} to {hi:g}); widen it or improve the coarse "
            "alignment"
        )
    above = coarse[y > 0.4 * y[top]]
    width = max(0.5 * float(np.ptp(above)), step)
    fine = np.linspace(coarse[top] - 1.8 * width, coarse[top] + 1.8 * width, 17)
    y_fine = np.array([measure(v) for v in fine])
    guess = (y_fine.max(), fine[int(np.argmax(y_fine))], 0.7 * width)
    best, error = fit(gaussian, fine, y_fine, guess)
    x_all, y_all = np.concatenate([coarse, fine]), np.concatenate([y, y_fine])
    order = np.argsort(x_all)
    return PeakScan(
        x_all[order],
        y_all[order],
        float(best[1]),
        float(error[1]),
        (float(best[0]), float(best[1]), abs(float(best[2]))),
    )
