"""Tweezer paths: position [um] as a function of time [us].

Build one from the constructors below, join several with ``+``, or wrap any
function of time with :func:`parametric`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline


def _constant_acceleration(u):
    return np.where(u < 0.5, 2 * u**2, 1 - 2 * (1 - u) ** 2)


#: Motion profiles: fraction of the path travelled against fraction of time.
PROFILES: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "minjerk": lambda u: u**3 * (10 - 15 * u + 6 * u**2),
    "constant_jerk": lambda u: u**2 * (3 - 2 * u),
    "sine": lambda u: np.sin(0.5 * np.pi * u) ** 2,
    "constant_acceleration": _constant_acceleration,
    "linear": lambda u: u,
}


@dataclass(frozen=True)
class Trajectory:
    """A path ``func(t) -> (3, N)`` on ``0 <= t <= duration``; it holds its end points outside."""

    duration: float
    func: Callable[[np.ndarray], np.ndarray]

    def __post_init__(self) -> None:
        if not self.duration > 0:
            raise ValueError("duration must be positive")

    def __call__(self, t) -> np.ndarray:
        """Position at time(s) ``t``, shape ``(3, N)``."""
        t = np.clip(np.atleast_1d(np.asarray(t, float)), 0.0, self.duration)
        out = np.asarray(self.func(t), float)
        if out.shape != (3, t.size):
            raise ValueError(f"trajectory must return shape (3, {t.size}), got {out.shape}")
        if not np.isfinite(out).all():
            raise ValueError("trajectory returned a non-finite position")
        return out

    @property
    def start(self) -> np.ndarray:
        """First point."""
        return self(0.0)[:, 0]

    @property
    def end(self) -> np.ndarray:
        """Last point."""
        return self(self.duration)[:, 0]

    def __add__(self, other: Trajectory) -> Trajectory:
        """Run ``other`` after this path. The two must meet."""
        if not np.allclose(self.end, other.start, atol=1e-3):
            raise ValueError(f"paths do not meet: {self.end} um then {other.start} um")
        first = self

        def joined(t):
            return np.where(t <= first.duration, first(t), other(t - first.duration))

        return Trajectory(self.duration + other.duration, joined)


def _point(p) -> np.ndarray:
    p = np.asarray(p, float)
    if p.shape != (3,):
        raise ValueError(f"a point is (x, y, z) in um, got shape {p.shape}")
    return p


def _profile(profile) -> Callable:
    if callable(profile):
        return profile
    try:
        return PROFILES[profile]
    except KeyError:
        raise ValueError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}") from None


def hold(point, duration: float) -> Trajectory:
    """Stay at ``point``."""
    p = _point(point)
    return Trajectory(duration, lambda t: np.repeat(p[:, None], t.size, axis=1))


def line(start, stop, duration: float, profile="minjerk") -> Trajectory:
    """Straight line from ``start`` to ``stop`` with a motion profile (a name or a function)."""
    a, b, s = _point(start), _point(stop), _profile(profile)
    return Trajectory(duration, lambda t: a[:, None] + (b - a)[:, None] * s(t / duration))


def waypoints(points: Sequence, durations: Sequence[float], profile="minjerk") -> Trajectory:
    """Visit ``points`` in turn along straight lines, resting at each one."""
    if len(points) != len(durations) + 1 or not durations:
        raise ValueError("need one duration per leg: len(points) == len(durations) + 1")
    legs = [
        line(a, b, d, profile) for a, b, d in zip(points[:-1], points[1:], durations, strict=True)
    ]
    path = legs[0]
    for leg in legs[1:]:
        path = path + leg
    return path


def helix(radius: float, height: float, turns: float, duration: float, profile="minjerk"):
    """Climb from ``(radius, 0, 0)`` to ``z = height`` while circling the z axis."""
    s = _profile(profile)

    def func(t):
        u = s(t / duration)
        angle = 2 * np.pi * turns * u
        return np.stack([radius * np.cos(angle), radius * np.sin(angle), height * u])

    return Trajectory(duration, func)


def parametric(func: Callable, duration: float) -> Trajectory:
    """Wrap ``func(t) -> (x, y, z)``. Each coordinate may be an array or a constant."""

    def stacked(t):
        return np.stack([np.broadcast_to(np.asarray(c, float), t.shape) for c in func(t)])

    return Trajectory(duration, stacked)


def from_samples(t, xyz) -> Trajectory:
    """Smooth path through measured or precomputed samples ``xyz`` of shape ``(N, 3)``."""
    t, xyz = np.asarray(t, float), np.asarray(xyz, float)
    if t.ndim != 1 or xyz.shape != (t.size, 3) or t.size < 2:
        raise ValueError("need t of shape (N,) and xyz of shape (N, 3) with N >= 2")
    if np.any(np.diff(t) <= 0):
        raise ValueError("sample times must increase")
    spline = make_interp_spline(t - t[0], xyz, k=min(3, t.size - 1))
    return Trajectory(float(t[-1] - t[0]), lambda u: spline(u).T)
