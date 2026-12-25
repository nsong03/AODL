"""Put atoms in the moving light and see whether they stay.

The atoms are classical points that do not interact. They feel the light that the waveforms
really make, aberrations and ghosts included, because it comes from a :class:`Microscope`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .optics import Microscope

PLANCK = 6.62607015e-34  # J s
DALTON = 1.66053907e-27  # kg


@dataclass(frozen=True)
class Atom:
    """An atom and the depth of its trap."""

    mass: float = 86.909  #: [Da]; the default is rubidium 87
    trap_depth: float = 20.0  #: depth of a perfect tweezer, as a frequency U/h [MHz]

    @property
    def depth(self) -> float:
        """Trap depth per unit mass [um^2/us^2]."""
        return PLANCK * self.trap_depth * 1e6 / (self.mass * DALTON)

    def trap_frequency(self, config) -> tuple[float, float]:
        """Angular frequency of small oscillations, sideways and along z [rad/us]."""
        across = np.sqrt(4 * self.depth) / config.waist
        along = np.sqrt(2 * self.depth) / config.rayleigh_range
        return float(across), float(along)


@dataclass(frozen=True)
class Flight:
    """What happened to the atoms. Energies are in units of the trap depth."""

    t: np.ndarray  #: times at which positions were kept [us]
    offset: np.ndarray  #: atom minus path [um], shape (times, 3, atoms)
    energy: np.ndarray  #: final energy above the bottom of the trap; above 1 the atom is lost

    @property
    def survival(self) -> float:
        """Fraction of the atoms still trapped."""
        return float(np.mean(self.energy < 1))

    @property
    def heating(self) -> float:
        """Mean final energy of the atoms still trapped."""
        kept = self.energy[self.energy < 1]
        return float(kept.mean()) if kept.size else float("nan")


def carry(
    scope: Microscope,
    path: Callable,
    duration: float,
    *,
    atom: Atom | None = None,
    atoms: int = 300,
    start_energy: float = 0.05,
    step: float = 0.05,
    seed: int = 0,
    storage: float = 0.0,
) -> Flight:
    """Fly atoms along ``path`` in the light seen by ``scope``.

    ``path(t)`` returns the wanted x, y and z in um. Every atom starts with the same total
    energy, ``start_energy`` trap depths above the bottom, in a random direction. The light is
    computed on a grid that rides along with the path, 4 waists and 5 Rayleigh ranges wide;
    outside it atoms fly freely.

    ``storage`` adds a perfect tweezer of its own on the path, that many trap depths deep. With a
    fixed path and ``storage=1`` this shows what a passing array does to an atom at rest.
    """
    atom, c = atom or Atom(), scope.config
    count = int(np.ceil(duration / 0.25)) + 1
    frames = np.linspace(0.0, duration, count)
    where = np.asarray(path(frames), float)
    side = np.linspace(-4, 4, 49) * c.waist
    along = np.linspace(-5, 5, 41) * c.rayleigh_range
    light = [_grid(scope, axis, frames, where, side, along) for axis in (0, 1)]
    slope = [(np.gradient(g, side, axis=2), np.gradient(g, along, axis=1)) for g in light]

    def read(tables, axis, frame, weight, r):
        """Bilinear in space and linear in time, for each of ``tables``."""
        a = (r[axis] - side[0]) / (side[1] - side[0])
        b = (r[2] - along[0]) / (along[1] - along[0])
        inside = (a >= 0) & (a < side.size - 1) & (b >= 0) & (b < along.size - 1)
        i, j = np.where(inside, a, 0).astype(int), np.where(inside, b, 0).astype(int)
        a, b = a - i, b - j
        out = []
        for table in tables:
            now = (1 - weight) * table[frame] + weight * table[min(frame + 1, count - 1)]
            low = now[j, i] * (1 - a) + now[j, i + 1] * a
            high = now[j + 1, i] * (1 - a) + now[j + 1, i + 1] * a
            out.append(np.where(inside, low * (1 - b) + high * b, 0.0))
        return out

    def force(t, r):
        frame = min(int(t / frames[1]), count - 1)
        weight = t / frames[1] - frame
        x, dx, xz = read((light[0], *slope[0]), 0, frame, weight, r)
        y, dy, yz = read((light[1], *slope[1]), 1, frame, weight, r)
        pull = atom.depth * np.stack([dx * y, x * dy, xz * y + x * yz])
        if storage:
            wide = 1 + (r[2] / c.rayleigh_range) ** 2
            beam = 2 * (r[0] ** 2 + r[1] ** 2) / (wide * c.waist**2)
            deep = storage * atom.depth * np.exp(-beam) / wide
            pull -= deep * np.stack(
                [
                    4 * r[0] / (wide * c.waist**2),
                    4 * r[1] / (wide * c.waist**2),
                    2 * r[2] / (wide * c.rayleigh_range**2) * (1 - beam),
                ]
            )
        return pull, x * y

    # The atoms start at rest on average in a perfect tweezer at the start of the path.
    rng = np.random.default_rng(seed)
    across, up = atom.trap_frequency(c)
    kick = rng.normal(size=(6, atoms))
    kick *= np.sqrt(2 * start_energy * atom.depth / (kick**2).sum(0))
    r, v = kick[:3] / np.array([across, across, up])[:, None], kick[3:]

    steps = int(np.ceil(duration / step))
    dt = duration / steps
    grid = np.linspace(0, duration, steps + 1)
    track = np.asarray(path(grid), float)
    lab = r + track[:, :1]
    keep = max(steps // 200, 1)
    times, offsets = [0.0], [r.copy()]
    pull, _ = force(0.0, r)
    for k in range(steps):  # velocity Verlet
        v = v + 0.5 * dt * pull
        lab = lab + dt * v
        r = lab - track[:, k + 1 : k + 2]
        pull, _ = force(grid[k + 1], r)
        v = v + 0.5 * dt * pull
        if (k + 1) % keep == 0:
            times.append(grid[k + 1])
            offsets.append(r.copy())
    w2 = 1 + (r[2] / c.rayleigh_range) ** 2
    trap = np.exp(-2 * (r[0] ** 2 + r[1] ** 2) / (w2 * c.waist**2)) / w2
    energy = 0.5 * (v**2).sum(0) / atom.depth + 1 - trap
    return Flight(np.array(times), np.stack(offsets), energy)


def _grid(scope, axis, t, where, side, along):
    """Light of one axis around the path: shape (times, along, side)."""
    c = scope.config
    scale = c.wavelength * c.focal_length
    fine, _ = scope.pupil(axis, t[:1], points=576)
    ride = where[axis][:, None] * fine - where[2][:, None] * fine**2 / (2 * c.focal_length)
    ride = np.exp(-2j * np.pi / scale * ride).astype(np.complex64)
    # Seen from the path, the field near it varies slowly, so a quarter of the points will do.
    # Smooth before thinning out: otherwise tweezers 91 um away fold back onto the atoms.
    q = fine.reshape(-1, 4).mean(1)
    gap = q[1] - q[0]
    thin = np.clip(1 - np.abs(fine[:, None] - q) / gap, 0, None).astype(np.float32)
    lens = np.exp(1j * np.pi / (scale * c.focal_length) * np.outer(along, q**2))
    kernel = np.exp(-2j * np.pi / scale * np.outer(q, side)) / np.sinc(gap * side / scale) ** 2
    to_light = (lens.T[:, :, None] * kernel[:, None, :]).reshape(q.size, -1).astype(np.complex64)
    total = 0.0
    for shift, weight in zip(*scope._moments(), strict=True):
        field = (scope.pupil(axis, t + shift, points=fine.size)[1] * ride) @ thin
        near = field @ to_light
        total = total + np.float32(weight) * (near.real**2 + near.imag**2)
    norm = np.exp(-((fine / c.beam_radius) ** 2)).sum() ** 2
    return total.reshape(len(t), along.size, side.size) / (norm * scope._axis_level[axis])
