"""The public recipe from which transport instances are drawn.

Both the visible calibration set and the evaluation set are produced by
:func:`build_instances`; they differ only in the base seed.  Every instance gets its own
independent random streams via ``numpy.random.SeedSequence.spawn``, so no two instances
-- and no two sets with different base seeds -- share any randomness.

Recipe of one request (:func:`draw_request`)
--------------------------------------------
* Array: 10 x 10 sites; ``pitch_x`` uniform in [9.5, 11.5] um, ``pitch_y`` uniform in
  [11.5, 13.5] um (rounded to 10 nm).
* Path: three way-points.  The first is uniform in a +-8 um square around the axis; each
  of the two legs has a length uniform in ``LEG_LENGTH`` and a direction drawn uniformly,
  redrawn until the way-point stays inside a +-``PATH_HALF_RANGE`` square.  The time of
  a leg is its length divided by a mean speed uniform in the ``speed`` range of the kind
  (rounded to 1 us).
* Timing: the graded window opens at ``WINDOW_START``; the first way-point is left
  ``REST`` later; the window closes ``REST`` + ``TAIL`` after the last way-point is
  reached.  The final waveforms may be between the end of the window and ``EXTRA``
  longer.
* ``kind = "planar"``: ``z_target = 0``.  ``kind = "displaced"``: ``|z_target|`` uniform
  in ``Z_RANGE`` with random sign; the legs are slower (see ``MEAN_SPEED``).

The state of the installed unit is drawn by :func:`tweezerlab.device.draw_device`.
"""

from __future__ import annotations

import math

import numpy as np

from .device import draw_device
from .instance import Instance
from .motion import MotionRequest

N_SITES = 10
PITCH_X_RANGE = (9.5e-6, 11.5e-6)
PITCH_Y_RANGE = (11.5e-6, 13.5e-6)
START_HALF_RANGE = 8.0e-6
PATH_HALF_RANGE = 30.0e-6
LEG_LENGTH = (22.0e-6, 38.0e-6)
#: Mean speed of a leg (length / time) [m/s]; the peak speed is 1.875 times larger.
MEAN_SPEED = {"planar": (0.26, 0.38), "displaced": (0.14, 0.20)}
Z_RANGE = (7.0e-6, 11.0e-6)
WINDOW_START = 40.0e-6
REST = 20.0e-6
TAIL = 20.0e-6
EXTRA = 100.0e-6

KINDS = ("planar", "displaced")


def draw_request(kind: str, rng: np.random.Generator) -> MotionRequest:
    """Draw one motion request of the given kind.  See the module docstring."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    pitch_x = round(float(rng.uniform(*PITCH_X_RANGE)), 8)
    pitch_y = round(float(rng.uniform(*PITCH_Y_RANGE)), 8)
    point = rng.uniform(-START_HALF_RANGE, START_HALF_RANGE, size=2)
    t = round(WINDOW_START + REST, 6)
    waypoints = [(t, round(float(point[0]), 8), round(float(point[1]), 8))]
    for _ in range(2):
        while True:
            length = rng.uniform(*LEG_LENGTH)
            angle = rng.uniform(0.0, 2.0 * math.pi)
            nxt = point + length * np.array([math.cos(angle), math.sin(angle)])
            if np.all(np.abs(nxt) <= PATH_HALF_RANGE):
                break
        speed = rng.uniform(*MEAN_SPEED[kind])
        t = t + round(length / speed, 6)
        point = nxt
        waypoints.append((round(t, 6), round(float(point[0]), 8), round(float(point[1]), 8)))
    z_target = 0.0
    if kind == "displaced":
        z_target = round(float(rng.choice([-1.0, 1.0]) * rng.uniform(*Z_RANGE)), 8)
    window_end = round(waypoints[-1][0] + REST + TAIL, 6)
    return MotionRequest(
        kind=kind,
        n_x=N_SITES,
        n_y=N_SITES,
        pitch_x=pitch_x,
        pitch_y=pitch_y,
        z_target=z_target,
        waypoints=tuple(waypoints),
        window=(WINDOW_START, window_end),
        min_duration=window_end,
        max_duration=round(window_end + EXTRA, 6),
    )


def build_instances(
    base_seed: int, n_planar: int, n_displaced: int, prefix: str
) -> list[Instance]:
    """Build ``n_planar`` planar and ``n_displaced`` displaced instances from one base seed.

    Instance ``k`` uses the ``k``-th child of ``SeedSequence(base_seed)``, which is split
    again into four independent streams: request, unit, camera noise, evaluation times.
    """
    kinds = ["planar"] * int(n_planar) + ["displaced"] * int(n_displaced)
    children = np.random.SeedSequence(int(base_seed)).spawn(len(kinds))
    counters = {kind: 0 for kind in KINDS}
    out: list[Instance] = []
    for kind, child in zip(kinds, children):
        s_request, s_device, s_noise, s_eval = child.spawn(4)
        request = draw_request(kind, np.random.default_rng(s_request))
        device = draw_device(np.random.default_rng(s_device))
        out.append(
            Instance(
                name=f"{prefix}-{kind}-{counters[kind]}",
                request=request,
                device=device,
                noise_seed=int(s_noise.generate_state(1)[0]),
                eval_seed=int(s_eval.generate_state(1)[0]),
            )
        )
        counters[kind] += 1
    return out


__all__ = [
    "EXTRA",
    "KINDS",
    "LEG_LENGTH",
    "MEAN_SPEED",
    "N_SITES",
    "PATH_HALF_RANGE",
    "PITCH_X_RANGE",
    "PITCH_Y_RANGE",
    "REST",
    "START_HALF_RANGE",
    "TAIL",
    "WINDOW_START",
    "Z_RANGE",
    "build_instances",
    "draw_request",
]
