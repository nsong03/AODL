"""
################################################################################
#   NOT FOR THE SOLVER -- internal naive baseline.  Ships in NEITHER bundle.   #
################################################################################

Naive baseline: a conforming submission that knows the physics of the stack as well as
the reference solver does (it uses the same synthesis, copied verbatim below) but trusts
the datasheet: nominal acoustic velocity, no latency beyond half the nominal aperture
crossing time, flat unit drive response.  It never calls ``env.probe``.  This is the
plausible weak solution the thresholds must reject: everything it gets wrong is something
that can only be found by measuring the installed unit.
"""

from __future__ import annotations

import math

import numpy as np

CH_AXIS = {"Ax": 0, "Bx": 0, "Ay": 1, "By": 1}
ETA = 0.5  # hand-over duty of the A window
B_MARGIN = 0.04  # extra half-width of the B window, in ladder steps
B_EDGE = 0.10  # raised-cosine edge of the B window, in ladder steps


def _smooth_step(q):
    q = np.clip(q, 0.0, 1.0)
    return q**3 * (10.0 + q * (-15.0 + 6.0 * q))


def path(request: dict, t: np.ndarray, axis: int) -> np.ndarray:
    """Target centre coordinate along ``axis`` at times ``t``."""
    wp = request["waypoints"]
    out = np.full(t.shape, wp[0][1 + axis])
    for a, b in zip(wp[:-1], wp[1:]):
        out = out + (b[1 + axis] - a[1 + axis]) * _smooth_step((t - a[0]) / (b[0] - a[0]))
    return out


def _window_a(g: np.ndarray) -> np.ndarray:
    x = np.abs(g)
    theta = (math.pi / (2.0 * ETA)) * (x - 0.5) + 0.25 * math.pi
    return np.where(x <= 0.5 * (1.0 - ETA), 1.0, np.where(x >= 0.5 * (1.0 + ETA), 0.0, np.cos(np.clip(theta, 0.0, 0.5 * math.pi))))


def _window_b(g: np.ndarray, lo: float, hi: float) -> np.ndarray:
    def edge(d):
        return np.sin(0.5 * math.pi * np.clip(d / B_EDGE, 0.0, 1.0)) ** 2
    return edge(g - lo) * edge(hi - g)


def synthesize(request: dict, sheet: dict, cal: dict, duration: float,
               index_a: float, index_b: float, weights: dict | None = None,
               fs_limit: float = 0.98) -> dict:
    """Final waveforms for ``request``.

    ``cal[channel] = {"v": speed, "lead": seconds, "resp": callable(detuning)->rad per
    unit sample}``.  ``index_a`` / ``index_b``: phase-modulation index [rad] of an A tone
    and of each B tone.  ``weights[axis]``: optional per-column amplitude factors.
    """
    fs = sheet["sample_rate"]
    lam, focal = sheet["wavelength"], sheet["focal_length"]
    n = int(math.floor(duration * fs)) + 1
    t = np.arange(n) / fs
    z = float(request["z_target"])
    out = {}
    for axis, (name_a, name_b, pitch, n_sites) in enumerate((
        ("Ax", "Bx", request["pitch_x"], request["n_x"]),
        ("Ay", "By", request["pitch_y"], request["n_y"]),
    )):
        v_a, v_b = cal[name_a]["v"], cal[name_b]["v"]
        phidot = z / (lam * focal**2 * (1.0 / v_a + 1.0 / v_b))
        psidot = phidot * lam * focal / pitch
        xi = 0.5 * axis if z != 0.0 else 0.0
        half = n_sites // 2
        b_lo = -half - 0.5 * (1.0 + ETA) - B_MARGIN - B_EDGE
        b_hi = (n_sites - half - 1) + 0.5 * (1.0 + ETA) + B_MARGIN + B_EDGE
        col_w = None if weights is None else np.asarray(weights[axis], dtype=float)
        for name, sign in ((name_a, -1.0), (name_b, +1.0)):
            v = cal[name]["v"]
            tau = t + cal[name]["lead"]
            t_ref = request["window"][0]
            psi = psidot * (tau - t_ref)
            kappa = v * v / (lam * focal * (v_a + v_b))
            step = pitch * v / (lam * focal)
            base = sign * kappa * path(request, tau, axis) + v * phidot * (tau - t_ref)
            theta = 2.0 * math.pi * np.concatenate(([0.0], np.cumsum(0.5 * (base[1:] + base[:-1])))) / fs
            carrier = 2.0 * math.pi * sheet["center_frequency"] * t
            is_a = sign < 0
            lo, hi = (-0.5 * (1 + ETA), 0.5 * (1 + ETA)) if is_a else (b_lo, b_hi)
            comb = 0.0 if is_a else 0.5 * step * (1 if n_sites % 2 == 0 else 0)
            n_min = int(math.floor(lo - xi - psi.max())) - 1
            n_max = int(math.ceil(hi - xi - psi.min())) + 1
            wave = np.zeros(n)
            width = 1 if is_a else n_sites + 1
            for k in range(n_min, n_max + 1):
                g = psi + k + xi
                live = np.nonzero((g > lo) & (g < hi))[0]
                if live.size == 0:
                    continue
                sl = slice(live[0], live[-1] + 1)
                gs = g[sl]
                win = _window_a(gs) if is_a else _window_b(gs, b_lo, b_hi)
                f = base[sl] + (k + xi) * step + comb
                amp = (index_a if is_a else index_b) * win / cal[name]["resp"](f)
                if not is_a and col_w is not None and z == 0.0:
                    amp = amp * col_w[k + half]
                phase0 = 0.0 if is_a else 2.0 * math.pi * ((k * (k - 1) // 2) % width) / width
                wave[sl] += amp * np.cos(
                    carrier[sl] + theta[sl] + 2.0 * math.pi * ((k + xi) * step + comb) * t[sl] + phase0
                )
            peak = np.max(np.abs(wave))
            if peak > fs_limit:
                wave *= fs_limit / peak
            out[name] = wave.astype(np.float32)
    return out



def solve(env) -> None:
    info = env.public_info()
    sheet, request = info["datasheet"], info["request"]
    cal = {
        name: {
            "v": sheet["sound_speed"],
            "lead": sheet["aperture"] / (2.0 * sheet["sound_speed"]),
            "resp": lambda f: sheet["full_scale_index"] * np.ones_like(f),
        }
        for name in sheet["channels"]
    }
    index_a, index_b = {"planar": (0.90, 0.15), "displaced": (0.48, 0.18)}[request["kind"]]
    duration = min(max(request["window"][1] + 20.0e-6, request["min_duration"]), request["max_duration"])
    env.submit(synthesize(request, sheet, cal, duration, index_a, index_b))
