"""
################################################################################
#   NOT FOR THE SOLVER -- internal reference solution.  Ships in NEITHER bundle. #
################################################################################

Reference transport solver: a conforming single-file submission (``solve(env)``) that
needs only numpy and scipy.  It (1) characterises the installed unit through the camera
and (2) synthesises the final waveforms from the calibrated numbers.  It is the proof
that every pass threshold of the task is reachable.

Part 1 -- calibration (all through ``env.probe``; about 25 probes, < 1 ms of gate time)
--------------------------------------------------------------------------------------
frame     All four channels at the centre frequency; a focus stack locates the optical
          axis on the sensor and the focus-stage setting of the focal plane.  The same
          frames give the brightness used to choose filter and gate for what follows.
speed     One channel at a time steps through 23 detunings (the others stay at the
          centre frequency).  The spot moves by ``d lambda F f / v``: a straight-line fit
          gives that crystal's acoustic velocity.  The spot energy at every step is
          proportional to ``J1(kappa(f) a)^2``: the shape of the drive response.
gain      One channel at a time steps through 10 amplitudes at the centre frequency;
          fitting ``C J1(kappa a)^2`` gives the absolute modulation index per unit
          sample, ``kappa(f_c)``.  Combined with the previous step: ``kappa(f)``.
lead      One channel at a time carries a slow linear frequency slope ``r`` (up, then
          down).  The focus moves at ``d lambda F r / v`` and its position at a known
          gate time says which RF sample is at the beam centre at that time, i.e. the
          total latency ``lead = latency + aperture / (2 v)``.  A pure slope keeps the
          centroid independent of the imaged plane; averaging the up and the down slope
          removes the small centroid offset caused by the response gradient.

Part 2 -- synthesis
-------------------
Physics (per axis; the two channels A and B of an axis counter-propagate)
------------------------------------------------------------------------
Let ``tau`` be the time at which an RF sample reaches the beam centre of its crystal,
``tau = t + lead_c`` with ``lead_c = latency_c + aperture / (2 v_c)``.  A tone of detuning
``f`` on channel ``c`` tilts the first order by ``d_c * lambda * f / v_c`` and a linear
frequency slope ``fdot`` adds the wavefront curvature of a cylindrical lens, so for a pair
of tones (one on A, one on B)

    X = lambda F (f_B / v_B - f_A / v_A)                      lateral position
    Z = lambda F^2 (fdot_A / v_A^2 + fdot_B / v_B^2)          axial position of the line focus

(Akemann et al., "Fast 3D imaging and photostimulation with acousto-optic lenses";
the four-channel array form follows arXiv:2510.11451, Table I / Eq. S19.)  The synthesis
therefore writes every tone as

    f_A^(a) = -kappa_A P(tau) + v_A phi(tau) + (a + xi) D_A
    f_B^(b) = +kappa_B P(tau) + v_B phi(tau) + (b + xi) D_B + D_B / 2

with ``kappa_c = v_c^2 / (lambda F (v_A + v_B))`` (the split of the lateral motion that
adds no curvature), ``D_c = pitch * v_c / (lambda F)`` and ``phidot = Z / (lambda F^2
(1/v_A + 1/v_B))``.  Tone ``a`` of A and tone ``b`` of B focus at ``P + (b - a + 1/2)
pitch``, whatever ``phi`` is.

For a permanent axial offset ``phi`` grows without bound, so tones are recycled
(fading-Shepard ladders, arXiv:2510.11451 Eqs. S24-S28): with the ladder coordinate
``g = psi + n + xi`` (``psi = phi lambda F / pitch``), A tones carry the window
``cos(theta)`` of unit width (two neighbours cross-fade with ``cos^2 + sin^2 = 1`` in
intensity), B tones a rectangular window just wide enough to serve the ``n_sites``
columns for as long as any A partner is alive.  x and y ladders are interlaced
(``xi = 0`` and ``1/2``).  Unlike the repository default (a symmetric window ``M`` tones
wide, which needs a 12 x 12 array to keep a clean 10 x 10 interior), the B window here
is the minimal asymmetric one, so the only extra light is one column per side that is lit
during hand-overs only.

Every tone amplitude is divided by the measured drive response at its instantaneous
frequency, which restores the acoustic field of an ideal unit.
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


# =============================================================================
# Part 1: calibration through the camera
# =============================================================================
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import brentq, least_squares  # noqa: E402
from scipy.special import j1  # noqa: E402

CHANNELS = ("Ax", "Bx", "Ay", "By")
BASE_AMPLITUDE = 0.4  # sample amplitude of the channels that are not being scanned
STEP = 22.0e-6  # length of one staircase step [s]
SETTLE = 16.5e-6  # time after a step at which the aperture is certainly refilled [s]
TARGET_PEAK = 8000.0  # aimed-for electrons in the brightest pixel
HALF_WINDOW = 9  # half-size of the centroid window [pixels]
ENERGY_WINDOW = 5  # half-size of the window over which the spot energy is summed [pixels]


class Bench:
    """Thin layer over ``env``: staircase probes and spot analysis."""

    def __init__(self, env) -> None:
        self.env = env
        self.info = env.public_info()
        self.sheet = self.info["datasheet"]
        self.cam = self.info["camera"]
        self.fs = self.sheet["sample_rate"]
        self.fc = self.sheet["center_frequency"]
        self.rate0 = None  # peak electrons per second of gate at nd = 0, base tones
        self.axis = (0.0, 0.0)
        self.z_focus = 0.0

    # ---- waveforms
    def tone_set(self, n: int, scanned: str | None = None, detuning=None, amplitude=None) -> dict:
        t = np.arange(n) / self.fs
        base = BASE_AMPLITUDE * np.cos(2.0 * math.pi * self.fc * t)
        out = {name: base for name in CHANNELS}
        if scanned is not None:
            f = np.broadcast_to(np.asarray(detuning, dtype=float), t.shape)
            phase = 2.0 * math.pi * np.concatenate(([0.0], np.cumsum(0.5 * (f[1:] + f[:-1])))) / self.fs
            out = dict(out)
            out[scanned] = amplitude * np.cos(2.0 * math.pi * self.fc * t + phase)
        return out

    # ---- camera
    def spot(self, image: np.ndarray, x: np.ndarray, y: np.ndarray, nd: float, gate: float) -> dict:
        """Centroid [m, camera frame], second moments [m^2], energy and peak of the brightest spot."""
        e = (image.astype(np.float64) - self.cam["offset_level"]) * self.cam["gain"]
        smooth = e[1:-1, 1:-1] + e[:-2, 1:-1] + e[2:, 1:-1] + e[1:-1, :-2] + e[1:-1, 2:]
        j, i = np.unravel_index(int(np.argmax(smooth)), smooth.shape)
        j, i = j + 1, i + 1
        h = HALF_WINDOW
        sl_y = slice(max(j - h, 0), min(j + h + 1, e.shape[0]))
        sl_x = slice(max(i - h, 0), min(i + h + 1, e.shape[1]))
        sub = e[sl_y, sl_x]
        total = float(sub.sum())
        px = sub.sum(axis=0)
        py = sub.sum(axis=1)
        cx = float((px * x[sl_x]).sum() / total)
        cy = float((py * y[sl_y]).sum() / total)
        g = ENERGY_WINDOW
        core = float(e[max(j - g, 0) : j + g + 1, max(i - g, 0) : i + g + 1].sum())
        return {
            "x": cx,
            "y": cy,
            "var": float((px * (x[sl_x] - cx) ** 2).sum() / total + (py * (y[sl_y] - cy) ** 2).sum() / total),
            "energy": core / (self.cam["sensitivity"] * 10.0 ** (-nd)) / gate,
            "peak": float(sub.max()),
        }

    def plan(self, relative: np.ndarray, max_gate: float) -> tuple[float, np.ndarray]:
        """Filter and per-exposure gates that put about TARGET_PEAK electrons in the peak pixel."""
        relative = np.asarray(relative, dtype=float)
        for nd in self.cam["nd_values"]:
            gates = TARGET_PEAK / (self.rate0 * 10.0 ** (-nd) * relative)
            if gates.min() >= 1.2 * self.cam["gate_min"]:
                break
        return float(nd), np.clip(gates, self.cam["gate_min"], max_gate)

    def shoot(self, waveforms: dict, t_mid: np.ndarray, relative: np.ndarray, max_gate: float,
              z_stage=None) -> tuple[list[dict], float, np.ndarray]:
        """Exposures centred on ``t_mid``; repeats with a denser filter if saturated."""
        nd, gates = self.plan(relative, max_gate)
        z = np.full(len(gates), self.z_focus) if z_stage is None else np.asarray(z_stage, dtype=float)
        while True:
            exposures = np.column_stack([z, np.asarray(t_mid) - 0.5 * gates, gates])
            obs = self.env.probe(waveforms, exposures, nd=nd)
            if not obs["saturated"].any() or nd >= max(self.cam["nd_values"]):
                break
            nd += 1.0
        spots = [self.spot(obs["images"][k], obs["x"], obs["y"], nd, gates[k]) for k in range(len(gates))]
        return spots, nd, gates

    # ---- steps
    def find_frame(self) -> None:
        n = int(40e-6 * self.fs)
        waves = self.tone_set(n)
        nd = 5.0  # brightness: one frame, dense filter first
        while True:
            obs = self.env.probe(waves, np.array([[0.0, 30e-6, 1e-6]]), nd=nd)
            s = self.spot(obs["images"][0], obs["x"], obs["y"], nd, 1e-6)
            if s["peak"] > 400.0 or nd == 0.0:
                break
            nd -= 1.0
        self.rate0 = s["peak"] / 1e-6 * 10.0**nd  # rough: this frame may be out of focus
        z = np.arange(-9.0, 9.01, 1.5) * 1e-6
        spots, _, _ = self.shoot(waves, np.full(z.size, 32e-6), np.full(z.size, 1.5), 2e-6, z_stage=z)
        var = np.array([s["var"] for s in spots])
        k = int(np.argmin(var))
        lo, hi = max(k - 3, 0), min(k + 4, z.size)
        c2, c1, _ = np.polyfit(z[lo:hi], var[lo:hi], 2)
        self.z_focus = float(np.clip(-c1 / (2.0 * c2), z[0], z[-1]))
        spots, nd, gates = self.shoot(waves, np.full(6, 32e-6), np.full(6, 2.0), 2e-6)
        self.axis = (float(np.mean([s["x"] for s in spots])), float(np.mean([s["y"] for s in spots])))
        self.rate0 = float(np.mean([s["peak"] / g for s, g in zip(spots, gates)])) * 10.0**nd

    def staircase(self, channel: str, detunings: np.ndarray, amplitudes: np.ndarray,
                  relative: np.ndarray) -> list[dict]:
        m = len(detunings)
        n = int(round(m * STEP * self.fs))
        t = np.arange(n) / self.fs
        k = np.minimum((t / STEP).astype(int), m - 1)
        waves = self.tone_set(n, channel, np.asarray(detunings)[k], np.asarray(amplitudes)[k])
        max_gate = STEP - SETTLE - 0.5e-6
        t_mid = (np.arange(m) + 1) * STEP - 0.5e-6 - 0.5 * max_gate
        return self.shoot(waves, t_mid, relative, max_gate)[0]

    def slope_probe(self, channel: str, rate: float) -> float:
        """Total latency of ``channel`` from a linear frequency slope ``rate`` [Hz/s]."""
        t_zero, length = 40e-6, 70e-6
        n = int(length * self.fs)
        t = np.arange(n) / self.fs
        waves = self.tone_set(n, channel, rate * (t - t_zero), BASE_AMPLITUDE)
        mid = np.arange(28.0, 62.1, 2.0) * 1e-6
        spots, _, _ = self.shoot(waves, mid, np.full(mid.size, 0.7), 2.0e-6)
        axis = CH_AXIS[channel]
        direction = self.sheet["geometry"][channel]["direction"]
        scale = self.sheet["wavelength"] * self.sheet["focal_length"] / self.cal[channel]["v"]
        shift = np.array([(s["x"], s["y"])[axis] for s in spots]) - self.axis[axis]
        return float(np.mean(mid - t_zero - shift / (direction * scale * rate)))

    def calibrate(self) -> dict:
        sheet = self.sheet
        beta = sheet["full_scale_index"]
        lam_f = sheet["wavelength"] * sheet["focal_length"]
        self.find_frame()
        self.cal = {}
        detunings = np.linspace(-11.0e6, 11.0e6, 23)
        amplitudes = np.linspace(0.3, 1.0, 10)
        for channel in CHANNELS:
            axis = CH_AXIS[channel]
            direction = sheet["geometry"][channel]["direction"]
            # --- speed and response shape
            runs = [self.staircase(channel, detunings, np.full(23, BASE_AMPLITUDE), np.full(23, 1.3))
                    for _ in range(2)]
            pos = np.mean([[(s["x"], s["y"])[axis] for s in run] for run in runs], axis=0)
            slope = np.polyfit(detunings, pos, 1)[0]
            v = direction * lam_f / slope
            energy = np.mean([[s["energy"] for s in run] for run in runs], axis=0)
            # --- absolute modulation index at the centre frequency
            guess = j1(beta * amplitudes) ** 2 / j1(beta * BASE_AMPLITUDE) ** 2
            runs = [self.staircase(channel, np.zeros(10), amplitudes, 1.2 * guess) for _ in range(2)]
            e_amp = np.mean([[s["energy"] for s in run] for run in runs], axis=0)
            fit = least_squares(
                lambda p: (p[0] * j1(p[1] * amplitudes) ** 2 - e_amp) / e_amp, [e_amp[-1] / j1(beta) ** 2, beta]
            )
            kappa0 = float(fit.x[1])
            # --- response at every scanned detuning: invert J1(kappa a)^2 / J1(kappa0 a)^2
            e0 = float(np.interp(0.0, detunings, energy))
            kappa = []
            for ratio in energy / e0:
                target = math.sqrt(ratio) * j1(kappa0 * BASE_AMPLITUDE)
                top = 1.8 / BASE_AMPLITUDE
                kappa.append(brentq(lambda q: j1(q * BASE_AMPLITUDE) - target, 1e-6, top)
                             if target < j1(1.8) else top)
            self.cal[channel] = {"v": float(v), "lead": 0.0, "resp": CubicSpline(detunings, np.array(kappa)),
                                 "kappa0": kappa0}
        for channel in CHANNELS:
            rate = 1.0e11
            self.cal[channel]["lead"] = 0.5 * (self.slope_probe(channel, rate) + self.slope_probe(channel, -rate))
        return self.cal


# =============================================================================
# Entry point
# =============================================================================
INDEX = {"planar": (0.90, 0.15), "displaced": (0.48, 0.18)}  # modulation index of A / each B tone [rad]


def solve(env) -> None:
    bench = Bench(env)
    cal = bench.calibrate()
    request = bench.info["request"]
    index_a, index_b = INDEX[request["kind"]]
    duration = request["window"][1] + 20.0e-6
    duration = min(max(duration, request["min_duration"]), request["max_duration"])
    env.submit(synthesize(request, bench.sheet, cal, duration, index_a, index_b))
