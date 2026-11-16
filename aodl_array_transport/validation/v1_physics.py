"""NOT FOR THE SOLVER -- gate V1: physics sanity, invariants and contract validators.

    python validation/v1_physics.py

Every check prints one line and the script exits non-zero if any fails.  The numbers are
re-derived here from first principles (closed-form expectations), not copied from the
package under test.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "1_simulation_env"))
sys.path.insert(0, str(ROOT / "3_grader"))

from tweezerlab import (  # noqa: E402
    CHANNELS, ChannelState, ContractError, DeviceState, RFDrive, Simulator, default_config,
    nominal_device, validate_waveforms,
)
from tweezerlab.camera import CameraSpec, collected_energy, digitize  # noqa: E402
from tweezerlab.dataset import build_instances  # noqa: E402
from tweezerlab.instance import BudgetExceeded  # noqa: E402
from tweezerlab.measure import locate_spot  # noqa: E402
from tweezerlab import scoring  # noqa: E402

CFG = default_config()
FS, FC = CFG.sample_rate, CFG.center_frequency
FAILS = []


def check(name: str, value: float, limit: float, detail: str = "") -> None:
    ok = bool(abs(value) <= limit)
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} {value:+.3e} (limit {limit:.1e}) {detail}")
    if not ok:
        FAILS.append(name)


def tones(duration: float, detuning: dict | None = None, amp: float = 0.2, slope: dict | None = None) -> dict:
    t = np.arange(int(duration * FS)) / FS
    out = {}
    for name in CHANNELS:
        f = (detuning or {}).get(name, 0.0)
        r = (slope or {}).get(name, 0.0)
        out[name] = amp * np.cos(2 * np.pi * ((FC + f) * t + 0.5 * r * t * t))
    return out


def device(**per_channel) -> DeviceState:
    states = {name: ChannelState(sound_speed=CFG.sound_speed) for name in CHANNELS}
    for name, kwargs in per_channel.items():
        states[name] = ChannelState(**{"sound_speed": CFG.sound_speed, **kwargs})
    return DeviceState(channels=states)


def spot(sim: Simulator, t: float, centre=(0.0, 0.0, 0.0), half=3e-6) -> dict:
    x = centre[0] + np.arange(-half, half + 1e-9, 0.1e-6)
    y = centre[1] + np.arange(-half, half + 1e-9, 0.1e-6)
    z = centre[2] + np.arange(-8e-6, 8.01e-6, 0.5e-6)
    return locate_spot(sim.intensity(t, x, y, z), x, y, z)


# --- 1. the unit of the datasheet reproduces the validated draft simulator exactly ------
draft = ROOT.parent / "task_package" / "context"
if draft.is_dir():
    sys.path.insert(0, str(draft))
    import aodstack

    w = tones(60e-6, {"Bx": 2e6, "Ay": -1e6}, slope={"Ax": 3e10, "By": -2e10})
    xs = np.arange(-30e-6, 30e-6, 0.4e-6)
    zs = np.array([-3e-6, 0.0, 4e-6])
    u0 = aodstack.Simulator(aodstack.RFDrive(w)).field(45e-6, xs, xs, zs)
    u1 = Simulator(RFDrive(w), CFG, nominal_device()).field(45e-6, xs, xs, zs)
    check("nominal unit == validated draft simulator (complex field)", np.abs(u0 - u1).max() / np.abs(u0).max(), 1e-12)
else:
    print("SKIP  draft simulator not present")

# --- 2. deflection follows each crystal's own velocity: X = d * lambda * F * f / v ------
for name, direction, axis in (("Ax", -1, "x"), ("Bx", +1, "x"), ("Ay", -1, "y"), ("By", +1, "y")):
    v = 650.0 * 1.013
    sim = Simulator(RFDrive(tones(60e-6, {name: 3e6})), CFG, device(**{name: {"sound_speed": v}}))
    expect = direction * CFG.wavelength * CFG.focal_length * 3e6 / v
    centre = (expect, 0.0, 0.0) if axis == "x" else (0.0, expect, 0.0)
    check(f"deflection {name} at v = {v:.1f} m/s [m]", spot(sim, 45e-6, centre)[axis] - expect, 2e-10)

# --- 3. latency is exactly a shift of the RF record by the same time ---------------------
shift = 500  # samples = 0.8 us
w = tones(70e-6, {"Bx": 1.5e6}, slope={"Bx": 4e10, "Ay": 2e10})
n = w["Ax"].size
edge = np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / 2000.0, 0, 1)
taper = np.sin(0.5 * np.pi * edge) ** 2  # smooth on/off so both records hold the whole pulse
w = {k: np.concatenate([v * taper, np.zeros(shift)]) for k, v in w.items()}
w_shift = {k: np.concatenate([np.zeros(shift), v[:-shift]]) for k, v in w.items()}
lat = device(**{k: {"latency": shift / FS} for k in CHANNELS})
xs = np.arange(-25e-6, 25e-6, 0.5e-6)
a = Simulator(RFDrive(w), CFG, lat).field(50e-6, xs, xs, np.array([0.0, 3e-6]))
b = Simulator(RFDrive(w_shift), CFG, nominal_device()).field(50e-6, xs, xs, np.array([0.0, 3e-6]))
check("latency == record shifted by latency (complex field)", np.abs(a - b).max() / np.abs(a).max(), 1e-9)

# --- 4. drive response acts as an amplitude factor at the tone frequency -----------------
state = {"gain": 0.9, "ripple": ((0.07, 22e6, 0.6), (0.02, 8e6, 2.0))}
h = ChannelState(sound_speed=650.0, **state).response(FC + 4e6, FC)
expect_h = 0.9 * (1 + 0.07 * math.cos(2 * math.pi * 4e6 / 22e6 + 0.6) + 0.02 * math.cos(2 * math.pi * 4e6 / 8e6 + 2.0))
check("response value (closed form)", h - expect_h, 1e-14)
w = tones(60e-6, {"Bx": 4e6}, amp=0.5)
w2 = dict(w)
w2["Bx"] = w["Bx"] * expect_h
xs = 41.2e-6 + np.arange(-4e-6, 4e-6, 0.2e-6)
a = Simulator(RFDrive(w), CFG, device(Bx=state)).intensity(45e-6, xs, np.arange(-3e-6, 3e-6, 0.2e-6), np.array([0.0]))
b = Simulator(RFDrive(w2), CFG, nominal_device()).intensity(45e-6, xs, np.arange(-3e-6, 3e-6, 0.2e-6), np.array([0.0]))
check("response == rescaled tone (intensity)", np.abs(a - b).max() / b.max(), 1e-6)

# --- 5. diffraction efficiency of a weak tone: J1(index * a)^2 per deflector --------------
from math import fsum  # noqa: E402


def bessel_j1(x: float) -> float:
    return fsum((-1) ** k / (math.factorial(k) * math.factorial(k + 1)) * (x / 2) ** (2 * k + 1) for k in range(20))


sim = Simulator(RFDrive(tones(60e-6, amp=0.2)), CFG, nominal_device())
clip = math.erf(math.sqrt(2) * (CFG.aperture / 2) / CFG.beam_radius) ** 2
expect = bessel_j1(CFG.full_scale_index * 0.2) ** 8 * clip
check("power behind the stack, J1^8 x aperture clip (relative)", float(sim.diffracted_power(45e-6)[0]) / expect - 1, 2e-3)

# --- 6. axial position of a four-channel frequency slope: z = lambda F^2 (r/vA^2 + r/vB^2) -
for sign in (+1, -1):
    r = sign * 4.0e10
    vs = {"Ax": 646.0, "Bx": 652.0, "Ay": 655.0, "By": 648.0}
    dev = device(**{k: {"sound_speed": v} for k, v in vs.items()})
    sim = Simulator(RFDrive(tones(70e-6, slope={k: r for k in CHANNELS})), CFG, dev)
    zx = CFG.wavelength * CFG.focal_length**2 * r * (1 / vs["Ax"] ** 2 + 1 / vs["Bx"] ** 2)
    zy = CFG.wavelength * CFG.focal_length**2 * r * (1 / vs["Ay"] ** 2 + 1 / vs["By"] ** 2)
    t = 50e-6
    # the slope also moves the spot: X = lambda F r (t - D/2v)(1/vB - 1/vA)
    X = CFG.wavelength * CFG.focal_length * r * ((t - CFG.aperture / 2 / vs["Bx"]) / vs["Bx"] - (t - CFG.aperture / 2 / vs["Ax"]) / vs["Ax"])
    Y = CFG.wavelength * CFG.focal_length * r * ((t - CFG.aperture / 2 / vs["By"]) / vs["By"] - (t - CFG.aperture / 2 / vs["Ay"]) / vs["Ay"])
    s = spot(sim, t, (X, Y, 0.5 * (zx + zy)))
    check(f"x focus of slope {r:+.0e} Hz/s [m]", s["zx"] - zx, 3e-8, f"expect {zx*1e6:+.3f} um")
    check(f"y focus of slope {r:+.0e} Hz/s [m]", s["zy"] - zy, 3e-8, f"expect {zy*1e6:+.3f} um")
    check(f"lateral position during slope {r:+.0e} [m]", s["x"] - X, 2e-9)

# --- 7. aperture fill: no light before latency + D/2v ... full after latency + D/v --------
dev = device(**{k: {"latency": 1.0e-6} for k in CHANNELS})
sim = Simulator(RFDrive(tones(60e-6)), CFG, dev)
p = sim.diffracted_power(np.array([1.0e-6 + 0.2 * CFG.aperture / 650.0, 1.0e-6 + CFG.aperture / 650.0 + 0.3e-6]))
check("power before the wave reaches the beam (relative)", p[0] / p[1], 1e-3)

# --- 8. camera: energy conservation, registration, noise statistics, saturation -----------
cam = CameraSpec()
dev = DeviceState(channels=nominal_device().channels, camera_offset=(3.0e-6, -2.0e-6), stage_offset=1.5e-6)
sim = Simulator(RFDrive(tones(60e-6, amp=0.4)), CFG, dev)
gate = 2e-6
energy = collected_energy(sim, dev, cam, -1.5e-6, 40e-6, gate)
total = float(sim.diffracted_power(41e-6)[0]) * gate
check("camera: summed pixel energy == power x gate (relative)", energy.sum() / total - 1, 2e-4)
x = cam.axis(cam.n_x)
cx = (energy.sum(0) * x).sum() / energy.sum()
cy = (energy.sum(1) * x).sum() / energy.sum()
check("camera: spot appears at -camera_offset, x [m]", cx + 3.0e-6, 2e-9)
check("camera: spot appears at -camera_offset, y [m]", cy - 2.0e-6, 2e-9)
focus = [collected_energy(sim, dev, cam, z, 40e-6, 1e-6, (236, 240, 32, 32)).max() for z in (-3.5e-6, -1.5e-6, 0.5e-6)]
check("camera: sharpest at z_stage = -stage_offset", float(focus[1] <= max(focus[0], focus[2])), 0.5)
flat = np.full((200, 200), 2000.0 / cam.sensitivity)
quiet = CameraSpec(shot_jitter=0.0)
counts = digitize(flat, quiet, 0.0, np.random.default_rng(1)).astype(float)
check("camera: mean counts = offset + e/gain", counts.mean() - (100 + 2000 / 4), 0.5)
var_expect = (2000 + 36) / 16 + 1 / 12
check("camera: count variance = (shot + read)/gain^2 (relative)", counts.var() / var_expect - 1, 0.05)
check("camera: nd = 2 divides the signal by 100", (digitize(flat, quiet, 2.0, np.random.default_rng(1)).mean() - 100) * 4 / 20 - 1, 0.05)
sat = digitize(np.full((8, 8), 1e6 / cam.sensitivity), cam, 0.0, np.random.default_rng(2))
check("camera: saturates at 4095", float(sat.max() - 4095) + float(sat.min() - 4095), 0)
a = digitize(flat, cam, 0.0, np.random.default_rng([5, 3]))
b = digitize(flat, cam, 0.0, np.random.default_rng([5, 3]))
check("camera: seeded noise repeats exactly", float(np.abs(a.astype(int) - b.astype(int)).max()), 0)

# --- 9. contract validators: accept and reject fixtures -------------------------------------
good = {k: np.zeros(1000, dtype=np.float32) for k in CHANNELS}


def rejected(mutate) -> float:
    w = {k: v.copy() for k, v in good.items()}
    w = mutate(w) or w
    try:
        validate_waveforms(w, CFG, 0.0, 1e-3)
    except ContractError:
        return 0.0
    return 1.0


validate_waveforms(good, CFG, 0.0, 1e-3)
print("PASS  validator accepts a conforming waveform set")
fixtures = {
    "missing channel": lambda w: {k: w[k] for k in ("Ax", "Bx", "Ay")},
    "extra key": lambda w: {**w, "Cx": w["Ax"]},
    "unequal lengths": lambda w: {**w, "Bx": w["Bx"][:-1]},
    "two-dimensional": lambda w: {**w, "Ax": w["Ax"].reshape(2, -1)},
    "integer dtype": lambda w: {**w, "Ax": w["Ax"].astype(np.int16)},
    "complex dtype": lambda w: {**w, "Ax": w["Ax"].astype(np.complex64)},
    "NaN sample": lambda w: w["Ay"].__setitem__(3, np.nan),
    "beyond full scale": lambda w: w["By"].__setitem__(3, 1.01),
    "too short": lambda w: {k: v[:8] for k, v in w.items()},
    "list instead of array": lambda w: {**w, "Ax": list(w["Ax"])},
    "not a dict": lambda w: [w[k] for k in CHANNELS],
}
for name, mutate in fixtures.items():
    check(f"validator rejects: {name}", rejected(mutate), 0)
try:
    validate_waveforms(good, CFG, 5e-6, 1e-3)
    check("validator rejects: too short for the request", 1, 0)
except ContractError:
    check("validator rejects: too short for the request", 0, 0)

inst = build_instances(99, 1, 0, "t")[0]
probe_w = {k: v.astype(np.float32) for k, v in tones(30e-6).items()}
bad_exposures = {
    "wrong shape": np.zeros((2, 2)),
    "gate too short": np.array([[0.0, 1e-6, 1e-7]]),
    "gate too long": np.array([[0.0, 1e-6, 30e-6]]),
    "stage out of range": np.array([[1e-3, 1e-6, 1e-6]]),
    "negative start": np.array([[0.0, -1e-6, 1e-6]]),
    "too many exposures": np.tile([0.0, 1e-6, 1e-6], (49, 1)),
    "non-finite": np.array([[np.nan, 1e-6, 1e-6]]),
}
for name, exp in bad_exposures.items():
    try:
        inst.probe(probe_w, exp)
        check(f"probe rejects exposures: {name}", 1, 0)
    except ContractError:
        check(f"probe rejects exposures: {name}", 0, 0)
for name, kwargs in {"nd not on the wheel": {"nd": 0.5}, "roi off the sensor": {"roi": (500, 0, 64, 64)}}.items():
    try:
        inst.probe(probe_w, np.array([[0.0, 1e-6, 1e-6]]), **kwargs)
        check(f"probe rejects: {name}", 1, 0)
    except ContractError:
        check(f"probe rejects: {name}", 0, 0)
check("rejected requests consume no budget", inst.log["probes"] + inst.log["exposures"], 0)
ok = inst.probe(probe_w, np.array([[0.0, 20e-6, 1e-6]]), nd=3.0, roi=(224, 224, 64, 64))
check("probe returns uint16 images of the roi shape", float(ok["images"].shape != (1, 64, 64) or ok["images"].dtype != np.uint16), 0)
inst.budget = type(inst.budget)(max_gate_time=3e-6)
try:
    inst.probe(probe_w, np.array([[0.0, 20e-6, 3e-6]]))
    check("probe beyond the gate-time budget raises", 1, 0)
except BudgetExceeded:
    check("probe beyond the gate-time budget raises", 0, 0)
check("over-budget request is logged and consumes nothing", inst.log["over_budget"] - 1 + inst.log["probes"] - 1, 0)

# --- 10. datasets: public recipe, disjoint streams ------------------------------------------
from grader_internal.heldout_spec import evaluation_instances  # noqa: E402

cal = build_instances(20260311, 2, 2, "cal")
held = evaluation_instances()
speeds = lambda group: {round(i.device.channels["Ax"].sound_speed, 9) for i in group}  # noqa: E731
check("calibration and evaluation units share no draw", len(speeds(cal) & speeds(held)), 0)
check("evaluation set has 3 planar + 3 displaced", sum(i.request.kind == "planar" for i in held) - 3 + len(held) - 6, 0)
again = evaluation_instances()
check("evaluation set is reproducible", sum(a.device != b.device or a.request != b.request for a, b in zip(held, again)), 0)
worst = 0.0
for i in cal + held + build_instances(5, 20, 20, "x"):
    r, d = i.request, i.device
    reach = max(abs(p) for w in r.waypoints for p in w[1:]) + 5.5 * max(r.pitch_x, r.pitch_y) + 4e-6
    worst = max(worst, reach)
    for c in d.channels.values():
        assert abs(c.sound_speed / 650 - 1) <= 0.015 and 0.4e-6 <= c.latency <= 2.4e-6 and 0.85 <= c.gain <= 1.15
        f = np.linspace(85e6, 115e6, 3001)
        assert np.abs(c.response(f, FC) / c.gain - 1).max() <= 0.11
    assert (r.z_target == 0) == (r.kind == "planar") and r.min_duration == r.window[1]
check("array + one extra column always inside the camera field [m]", float(worst > 127e-6), 0, f"reach {worst*1e6:.1f} um")

# --- 11. scoring arithmetic -------------------------------------------------------------------
check("_lerp end points and clip", scoring._lerp(1.0, 1.0, 0.1) + (1 - scoring._lerp(0.1, 1.0, 0.1)) + scoring._lerp(5.0, 1.0, 0.1) + abs(scoring._lerp(0.55, 1.0, 0.1) - 0.5), 1e-12)
check("point weights sum to 100", sum(w for _, w, _ in scoring.POINT_SCALES) - 100, 0)
check("no metrics -> 0 points", scoring.instance_points("planar", None), 0)
empty = scoring.build_report([])
check("empty report: every criterion pass is null, overall_pass false", sum(c["pass"] is not None for c in empty["rubric"].values()) + int(empty["overall_pass"]), 0)
check("rubric has fewer than 50 criteria", float(len(empty["rubric"]) >= 50), 0, f"{len(empty['rubric'])} criteria")

print(f"\n{len(FAILS)} failed" if FAILS else "\nall V1 checks passed")
sys.exit(1 if FAILS else 0)
