"""CALIBRATION AID -- NOT FOR THE AGENT.

Validates the playground simulator (context/aodstack) three ways and prints a report:

1. against closed-form expectations (deflection per MHz, focus shift per sweep rate,
   acoustic propagation time, weak-drive efficiency, aperture fill time);
2. against the repository's FFT checker (``aodl.check``, ``bragg_band`` pupil): complex
   focal field, unconfined mode -- the two implement the same equations;
3. against the repository's closed-form engine (``aodl.engine.simulate``): spot positions,
   focus, relative powers, for static / moving / z-shifted / fading-Shepard arrays.

Needs the ``aodl`` package.  Run:  python validate_simulator.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.special import jv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context"))

import aodstack as A  # noqa: E402
import evaluate as E  # noqa: E402
import task_spec as TS  # noqa: E402
from aodstack.measure import locate_spot  # noqa: E402
from aodl.check.demod import demodulate  # noqa: E402
from aodl.check.pupil import ApertureGrid, axis_pupil  # noqa: E402
from aodl.check.record import from_arrays  # noqa: E402
from aodl.check.transform import zoom_field  # noqa: E402
from aodl.engine import simulate  # noqa: E402
from aodl.params import default_1030  # noqa: E402
from aodl.trajectory.spec import ArraySpec, Hold, Lift, TrajectorySpec, Translate  # noqa: E402
from aodl.units import MHz, um, us  # noqa: E402
from aodl.waveform.export import render_samples  # noqa: E402
from aodl.waveform.shepard import ShepardConfig  # noqa: E402
from aodl.waveform.synthesis import synthesize  # noqa: E402

CFG = A.default_config()
E.MIN_PEAK = 0.0  # the validation cases include very weak drives
UNCONFINED = replace(CFG, confined=False, grid_cells=24576)
PARAMS = default_1030()
TAU = CFG.aperture / CFG.sound_speed
K_DEF = CFG.wavelength * CFG.focal_length / CFG.sound_speed
K_AX = CFG.wavelength * CFG.focal_length**2 / CFG.sound_speed**2


def analytic() -> None:
    print("== 1. closed-form expectations (confined = physical configuration) ==")
    fs = CFG.sample_rate
    t = np.arange(int(120e-6 * fs)) / fs
    tone = lambda f, a=0.2: a * np.cos(2 * np.pi * f * t)  # noqa: E731
    x = np.arange(-3e-6, 3.001e-6, 0.2e-6)
    z = np.arange(-6e-6, 6.01e-6, 0.75e-6)
    sim = A.Simulator(A.RFDrive({c: tone(100e6) for c in A.CHANNELS}))
    m = locate_spot(sim.intensity(60e-6, x, x, z), x, x, z)
    print(f"static spot: x,y,z = {m['x']*1e9:.4f}, {m['y']*1e9:.4f}, {m['z']*1e9:.4f} nm; "
          f"w = {m['wx']*1e6:.5f} um (unclipped Gaussian lambda F/(pi w_in) = {CFG.focal_waist*1e6:.5f})")
    print(f"first-order efficiency: simulated {sim.diffracted_power(60e-6)[0]:.6e}, "
          f"J1(0.3)^8 = {jv(1, 0.3)**8:.6e}")
    ts = np.array([5.0, 5.77, 6.5, 8, 10, 11.54, 13]) * 1e-6
    frac = sim.diffracted_power(ts) / sim.diffracted_power(60e-6)
    print("turn-on, power/final at t[us] " + ", ".join(f"{a*1e6:g}:{b:.4f}" for a, b in zip(ts, frac))
          + f"   (D/2v = {TAU/2*1e6:.2f} us, D/v = {TAU*1e6:.2f} us)")
    for ch, df, axis, sign in (("Bx", 1e6, "x", +1), ("Ax", 1e6, "x", -1), ("By", 2e6, "y", +1), ("Ay", 2e6, "y", -1)):
        d = {c: tone(100e6) for c in A.CHANNELS}
        d[ch] = tone(100e6 + df)
        s = A.Simulator(A.RFDrive(d))
        c0 = sign * K_DEF * df
        xx = c0 + x if axis == "x" else x
        yy = c0 + x if axis == "y" else x
        m = locate_spot(s.intensity(60e-6, xx, yy, z), xx, yy, z)
        print(f"{ch} +{df/1e6:g} MHz: spot {axis} = {m[axis]*1e6:+.5f} um, expected {c0*1e6:+.5f} um "
              f"(lambda F/v = {K_DEF*1e12:.4f} um/MHz)")
    b = 48.5e6 / 1e-3
    sw = 0.2 * np.cos(2 * np.pi * (97e6 * t + 0.5 * b * t**2))
    s = A.Simulator(A.RFDrive({c: sw for c in A.CHANNELS}))
    zz = np.arange(4e-6, 16.01e-6, 0.75e-6)
    m = locate_spot(s.intensity(60e-6, x, x, zz), x, x, zz)
    print(f"all four channels swept at {b/1e9:.1f} MHz/ms: z = {m['z']*1e6:.4f} um, "
          f"expected 2 lambda F^2/v^2 * rate = {2*K_AX*b*1e6:.4f} um; zx - zy = {(m['zx']-m['zy'])*1e9:.3f} nm; "
          f"x = {m['x']*1e9:.3f} nm")
    d = {c: tone(100e6) for c in A.CHANNELS}
    f0 = -2e6
    d["Bx"] = 0.2 * np.cos(2 * np.pi * ((100e6 + f0) * t + 0.5 * b * t**2))
    s = A.Simulator(A.RFDrive(d))
    tt = 60e-6
    c0 = K_DEF * (f0 + b * (tt - TAU / 2))
    xx = c0 + x
    zz = np.arange(-4e-6, 9.01e-6, 0.75e-6)
    m = locate_spot(s.intensity(tt, xx, x, zz), xx, x, zz)
    print(f"Bx alone swept: x = {m['x']*1e6:.5f} um; expected with frequency read D/2v earlier "
          f"{c0*1e6:.5f} um (instantaneous frequency would give {K_DEF*(f0+b*tt)*1e6:.5f}); "
          f"zx = {m['zx']*1e6:.4f} um (expected lambda F^2/v^2 * rate = {K_AX*b*1e6:.4f}), zy = {m['zy']*1e6:.4f} um")


def to_drive(wfs, config, t_end=None):
    t1 = wfs.t_span[1] if t_end is None else t_end
    arrays, scale = render_samples(wfs, config.sample_rate, (0.0, t1), dtype=np.float64, return_scale=True)
    k = wfs.params.channels["Ax"].drive_strength * scale / config.full_scale_index
    return A.RFDrive({n: a * k for n, a in arrays.items()}, config), arrays, scale


def versus_checker() -> None:
    print("\n== 2. versus the repository's FFT checker (bragg_band), complex field, unconfined ==")
    spec = TrajectorySpec(array=ArraySpec(3, 3, 1.0 * MHz, 1.3 * MHz),
                          moves=(Lift(5 * um, 40 * us), Translate(15 * um, 10 * um, 60 * us), Lift(-5 * um, 40 * us)))
    wfs = synthesize(spec, PARAMS)
    drive, arrays, scale = to_drive(wfs, UNCONFINED)
    sim = A.Simulator(drive)
    bb = demodulate(from_arrays(arrays, UNCONFINED.sample_rate, PARAMS, normalization=scale), oversample=2)
    grid = ApertureGrid.design(PARAMS, "bragg_band")
    xs = np.linspace(-20e-6, 35e-6, 221)
    norm = (2 / (np.pi * CFG.beam_radius**2)) ** 0.25 / np.sqrt(CFG.wavelength * CFG.focal_length)
    worst = 0.0
    for t in (30e-6, 70e-6, 100e-6, 125e-6):
        for zl in (0.0, 5e-6):
            for axis, pup in zip("xy", sim.pupil(t)):
                mine = A.propagate_axis(pup, sim.u, xs, [zl], UNCONFINED)[0, 0]
                theirs = zoom_field(axis_pupil(bb, axis, t, grid, mode="bragg_band"), grid, PARAMS.optics, xs, zl) * norm
                worst = max(worst, float(np.abs(mine - theirs).max() / np.abs(theirs).max()))
    print(f"3x3 lift/translate/lower, 4 times x 2 planes x 2 axes: max |dU|/max|U| = {worst:.2e}")


def versus_engine() -> None:
    print("\n== 3. versus the repository's closed-form engine ==")
    print("(differences of the playground measurement from the engine's per-spot metrics; 'exact' rows are"
          " instants where the engine's second-order aperture expansion is exact)")

    def run(label, spec, times, z_of_t, amp=1.0, order=3, config=CFG, **opts):
        p = replace(PARAMS, channels={n: replace(a, mixing_order=order) for n, a in PARAMS.channels.items()})
        wfs = synthesize(spec, p, amp=amp, **opts)
        drive, _, _ = to_drive(wfs, config)
        sim = A.Simulator(drive)
        X, Y, Z = spec.compile()
        lead = 0.0 if opts.get("retard_compensate") else TAU / 2
        T = spec.duration
        mx, my = spec.array.mx, spec.array.my

        def center(self, t):
            tt = np.clip(np.asarray(t, float) - lead, 0, T)
            return X(tt), Y(tt)

        def site_offsets(self):
            return ((np.arange(mx) - (mx - 1) / 2) * K_DEF * spec.array.delta_f_x,
                    (np.arange(my) - (my - 1) / 2) * K_DEF * spec.array.delta_f_y)

        VT = type("VT", (TS.Task,), {"center": center, "site_offsets": site_offsets})
        tab = simulate(wfs, np.array(times)).spot_table()
        for i, t in enumerate(times):
            zt = float(z_of_t(t)) if callable(z_of_t) else float(z_of_t)
            task = VT(name="v", filename="", z_target=zt, knots=((0, 0, 0),), window=(0, 1), min_duration=0, max_duration=1)
            f = E.measure_frame(sim, task, t)
            sel = tab["frame"] == i
            ex, ey, ez, ep, ewx = (tab[k][sel] for k in ("x", "y", "z_lab", "power", "wx"))
            rows = []
            for j in range(my):
                for ii in range(mx):
                    d = np.hypot(ex - f["target_x"][j, ii], ey - f["target_y"][j, ii])
                    cand = np.where(d < 3e-6)[0]
                    if cand.size == 0 or not f["lit"][j, ii]:
                        continue
                    g = cand[np.argmax(ep[cand])]
                    rows.append((f["x"][j, ii] - ex[g], f["y"][j, ii] - ey[g], f["z"][j, ii] - ez[g],
                                 f["power"][j, ii], ep[cand].sum(), f["wx"][j, ii] / ewx[g] - 1))
            r = np.array(rows)
            rel = r[:, 3] / r[:, 3].mean() - r[:, 4] / r[:, 4].mean()
            print(f"{label:44s} t={t*1e6:6.1f} us  n={len(rows):3d}  |dx|,|dy| <= {np.abs(r[:, :2]).max()*1e9:7.3f} nm  "
                  f"|dz| <= {np.abs(r[:, 2]).max()*1e9:7.3f} nm  rel.power <= {np.abs(rel).max():.1e}  "
                  f"radius <= {np.abs(r[:, 5]).max():.1e}")

    a2 = ArraySpec(2, 2, 1.0 * MHz, 1.3 * MHz)
    a3 = ArraySpec(3, 3, 1.0 * MHz, 1.3 * MHz)
    a10 = ArraySpec(10, 10, 1.0 * MHz, 1.3 * MHz)
    for config, tag in ((UNCONFINED, "unconfined"), (CFG, "confined")):
        print(f"-- {tag} --")
        run("static 2x2 [exact]", TrajectorySpec(array=a2, moves=(Hold(80 * us),)), [40e-6], 0.0, config=config)
        run("static 10x10, tone amp 0.2, engine order 1 [exact]", TrajectorySpec(array=a10, moves=(Hold(80 * us),)), [40e-6], 0.0, amp=0.2, order=1, config=config)
        run("static 10x10, tone amp 0.5, engine order 3 [exact]", TrajectorySpec(array=a10, moves=(Hold(80 * us),)), [40e-6], 0.0, amp=0.5, config=config)
        sp = TrajectorySpec(array=a3, moves=(Hold(30 * us), Translate(36 * um, 12 * um, 100 * us), Hold(30 * us)))
        run("moving 3x3, mid-move [exact]", sp, [80e-6 + TAU / 2], 0.0, amp=0.3, config=config)
        run("moving 3x3, accelerating", sp, [60e-6, 110e-6], 0.0, amp=0.3, config=config)
        run("moving 3x3, lead-compensated, mid-move [exact]", sp, [80e-6], 0.0, amp=0.3, config=config, retard_compensate=True)
        sp10 = TrajectorySpec(array=a10, moves=(Hold(30 * us), Translate(36 * um, 12 * um, 100 * us), Hold(30 * us)))
        run("moving 10x10, engine order 1, mid-move [exact]", sp10, [80e-6 + TAU / 2], 0.0, amp=0.2, order=1, config=config)
        sp = TrajectorySpec(array=a3, moves=(Lift(5 * um, 40 * us), Translate(15 * um, 10 * um, 60 * us), Lift(-5 * um, 40 * us)))
        Z = sp.compile()[2]
        zf = lambda t, Z=Z, sp=sp: Z(np.clip(t - TAU / 2, 0, sp.duration))  # noqa: E731
        run("3x3 lifted 5 um, translating, mid-move [exact]", sp, [70e-6 + TAU / 2], zf, amp=0.3, config=config)
        run("3x3 during lift / lower", sp, [30e-6, 125e-6], zf, amp=0.3, config=config)
    shepard_images()


def shepard_images() -> None:
    """Fading-Shepard drives.

    (a) A single tweezer on a plateau between hand-overs (the repository's own
        checker-vs-engine test case): one pupil term, so the engine is exact and the complex
        fields must agree.
    (b) A 3x3 array held at z = +10 um with hand-overs in progress.  The engine expands every
        fade envelope to second order in the aperture coordinate, which the repository
        documents as approximate while a fade is under way, so the reference here is its FFT
        checker, which makes no expansion; the engine image is quoted for scale.
    """
    from aodl.api import fade_schedule
    from aodl.device.aodl import build_terms
    from aodl.engine import FrameGrid
    from aodl.field.focal import term_field

    p = replace(PARAMS, channels={n: replace(a, mixing_order=1) for n, a in PARAMS.channels.items()})
    print("-- (a) fading-Shepard single tweezer at z = +10 um, on a plateau: complex field vs engine --")
    spec = TrajectorySpec(array=ArraySpec(1, 1), moves=(Lift(10 * um, 60 * us), Hold(400 * us), Lift(-10 * um, 60 * us)))
    wfs = synthesize(spec, p, amp=0.05, shepard=ShepardConfig(8.0 * MHz, 6.5 * MHz))
    events = np.asarray([e.time for e in fade_schedule(wfs, p)])
    best = int(np.argmax(np.diff(events)))
    t = 0.5 * (events[best] + events[best + 1]) + 0.5 * TAU
    axis = np.linspace(-5e-6, 5e-6, 81)
    x2, y2 = np.meshgrid(axis, axis, indexing="ij")
    want = term_field(build_terms(wfs, t, tuple(wfs.channels)), p.optics, x2, y2, 10e-6).sum(axis=0)
    for config, tag in ((UNCONFINED, "unconfined"), (CFG, "confined")):
        sim = A.Simulator(to_drive(wfs, config)[0])
        got = sim.field(t, axis, axis, np.array([10e-6]))[0].T  # -> [x, y]
        k = int(np.argmax(np.abs(want)))
        a = got.ravel() / got.ravel()[k]
        b = want.ravel() / want.ravel()[k]
        print(f"{tag:10s} t={t*1e6:6.1f} us  max|dU|/max|U| (each normalised at the peak) = {np.abs(a - b).max():.2e}")

    print("-- (b) fading-Shepard 3x3 held at z = +10 um, hand-overs in progress --")
    spec = TrajectorySpec(array=ArraySpec(3, 3, 1.0 * MHz, 1.3 * MHz), moves=(Lift(10 * um, 60 * us), Hold(300 * us)))
    wfs = synthesize(spec, p, amp=0.1, shepard=ShepardConfig(1.0 * MHz, 1.3 * MHz))
    times = [150e-6, 230e-6, 310e-6]
    drive, arrays, scale = to_drive(wfs, UNCONFINED)
    sim = A.Simulator(drive)
    bb = demodulate(from_arrays(arrays, UNCONFINED.sample_rate, p, normalization=scale), oversample=2)
    norm = (2 / (np.pi * CFG.beam_radius**2)) ** 0.25 / np.sqrt(CFG.wavelength * CFG.focal_length)
    xs = np.linspace(-30e-6, 30e-6, 241)
    for mode in ("bragg_band", "weak"):
        cgrid = ApertureGrid.design(p, mode)
        worst = 0.0
        for t in times:
            for axis_name, pup in zip("xy", sim.pupil(t)):
                mine = A.propagate_axis(pup, sim.u, xs, [10e-6], UNCONFINED)[0, 0]
                theirs = zoom_field(axis_pupil(bb, axis_name, t, cgrid, mode=mode), cgrid, p.optics, xs, 10e-6) * norm
                scale_c = np.vdot(theirs, mine) / np.vdot(theirs, theirs) if mode == "weak" else 1.0
                worst = max(worst, float(np.abs(mine - scale_c * theirs).max() / np.abs(mine).max()))
        note = " (after one common complex factor: the weak model has no compression)" if mode == "weak" else ""
        print(f"vs FFT checker, {mode:10s}: max |dU|/max|U| = {worst:.2e}{note}")
    n_sub = 50
    grid = FrameGrid(-30e-6, 30e-6, 241, -36e-6, 36e-6, 289)
    for t in times:
        sub = A.Simulator.subframe_times(t, 10e-6, n_sub)
        res = simulate(wfs, sub)
        theirs = np.mean([res.frame(i, grid, 10e-6) for i in range(n_sub)], axis=0)
        mine = sim.intensity(t, grid.x, grid.y, np.array([10e-6]), exposure=10e-6, n_sub=n_sub)[0]
        a, b = mine / mine.sum(), theirs / theirs.sum()
        print(f"vs engine image (10 us mean, same instants) t={t*1e6:6.1f} us: max|dI|/max(I) = "
              f"{np.abs(a - b).max() / b.max():.2e}  [engine's fade expansion, see docstring]")


if __name__ == "__main__":
    analytic()
    versus_checker()
    versus_engine()
