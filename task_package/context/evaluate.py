"""Measure the tweezer array produced by a set of RF waveforms.

Usage::

    python evaluate.py SUBMISSION_DIR [--task task1|task2] [--frames 12] [--json out.json]

``SUBMISSION_DIR`` holds ``task1.npz`` and/or ``task2.npz`` in the format written by
:meth:`aodstack.RFDrive.save`.  For every requested task the waveforms are run through the
simulator at ``--frames`` exposure mid-times spread uniformly over the graded window and
the measurements below are printed.

How the measurement works (per exposure)
----------------------------------------
* The intensity is averaged over ``task_spec.EXPOSURE`` (``task_spec.N_SUB`` instants) in
  a frame that follows the target trajectory of the array centre.
* Every one of the 100 sites has a search box centred on its target position: one pitch
  wide along x and y, and ``+-9 um`` along z around the target plane.  The brightest spot
  in the box is characterised with :func:`aodstack.measure.locate_spot`.  A site is *lit*
  when its brightest voxel is not on the box boundary and reaches a quarter of the
  median over all boxes (and is not numerically dark).
* Light away from the sites is inspected in the target plane, over a field reaching three
  pitches beyond the outermost sites, excluding a ``+-3 um`` square around every site.

Reported quantities (all scalars; ``um`` = micrometres)
-------------------------------------------------------
``spots_detected_min``            smallest number of lit sites in any exposure
``lateral_error_rms_um / _max_um``  distance in the xy plane between measured spot position and
                                  target site, over all sites and exposures
``centroid_error_max_um``         largest xy error of the mean spot position
``shape_error_rms_um / _max_um``  xy error after removing each exposure's mean error
``axial_error_rms_um / _max_um``  |measured z - target z|
``axial_position_mean_um``        mean measured z of the lit sites
``astigmatism_rms_um / _max_um``  |zx - zy|, the separation of the x and y line foci
``waist_deviation_mean / _max``   max(|wx/w_ref - 1|, |wy/w_ref - 1|), w_ref being the focal
                                  radius of a single stationary spot made by this apparatus
``ellipticity_max``               |wx - wy| / mean(wx, wy)
``strehl_mean / _min``            peak intensity divided by the peak intensity of the
                                  stationary reference spot carrying the same power
``peak_uniformity_cv_median / _max``  std/mean of the 100 peak intensities within one exposure
``peak_min_over_max_worst_frame`` smallest min/max of the 100 peaks within one exposure
``peak_temporal_cv_mean / _max``  std/mean over the exposures of one site's peak intensity
``peak_global_min_over_max``      min/max of the peak over all sites and exposures
``total_trap_power_temporal_cv``  std/mean over the exposures of the summed spot power
``mean_trap_power_ppb``           mean power per spot, in 1e-9 of the input beam power
``in_trap_power_fraction_min / _mean``  summed spot power / total power behind the AOD stack
``stray_peak_ratio_max / _median``  brightest intensity away from the sites / median peak of
                                  the lit sites

A site that is not lit enters the statistics with 5 um (lateral), 9 um (axial and
astigmatism), a waist ratio of 2, an ellipticity of 1 and zero peak, power and Strehl
ratio.  A std/mean ratio whose mean is zero is infinite, as is the stray ratio of an
exposure without any lit site.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from aodstack import CHANNELS, RFDrive, Simulator, SystemConfig, default_config
from aodstack.measure import locate_spot
from aodstack.optics import propagate_axis
from task_spec import EXPOSURE, N_SUB, TASKS, Task

um = 1.0e-6

#: Lateral sampling of the search boxes and of the stray-light plane [m].
STEP_XY = 0.25 * um
STEP_WIDE = 0.5 * um
#: Axial sampling: target plane +- Z_HALF in steps of STEP_Z [m].
STEP_Z = 1.0 * um
Z_HALF = 9.0 * um
#: Half-width of the transverse window used for the per-spot fits [m].
FIT_HALF = 2.5 * um
#: A site is lit when its brightest voxel is interior to its search box and at least this
#: fraction of the exposure's median box maximum.
DETECT_FRACTION = 0.25
#: ... and at least this intensity [(input power) / m^2]; about 1e-5 of the peak of a spot
#: carrying the smallest accepted power, it only rejects numerical noise.
MIN_PEAK = 1.0
#: Stray-light plane: this many pitches beyond the outermost sites.
WIDE_MARGIN = 3.0
#: Exclusion half-width around every target site in the stray-light plane [m].
SITE_MASK = 3.0 * um
#: Values assigned to a site that is not lit.
PENALTY_LATERAL = 5.0 * um
PENALTY_AXIAL = Z_HALF

SPOT_KEYS = ("x", "y", "z", "zx", "zy", "wx", "wy", "peak", "power")

_REFERENCE: dict[SystemConfig, dict[str, float]] = {}


def reference_spot(config: SystemConfig | None = None) -> dict[str, float]:
    """A single stationary spot on the optical axis: fitted radius and peak per unit power."""
    cfg = default_config() if config is None else config
    if cfg not in _REFERENCE:
        n = int(60e-6 * cfg.sample_rate)
        t = np.arange(n) / cfg.sample_rate
        tone = 0.2 * np.cos(2.0 * np.pi * cfg.center_frequency * t)
        sim = Simulator(RFDrive({name: tone for name in CHANNELS}, cfg))
        x = np.arange(-FIT_HALF, FIT_HALF + 0.5 * STEP_XY, STEP_XY)
        z = np.arange(-Z_HALF, Z_HALF + 0.5 * STEP_Z, STEP_Z)
        spot = locate_spot(sim.intensity(40e-6, x, x, z), x, x, z)
        _REFERENCE[cfg] = {
            "waist": 0.5 * (spot["wx"] + spot["wy"]),
            "peak_per_power": spot["peak"] / spot["power"],
        }
    return _REFERENCE[cfg]


def _site_grid(offsets: np.ndarray, pitch: float) -> tuple[np.ndarray, list[slice]]:
    """Samples covering every site's search interval along one axis, and each site's slice."""
    per = int(round(pitch / STEP_XY))
    step = pitch / per
    half = per // 2
    line = offsets[0] - half * step + step * np.arange(per * (offsets.size - 1) + 2 * half + 1)
    slices = [slice(i * per, i * per + 2 * half + 1) for i in range(offsets.size)]
    return line, slices


def measure_frame(sim: Simulator, task: Task, t: float) -> dict[str, np.ndarray | float]:
    """Per-site measurements of the exposure centred on ``t``.

    Returns arrays indexed ``[row (y), column (x)]`` for the keys ``x, y, z, zx, zy, wx, wy,
    peak, power, lit, target_x, target_y`` and the scalars ``total_power`` (power behind
    the stack), ``stray_peak`` and ``median_peak``.
    """
    cfg = sim.config
    times = Simulator.subframe_times(t, EXPOSURE, N_SUB)
    cx, cy = task.center(times)
    c0x, c0y = (float(v) for v in task.center(t))
    shift_x, shift_y = cx - c0x, cy - c0y
    px, py = sim.pupil(times)
    du = float(sim.u[1] - sim.u[0])
    total = float(
        np.mean((np.sum(np.abs(px) ** 2, axis=1) * du) * (np.sum(np.abs(py) ** 2, axis=1) * du))
    )

    ox, oy = task.site_offsets()
    pitch_x = float(ox[1] - ox[0])
    pitch_y = float(oy[1] - oy[0])
    line_x, slices_x = _site_grid(ox, pitch_x)
    line_y, slices_y = _site_grid(oy, pitch_y)
    line_x = line_x + c0x
    line_y = line_y + c0y
    z = task.z_target + np.arange(-Z_HALF, Z_HALF + 0.5 * STEP_Z, STEP_Z)
    ax = np.abs(propagate_axis(px, sim.u, line_x, z, cfg, shift_x)) ** 2  # (K, Nz, Nx)
    ay = np.abs(propagate_axis(py, sim.u, line_y, z, cfg, shift_y)) ** 2
    ax = np.ascontiguousarray(ax.transpose(1, 0, 2))  # (Nz, K, Nx)
    ay = np.ascontiguousarray(ay.transpose(1, 2, 0))  # (Nz, Ny, K)

    shape = (oy.size, ox.size)
    out: dict[str, np.ndarray | float] = {key: np.full(shape, np.nan) for key in SPOT_KEYS}
    edge = np.ones(shape, dtype=bool)
    box_peak = np.zeros(shape)
    for j, sy in enumerate(slices_y):
        for i, sx in enumerate(slices_x):
            volume = (ay[:, sy, :] @ ax[:, :, sx]) / times.size  # (Nz, ny, nx)
            box_peak[j, i] = volume.max()
            if not box_peak[j, i] > 0.0:
                continue
            spot = locate_spot(volume, line_x[sx], line_y[sy], z, half_width=FIT_HALF)
            edge[j, i] = bool(spot["edge"])
            for key in SPOT_KEYS:
                out[key][j, i] = spot[key]

    finite = np.all([np.isfinite(out[key]) for key in SPOT_KEYS], axis=0)
    median_peak = float(np.median(box_peak))
    lit = finite & ~edge & (box_peak >= DETECT_FRACTION * median_peak) & (box_peak >= MIN_PEAK)
    out["lit"] = lit
    out["target_x"] = c0x + ox[None, :] + np.zeros(shape)
    out["target_y"] = c0y + oy[:, None] + np.zeros(shape)
    out["total_power"] = total

    wide_x_line = np.arange(
        ox[0] - WIDE_MARGIN * pitch_x, ox[-1] + WIDE_MARGIN * pitch_x + STEP_WIDE, STEP_WIDE
    )
    wide_y_line = np.arange(
        oy[0] - WIDE_MARGIN * pitch_y, oy[-1] + WIDE_MARGIN * pitch_y + STEP_WIDE, STEP_WIDE
    )
    zt = np.array([task.z_target])
    wide_x = np.abs(propagate_axis(px, sim.u, wide_x_line + c0x, zt, cfg, shift_x))[:, 0, :] ** 2
    wide_y = np.abs(propagate_axis(py, sim.u, wide_y_line + c0y, zt, cfg, shift_y))[:, 0, :] ** 2
    wide = (wide_y.T @ wide_x) / times.size
    near_x = np.min(np.abs(wide_x_line[:, None] - ox[None, :]), axis=1) <= SITE_MASK
    near_y = np.min(np.abs(wide_y_line[:, None] - oy[None, :]), axis=1) <= SITE_MASK
    stray = np.where(near_y[:, None] & near_x[None, :], 0.0, wide)
    out["stray_peak"] = float(stray.max())
    out["median_peak"] = median_peak
    return out


def _cv(values: np.ndarray, axis: int) -> np.ndarray:
    """std/mean along ``axis``; infinite where the mean vanishes."""
    mean = np.mean(values, axis=axis)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mean > 0.0, np.std(values, axis=axis) / mean, np.inf)


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def evaluate(
    sim: Simulator,
    task: Task,
    times: np.ndarray | None = None,
    reference: dict[str, float] | None = None,
) -> dict[str, float]:
    """Measure ``task`` at the exposure mid-times ``times`` and reduce to scalars.

    See the module docstring for the meaning of every key.
    """
    times = task.uniform_times() if times is None else np.asarray(times, dtype=np.float64)
    reference = reference_spot(sim.config) if reference is None else reference
    frames = [measure_frame(sim, task, float(t)) for t in times]
    n_frames = times.size
    lit = np.array([f["lit"] for f in frames])  # (T, Ny, Nx)

    def stack(key: str) -> np.ndarray:
        return np.array([f[key] for f in frames])

    x, y, z = stack("x"), stack("y"), stack("z")
    tx, ty = stack("target_x"), stack("target_y")
    dx = np.where(lit, x - tx, np.nan)
    dy = np.where(lit, y - ty, np.nan)
    lateral = np.where(lit, np.hypot(x - tx, y - ty), PENALTY_LATERAL)
    axial = np.where(lit, np.abs(z - task.z_target), PENALTY_AXIAL)
    astig = np.where(lit, np.abs(stack("zx") - stack("zy")), PENALTY_AXIAL)
    w_ref = reference["waist"]
    wx = np.where(lit, stack("wx") / w_ref, 2.0)
    wy = np.where(lit, stack("wy") / w_ref, 2.0)
    waist_dev = np.maximum(np.abs(wx - 1.0), np.abs(wy - 1.0))
    ellipticity = np.where(lit, np.abs(wx - wy) / (0.5 * (wx + wy)), 1.0)
    peak = np.where(lit, stack("peak"), 0.0)
    power = np.where(lit, stack("power"), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        strehl = np.where(lit & (power > 0.0), peak / (reference["peak_per_power"] * power), 0.0)

    shape_err = np.full(lit.shape, PENALTY_LATERAL)
    centroid_err = np.full(n_frames, PENALTY_LATERAL)
    for k in range(n_frames):
        if lit[k].sum() >= 3:
            mx = np.nanmean(dx[k])
            my = np.nanmean(dy[k])
            centroid_err[k] = math.hypot(mx, my)
            shape_err[k] = np.where(lit[k], np.hypot(dx[k] - mx, dy[k] - my), PENALTY_LATERAL)

    flat_peak = peak.reshape(n_frames, -1)
    flat_power = power.reshape(n_frames, -1)
    counts = lit.reshape(n_frames, -1).sum(axis=1)
    frame_cv = _cv(flat_peak, axis=1)
    frame_max = flat_peak.max(axis=1)
    frame_ratio = flat_peak.min(axis=1) / np.where(frame_max > 0.0, frame_max, np.inf)
    site_cv = _cv(flat_peak, axis=0)
    trap_power = flat_power.sum(axis=1)
    total_power = np.array([f["total_power"] for f in frames])
    in_trap = trap_power / np.where(total_power > 0.0, total_power, np.inf)
    stray = np.full(n_frames, np.inf)
    for k, f in enumerate(frames):
        if lit[k].any():
            stray[k] = f["stray_peak"] / float(np.median(peak[k][lit[k]]))
    global_max = float(flat_peak.max())
    return {
        "frames_evaluated": float(n_frames),
        "spots_detected_min": float(counts.min()),
        "spots_detected_mean": float(counts.mean()),
        "lateral_error_rms_um": _rms(lateral) / um,
        "lateral_error_max_um": float(lateral.max()) / um,
        "centroid_error_max_um": float(centroid_err.max()) / um,
        "shape_error_rms_um": _rms(shape_err) / um,
        "shape_error_max_um": float(shape_err.max()) / um,
        "axial_position_mean_um": float(np.mean(z[lit])) / um if lit.any() else float("nan"),
        "axial_error_rms_um": _rms(axial) / um,
        "axial_error_max_um": float(axial.max()) / um,
        "astigmatism_rms_um": _rms(astig) / um,
        "astigmatism_max_um": float(astig.max()) / um,
        "waist_deviation_mean": float(waist_dev.mean()),
        "waist_deviation_max": float(waist_dev.max()),
        "ellipticity_max": float(ellipticity.max()),
        "strehl_mean": float(strehl.mean()),
        "strehl_min": float(strehl.min()),
        "peak_uniformity_cv_median": float(np.median(frame_cv)),
        "peak_uniformity_cv_max": float(frame_cv.max()),
        "peak_min_over_max_worst_frame": float(frame_ratio.min()),
        "peak_temporal_cv_mean": float(site_cv.mean()),
        "peak_temporal_cv_max": float(site_cv.max()),
        "peak_global_min_over_max": float(flat_peak.min() / global_max) if global_max > 0 else 0.0,
        "total_trap_power_temporal_cv": float(_cv(trap_power, axis=0)),
        "mean_trap_power_ppb": float(flat_power.mean()) * 1e9,
        "in_trap_power_fraction_min": float(in_trap.min()),
        "in_trap_power_fraction_mean": float(in_trap.mean()),
        "stray_peak_ratio_max": float(stray.max()),
        "stray_peak_ratio_median": float(np.median(stray)),
    }


def load_submission(
    path: str | Path, task: Task, config: SystemConfig | None = None
) -> tuple[RFDrive | None, dict[str, float | str]]:
    """Read one submission file and check its format.

    Returns ``(drive, info)``.  ``info["valid"]`` is 1.0 when the file exists, holds the four
    real, finite, equal-length channel arrays ``Ax, Bx, Ay, By`` at the DAC sample rate and
    its length is within the task's allowed range; otherwise ``drive`` is ``None`` and
    ``info["problem"]`` says why.  Samples beyond full scale are clipped (and reported through
    ``info["max_abs_sample"]``).
    """
    cfg = default_config() if config is None else config
    info: dict[str, float | str] = {"valid": 0.0, "max_abs_sample": float("nan"),
                                    "duration_us": float("nan"), "problem": ""}
    path = Path(path)
    if not path.is_file():
        info["problem"] = f"{path.name} not found"
        return None, info
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [name for name in CHANNELS if name not in data.files]
            if missing:
                raise ValueError(f"missing channel array(s) {missing}")
            if "sample_rate" in data.files:
                rate = float(data["sample_rate"])
                if abs(rate - cfg.sample_rate) > 1e-6 * cfg.sample_rate:
                    raise ValueError(f"sample_rate {rate:g} differs from {cfg.sample_rate:g}")
            samples = {name: np.asarray(data[name]) for name in CHANNELS}
        for name, arr in samples.items():
            if arr.ndim != 1 or not np.isrealobj(arr) or not np.all(np.isfinite(arr)):
                raise ValueError(f"channel {name} must be a 1-D array of finite real numbers")
        peak = max(float(np.max(np.abs(arr))) for arr in samples.values())
        info["max_abs_sample"] = peak
        drive = RFDrive(samples, cfg, clip=True)
        info["duration_us"] = drive.duration / 1e-6
        slack = 1.0 / cfg.sample_rate
        if not task.min_duration - slack <= drive.duration <= task.max_duration + slack:
            raise ValueError(
                f"waveform lasts {drive.duration / 1e-6:.2f} us; allowed "
                f"{task.min_duration / 1e-6:g} to {task.max_duration / 1e-6:g} us"
            )
    except Exception as exc:  # noqa: BLE001 - any malformed file is simply invalid
        info["problem"] = str(exc)
        return None, info
    info["valid"] = 1.0
    return drive, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("submission", help="directory holding task1.npz / task2.npz")
    parser.add_argument("--task", choices=sorted(TASKS), action="append")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--json", default=None, help="also write the numbers to this file")
    args = parser.parse_args()
    report: dict[str, dict[str, float | str]] = {}
    for name in args.task or sorted(TASKS):
        task = TASKS[name]
        drive, info = load_submission(Path(args.submission) / task.filename, task)
        result: dict[str, float | str] = dict(info)
        if drive is not None:
            result.update(evaluate(Simulator(drive), task, task.uniform_times(args.frames)))
        report[name] = result
        print(f"== {name} ({task.filename})")
        for key, value in result.items():
            print(f"  {key:34s} {value:.6g}" if isinstance(value, float) else f"  {key:34s} {value}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
