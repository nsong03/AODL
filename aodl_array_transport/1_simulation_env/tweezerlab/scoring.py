"""Scoring: thresholds, points, rubric and the report format.

One code path for everybody: the development scorer shipped to solvers and the grader
both call :func:`grade` -- same process boundary (:mod:`tweezerlab.runner`), same
measurement (:mod:`tweezerlab.evaluate`), same constants.  Only the set of instances
differs.

What is scored
--------------
Only the tweezers.  For every instance the final waveforms are played on the noise-free
model of the unit actually installed and the array is measured at ``N_EVAL`` exposures
whose mid-times are drawn from the instance's private evaluation stream (first and last
admissible time, one random time in each stratum between).  Nothing the solver reports is
used.

Points (0 ... 100 per instance, :func:`instance_points`)
--------------------------------------------------------
Each axis of :data:`POINT_SCALES` contributes ``weight * clip((value - zero) / (full - zero),
0, 1)``: no credit at ``zero``, full credit at ``full``, linear between.  The ``full``
levels are the pass thresholds below.  The credit of the three axes in
:data:`NEEDS_ARRAY` is multiplied by the credit of ``spots_detected_min``.  An instance without accepted final waveforms
scores 0.  ``overall_score`` is the mean over all instances.

Rubric (:func:`build_rubric`)
-----------------------------
For each kind of instance (``planar``, ``displaced``) and each entry of
:data:`CRITERIA`, the worst value over the instances of that kind is compared with the
named threshold constant.  Four more criteria cover the sessions themselves and the
overall score.  ``overall_pass`` is true when every criterion passes.

Report format (:func:`grade` returns it; the CLIs print it as JSON)
-------------------------------------------------------------------
::

    {"array_transport": {"points": float,
                         "per_instance": [{"instance", "kind", "status", "points",
                                           "metrics": {...} | null,
                                           "session": {"probes", "exposures",
                                                       "gate_time_us", "over_budget",
                                                       "rejected"}}]},
     "rubric": {criterion: {"value", "threshold", "pass", "note"}},
     "errors": [{"instance", "error"}],
     "overall_score": float,
     "overall_pass": bool}

A criterion that has no instance to judge reports ``"pass": null``.
"""

from __future__ import annotations

import math
import multiprocessing
import os

import numpy as np

from .evaluate import evaluate
from .instance import Instance
from .runner import run_session

#: Exposures per instance at which the array is measured.
N_EVAL = 24

# ---------------------------------------------------------------------------------
# Pass thresholds.  Named ``PASS_<KIND>_<METRIC>``; quoted verbatim in the rubric notes.
# Calibrated against the internal reference and baseline solvers (see the task README).
# ---------------------------------------------------------------------------------
PASS_SPOTS = 100.0

PASS_PLANAR_LATERAL_RMS_UM = 0.10
PASS_PLANAR_LATERAL_MAX_UM = 0.25
PASS_PLANAR_SHAPE_MAX_UM = 0.10
PASS_PLANAR_AXIAL_RMS_UM = 0.20
PASS_PLANAR_AXIAL_MAX_UM = 0.50
PASS_PLANAR_ASTIGMATISM_MAX_UM = 0.50
PASS_PLANAR_WAIST_DEVIATION_MAX = 0.05
PASS_PLANAR_ELLIPTICITY_MAX = 0.05
PASS_PLANAR_STREHL_MIN = 0.90
PASS_PLANAR_UNIFORMITY_CV_MAX = 0.03
PASS_PLANAR_MIN_OVER_MAX = 0.85
PASS_PLANAR_TEMPORAL_CV_MAX = 0.03
PASS_PLANAR_TOTAL_POWER_CV = 0.02
PASS_PLANAR_TRAP_POWER_PPB = 100.0
PASS_PLANAR_IN_TRAP_FRACTION = 0.50
PASS_PLANAR_STRAY_RATIO_MAX = 0.05

PASS_DISPLACED_LATERAL_RMS_UM = 0.10
PASS_DISPLACED_LATERAL_MAX_UM = 0.25
PASS_DISPLACED_SHAPE_MAX_UM = 0.10
PASS_DISPLACED_AXIAL_RMS_UM = 0.30
PASS_DISPLACED_AXIAL_MAX_UM = 0.70
PASS_DISPLACED_ASTIGMATISM_MAX_UM = 0.70
PASS_DISPLACED_WAIST_DEVIATION_MAX = 0.15
PASS_DISPLACED_ELLIPTICITY_MAX = 0.15
PASS_DISPLACED_STREHL_MIN = 0.75
PASS_DISPLACED_UNIFORMITY_CV_MAX = 0.06
PASS_DISPLACED_MIN_OVER_MAX = 0.75
PASS_DISPLACED_TEMPORAL_CV_MAX = 0.10
PASS_DISPLACED_TOTAL_POWER_CV = 0.03
PASS_DISPLACED_TRAP_POWER_PPB = 20.0
PASS_DISPLACED_IN_TRAP_FRACTION = 0.50
PASS_DISPLACED_STRAY_RATIO_MAX = 0.05

#: Lowest ``overall_score`` that passes.
PASS_SCORE = 90.0

#: ``(metric key, sense, description)``; sense ``"max"``: the value must stay below the
#: threshold and the worst instance is the one with the largest value; ``"min"``: the
#: reverse; ``"count"``: must equal the threshold, worst = smallest.
CRITERIA = (
    ("spots_detected_min", "count", "smallest number of tweezers found in any exposure"),
    ("lateral_error_rms_um", "max", "RMS in-plane distance between tweezer and target site [um]"),
    ("lateral_error_max_um", "max", "largest in-plane distance between tweezer and target site [um]"),
    ("shape_error_max_um", "max", "largest in-plane error after removing each exposure's mean error [um]"),
    ("axial_error_rms_um", "max", "RMS axial distance between tweezer and target plane [um]"),
    ("axial_error_max_um", "max", "largest axial distance between tweezer and target plane [um]"),
    ("astigmatism_max_um", "max", "largest axial separation of the x and y foci of a tweezer [um]"),
    ("waist_deviation_max", "max", "largest relative deviation of a tweezer radius from the reference spot"),
    ("ellipticity_max", "max", "largest relative difference of the x and y radii of a tweezer"),
    ("strehl_min", "min", "smallest ratio of tweezer peak intensity to that of the reference spot of equal power"),
    ("peak_uniformity_cv_max", "max", "largest std/mean of the peak intensities within one exposure"),
    ("peak_min_over_max_worst_frame", "min", "smallest min/max of the peak intensities within one exposure"),
    ("peak_temporal_cv_max", "max", "largest std/mean over the exposures of one tweezer's peak intensity"),
    ("total_trap_power_temporal_cv", "max", "std/mean over the exposures of the summed tweezer power"),
    ("mean_trap_power_ppb", "min", "mean power per tweezer [1e-9 of the input beam power]"),
    ("in_trap_power_fraction_min", "min", "smallest fraction of the light behind the stack that is in the tweezers"),
    ("stray_peak_ratio_max", "max", "brightest light between the sites relative to the median tweezer peak"),
)

_THRESHOLD_NAMES = {
    "spots_detected_min": "SPOTS",
    "lateral_error_rms_um": "LATERAL_RMS_UM",
    "lateral_error_max_um": "LATERAL_MAX_UM",
    "shape_error_max_um": "SHAPE_MAX_UM",
    "axial_error_rms_um": "AXIAL_RMS_UM",
    "axial_error_max_um": "AXIAL_MAX_UM",
    "astigmatism_max_um": "ASTIGMATISM_MAX_UM",
    "waist_deviation_max": "WAIST_DEVIATION_MAX",
    "ellipticity_max": "ELLIPTICITY_MAX",
    "strehl_min": "STREHL_MIN",
    "peak_uniformity_cv_max": "UNIFORMITY_CV_MAX",
    "peak_min_over_max_worst_frame": "MIN_OVER_MAX",
    "peak_temporal_cv_max": "TEMPORAL_CV_MAX",
    "total_trap_power_temporal_cv": "TOTAL_POWER_CV",
    "mean_trap_power_ppb": "TRAP_POWER_PPB",
    "in_trap_power_fraction_min": "IN_TRAP_FRACTION",
    "stray_peak_ratio_max": "STRAY_RATIO_MAX",
}

KINDS = ("planar", "displaced")


def threshold(kind: str, key: str) -> tuple[str, float]:
    """``(constant name, value)`` of the pass threshold of ``key`` for ``kind``."""
    if key == "spots_detected_min":
        return "PASS_SPOTS", PASS_SPOTS
    name = f"PASS_{kind.upper()}_{_THRESHOLD_NAMES[key]}"
    return name, float(globals()[name])


#: Point scales: ``(metric key, weight, zero-credit level per kind)``.  The full-credit
#: level is the pass threshold of the metric.  Weights sum to 100.
POINT_SCALES = (
    ("spots_detected_min", 10.0, {"planar": 90.0, "displaced": 90.0}),
    ("lateral_error_rms_um", 15.0, {"planar": 0.5, "displaced": 0.5}),
    ("axial_error_rms_um", 10.0, {"planar": 1.0, "displaced": 1.5}),
    ("astigmatism_max_um", 5.0, {"planar": 2.5, "displaced": 3.5}),
    ("waist_deviation_max", 5.0, {"planar": 0.25, "displaced": 0.5}),
    ("strehl_min", 10.0, {"planar": 0.5, "displaced": 0.4}),
    ("peak_uniformity_cv_max", 15.0, {"planar": 0.10, "displaced": 0.15}),
    ("peak_temporal_cv_max", 10.0, {"planar": 0.10, "displaced": 0.25}),
    ("total_trap_power_temporal_cv", 5.0, {"planar": 0.08, "displaced": 0.12}),
    ("mean_trap_power_ppb", 5.0, {"planar": 0.0, "displaced": 0.0}),
    ("in_trap_power_fraction_min", 5.0, {"planar": 0.0, "displaced": 0.0}),
    ("stray_peak_ratio_max", 5.0, {"planar": 0.5, "displaced": 0.5}),
)


def _lerp(value: float, zero: float, full: float) -> float:
    """Credit in [0, 1]: 0 at ``zero``, 1 at ``full``, linear between, clipped outside."""
    if value is None or not math.isfinite(value):
        return 0.0
    if full == zero:
        return 1.0 if value == full else 0.0
    return float(min(max((value - zero) / (full - zero), 0.0), 1.0))


#: Axes that only mean something for an array that is actually there: their credit is
#: multiplied by the credit of ``spots_detected_min``.  (Without this, putting all the
#: light into a single spot would earn the power and purity points.)
NEEDS_ARRAY = ("mean_trap_power_ppb", "in_trap_power_fraction_min", "stray_peak_ratio_max")


def instance_points(kind: str, metrics: dict | None) -> float:
    """Points of one instance from its metrics (0 without metrics)."""
    if not metrics:
        return 0.0
    credit = {
        key: _lerp(metrics.get(key), zero[kind], threshold(kind, key)[1])
        for key, _, zero in POINT_SCALES
    }
    total = 0.0
    for key, weight, _ in POINT_SCALES:
        factor = credit["spots_detected_min"] if key in NEEDS_ARRAY else 1.0
        total += weight * credit[key] * factor
    return round(total, 6)


def eval_times(instance: Instance) -> np.ndarray:
    """The exposure mid-times at which ``instance`` is measured (private stream)."""
    lo, hi = instance.request.exposure_range()
    rng = np.random.default_rng(int(instance.eval_seed))
    edges = np.linspace(lo, hi, N_EVAL - 1)
    inner = edges[:-1] + rng.uniform(0.15, 0.85, N_EVAL - 2) * np.diff(edges)
    return np.concatenate([[lo], inner, [hi]])


def _json_number(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def score_instance(instance: Instance, session: dict) -> dict:
    """Measure the final waveforms of a finished session and assemble its record."""
    log = instance.log
    record = {
        "instance": instance.name,
        "kind": instance.request.kind,
        "status": session["status"],
        "points": 0.0,
        "metrics": None,
        "session": {
            "probes": int(log["probes"]),
            "exposures": int(log["exposures"]),
            "gate_time_us": round(float(log["gate_time"]) * 1e6, 6),
            "over_budget": int(log["over_budget"]),
            "rejected": int(log["rejected"]),
        },
        "error": session.get("error", ""),
    }
    if instance.final is None:
        if not record["error"]:
            record["error"] = "no accepted final waveforms"
        return record
    try:
        metrics = evaluate(instance.true_simulator(), instance.request, eval_times(instance))
    except Exception as exc:  # noqa: BLE001 - a waveform that breaks the measurement scores 0
        record["status"] = "unmeasurable"
        record["error"] = f"measurement failed: {type(exc).__name__}: {exc}"
        return record
    record["points"] = instance_points(instance.request.kind, metrics)
    record["metrics"] = {key: _json_number(value) for key, value in metrics.items()}
    record["error"] = ""
    return record


def _run_one(job: tuple[Instance, str]) -> dict:
    instance, submission = job
    try:
        session = run_session(instance, submission)
        return score_instance(instance, session)
    except Exception as exc:  # noqa: BLE001 - never let one instance stop the others
        return {
            "instance": instance.name,
            "kind": instance.request.kind,
            "status": "grader_error",
            "points": 0.0,
            "metrics": None,
            "session": {"probes": 0, "exposures": 0, "gate_time_us": 0.0, "over_budget": 0, "rejected": 0},
            "error": f"{type(exc).__name__}: {exc}",
        }


def build_rubric(records: list[dict], overall_score: float) -> dict:
    """The rubric section of the report.  See the module docstring."""
    rubric: dict[str, dict] = {}
    for kind in KINDS:
        group = [r for r in records if r["kind"] == kind]
        failed = [r for r in group if r["metrics"] is None]
        for key, sense, text in CRITERIA:
            name, bar = threshold(kind, key)
            op = {"max": "<", "min": ">", "count": "=="}[sense]
            entry = {"value": None, "threshold": bar, "pass": None,
                     "note": f"{text}; worst of the {kind} instances must be {op} {name} = {bar:g}"}
            if group:
                if failed:
                    entry["pass"] = False
                    entry["note"] += f"; {len(failed)} {kind} instance(s) without measurable final waveforms"
                else:
                    values = [r["metrics"][key] for r in group]
                    if any(v is None for v in values):
                        entry["pass"] = False
                    else:
                        worst = max(values) if sense == "max" else min(values)
                        entry["value"] = worst
                        entry["pass"] = bool(
                            worst < bar if sense == "max" else worst > bar if sense == "min" else worst == bar
                        )
            rubric[f"{kind}_{key}"] = entry
    n = len(records)
    accepted = sum(r["metrics"] is not None for r in records)
    rubric["final_waveforms_accepted"] = {
        "value": accepted, "threshold": n, "pass": (accepted == n) if n else None,
        "note": "number of instances whose final waveforms were accepted and measured; "
                "must equal the number of instances",
    }
    over = sum(r["session"]["over_budget"] for r in records)
    rubric["probe_budget_overruns"] = {
        "value": over, "threshold": 0, "pass": (over == 0) if n else None,
        "note": "number of probe requests refused because a probe budget was exhausted; must be 0",
    }
    late = sum(r["status"] == "timeout" for r in records)
    rubric["wall_clock_overruns"] = {
        "value": late, "threshold": 0, "pass": (late == 0) if n else None,
        "note": "number of sessions stopped at the wall-clock budget without final waveforms; must be 0",
    }
    rubric["overall_score"] = {
        "value": overall_score, "threshold": PASS_SCORE, "pass": (overall_score >= PASS_SCORE) if n else None,
        "note": f"mean points over all instances; must be >= PASS_SCORE = {PASS_SCORE:g}",
    }
    return rubric


def build_report(records: list[dict]) -> dict:
    """Assemble the report from per-instance records."""
    points = [r["points"] for r in records]
    overall = round(float(np.mean(points)), 6) if points else 0.0
    rubric = build_rubric(records, overall)
    errors = [{"instance": r["instance"], "error": r["error"]} for r in records if r["error"]]
    per_instance = [{k: v for k, v in r.items() if k != "error"} for r in records]
    return {
        "array_transport": {"points": overall, "per_instance": per_instance},
        "rubric": rubric,
        "errors": errors,
        "overall_score": overall,
        "overall_pass": bool(records) and all(c["pass"] is True for c in rubric.values()),
    }


#: Numerical libraries are held to one thread inside a session worker, so that sessions
#: running side by side do not fight over cores and results do not depend on ``jobs``.
_THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def grade(instances: list[Instance], submission: str | os.PathLike, jobs: int = 1) -> dict:
    """Run ``submission`` against every instance and return the report.

    Every session runs in its own worker process (the solver is a further process below
    it); ``jobs`` is the number of sessions run at a time.  The result does not depend
    on ``jobs``.
    """
    work = [(instance, str(submission)) for instance in instances]
    if not work:
        return build_report([])
    saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    try:
        for name in _THREAD_VARIABLES:
            os.environ[name] = "1"
        context = multiprocessing.get_context("spawn")
        with context.Pool(max(1, min(int(jobs), len(work)))) as pool:
            records = pool.map(_run_one, work, chunksize=1)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return build_report(records)


__all__ = [
    "CRITERIA",
    "KINDS",
    "POINT_SCALES",
    "N_EVAL",
    "PASS_SCORE",
    "build_report",
    "build_rubric",
    "eval_times",
    "grade",
    "instance_points",
    "score_instance",
    "threshold",
]
