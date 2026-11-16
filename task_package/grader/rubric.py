"""The rubric as data: one report key, one comparison, one threshold per item."""

from __future__ import annotations

import math

# (key suffix, operator, threshold task 1, threshold task 2, what it grades)
# A threshold of None leaves the item out of that task.
_TASK_ITEMS = [
    ("spots_detected_min", "==", 100, 100, "Tweezer count"),
    ("lateral_error_rms_um", "<", 0.10, 0.10, "RMS in-plane position error"),
    ("lateral_error_max_um", "<", 0.25, 0.25, "Worst in-plane position error"),
    ("shape_error_max_um", "<", 0.15, 0.15, "Worst array-shape error"),
    ("axial_position_mean_um", ">", None, 9.8, "Mean axial displacement"),
    ("axial_error_rms_um", "<", 0.20, 0.30, "RMS axial position error"),
    ("axial_error_max_um", "<", 0.50, 0.70, "Worst axial position error"),
    ("astigmatism_max_um", "<", 0.50, 0.70, "Worst astigmatic focus split"),
    ("waist_deviation_max", "<", 0.05, 0.15, "Worst spot-radius deviation"),
    ("ellipticity_max", "<", 0.05, 0.15, "Worst spot ellipticity"),
    ("strehl_min", ">", 0.90, 0.75, "Worst Strehl-like peak ratio"),
    ("peak_uniformity_cv_max", "<", 0.03, 0.06, "Worst-exposure intensity spread"),
    ("peak_min_over_max_worst_frame", ">", 0.85, 0.75, "Worst-exposure min/max intensity ratio"),
    ("peak_temporal_cv_max", "<", 0.03, 0.10, "Worst single-tweezer intensity fluctuation"),
    ("total_trap_power_temporal_cv", "<", 0.02, 0.03, "Total tweezer power fluctuation"),
    ("mean_trap_power_ppb", ">", 100.0, 20.0, "Mean power per tweezer"),
    ("in_trap_power_fraction_min", ">", 0.50, 0.50, "Smallest in-tweezer power fraction"),
    ("stray_peak_ratio_max", "<", 1.25, 1.25, "Brightest parasitic spot"),
]

_GENERAL_ITEMS = [
    ("task1.valid", "==", 1, "Task 1 file format"),
    ("task1.max_abs_sample", "<=", 1.0, "Task 1 amplitude limit"),
    ("task2.valid", "==", 1, "Task 2 file format"),
    ("task2.max_abs_sample", "<=", 1.0, "Task 2 amplitude limit"),
]

_WORDS = {"<": "is below", ">": "is above", "<=": "is at most", "==": "equals"}


def items() -> list[dict]:
    """Every rubric item: ``id, group, key, op, threshold, grades, text``."""
    out = []
    for group, column in (("Task 1", 2), ("Task 2", 3)):
        prefix = "task1" if column == 2 else "task2"
        for row in _TASK_ITEMS:
            if row[column] is None:
                continue
            out.append({"group": group, "key": f"{prefix}.{row[0]}", "op": row[1],
                        "threshold": row[column], "grades": row[4]})
    for key, op, threshold, grades in _GENERAL_ITEMS:
        out.append({"group": "General", "key": key, "op": op, "threshold": threshold,
                    "grades": grades})
    for n, item in enumerate(out, start=1):
        item["id"] = n
        item["text"] = f"{item['grades']}: `{item['key']}` {_WORDS[item['op']]} {item['threshold']:g}"
    return out


def passes(value: float, op: str, threshold: float) -> bool:
    """Evaluate one condition; a missing or non-finite value fails."""
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    return {"<": value < threshold, ">": value > threshold, "<=": value <= threshold,
            "==": value == threshold}[op]


def score(report: dict[str, float]) -> list[dict]:
    """Attach ``value`` and ``passed`` to every item for a flat ``{key: value}`` report."""
    out = []
    for item in items():
        value = report.get(item["key"])
        out.append({**item, "value": value, "passed": passes(value, item["op"], item["threshold"])})
    return out


def rubric_text() -> str:
    """The human-readable rubric (``rubric.txt``)."""
    lines = [
        "RUBRIC",
        "",
        "Every item is graded pass/fail from one key of grade_report.json (section \"metrics\"),",
        "which grader/grade.py produces by re-simulating the submitted waveforms.",
        "A key that is missing or not a finite number fails its item.",
    ]
    group = None
    for item in items():
        if item["group"] != group:
            group = item["group"]
            lines += ["", f"== {group} =="]
        lines.append(f"{item['id']:2d}. {item['text']}.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(rubric_text(), end="")
