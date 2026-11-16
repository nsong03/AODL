"""Grade a submission.

    python grade.py SUBMISSION_DIR [--out grade_report.json]

``SUBMISSION_DIR`` must contain ``task1.npz`` and ``task2.npz`` (format: prompt.txt).  The
waveforms are re-simulated with the grader's own copy of the simulator, the tweezers are
located at 24 exposures per task and the scalar metrics are written to the report under
``metrics`` with keys ``task1.<name>`` / ``task2.<name>``; ``rubric`` holds the pass/fail of
every rubric item.  Nothing reported by the submitter is trusted.

Needs numpy and scipy only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rubric  # noqa: E402
from aodstack import Simulator  # noqa: E402
from evaluate import evaluate, load_submission  # noqa: E402
from task_spec import EXPOSURE, TASKS, Task  # noqa: E402

#: Exposures per task and the seed of their (undisclosed) placement.
N_EVAL = 24
SEED = 20251011


def eval_times(task: Task) -> np.ndarray:
    """First and last admissible exposure plus one randomly placed in each stratum between."""
    lo, hi = task.exposure_range()
    rng = np.random.default_rng(SEED + sum(map(ord, task.name)))
    edges = np.linspace(lo, hi, N_EVAL - 1)
    inner = edges[:-1] + rng.uniform(0.15, 0.85, N_EVAL - 2) * np.diff(edges)
    return np.concatenate([[lo], inner, [hi]])


def grade(submission: Path, verbose: bool = True) -> dict:
    metrics: dict[str, float] = {}
    notes: dict[str, str] = {}
    for name, task in TASKS.items():
        start = time.time()
        drive, info = load_submission(submission / task.filename, task)
        metrics[f"{name}.valid"] = float(info["valid"])
        metrics[f"{name}.max_abs_sample"] = float(info["max_abs_sample"])
        metrics[f"{name}.duration_us"] = float(info["duration_us"])
        if drive is None:
            notes[name] = str(info["problem"])
            continue
        result = evaluate(Simulator(drive), task, eval_times(task))
        metrics.update({f"{name}.{key}": float(value) for key, value in result.items()})
        if verbose:
            print(f"[{name}] evaluated in {time.time() - start:.1f} s", file=sys.stderr)
    scored = rubric.score(metrics)
    return {
        "metrics": {k: (v if np.isfinite(v) else None) for k, v in metrics.items()},
        "notes": notes,
        "rubric": [
            {k: item[k] for k in ("id", "group", "key", "op", "threshold", "value", "passed")}
            for item in scored
        ],
        "items_passed": sum(item["passed"] for item in scored),
        "items_total": len(scored),
        "evaluation": {"exposure_us": EXPOSURE / 1e-6, "frames_per_task": N_EVAL},
    }


def table(report: dict) -> str:
    lines = [f"{'#':>2}  {'key':44s} {'value':>12s}  {'cond':>10s}  result", "-" * 82]
    for item in report["rubric"]:
        value = item["value"]
        shown = "missing" if value is None else f"{value:.5g}"
        cond = f"{item['op']} {item['threshold']:g}"
        lines.append(
            f"{item['id']:2d}  {item['key']:44s} {shown:>12s}  {cond:>10s}  "
            f"{'PASS' if item['passed'] else 'FAIL'}"
        )
    lines.append("-" * 82)
    lines.append(f"passed {report['items_passed']} of {report['items_total']} rubric items")
    for name, note in report["notes"].items():
        lines.append(f"note [{name}]: {note}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grade a submission directory.")
    parser.add_argument("submission")
    parser.add_argument("--out", default="grade_report.json")
    args = parser.parse_args()
    report = grade(Path(args.submission))
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(table(report))
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
