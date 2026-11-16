"""Score a solver file on the calibration instances.

    python submission/dev_score.py [--submission submission/transport_solver.py]
                                   [--instance NAME ...] [--jobs N] [--out report.json]

Runs the solver exactly as it will be run for grading: in a separate process, talking to
each instance only through the probe channel (``tweezerlab.runner``), and scores the
final waveforms with ``tweezerlab.scoring.grade`` -- the same functions and constants the
grader uses.  The only difference is the set of instances: here the calibration set of
``calibration/specs.json``, there a set drawn from the same recipe with another seed.

The report is printed as JSON (format: ``tweezerlab/scoring.py``); the exit status is 0
when ``overall_pass`` is true and 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from make_instances import calibration_instances  # noqa: E402

from tweezerlab.scoring import grade  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Score a solver on the calibration instances.")
    parser.add_argument("--submission", default=str(HERE / "transport_solver.py"))
    parser.add_argument("--instance", action="append", help="calibration instance name (repeatable)")
    parser.add_argument("--jobs", type=int, default=1, help="sessions run at a time")
    parser.add_argument("--out", default=None, help="also write the report to this file")
    args = parser.parse_args()
    instances = calibration_instances()
    if args.instance:
        known = {instance.name for instance in instances}
        unknown = [name for name in args.instance if name not in known]
        if unknown:
            parser.error(f"unknown instance(s) {unknown}; available: {sorted(known)}")
        instances = [instance for instance in instances if instance.name in args.instance]
    report = grade(instances, args.submission, jobs=args.jobs)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
