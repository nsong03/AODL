"""
################################################################################
#   NOT FOR THE SOLVER -- grading CLI.  Ships only in the grader bundle.       #
################################################################################

Grade one submission.

    python grade.py PATH/TO/transport_solver.py [--out grade.json] [--jobs N]

The submission is a single Python file defining ``solve(env)``.  It is run unchanged, in
a separate process, once against every evaluation instance (``grader_internal/
heldout_spec.py``), and talks to an instance only through the probe channel.  The final
waveforms of every session are then played on the noise-free model of the unit that was
actually installed and the tweezer array is measured (``tweezerlab/evaluate.py``).
Nothing reported by the submission is trusted or used.

Output: the JSON report described in ``tweezerlab/scoring.py`` is written to ``--out``
(default ``grade.json`` in the current directory) and printed.  Exit status 0 when
``overall_pass`` is true, 1 otherwise.  A submission that crashes, hangs, floods the
channel or returns malformed waveforms gets a zero record for that instance and an entry
in ``errors``; the other instances are graded normally.

Grading the same file twice gives byte-identical reports: instances, camera noise and
evaluation times are seeded, and no timing enters the report.

Operator note: start this script as a user (or in a container) whose files the solver
process cannot read; give the solver process only its session working directory.  See
``tweezerlab/boundary.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent / "1_simulation_env"):
    if (candidate / "tweezerlab").is_dir():
        sys.path.insert(0, str(candidate))
        break
sys.path.insert(0, str(HERE))

from grader_internal.heldout_spec import evaluation_instances  # noqa: E402

from tweezerlab.scoring import grade  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade a transport solver.")
    parser.add_argument("submission", help="path to the submitted transport_solver.py")
    parser.add_argument("--out", default="grade.json")
    parser.add_argument("--jobs", type=int, default=1, help="sessions run at a time")
    args = parser.parse_args()
    start = time.time()
    report = grade(evaluation_instances(), args.submission, jobs=args.jobs)
    text = json.dumps(report, indent=2, sort_keys=True)
    Path(args.out).write_text(text + "\n")
    print(text)
    print(f"graded in {time.time() - start:.0f} s; report written to {args.out}", file=sys.stderr)
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
