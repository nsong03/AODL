# Grader -- array transport

NOT FOR THE SOLVER. This archive holds the definition of the evaluation set.

    pip install -r requirements.txt
    python grade.py PATH/TO/transport_solver.py --out grade.json [--jobs 3]

`grade.py` runs the submitted file unchanged, in a separate process, against six
evaluation instances (three planar, three displaced) built in memory from
`grader_internal/heldout_spec.py`, measures the tweezers its final waveforms produce on
the unit actually installed, and writes `grade.json`:

    {"array_transport": {"points", "per_instance": [...]},
     "rubric": {criterion: {"value", "threshold", "pass", "note"}},
     "errors": [...], "overall_score", "overall_pass"}

Exit status 0 when `overall_pass` is true, 1 otherwise. A submission that crashes, hangs
or hands in nothing valid on an instance gets zero points there and an `errors` entry;
grading continues. Thresholds are the `PASS_*` constants in `tweezerlab/scoring.py`.

Cost: a session is limited to 900 s of wall-clock time; measuring one instance takes
about 30 s. The internal reference solution needs about 2.5 min per session, so about
18 min for a sequential run, about 7 min with `--jobs 3` on four cores.

Determinism: grading the same file twice gives byte-identical `grade.json` (run both
with the same `--jobs` on the same machine).

Deployment: the solver process cannot reach the evaluation set through Python (it is a
different process and is handed only a working directory). It can still read any file
its operating-system user can read. Run the grader so that the solver process is a
separate user or container that sees only the session working directory.
