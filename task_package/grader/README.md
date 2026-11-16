# Grader

Self-contained: Python >= 3.10 and numpy.  `aodstack/`, `task_spec.py` and `evaluate.py`
are byte-identical copies of the files the agent received in `context.zip`.

```
python grade.py path/to/submission --out grade_report.json
```

`submission/` must hold `task1.npz` and `task2.npz` (format: `prompt.txt`).  The grader
re-simulates the waveforms, takes 24 exposures per task (first and last admissible
exposure plus one randomly placed in each of 22 strata of the graded window; fixed seed in
`grade.py`, not known to the agent), locates the 100 tweezers in each and writes

* `metrics` — flat `{ "task1.<name>": value, "task2.<name>": value }`; the names are
  documented at the top of `evaluate.py`.  A non-finite value is stored as `null`.
* `rubric` — one entry per rubric item: `id, group, key, op, threshold, value, passed`.
* `items_passed`, `items_total`, `notes` (why a file was rejected, if it was).

and prints the same as a table.  `python rubric.py` prints `rubric.txt`; the thresholds live
in `rubric.py` only.  Runtime: about 25 s per task on four cores.

A missing or malformed file fails every item of its task.  Samples beyond full scale are
clipped before simulation and fail the amplitude item.
