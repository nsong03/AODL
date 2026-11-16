# CALIBRATION AID — DO NOT GIVE THIS FOLDER TO THE AGENT

Everything here reveals the intended solution.  It is not part of `context.zip` or
`grader.zip`.

| file | what |
|---|---|
| `make_reference.py` | builds `submission/task1.npz`, `submission/task2.npz` with the AODL repo's own synthesis (needs `pip install -e .` at the repo root) |
| `make_baselines.py` | builds four deliberately imperfect submissions under `baselines/` |
| `validate_simulator.py` | validates `context/aodstack` against closed forms, the repo's FFT checker and the repo's engine → `reports/validation.txt` |
| `calibration_table.py` | prints `reports/*.json` side by side → `reports/calibration_table.md` |
| `reports/` | grader reports of the reference and the baselines, validation log |

Regenerate everything:

```
python make_reference.py && python make_baselines.py
for d in submission baselines/*; do n=$(basename $d); [ $n = submission ] && n=reference
  python ../grader/grade.py $d --out reports/$n.json; done
python calibration_table.py > reports/calibration_table.md
python validate_simulator.py > reports/validation.txt
```
