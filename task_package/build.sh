#!/usr/bin/env bash
# Regenerates grader/ shared files, rubric.txt, context.zip and grader.zip.
set -euo pipefail
cd "$(dirname "$0")"
# the grader carries its own, identical copy of the simulator and of the measurement code
rm -rf grader/aodstack
cp -r context/aodstack grader/aodstack
cp context/task_spec.py context/evaluate.py grader/
find context grader -name __pycache__ -type d -prune -exec rm -rf {} +
python grader/rubric.py > rubric.txt
rm -f context.zip grader.zip
python - <<'PY'
import pathlib, zipfile
for name in ("context", "grader"):
    root = pathlib.Path(name)
    with zipfile.ZipFile(f"{name}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                zf.write(path, path.as_posix())
    print(name + ".zip", len(zipfile.ZipFile(f"{name}.zip").namelist()), "files")
PY
