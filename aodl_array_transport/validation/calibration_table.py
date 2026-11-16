"""NOT FOR THE SOLVER -- gate V6 helper: reference vs naive, per rubric criterion.

    python validation/calibration_table.py [reports-prefix]

Reads ``validation/reports/<prefix>_reference.json`` and ``<prefix>_naive.json``
(default prefix ``heldout``; written by ``3_grader/grade.py --out``) and prints, for every
rubric criterion, both values, the threshold and the reference's margin (the factor by
which the reference clears the bar).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def margin(value, bar, note: str) -> str:
    if value is None or isinstance(bar, int):
        return ""
    if "must be <" in note:
        return f"{bar / value:.1f}x" if value > 0 else "inf"
    if "must be >" in note:
        return f"{value / bar:.2f}x"
    return ""


def main() -> None:
    prefix = sys.argv[1] if len(sys.argv) > 1 else "heldout"
    ref = json.loads((HERE / "reports" / f"{prefix}_reference.json").read_text())
    nai = json.loads((HERE / "reports" / f"{prefix}_naive.json").read_text())
    print(f"| criterion | threshold | reference | margin | naive |")
    print("|---|---|---|---|---|")
    for key, r in ref["rubric"].items():
        n = nai["rubric"][key]
        fmt = lambda e: ("n/a" if e["value"] is None else f"{e['value']:.4g}") + (" P" if e["pass"] else " **F**")  # noqa: E731
        print(f"| `{key}` | {r['threshold']:g} | {fmt(r)} | {margin(r['value'], r['threshold'], r['note'])} | {fmt(n)} |")
    for label, rep in (("reference", ref), ("naive", nai)):
        passed = sum(bool(c["pass"]) for c in rep["rubric"].values())
        print(f"\n{label}: overall_score {rep['overall_score']:.2f}, overall_pass {rep['overall_pass']}, "
              f"{passed}/{len(rep['rubric'])} criteria; per instance: "
              + ", ".join(f"{p['instance']} {p['points']:.1f}" for p in rep["array_transport"]["per_instance"]))


if __name__ == "__main__":
    main()
