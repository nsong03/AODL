"""CALIBRATION AID -- NOT FOR THE AGENT.  Prints reports/*.json side by side (markdown)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ["reference", "naive_direct", "split_no_lead", "repo_default", "flat_task2"]


def main() -> None:
    reports = {n: json.loads((HERE / "reports" / f"{n}.json").read_text()) for n in ORDER
               if (HERE / "reports" / f"{n}.json").exists()}
    names = list(reports)
    print("| # | key | condition | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    first = reports[names[0]]["rubric"]
    for i, item in enumerate(first):
        cells = []
        for n in names:
            it = reports[n]["rubric"][i]
            v = it["value"]
            shown = "missing" if v is None else f"{v:.3g}"
            cells.append(f"{shown} {'P' if it['passed'] else '**F**'}")
        print(f"| {item['id']} | `{item['key']}` | {item['op']} {item['threshold']:g} | " + " | ".join(cells) + " |")
    print("| | **items passed** | | " + " | ".join(f"{reports[n]['items_passed']}/{reports[n]['items_total']}" for n in names) + " |")


if __name__ == "__main__":
    sys.exit(main())
