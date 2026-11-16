"""(Re)build the visible calibration instances.

    python make_instances.py

Reads ``calibration/specs.json`` (base seed and counts), draws the instances with the
public recipe :func:`tweezerlab.dataset.build_instances` and writes
``calibration/instances.json``: for every calibration instance its name, its motion
request and -- because this is the *calibration* set, meant for development -- the
actual state of its unit.  The evaluation set comes from the same recipe with a base seed
that is not in this bundle.

Import :func:`calibration_instances` to get the :class:`tweezerlab.instance.Instance`
objects themselves.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
for candidate in (HERE, HERE.parent.parent / "1_simulation_env"):
    if (candidate / "tweezerlab").is_dir():
        sys.path.insert(0, str(candidate))
        break

from tweezerlab.dataset import build_instances  # noqa: E402

SPECS = HERE / "calibration" / "specs.json"


def calibration_instances() -> list:
    """The calibration instances, freshly built (unused budgets, no final answer)."""
    spec = json.loads(SPECS.read_text())
    return build_instances(spec["base_seed"], spec["n_planar"], spec["n_displaced"], spec["prefix"])


def main() -> None:
    rows = []
    for instance in calibration_instances():
        rows.append(
            {
                "name": instance.name,
                "request": instance.request.to_public(),
                "unit": asdict(instance.device),
            }
        )
    out = HERE / "calibration" / "instances.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"wrote {len(rows)} instances to {out}")


if __name__ == "__main__":
    main()
