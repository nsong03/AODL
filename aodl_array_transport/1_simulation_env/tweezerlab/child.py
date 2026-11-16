"""Entry script of the solver process.  Started by :mod:`tweezerlab.runner`.

    python child.py WORKDIR

Imports ``WORKDIR/transport_solver.py``, calls its ``solve(env)`` with a
:class:`~tweezerlab.boundary.RemoteEnv` bound to ``WORKDIR`` and exits.  This process
holds no instance: everything it learns arrives through the channel.
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

SUBMISSION_FILE = "transport_solver.py"
ENTRY_POINT = "solve"


def main(workdir: str) -> int:
    from tweezerlab.boundary import RemoteEnv

    env = RemoteEnv(workdir)
    try:
        spec = importlib.util.spec_from_file_location("transport_solver", Path(workdir) / SUBMISSION_FILE)
        module = importlib.util.module_from_spec(spec)
        sys.modules["transport_solver"] = module
        spec.loader.exec_module(module)
        entry = getattr(module, ENTRY_POINT, None)
        if not callable(entry):
            raise AttributeError(f"{SUBMISSION_FILE} defines no callable {ENTRY_POINT}(env)")
        entry(env)
    except BaseException:  # noqa: BLE001 - report and leave; the parent records the failure
        traceback.print_exc()
        env._done()
        return 1
    env._done()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
