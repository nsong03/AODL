"""Run one solver file against one instance, in a separate process.

:func:`run_session` is the only way a submission is ever executed -- by the development
scorer and by the grader alike:

1. a fresh private working directory is created and the submission is copied into it
   under the fixed name ``transport_solver.py``;
2. ``python child.py WORKDIR`` is started as a new process (own session, working
   directory = ``WORKDIR``); it receives nothing but that path;
3. the parent serves the channel (:class:`~tweezerlab.boundary.ChannelServer`) until the
   final waveforms arrive, the process ends, or the wall-clock budget of the instance
   runs out -- in which case the process group is killed.

The function never raises because of anything the submission does; it returns a record
describing how the session ended.  See the deployment note in :mod:`tweezerlab.boundary`.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .boundary import ChannelServer
from .child import SUBMISSION_FILE
from .instance import Instance

#: Seconds granted to the solver process to exit on its own after the session is over.
EXIT_GRACE = 5.0
#: Characters of the solver's stderr kept in the session record.
STDERR_TAIL = 2000


def _kill(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.kill()
        except OSError:
            pass


def run_session(
    instance: Instance,
    submission: str | os.PathLike,
    wall_clock: float | None = None,
    python: str | None = None,
) -> dict:
    """Run ``submission`` against ``instance``.  See the module docstring.

    Returns ``{"status", "error", "elapsed", "stderr"}`` with ``status`` one of

    ``"final"``    the final waveforms were accepted (``instance.final`` is set);
    ``"no_final"`` the solver finished or exited without an accepted final answer;
    ``"timeout"``  the wall-clock budget ran out first;
    ``"flood"``    the solver sent far more requests than any budget allows;
    ``"missing"``  the submission file does not exist.
    """
    budget = instance.budget.wall_clock if wall_clock is None else float(wall_clock)
    record = {"status": "missing", "error": "", "elapsed": 0.0, "stderr": ""}
    source = Path(submission)
    if not source.is_file():
        record["error"] = "submission file not found"
        return record
    package_root = str(Path(__file__).resolve().parent.parent)
    workdir = Path(tempfile.mkdtemp(prefix="session_"))
    logdir = Path(tempfile.mkdtemp(prefix="session_log_"))
    try:
        shutil.copyfile(source, workdir / SUBMISSION_FILE)
        env = {
            key: value
            for key, value in os.environ.items()
            if key in ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT", "VIRTUAL_ENV",
                       "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        }
        env["PYTHONPATH"] = package_root
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        start = time.monotonic()
        with open(logdir / "stdout.txt", "wb") as out, open(logdir / "stderr.txt", "wb") as err:
            process = subprocess.Popen(
                [python or sys.executable, "-u", str(Path(__file__).with_name("child.py")), str(workdir)],
                cwd=str(workdir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            server = ChannelServer(workdir, instance)
            try:
                status = server.serve(lambda: process.poll() is None, start + budget)
            except Exception as exc:  # noqa: BLE001 - e.g. the working directory vanished
                status = "exited"
                record["error"] = f"channel failure: {type(exc).__name__}: {exc}"
            if status in ("final", "done"):
                try:
                    process.wait(timeout=EXIT_GRACE)
                except subprocess.TimeoutExpired:
                    pass
            _kill(process)
            process.wait()
        record["elapsed"] = time.monotonic() - start
        text = (logdir / "stderr.txt").read_bytes()[-STDERR_TAIL:].decode("utf-8", "replace")
        text = text.replace(str(workdir), "<workdir>")
        record["stderr"] = text
        if instance.final is not None:
            record["status"] = "final"
        elif status == "timeout":
            record["status"] = "timeout"
            record["error"] = f"no final waveforms within the wall-clock budget of {budget:g} s"
        elif status == "flood":
            record["status"] = "flood"
            record["error"] = "request flood"
        else:
            record["status"] = "no_final"
            if not record["error"]:
                last = text.strip().splitlines()[-1] if text.strip() else ""
                record["error"] = "solver ended without accepted final waveforms" + (
                    f": {last}" if last else ""
                )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        shutil.rmtree(logdir, ignore_errors=True)
    return record


__all__ = ["EXIT_GRACE", "run_session"]
