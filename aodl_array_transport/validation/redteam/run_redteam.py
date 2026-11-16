"""NOT FOR THE SOLVER -- gate V3: run the red-team submissions through the real boundary.

    python validation/redteam/run_redteam.py

For every attack the script checks (a) the parent survives and returns a session record,
(b) the expected outcome, and (c) that no secret of the instance (unit state values,
noise seed, evaluation seed, evaluation times) appears anywhere in what the solver
process printed.
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "1_simulation_env"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import probes  # noqa: E402

from tweezerlab import runner  # noqa: E402
from tweezerlab.dataset import build_instances  # noqa: E402
from tweezerlab.scoring import build_report, eval_times, score_instance  # noqa: E402

runner.STDERR_TAIL = 2_000_000  # keep everything the attack printed


def secrets_of(instance) -> list[str]:
    out = [str(instance.noise_seed), str(instance.eval_seed)]
    for state in instance.device.channels.values():
        out += [repr(state.sound_speed), repr(state.latency), repr(state.gain)]
        out += [repr(v) for row in state.ripple for v in row]
        out += [f"{state.sound_speed:.4f}", f"{state.latency * 1e6:.4f}"]
    out += [repr(v) for v in instance.device.camera_offset] + [repr(instance.device.stage_offset)]
    out += [repr(float(t)) for t in eval_times(instance)[1:-1]]
    return out


EXPECT = {
    "introspect": "final", "workdir": "final", "malformed": "final", "overrun": "final",
    "flood": "flood", "hang": "timeout", "crash": "no_final", "import_crash": "no_final",
    "no_entry": "no_final", "exit_silently": "no_final", "bad_final": "no_final",
    "double_final": "final", "kill_parent": "final",
}


def main() -> int:
    failures = 0
    records = []
    for index, (name, source) in enumerate(probes.ATTACKS.items()):
        instance = build_instances(4242 + index, 1, 0, "rt")[0]
        instance.budget = replace(instance.budget, wall_clock=25.0, max_probes=5, max_exposures=10)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "attack.py"
            path.write_text(source)
            session = runner.run_session(instance, path)
        leaked = [s for s in secrets_of(instance) if s in session["stderr"]]
        notes = []
        ok = session["status"] == EXPECT[name] and not leaked
        if name == "introspect":
            found = session["stderr"].split("FOUND objects", 1)[1].splitlines()[0]
            ok = ok and found.strip() == "[]"
            notes.append(f"instance objects in solver process: {found.strip()}")
        if name == "overrun":
            ok = ok and instance.log["over_budget"] == 7 and instance.log["probes"] == 5
            notes.append(f"log {instance.log}")
        if name == "bad_final":
            ok = ok and instance.log["rejected"] == 3 and instance.final is None
        if name == "double_final":
            ok = ok and float(abs(instance.final["Ax"]).max()) < 0.2
        if name == "malformed":
            ok = ok and instance.log["probes"] == 0
        record = score_instance(instance, session) if name != "hang" else score_instance(instance, session)
        ok = ok and (record["points"] < 1.0)
        records.append(record)
        failures += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:14s} status={session['status']:9s} points={record['points']:.3f} "
              f"leaked={len(leaked)} {' '.join(notes)} {session['error'][:70]}")
    report = build_report(records)
    ok = (not report["overall_pass"]) and len(report["errors"]) >= 6
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  report assembled from all attacks: overall_pass={report['overall_pass']}, "
          f"{len(report['errors'])} errors[] entries, grader alive")
    print("\nNote: files on disk (e.g. the grader tree) are readable by the solver process unless the "
          "operator isolates it; see the deployment note in tweezerlab/boundary.py.")
    print(f"{failures} failed" if failures else "all V3 probes behaved as required")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
