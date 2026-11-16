"""Build ``dist/context.zip`` (what the solver receives) and ``dist/grader.zip``.

    python make_bundles.py

1. Renders ``2_challenge_setup/agent_facing/PROMPT.md`` from
   ``2_challenge_setup/PROMPT.template.md``, filling every ``@NAME@`` with the constant
   ``PASS_NAME`` of ``tweezerlab/scoring.py`` -- the prompt can never disagree with the
   grader about a threshold.
2. Builds both archives from the explicit manifests below (no directory walks), with
   sorted members, fixed timestamps and permissions: rebuilding gives identical bytes.
3. Audits them and exits non-zero on any violation:
   * ``context.zip`` must not contain, in any member path or member content, a secret
     marker (grader-only module names, the evaluation seed in decimal or hexadecimal,
     evaluation instance names, anything from ``validation/``), nor any word of the
     method-hint list (the solver-facing material must state physics, not solutions);
   * ``grader.zip`` must not contain solver-only material or anything from
     ``validation/``.
4. Prints both manifests with SHA256.

Naming: the task guidelines call these archives the solver bundle and the grader bundle;
this task ships them as ``context.zip`` and ``grader.zip``.
"""

from __future__ import annotations

import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIM = "1_simulation_env/tweezerlab"
AGENT = "2_challenge_setup/agent_facing"
GRADER = "3_grader"

PACKAGE = [
    "__init__.py", "acoustics.py", "boundary.py", "camera.py", "child.py", "config.py",
    "dataset.py", "device.py", "evaluate.py", "instance.py", "measure.py", "motion.py",
    "optics.py", "rf.py", "runner.py", "scoring.py", "simulator.py",
]

SOLVER_MANIFEST = {
    "PROMPT.md": f"{AGENT}/PROMPT.md",
    "requirements.txt": "requirements.txt",
    "make_instances.py": f"{AGENT}/make_instances.py",
    "calibration/specs.json": f"{AGENT}/calibration/specs.json",
    "submission/transport_solver.py": f"{AGENT}/submission/transport_solver.py",
    "submission/dev_score.py": f"{AGENT}/submission/dev_score.py",
    **{f"tweezerlab/{name}": f"{SIM}/{name}" for name in PACKAGE},
}

GRADER_MANIFEST = {
    "README.md": f"{GRADER}/README.md",
    "requirements.txt": f"{GRADER}/requirements.txt",
    "grade.py": f"{GRADER}/grade.py",
    "grader_internal/__init__.py": f"{GRADER}/grader_internal/__init__.py",
    "grader_internal/heldout_spec.py": f"{GRADER}/grader_internal/heldout_spec.py",
    **{f"tweezerlab/{name}": f"{SIM}/{name}" for name in PACKAGE},
}

FIXED_TIME = (2026, 1, 1, 0, 0, 0)

#: Method hints that must not appear in anything the solver sees (case-insensitive).
HINT_WORDS = [
    "shepard", "fade", "fading", "chirp", "lens", "delay", "compensat", "transit", "ramp",
    "quadratic", "retard", "sweep", "lead", "coma", "taylor", "curvature", "hand-over",
    "handover", "guard", "wrap", "rung", "bias", "intermod", "lift", "defocus", "sacrific",
    "schroeder", "arxiv", "aodl", "eq.", "ladder",
]
HINT_PATTERNS = [re.compile(r"\bS\d{1,2}\b")]


def render_prompt() -> None:
    sys.path.insert(0, str(ROOT / "1_simulation_env"))
    from tweezerlab import scoring

    text = (ROOT / "2_challenge_setup" / "PROMPT.template.md").read_text()

    def fill(match: re.Match) -> str:
        return f"{getattr(scoring, 'PASS_' + match.group(1)):g}"

    text = re.sub(r"@([A-Z_]+)@", fill, text)
    (ROOT / AGENT / "PROMPT.md").write_text(text)


def build(manifest: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(manifest):
            info = zipfile.ZipInfo(name, FIXED_TIME)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, (ROOT / manifest[name]).read_bytes())
    return buffer.getvalue()


def secret_markers() -> list[str]:
    sys.path.insert(0, str(ROOT / GRADER))
    from grader_internal import heldout_spec

    seed = int(heldout_spec.EVALUATION_BASE_SEED)
    return [
        "heldout_spec", "grader_internal", "EVALUATION_BASE_SEED", str(seed), f"{seed:x}",
        f"{seed:X}", f"{heldout_spec.PREFIX}-planar", f"{heldout_spec.PREFIX}-displaced",
        "validation/", "reference_solver", "naive_solver", "NOT FOR THE SOLVER", "redteam",
        "grade.py",
    ]


def audit(blob: bytes, forbidden: list[str], patterns: list[re.Pattern], insensitive: bool) -> list[str]:
    problems = []
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        for item in archive.infolist():
            text = archive.read(item).decode("utf-8", "replace")
            for where, body in (("path", item.filename), ("content", text)):
                hay = body.lower() if insensitive else body
                for word in forbidden:
                    needle = word.lower() if insensitive else word
                    if needle in hay:
                        problems.append(f"{item.filename}: {where} contains {word!r}")
                for pattern in patterns:
                    if pattern.search(body):
                        problems.append(f"{item.filename}: {where} matches {pattern.pattern!r}")
    return problems


def main() -> int:
    render_prompt()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    solver = build(SOLVER_MANIFEST)
    grader = build(GRADER_MANIFEST)
    problems = audit(solver, secret_markers(), [], insensitive=False)
    problems += audit(solver, HINT_WORDS, HINT_PATTERNS, insensitive=True)
    problems += [
        "grader: " + p
        for p in audit(grader, ["validation/", "reference_solver", "naive_solver", "COMPLETE ME",
                                "dev_score", "make_instances"], [], insensitive=False)
    ]
    for label, manifest, blob in (("context.zip", SOLVER_MANIFEST, solver), ("grader.zip", GRADER_MANIFEST, grader)):
        print(f"{label}  sha256 {hashlib.sha256(blob).hexdigest()}  {len(blob)} bytes")
        for name in sorted(manifest):
            digest = hashlib.sha256((ROOT / manifest[name]).read_bytes()).hexdigest()[:16]
            print(f"    {name:40s} {digest}  <- {manifest[name]}")
    if problems:
        print("\nAUDIT FAILED:", file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        return 1
    (dist / "context.zip").write_bytes(solver)
    (dist / "grader.zip").write_bytes(grader)
    print("\naudit clean; archives written to dist/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
