# START HERE — handoff for the AODL array-transport RL task

You are picking up a partly verified RL training task. Read this file first, then
`PHYSICS_PRIMER.md` (the AODL and 3D-tweezer background you will need), then
`RL_TASK_GUIDELINES.md` (the binding build rules).

## What's in this zip

```
HANDOFF_README.md          this file
PHYSICS_PRIMER.md          AODs, the 4-channel AODL, chirp lensing, z control, Shepard tones,
                           the hidden device effects, handy numbers, glossary
RL_TASK_GUIDELINES.md      the task-author's build rules (verbatim, binding)
aodl_array_transport/      THE TASK (canonical layout from the guidelines)
  1_simulation_env/tweezerlab/   physics + camera + hidden device + boundary + scoring
  2_challenge_setup/             PROMPT.template.md → agent_facing/ (PROMPT.md, calibration,
                                 make_instances.py, submission/ skeleton + dev_score.py)
  3_grader/                      grade.py + grader_internal/ (held-out specs + secret seed)
  validation/                    reference_solver.py, naive_solver.py, v1_physics.py,
                                 redteam/, calibration_table.py, reports/*.json
  make_bundles.py                deterministic builder + secret/hint audit → dist/
  dist/context.zip               what the SOLVER agent gets   (= "solver_bundle")
  dist/grader.zip                what the GRADER agent gets   (= "grader_bundle")
  text_sections/                 the five submission-form fields (see below)
reference_material/
  aodl_repo/                     the original validated AODL simulator (src/aodl, docs,
                                 pyproject) the task was derived from. Background only.
  first_draft_task_package/      the superseded first draft (waveform-submission style,
                                 `aodstack` simulator + validation log against the repo).
                                 Its .npz waveforms were dropped (regenerable).
```

## The task in one paragraph

The solver agent writes one file, `transport_solver.py`, defining `solve(env)`. For each
instance it gets a motion request: a 10×10 tweezer array whose centre follows a 2D waypoint
path with given timing, either in the focal plane ("planar") or at a permanent nonzero z
offset ("displaced"). It also gets a nominal datasheet for a 4-channel acousto-optic
deflector unit, plus `env.probe`, which plays RF waveforms on the *installed* unit and
returns noisy gated 12-bit camera frames. The installed unit deviates from the datasheet in
hidden ways: per-crystal acoustic velocity, per-channel latency, gain and frequency-response
ripple, camera and focus-stage offsets. The solver must calibrate through the camera within
budgets (200 probes, 1500 exposures, 3000 µs gate time, 900 s wall clock), then return the
four RF waveforms. The grader runs the file unchanged in a separate process on six held-out
instances (3 planar + 3 displaced). It simulates the final waveforms noise-free on the true
hidden unit and measures tweezer quality only.

## The task author's requirements (keep these intact)

1. **Physical accuracy is the top priority.** The simulator must be faithful (traveling-wave
   retarded time, thin grating with all orders/mixing, passband, aperture, paraxial focus).
2. **No hints for the solver.** Nothing solver-facing may mention or imply the solution:
   waveform design method, chirp-as-lens, fading-Shepard / tone recycling, delay or transit
   compensation, ramps, A/B motion split, sacrificial rows, intermodulation management, etc.
   These must emerge from the physics. `make_bundles.py` hard-fails on a list of method
   words. **This primer must never be placed in `context.zip`.**
3. **Grade only the final tweezers:** count, in-plane and axial position, array shape,
   astigmatism, radius, ellipticity, Strehl, uniformity, temporal stability, power, in-trap
   fraction, stray light, and contract/budget validity. Not the code.
4. **Rubric:** fewer than 50 items, human readable, each atomized (one thing, one grader
   output key, one pass condition, no lists or qualifications). Unweighted.
5. Final deliverables are named **`context.zip`** and **`grader.zip`**.

### The five text sections (`aodl_array_transport/text_sections/`), and the form rules

These go into the task-submission form. They are written in the task author's voice
(plain, direct, conversational-technical). Keep that voice if you edit them.

- `1_backstory.txt`: 1–3 paragraphs of in-universe backstory (where the agent is deployed,
  who it works for, the problem, what solving it requires).
- `2_prompt.txt`: assigns the task and deliverables without ambiguity. Rules: no
  unnecessarily helpful info, don't explain concepts an expert knows, **no links** (the
  agent has no internet beyond pip/conda), avoid naming files; if unavoidable use paths
  relative to the top of the unzipped context bundle.
- `3_context_files.txt`: explains the context files to reviewers/admins: what's seeded
  for the agent to find, and anything non-obvious.
- `4_grader_info.txt` ("Agentic Grader Info"): **brief** supplementary info for the grading
  agent, with the exact evaluation filenames. Forbidden: naming specific directories or
  paths (other than folders inside the evaluation files), MCP tools, rubric weighting, or
  instructions about the grader agent's output format.
- `5_rubric.txt`: the 38-item rubric. Each item names one `rubric.<name>.pass` key of
  `grade.json`.

If you change grader constants, regenerate the rubric text (`validation/make_rubric_text.py`)
and PROMPT.md (`make_bundles.py` renders it from `PROMPT.template.md`), and update
`3_context_files.txt` numbers.

## Current status

| Item | Status |
|---|---|
| Simulator, camera, hidden device, boundary, runner, scoring | built |
| PROMPT.md, skeleton, dev_score, calibration specs | built |
| grade.py + held-out specs | built |
| Reference solver on held-out set | **38/38 items, score 100** (`validation/reports/heldout_reference.json`) |
| Datasheet-trusting naive baseline | **25/38, score 75.6, overall fail** (`heldout_naive.json`) |
| Unedited skeleton | **score 0** (`heldout_skeleton.json`) |
| Calibration-set runs | `cal_reference.json`, `cal_naive.json` |
| Bundle rebuild | byte-identical; secret + hint audit clean (re-checked by hand) |
| **V3 red team** (`validation/redteam/run_redteam.py`) | **not confirmed**: scripts exist, no results report |
| **V4 determinism** (grade reference twice → identical JSON) | **not confirmed** |
| **V5 clean-dir runs** (solver dev flow from unzipped context; grader on reference/skeleton/crashing stub with exit 0/1) | **not confirmed** |
| Independent verifier report for V1–V6 | **missing**: the build overseer stopped on usage limits before its final report |

The build was done by an overseer agent that was cut off twice by usage limits. All numbers
above come from report files on disk, not from a verifier's sign-off.

## Suggested next steps

1. Run V3, V4 and V5 as listed above (independently: don't trust the builder's claims) and
   write the results into `validation/reports/`.
2. Run `validation/v1_physics.py` and read its output against `PHYSICS_PRIMER.md` §6.
3. Review threshold margins (`validation/calibration_table.py`) and the anti-gaming
   story (e.g. does the power floor block "attenuate everything"? does the stray-light
   limit block extra spots?).
4. Sanity-check that displaced instances are hard but fair (the reference passes; is the
   900 s budget comfortable on the grading hardware?).
5. Rebuild with `python make_bundles.py`; check the SHA256s are stable across rebuilds.

## Costs and practicalities

- Python ≥ 3.10, numpy + scipy only (shipped code).
- A full grading run (`python grade.py <solver.py> --out grade.json --jobs 3`) takes several
  minutes to a few tens of minutes. A 10 µs camera exposure costs about 0.7 s of simulation.
- `make_bundles.py` runs no simulation and is cheap.
- The original repo (`reference_material/aodl_repo`) installs with `pip install -e .`. Its
  docs (`docs/PLAN.md` §1, `docs/theory_waveform.md`, `docs/conventions.md`) are the deep
  physics reference. Its `CLAUDE.md` conventions apply to that repo, not to this task.
