# Array transport on a four-channel acousto-optic stack

A closed-loop calibration-and-control task. The solver writes one Python file,
`transport_solver.py`, whose `solve(env)` must (1) characterise a newly installed
four-channel acousto-optic deflector unit by playing RF waveforms and looking at the
focal region with a gated camera, and (2) hand in RF waveforms that move a 10 × 10
optical-tweezer array along a requested 2-D path, either in the focal plane ("planar")
or held permanently out of it ("displaced"). Only the tweezers are scored.

```
1_simulation_env/tweezerlab/   physics, camera, instance, process boundary, scoring (shared verbatim)
2_challenge_setup/             PROMPT.template.md and agent_facing/ (exactly what the solver gets)
3_grader/                      grade.py and grader_internal/ (evaluation-set definition; secret)
validation/                    reference and naive solvers, gates V1/V3, reports; ships in neither archive
make_bundles.py                deterministic archive builder + secret and hint audit
dist/context.zip               the solver's archive   (guidelines: solver bundle)
dist/grader.zip                the grader's archive   (guidelines: grader bundle)
text_sections/                 drafts of the prose that accompanies the task
```

## The four moving parts

| part | here |
|---|---|
| simulation environment | `tweezerlab`: sample-driven model of the stack (travelling acoustic waves, thin phase grating with all orders, paraxial focusing), gated 12-bit camera, session budgets |
| solver | receives `dist/context.zip`, returns `transport_solver.py` |
| grader | receives `dist/grader.zip`, runs `python grade.py transport_solver.py` |
| hidden instance state | per unit: acoustic velocity of each crystal, RF-to-aperture latency of each channel, gain and frequency response of each channel, camera and focus-stage registration (`tweezerlab/device.py`) |

## Locked contract

* Submission file `transport_solver.py`, entry point `solve(env) -> None`.
* `env.public_info()`, `env.probe(waveforms, exposures, nd=0.0, roi=None)`,
  `env.submit(waveforms)`; formats in `2_challenge_setup/agent_facing/PROMPT.md` §3,
  repeated in the skeleton docstring and enforced by `tweezerlab/instance.py`.
* Channel operations: `public_info`, `probe`, `final`, `done` (`tweezerlab/boundary.py`).
* Report: `{"array_transport": {"points", "per_instance"}, "rubric", "errors",
  "overall_score", "overall_pass"}` (`tweezerlab/scoring.py`).

## Commands

    python validation/v1_physics.py                 # gate V1
    python validation/redteam/run_redteam.py        # gate V3
    python 2_challenge_setup/agent_facing/submission/dev_score.py --jobs 4      # skeleton on the calibration set
    python 3_grader/grade.py validation/reference_solver.py --jobs 3            # reference on the evaluation set
    python validation/calibration_table.py          # reference vs naive, per criterion
    python make_bundles.py                          # render PROMPT.md, build and audit both archives

## Compute budget

| item | planned | measured (4 cores, one BLAS thread per session) |
|---|---|---|
| one simulated instant (4 channels) | 10 ms | 9.3 ms |
| 10 µs exposure, full sensor | 0.7 s | 0.7 s |
| reference session (29 probes, about 1 ms of gate time) | ≤ 3 min | see `validation/README.md` |
| scoring one instance (24 exposures) | 30 s | 25–35 s |
| session at full probe budget (3000 µs gate) | ≤ 5 min of apparatus time | about 4 min |
| full grading run, reference, `--jobs 3` | ≤ 10 min | see `validation/README.md` |
| worst case (every session runs to the 900 s limit), sequential | 93 min | not run |

Levers if grading must be cheaper: `--jobs`; `Budget.wall_clock`; `Budget.max_gate_time`;
`scoring.N_EVAL`; the number of evaluation instances in `grader_internal/heldout_spec.py`.

## Deployment

The solver runs in a separate process that is handed only a working directory; the
evaluation set exists only in the grader's memory. That closes every in-process route.
Operators must additionally run the solver process as a separate user or container that
can read nothing but its working directory, so that the grader's files on disk are out
of reach as well.
