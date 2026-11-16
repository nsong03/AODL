# Simulation environment: `tweezerlab`

Shared verbatim by solver and grader. numpy only at run time (scipy is available to
solvers).

| module | content |
|---|---|
| `config.py` | datasheet (`SystemConfig`), channel geometry, units |
| `device.py` | actual state of a unit (`DeviceState`) and the public recipe `draw_device` |
| `rf.py`, `acoustics.py`, `optics.py`, `simulator.py` | RF source, acoustic waves and first-order diffraction, focusing |
| `camera.py` | gated camera: pixel and gate integration, shot/read noise, digitisation |
| `motion.py` | `MotionRequest` |
| `instance.py` | `Instance`: request + unit + camera + budgets; `probe`, `submit`, validators |
| `dataset.py` | public recipe for instances (`SeedSequence.spawn` streams) |
| `boundary.py`, `child.py`, `runner.py` | file channel, solver-process entry, session runner |
| `evaluate.py`, `measure.py` | measurement of the tweezer array |
| `scoring.py` | thresholds (`PASS_*`), point scales, rubric, report |

Provenance: `rf.py`, `optics.py`, `measure.py` and the core of `acoustics.py`,
`simulator.py`, `evaluate.py` are copied from the earlier draft package
(`task_package/context/aodstack`), which was validated against this repository's
simulator to about 1e-7 in the complex field. Added here: per-crystal velocity,
per-channel latency and drive response (`device.py`), the camera, the instance, the
boundary and the scoring. With the unit of the datasheet the field is bit-identical to
the draft (`validation/v1_physics.py`, first check).

Deployment: see the note in `boundary.py`.
