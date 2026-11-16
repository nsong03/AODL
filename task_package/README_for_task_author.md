# AODL benchmark task — notes for the task author

Nothing in this folder is committed.  The agent gets `prompt.txt` and `context.zip` only.
`grader.zip` and `rubric.txt` are for the evaluator.  **`reference_solution/` reveals the
solution and must never reach the agent.**

```
prompt.txt                 task statement for the agent
context.zip  <- context/   the playground (simulator, task spec, measurement script, README)
grader.zip   <- grader/    self-contained grader (own copy of the simulator)
rubric.txt                 39 atomized pass/fail items, generated from grader/rubric.py
build.sh                   copies the shared files into grader/, regenerates rubric.txt and both zips
reference_solution/        reference submission, baselines, validation + calibration reports
```

## Running the grader

```
unzip grader.zip && python grader/grade.py path/to/submission --out grade_report.json
```

numpy only (Python >= 3.10).  About 25 s per task.  The report has `metrics`
(`task1.<name>`, `task2.<name>`), `rubric` (per-item value / threshold / passed),
`items_passed`, `items_total`.  Thresholds live in `grader/rubric.py`; after editing them
run `./build.sh` (rewrites `rubric.txt`) and update the table in `prompt.txt` by hand.

## What the agent is given (context.zip)

`aodstack` — a from-samples simulator, numpy only:

* **RF source**: four real sample arrays at 625 MS/s, |sample| <= 1, band-limited
  reconstruction, silent outside the record.
* **Acoustics**: non-dispersive travelling wave; the amplitude at aperture coordinate `u`
  is the voltage at the emission time `t - (d*u + D/2)/v` (v = 650 m/s, D = 7.5 mm, direction
  d per channel from the repo's `conventions.py`: Ax -x, Bx +x, Ay -y, By +y).  Sound exists
  only inside the crystal.
* **Diffraction**: thin travelling phase grating `exp(i * 1.5 rad * V)` evaluated on a grid of
  1/8 acoustic wavelength, +1 order selected in the spatial-frequency domain (flat within
  +-11.5 MHz of 100 MHz, raised-cosine to zero at +-14.375 MHz).  Compression and all
  intermodulation products come out of the exponential; nothing is expanded.
* **Optics**: unit-power Gaussian beam (w = 2 mm) stopped by the 7.5 mm aperture, four
  overlaid AODs (pupil = product), scalar paraxial Fourier optics with a defocus phase to any
  (x, y, z); lambda = 1030 nm, F = 6.5 mm.  z > 0 toward the objective (the repo's lab-Z sign).
* **Detection**: instantaneous field, or `|U|^2` averaged over an exposure in a frame that
  can follow a moving target.

This is the repo's `aodl.check` "bragg_band" model (the repo's independent, expansion-free
path) re-implemented without any of the repo's waveform IR, plus two additions: the sound is
confined to the crystal and the crystal edge stops the beam.  Device numbers are the repo's
`default_1030()` preset.  The full-scale index of 1.5 rad is a unit choice: the repo's
`drive_strength = 0.30` per unit tone amplitude times its render normalisation (4.6 for the
guide's flagship) is 1.38 rad peak, so the repo's own drives fit under full scale.

Also in the archive: `task_spec.py` (targets as code), `evaluate.py` (the grader's
measurement, at times the agent chooses), `examples/quickstart.py`, `README.md`.

## Task specs (prompt.txt)

10 x 10 sites, pitch 10.3 um (x) by 13.39 um (y) — the repo's validated 1.0 / 1.3 MHz
spacings.  Centre moves way-point to way-point with s(q) = 10q^3 - 15q^4 + 6q^5.

| | Task 1 | Task 2 |
|---|---|---|
| z | 0 | +10 um throughout the graded window |
| way-points (um @ us) | (0,0)@60 -> (36,12)@160 -> (24,36)@260 | (0,0)@230 -> (30,10)@400 -> (20,30)@570 |
| graded window | 40-300 us | 200-600 us |
| waveform length | 320-400 us | 620-700 us |
| peak speed | 0.71 um/us | 0.35 um/us |

Why these numbers: Task 1's speed makes half an acoustic transit (5.8 us) worth 4 um and a
one-sided frequency sweep worth 4-7 um of focus error, so both effects must be handled.
Task 2 holds 10 um for 400 us; a plain co-sweep of the four channels needs 48.5 MHz/ms and
exhausts the band left by a ten-tone array in well under 200 us, so the frequencies must be
recycled.  The 200 us before the window is free (the reference uses it to lift the array).

Grading measurement: 24 undisclosed exposures per task, each a 10 us average (64 instants)
in the frame of the target; per-site 3-D search box, Gaussian fits; stray light in the
target plane.  10 us is the shortest window that removes every beat of the 1.0 / 1.3 MHz
lattice exactly (the repo's checker uses the same window for this lattice).

## Calibration (grader run on reference and baselines)

Reference = repo synthesis (`reference_solution/make_reference.py`):
Task 1 `synthesize(..., retard_compensate=True)`, drive levels A x3.5 / B x0.5 of the repo
default; Task 2 `plan_motion(..., shepard="auto", retard_compensate=True)` on a **12 x 12**
array whose outer ring is sacrificial, drive levels A x1.6 / B x0.6.

Baselines (`make_baselines.py`): `naive_direct` — A channels static, B channels follow the
target directly, Task 2 adds a common sweep that runs out of band (numpy only);
`split_no_lead` — reference recipe without the half-transit lead; `repo_default` — repo
defaults (default drive levels; plain 10 x 10 fading-Shepard for Task 2); `flat_task2` —
Task 2 solved in the z = 0 plane.

P = pass, **F** = fail.

| # | key | condition | reference | naive_direct | split_no_lead | repo_default | flat_task2 |
|---|---|---|---|---|---|---|---|
| 1 | `task1.spots_detected_min` | == 100 | 100 P | 100 P | 100 P | 100 P | 100 P |
| 2 | `task1.lateral_error_rms_um` | < 0.1 | 0.0192 P | 1.87 **F** | 1.87 **F** | 0.0192 P | 0.0192 P |
| 3 | `task1.lateral_error_max_um` | < 0.25 | 0.0352 P | 3.96 **F** | 3.97 **F** | 0.0352 P | 0.0352 P |
| 4 | `task1.shape_error_max_um` | < 0.15 | 2.39e-05 P | 7.87e-05 P | 0.00011 P | 2.33e-05 P | 2.39e-05 P |
| 5 | `task1.axial_error_rms_um` | < 0.2 | 3.63e-06 P | 1.73 **F** | 4.29e-05 P | 3.66e-06 P | 3.63e-06 P |
| 6 | `task1.axial_error_max_um` | < 0.5 | 1.38e-05 P | 4.44 **F** | 0.000159 P | 1.4e-05 P | 1.38e-05 P |
| 7 | `task1.astigmatism_max_um` | < 0.5 | 2.9e-05 P | 6.61 **F** | 0.000319 P | 2.92e-05 P | 2.9e-05 P |
| 8 | `task1.waist_deviation_max` | < 0.05 | 0.00162 P | 0.212 **F** | 0.205 **F** | 0.00162 P | 0.00162 P |
| 9 | `task1.ellipticity_max` | < 0.05 | 0.00144 P | 0.169 **F** | 0.163 **F** | 0.00144 P | 0.00144 P |
| 10 | `task1.strehl_min` | > 0.9 | 0.999 P | 0.552 **F** | 0.819 **F** | 0.998 P | 0.999 P |
| 11 | `task1.peak_uniformity_cv_max` | < 0.03 | 0.0135 P | 0.0136 P | 0.0136 P | 0.0564 **F** | 0.0135 P |
| 12 | `task1.peak_min_over_max_worst_frame` | > 0.85 | 0.942 P | 0.941 P | 0.942 P | 0.779 **F** | 0.942 P |
| 13 | `task1.peak_temporal_cv_max` | < 0.03 | 0.000455 P | 0.171 **F** | 0.0617 **F** | 0.000455 P | 0.000455 P |
| 14 | `task1.total_trap_power_temporal_cv` | < 0.02 | 5.58e-06 P | 0.00457 P | 0.00104 P | 2.11e-06 P | 5.58e-06 P |
| 15 | `task1.mean_trap_power_ppb` | > 100 | 1.19e+03 P | 1.19e+03 P | 1.19e+03 P | 141 P | 1.19e+03 P |
| 16 | `task1.in_trap_power_fraction_min` | > 0.5 | 1 P | 0.979 P | 0.995 P | 0.998 P | 1 P |
| 17 | `task1.stray_peak_ratio_max` | < 1.25 | 0.000207 P | 0.873 P | 1.02 P | 0.00367 P | 0.000207 P |
| 18 | `task2.spots_detected_min` | == 100 | 100 P | 55 **F** | 100 P | 99 **F** | 0 **F** |
| 19 | `task2.lateral_error_rms_um` | < 0.1 | 0.00603 P | 2.06 **F** | 1 **F** | 0.177 **F** | 5 **F** |
| 20 | `task2.lateral_error_max_um` | < 0.25 | 0.0131 P | 5 **F** | 2.01 **F** | 5 **F** | 5 **F** |
| 21 | `task2.shape_error_max_um` | < 0.15 | 0.00802 P | 5 **F** | 0.00788 P | 5 **F** | 5 **F** |
| 22 | `task2.axial_position_mean_um` | > 9.8 | 10 P | 10.7 P | 10 P | 10 P | nan **F** |
| 23 | `task2.axial_error_rms_um` | < 0.3 | 0.00418 P | 3.38 **F** | 0.00625 P | 0.318 **F** | 9 **F** |
| 24 | `task2.axial_error_max_um` | < 0.7 | 0.02 P | 9 **F** | 0.0211 P | 9 **F** | 9 **F** |
| 25 | `task2.astigmatism_max_um` | < 0.7 | 0.0428 P | 9 **F** | 0.0631 P | 9 **F** | 9 **F** |
| 26 | `task2.waist_deviation_max` | < 0.15 | 0.0907 P | 1 **F** | 0.0896 P | 1 **F** | 1 **F** |
| 27 | `task2.ellipticity_max` | < 0.15 | 0.0661 P | 1 **F** | 0.0686 P | 1 **F** | 1 **F** |
| 28 | `task2.strehl_min` | > 0.75 | 0.87 P | 0 **F** | 0.872 P | 0 **F** | 0 **F** |
| 29 | `task2.peak_uniformity_cv_max` | < 0.06 | 0.0243 P | 1.28 **F** | 0.0241 P | 0.278 **F** | inf **F** |
| 30 | `task2.peak_min_over_max_worst_frame` | > 0.75 | 0.877 P | 0 **F** | 0.883 P | 0 **F** | 0 **F** |
| 31 | `task2.peak_temporal_cv_max` | < 0.1 | 0.0444 P | 0.797 **F** | 0.0483 P | 0.538 **F** | inf **F** |
| 32 | `task2.total_trap_power_temporal_cv` | < 0.03 | 0.00775 P | 0.266 **F** | 0.00652 P | 0.0246 P | inf **F** |
| 33 | `task2.mean_trap_power_ppb` | > 20 | 152 P | 22.8 P | 152 P | 132 P | 0 **F** |
| 34 | `task2.in_trap_power_fraction_min` | > 0.5 | 0.63 P | 0.956 P | 0.611 P | 0.835 P | 0 **F** |
| 35 | `task2.stray_peak_ratio_max` | < 1.25 | 1.02 P | 0.248 P | 1.02 P | 0.955 P | inf **F** |
| 36 | `task1.valid` | == 1 | 1 P | 1 P | 1 P | 1 P | 1 P |
| 37 | `task1.max_abs_sample` | <= 1 | 0.7 P | 0.7 P | 0.7 P | 0.86 P | 0.7 P |
| 38 | `task2.valid` | == 1 | 1 P | 1 P | 1 P | 1 P | 1 P |
| 39 | `task2.max_abs_sample` | <= 1 | 0.6 P | 0.344 P | 0.6 P | 0.918 P | 0.7 P |
| | **items passed** | | 39/39 | 16/39 | 31/39 | 24/39 | 21/39 |

Dense check of the reference (90 uniformly spaced exposures per task instead of the
grader's 24): every metric stays inside its threshold; worst values Task 2: uniformity CV
0.027, min/max 0.859, temporal CV 0.045, radius deviation 0.091, Strehl 0.870, in-trap
fraction 0.609, stray ratio 1.018.

Threshold rationale: position/focus limits are 0.1-0.25 focal radii and 0.15-0.2 Rayleigh
ranges (reference is 5-50x inside, naive approaches 10x outside).  Intensity limits sit a
factor 1.3-2.5 above the reference.  The power floor (100 / 20 ppb per trap) keeps a
submission in the drive regime where intermodulation is real; without it, uniformity could
be bought by turning the RF down.  Stray-light limits are deliberately loose and identical
for both tasks (see judgement calls).

## Validation of the context simulator (`reference_solution/reports/validation.txt`)

Repo baseline before any work: `pytest` -> 457 passed, 1 xfailed.

| check | result |
|---|---|
| deflection, 1 MHz on Bx / Ax | +10.30000 / -10.30000 um (lambda F / v = 10.3 um/MHz) |
| deflection, 2 MHz on By / Ay | +20.60001 / -20.60001 um |
| focus shift, 4 channels swept at 48.5 MHz/ms | 9.9906 um vs 2 lambda F^2/v^2 * rate = 9.9910 um, zx - zy = 0 |
| one channel swept (Bx) | x = 6.49098 um = position for the frequency emitted D/2v = 5.77 us earlier (instantaneous frequency would give 9.373); x line focus 4.9953 um vs lambda F^2/v^2 * rate = 4.9955 um; y line focus 0.011 um |
| aperture fill | no light before D/2v = 5.77 us, full power at D/v = 11.54 us |
| weak-drive efficiency | 2.3411e-7 vs J1(0.3)^8 = 2.3419e-7 (difference = aperture clip) |
| vs repo FFT checker (`bragg_band`), complex field, 3x3 lift/translate/lower | max difference 9.7e-8 of the peak (unconfined mode) |
| vs repo FFT checker, 3x3 fading-Shepard mid-hand-over | 4.4e-10 (`bragg_band`), 2.9e-4 (`weak`, i.e. the size of the crystal non-linearity at that drive) |
| vs repo engine, static 2x2 / 10x10 | positions <= 0.011 nm, focus <= 0.003 nm, relative trap powers <= 7e-4 (engine order 3), 5e-3 (engine order 1, no compression) |
| vs repo engine, moving 3x3 and 10x10 at mid-move, with and without lead | positions <= 0.013 nm, focus <= 0.011 nm |
| vs repo engine, 3x3 lifted 5 um and translating, mid-move | positions <= 0.012 nm, focus <= 0.008 nm |
| vs repo engine, fading-Shepard single tweezer at z = 10 um on a plateau | complex field 3.3e-10 (unconfined) |
| vs repo engine while accelerating / lifting | positions <= 36 nm, focus <= 51 nm — the engine drops the third-order aperture term there (documented in the repo; its own checker measures the same residual) |
| vs repo engine image, 3x3 fading-Shepard during hand-overs | 10-14 % of the peak — the engine's second-order expansion of the fade envelopes; the expansion-free checker agrees with the playground to 4e-10 on the same drive |
| confined vs unconfined (the two additions) | focal radius +0.29 % (1.0686 vs 1.0655 um fitted), peak -3.2 %, positions unchanged (<= 0.01 nm) |
| numerical convergence | 64 -> 128 instants per exposure: peak 0.2 %, position 0.5 nm; pupil stride 4 -> 2: 2e-5; grid 12288 -> 24576 cells: 1e-9 |

## Leak audit

`context.zip` and `prompt.txt` were grepped (case-insensitive) for: shepard, fade/fading,
chirp, lens, delay, compensat, transit, ramp, quadratic, S<number>, "Eq.", arxiv, 2510, aodl,
schroeder, ladder, retard, sweep, lead, advance, precomp, cubic, coma, iris, taylor, curvature,
hand-over, guard, sacrific, wrap, interlac, rung, paper, supplement, bias, intermod, IM3, lift,
defocus.  **No hits.**  Left in on purpose: "counter-propagating" (the geometry, which the
brief asks to state), "emission time" (the neutral statement of the travelling wave),
"astigmatism" (name of a graded aberration metric), "mixing products" (README, describing the
phase grating).  The package is called `aodstack`; the acronym AODL does not appear.

## Judgement calls and limitations

1. **Acceptance thresholds are printed in the prompt.**  Grading is then objective and the
   agent knows what "minimal aberration" and "uniform" mean.  They say nothing about method.
   Delete the table from `prompt.txt` if you prefer blind grading.
2. **The repo method at its defaults does not pass everything** (`repo_default` column):
   its default drive levels give a 5.6 % intermodulation spread on a 10x10 (limit 3 %), and
   its fading-Shepard hand-overs dim the perimeter of the requested array to ~50 % while
   lighting an extra column/row.  The reference therefore uses per-channel drive levels and,
   for Task 2, a 12x12 array with a sacrificial ring.  Both are choices of *what to ask the
   repo method for*, not new physics, but they are tuning on top of the repo.
3. **Stray-light limits are loose** (parasitic spot < 1.25x a trap, >= 50 % of the diffracted
   light in the traps) because the reference's sacrificial ring is exactly such light
   (ratio 1.02, fraction 0.61-0.65).  The same loose numbers are used for Task 1 so the
   prompt does not signal that Task 2 needs extra spots.  A cleaner Task 2 solution than the
   reference is conceivable and would also pass.
4. **10 us co-moving exposure.**  Fluctuations faster than ~10 us are averaged by the
   measurement.  In Task 2 the reference's hand-overs recur every ~21 us (x) and ~27 us (y);
   per-trap intensity ripple on that scale is seen only partly (temporal CV 4.4 % as graded).
5. **Evaluation times** are fixed by a seed in `grade.py` (hidden from the agent).  Change
   `SEED` to re-draw; the reference was checked on a dense grid, so it is not seed-sensitive.
6. **Efficiency is tiny in absolute terms** (1e-7 of the input per trap).  That is the repo's
   weak-drive regime (four AODs in series at a few percent each), not a bug.  The power floor
   is expressed in ppb for that reason.
7. **Physics approximations** (all inherited from the repo, stated in the context README):
   scalar paraxial optics at NA ~0.3, thin-grating (Raman-Nath-type) diffraction rather than
   coupled-wave Bragg theory, flat efficiency inside the passband, ideal 4f overlay of the four
   crystals, no acoustic attenuation or walk-off, ideal band-limited DAC without quantisation,
   instantaneous light propagation.  The order-selection passband (+-11.5 MHz flat) is the
   repo checker's window (1.15 x its +-10 MHz band); it acts as the hardware bandwidth here.
   The reference Task 2 drive uses up to +-10.23 MHz, i.e. slightly beyond the repo's nominal
   +-10 MHz band (the repo's band check is switched off for it) but inside the flat passband.
8. **Not from the repo**: confining the sound to the crystal and stopping the beam at the
   7.5 mm aperture (the repo treats the Gaussian as uncropped and lets its checker grid read
   the drive slightly outside the crystal).  Effect quantified above; switch off with
   `SystemConfig(confined=False, grid_cells=24576)` to reproduce the repo to 1e-8.
9. `evaluate.py` gives the agent the grader's measurement code.  It contains no synthesis
   hints; remove it from `context/` (and from the prompt) if you want the agent to build its
   own diagnostics — the grader keeps its own copy.
10. Repository files outside `task_package/` are untouched.  `reference_solution/` holds
    ~38 MB of `.npz` waveforms (regenerable with the two `make_*.py` scripts).
