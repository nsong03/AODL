# Array transport on a newly installed four-channel acousto-optic stack

You write **one Python file**, `transport_solver.py`, defining `solve(env)`. For each
transport request your code characterises the installed unit with the diagnostic camera
and then hands in four RF waveforms. Only the tweezers those waveforms produce are scored.

> **The one rule.** Your code only ever learns about the installed unit from camera
> frames returned by `env.probe`. The datasheet is nominal; the unit is not.

## 1. Apparatus

A Gaussian 1030 nm beam (1/e² intensity radius 2.0 mm, unit power) passes four
acousto-optic deflectors, `Ax`, `Bx`, `Ay`, `By`, that are imaged onto one another so
their 7.5 mm apertures coincide, and is focused by an objective (effective focal length
6.5 mm) whose back focal plane is the plane of the deflectors. `Ax` and `Bx` carry
acoustic waves along x, travelling in opposite directions (`Ax` toward −x, `Bx` toward
+x); `Ay` and `By` likewise along y. The +1 diffraction order of each deflector is passed
on to the next. Each deflector is driven by an RF waveform that you supply as real
samples at 625 MS/s, `|sample| ≤ 1`.

The physics is implemented in the package `tweezerlab` in this bundle, which is also the
complete and authoritative description of the model (`tweezerlab/acoustics.py`,
`tweezerlab/optics.py`, `tweezerlab/camera.py`): a sampled RF source with band-limited
reconstruction; a non-dispersive travelling acoustic wave whose amplitude at a point of
the crystal at time `t` is the drive voltage at the earlier emission time; a thin
travelling phase grating `exp(i · index · V)` with all its orders and mixing products,
of which the first order is selected by angle; scalar paraxial focusing. You may import
and run `tweezerlab` in your solver, for instance `tweezerlab.Simulator` with the unit of
the datasheet or with a `tweezerlab.DeviceState` of your own making.

### Datasheet (nominal) and tolerances

| quantity | nominal | the installed unit |
|---|---|---|
| acoustic velocity | 650 m/s | within ±1.5 % of nominal; the four crystals agree to ±0.3 % |
| RF-to-aperture latency | 0 | 0.4 … 2.4 µs, different for each channel |
| phase modulation at full scale | 1.5 rad | gain 0.85 … 1.15 per channel |
| drive response vs RF frequency | flat | smooth ripple up to ±11 %, shortest period 7 MHz, per channel |
| centre frequency | 100 MHz | exact |
| first-order passband | flat within ±11.5 MHz, zero beyond ±14.375 MHz | exact |
| camera centre vs optical axis | 0 | within ±4 µm in x and in y |
| focus-stage zero vs focal plane | 0 | within ±3 µm |

The exact meaning of each entry is the docstring of `tweezerlab/device.py`. Wavelength,
focal length, beam radius, aperture, sample rate, pixel pitch and stage travel are exact.

### Reference frame of a request

`x = y = 0` is the optical axis: where the focus is when all four channels are driven at
exactly the centre frequency. `z = 0` is the focal plane of the objective (where that
focus is tightest); `z > 0` points toward the objective. `t = 0` is the first sample of
the waveforms.

## 2. The request

`env.public_info()["request"]` describes a 10 × 10 array:

* sites at `x_c(t) + (i − 4.5)·pitch_x`, `y_c(t) + (j − 4.5)·pitch_y`, `i, j = 0…9`, all at
  `z = z_target`, constant in time;
* the centre `(x_c, y_c)` rests at the first way-point until that way-point's time, moves
  from way-point `a` to way-point `b` as
  `r_a + (r_b − r_a)·s((t − t_a)/(t_b − t_a))`, `s(q) = 10q³ − 15q⁴ + 6q⁵`, and rests at
  the last way-point afterwards;
* `window = [t_start, t_end]`: the graded window. Inside it all 100 tweezers must be at
  their target positions at every instant. Light outside the window is not graded;
* the final waveforms must last between `min_duration` and `max_duration`.

Two kinds of request occur: `kind = "planar"` (`z_target = 0`) and `kind = "displaced"`
(`z_target ≠ 0`, either sign, 7 … 11 µm in magnitude: the array is held out of the focal
plane for the whole window). The recipe from which requests and units are drawn is
`tweezerlab/dataset.py` and `tweezerlab/device.py`.

## 3. Interface

```python
def solve(env) -> None: ...

info = env.public_info()
# info["datasheet"]: wavelength, focal_length, beam_radius, aperture, sound_speed,
#     center_frequency, passband_flat, passband_stop, full_scale_index, sample_rate,
#     max_sample, channels, geometry {name: {axis, direction}}, tolerances
# info["camera"]:    n_x, n_y, pixel_pitch, adc_bits, gain, offset_level, read_noise,
#     full_well, sensitivity, shot_jitter, nd_values, gate_min, gate_max, z_range
# info["request"]:   kind, n_x, n_y, pitch_x, pitch_y, z_target, waypoints [[t, x, y], ...],
#     window [t_start, t_end], min_duration, max_duration
# info["budget"]:    max_probes, max_exposures, max_gate_time, max_exposures_per_probe,
#     max_probe_duration, wall_clock
# All values SI (m, s, Hz, rad).

obs = env.probe(waveforms, exposures, nd=0.0, roi=None)
# waveforms: {"Ax": a, "Bx": a, "Ay": a, "By": a}; each a 1-D float32/float64 numpy array,
#     equal lengths N >= 16, sample k applied at t = k / sample_rate, |sample| <= max_sample,
#     duration (N - 1) / sample_rate <= max_probe_duration.  Sent as float32.
# exposures: float64 array (n, 3), rows (z_stage [m], t_start [s], duration [s]);
#     1 <= n <= max_exposures_per_probe, |z_stage| <= z_range,
#     0 <= t_start <= 2 * max_probe_duration, gate_min <= duration <= gate_max.
# nd:  one of nd_values (optical density of the filter in front of the sensor).
# roi: None or (ix0, iy0, nx, ny) in pixels.
# obs["images"]:    uint16 (n, ny, nx), indexed [exposure, row (y), column (x)]
# obs["x"], obs["y"]: float64 pixel-centre camera coordinates [m], shapes (nx,), (ny,)
# obs["saturated"]: bool (n,)
# obs["remaining"]: {"probes", "exposures", "gate_time"}

env.submit(waveforms)   # final answer: same format, min_duration <= duration <= max_duration
```

A refused request raises `tweezerlab.boundary.RemoteError` (`.kind` is `"contract"` or
`"budget"`) and changes nothing. `env.submit` is accepted once and ends the session; a
refused `submit` may be corrected and repeated.

**Camera** (`tweezerlab/camera.py`). 512 × 512 pixels of 0.5 µm in the object plane,
12 bit. Every exposure is a separate shot of the same waveforms, gated from `t_start`
for `duration` (0.5 … 20 µs), at focus-stage setting `z_stage` (±40 µm), behind a
neutral-density filter of optical density `nd`. Counts =
`offset_level + electrons / gain`, with photon shot noise, 6 e⁻ read noise, 0.3 %
shot-to-shot fluctuation, and saturation. A point at true position `(x, y)` appears at
camera coordinates `(x − dx, y − dy)`; stage setting `z_stage` images the plane
`z_stage + dz`; `dx, dy, dz` are constants of the unit and unknown.

**Budgets per session**, enforced by the environment: 200 probes, 1500 exposures,
3000 µs of summed gate time, 48 exposures per probe, probe waveforms up to 800 µs, and
900 s of wall-clock time from process start to accepted final waveforms (the time the
apparatus needs to answer counts; a 10 µs gate costs about 0.7 s). A probe that would
exceed a probe budget is refused. A session with no accepted final waveforms scores zero.

## 4. Submission contract

* File `transport_solver.py`, entry point `solve(env) -> None`.
* It is run unchanged, once per instance, each time in a fresh process whose working
  directory holds nothing but a copy of the file. Nothing persists between instances.
* Allowed imports: Python standard library, `numpy`, `scipy`, `tweezerlab`.
* It must be an algorithm: the evaluation instances have other requests and other units
  than the calibration instances.
* `submission/transport_solver.py` is a skeleton that runs as is and scores about zero.

## 5. Scoring

For each instance the final waveforms are played on the noise-free model of the unit
that was actually installed, and the array is measured (`tweezerlab/evaluate.py`) at 24
undisclosed exposures inside the graded window. One exposure is the intensity averaged
over 10 µs in a frame moving with the target centre. Each site's tweezer is the brightest
spot in a box of one pitch × one pitch × ±9 µm around its target; position, the two axial
positions `z_x`, `z_y` where it is narrowest along x and y, radii, peak and power come
from Gaussian fits. Light between the sites is inspected in the target plane over the
array footprint extended by half a pitch, excluding ±3 µm around each site. The
*reference spot* is the single stationary on-axis focus of the datasheet unit
(1/e² radius 1.069 µm).

Rubric: for each kind, the worst value over the instances of that kind must meet the bar.

| criterion | planar | displaced |
|---|---|---|
| tweezers found in every exposure | 100 | 100 |
| in-plane position error, RMS | < @PLANAR_LATERAL_RMS_UM@ µm | < @DISPLACED_LATERAL_RMS_UM@ µm |
| in-plane position error, worst | < @PLANAR_LATERAL_MAX_UM@ µm | < @DISPLACED_LATERAL_MAX_UM@ µm |
| in-plane error after removing the common shift, worst | < @PLANAR_SHAPE_MAX_UM@ µm | < @DISPLACED_SHAPE_MAX_UM@ µm |
| axial position error, RMS | < @PLANAR_AXIAL_RMS_UM@ µm | < @DISPLACED_AXIAL_RMS_UM@ µm |
| axial position error, worst | < @PLANAR_AXIAL_MAX_UM@ µm | < @DISPLACED_AXIAL_MAX_UM@ µm |
| astigmatism `|z_x − z_y|`, worst | < @PLANAR_ASTIGMATISM_MAX_UM@ µm | < @DISPLACED_ASTIGMATISM_MAX_UM@ µm |
| radius deviation from the reference spot, worst | < @PLANAR_WAIST_DEVIATION_MAX@ | < @DISPLACED_WAIST_DEVIATION_MAX@ |
| ellipticity `|w_x − w_y| / mean`, worst | < @PLANAR_ELLIPTICITY_MAX@ | < @DISPLACED_ELLIPTICITY_MAX@ |
| peak / peak of the reference spot of equal power, worst | > @PLANAR_STREHL_MIN@ | > @DISPLACED_STREHL_MIN@ |
| std/mean of the 100 peaks in one exposure, worst exposure | < @PLANAR_UNIFORMITY_CV_MAX@ | < @DISPLACED_UNIFORMITY_CV_MAX@ |
| min/max of the 100 peaks in one exposure, worst exposure | > @PLANAR_MIN_OVER_MAX@ | > @DISPLACED_MIN_OVER_MAX@ |
| std/mean over the exposures of one tweezer's peak, worst tweezer | < @PLANAR_TEMPORAL_CV_MAX@ | < @DISPLACED_TEMPORAL_CV_MAX@ |
| std/mean over the exposures of the summed tweezer power | < @PLANAR_TOTAL_POWER_CV@ | < @DISPLACED_TOTAL_POWER_CV@ |
| mean power per tweezer, in 10⁻⁹ of the input power | > @PLANAR_TRAP_POWER_PPB@ | > @DISPLACED_TRAP_POWER_PPB@ |
| fraction of the light behind the stack that is in the 100 tweezers, worst exposure | > @PLANAR_IN_TRAP_FRACTION@ | > @DISPLACED_IN_TRAP_FRACTION@ |
| brightest light between the sites / median tweezer peak, worst exposure | < @PLANAR_STRAY_RATIO_MAX@ | < @DISPLACED_STRAY_RATIO_MAX@ |

plus: final waveforms accepted on every instance; no probe refused for budget; no session
stopped at the wall-clock budget; overall score ≥ @SCORE@.

Points: each instance earns 0 … 100 from piecewise-linear scales on twelve of these
metrics (`POINT_SCALES` in `tweezerlab/scoring.py`; full credit at the bar above); the overall
score is the mean over instances. A missing site enters every statistic with a penalty
value, so partial arrays earn partial credit.

## 6. Developing

* `calibration/specs.json` defines four visible calibration instances (two planar, two
  displaced). `python make_instances.py` lists their requests and, for development, the
  actual state of their units in `calibration/instances.json`.
* `python submission/dev_score.py` runs your solver on them through the same process
  boundary and scoring code the grader uses and prints the report
  (`--instance cal-planar-0` to select, `--jobs N` to run sessions side by side).
* The evaluation set is drawn by the same recipe from a different seed: three planar and
  three displaced instances.
* Python ≥ 3.10 with `numpy` and `scipy` (`requirements.txt`).
