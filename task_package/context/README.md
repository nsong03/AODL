# aodstack — a simulated four-channel acousto-optic beam-steering stack

A numerical model of an optical-tweezer setup in which a Gaussian laser beam passes
through four acousto-optic deflectors (AODs) and is focused by a microscope objective.
You supply the four RF waveforms; the simulator returns the optical field and intensity
in the three-dimensional region around the focus at any time.

Requires Python >= 3.10 and numpy.  Nothing needs installing: run scripts from this
directory (or put it on `sys.path`).

```
aodstack/config.py      hardware parameters (SystemConfig), channel geometry, unit constants
aodstack/rf.py          RFDrive: the sampled waveforms, file format
aodstack/acoustics.py   acoustic waves in the crystals, first-order diffraction
aodstack/optics.py      input beam, propagation to the focal volume
aodstack/simulator.py   Simulator: waveforms in, field / intensity out
aodstack/measure.py     spot-fitting helpers
task_spec.py            the two tasks in executable form (targets, windows, file names)
evaluate.py             measures the tweezer array a submission produces
examples/quickstart.py  a first run
```

## The apparatus

| quantity | value | `SystemConfig` field |
|---|---|---|
| optical wavelength | 1030 nm | `wavelength` |
| objective effective focal length | 6.5 mm | `focal_length` |
| input beam 1/e² intensity radius at the AODs | 2.0 mm (unit power) | `beam_radius` |
| numerical aperture filled by the beam | 0.31 | `beam_na` |
| acoustic velocity | 650 m/s | `sound_speed` |
| crystal length along the acoustic axis | 7.5 mm | `aperture` |
| RF centre frequency | 100 MHz | `center_frequency` |
| first-order passband | flat within ±11.5 MHz of centre, zero beyond ±14.375 MHz | `passband_flat`, `passband_stop` |
| phase modulation at DAC full scale | 1.5 rad | `full_scale_index` |
| DAC sample rate | 625 MS/s (fixed) | `sample_rate` |
| DAC full scale | \|sample\| ≤ 1 | `max_sample` |

Four AODs, `Ax`, `Bx`, `Ay`, `By`, are imaged onto one another so that their apertures
coincide.  `Ax` and `Bx` carry acoustic waves travelling along the x axis, in opposite
directions (`Ax` toward −x, `Bx` toward +x); `Ay` and `By` likewise along y (`Ay` toward
−y, `By` toward +y).  Each transducer sits at the crystal face the wave leaves from.  The
+1 diffraction order of every AOD is passed on to the next; the plane of the AODs is the
back focal plane of the objective.  `aodstack.GEOMETRY` holds these orientations.

## The physics that is modelled

* **RF source.**  Real samples at the DAC rate, band-limited reconstruction between
  samples, silence before the first and after the last sample.
* **Acoustics.**  The RF voltage launches a travelling acoustic wave that crosses the
  crystal at the acoustic velocity without dispersion or loss.  The acoustic amplitude
  at a point of the crystal at time `t` is the voltage applied at the earlier emission
  time `t − (distance from the transducer) / (acoustic velocity)`
  (`acoustics.emission_time`, `acoustics.acoustic_amplitude`).
* **Diffraction.**  Each crystal is a thin travelling phase grating,
  `T = exp(i · full_scale_index · V)`, with all its diffraction orders and with the
  mixing products of a multi-frequency drive; the first order is selected by its
  propagation angle (`acoustics.first_order`, `acoustics.passband`).
* **Beam and aperture.**  Gaussian input beam, stopped by the 7.5 mm crystal aperture.
* **Focusing.**  Scalar paraxial propagation from the AOD plane through an ideal
  objective to any point `(x, y, z)` near the focus (`optics.propagate_axis`).  `z = 0`
  is the nominal focal plane and `z > 0` points toward the objective.
* **Time.**  `t = 0` is the instant the first RF sample is applied.  Light propagation
  is instantaneous.  The field is returned at single instants; `Simulator.intensity`
  can average `|U|²` over an exposure, optionally in a moving frame.

Not modelled: polarisation and vector effects, acoustic attenuation, dispersion or
beam walk-off, frequency-dependent diffraction efficiency inside the passband, DAC
quantisation, amplifier non-linearity, aberrations of the optics.

## Using it

```python
import numpy as np
from aodstack import RFDrive, Simulator, default_config, um, us

cfg = default_config()
t = np.arange(int(80 * us * cfg.sample_rate)) / cfg.sample_rate
samples = {ch: 0.2 * np.cos(2 * np.pi * cfg.center_frequency * t) for ch in ("Ax", "Bx", "Ay", "By")}
drive = RFDrive(samples)                 # or RFDrive.from_functions({...}, duration)
sim = Simulator(drive)

x = y = np.arange(-4, 4.01, 0.2) * um
z = np.arange(-8, 8.01, 1.0) * um
U = sim.field(40 * us, x, y, z)                          # complex, indexed [z, y, x]
I = sim.intensity(40 * us, x, y, z, exposure=10 * us)    # (input power) / m^2
drive.save("my_waveforms.npz")                           # arrays Ax, Bx, Ay, By + sample_rate
```

`RFDrive`
: `RFDrive(samples, config=None, clip=False)`, `RFDrive.from_functions(functions, duration)`,
  `.save(path)`, `RFDrive.load(path)`, `.times()`, `.peak()`, `.spectrum(channel)`,
  `.duration`, `.n_samples`.

`Simulator(drive)`
: `.field(t, x, y, z)` → complex `U[z, y, x]` at one instant;
  `.intensity(t, x, y, z, exposure=0.0, n_sub=64, offset=None)` → `I[z, y, x]`;
  `.intensity_at(times, x, y, z, offset=None)` → mean of `|U|²` over arbitrary instants;
  `.pupil(t)` → the two transverse factors of the field behind the stack on the aperture
  grid `.u`; `.channel_transmission(channel, t)` → first-order transmission of one AOD;
  `.diffracted_power(t)` → fraction of the input power behind the stack.

`aodstack.measure`
: `locate_spot(volume, x, y, z, half_width=None)` → position, line foci, radii, peak and
  power of the brightest spot in a volume; `fit_gaussian_1d`, `refine_peak`.

`evaluate.py`
: `python evaluate.py SUBMISSION_DIR [--task task1] [--frames 12]` prints the
  measurements listed in its docstring for the waveform files in `SUBMISSION_DIR`;
  `evaluate.evaluate(sim, task, times)` and `evaluate.measure_frame(sim, task, t)` do the
  same from Python.

Cost: one `intensity` call with a 10 µs exposure (64 instants) takes about a second;
`evaluate.py` takes about a second per exposure.
