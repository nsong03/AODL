# aodlkit

Move optical tweezers in 3D with an acousto-optic deflector lens (AODL), and let the device calibrate itself.

An AODL is two counter-propagating pairs of deflectors. Frequency *differences* within a pair steer the tweezer; *sweeping* a pair together focuses it. This package

1. turns any 3D path into the four RF waveforms that produce it, and
2. measures the timing, magnification and alignment errors of your device with a camera, and corrects the waveforms for them.

The method is that of Lu et al., [arXiv:2510.11451](https://arxiv.org/abs/2510.11451).

![The bench](docs/figures/layout.png)

![What it does](docs/figures/overview_what.png)

**New here?** Read the [quick guide](docs/guide.md) to get going, or the [overview](docs/overview.md) to see how everything is organised.

## Try it without installing anything

Open [`web/aodl_bench.html`](web/aodl_bench.html) in a browser (download it first if you are reading this on a website). It is one offline file with a 3D model of the bench: watch pulses of sound collide, drag every calibration scan by hand, fly a tweezer along a path, or play with the core idea using four sliders.

## Learn how it works

Four short notebooks build the idea up from one crystal. They need no optics background and every claim is measured in the simulator.

| | |
|---|---|
| [1. Steering light with sound](tutorials/1_steering_light_with_sound.ipynb) | how a note points a tweezer, and why changing it blurs the focus |
| [2. Fast moves without blur](tutorials/2_fast_moves_without_blur.ipynb) | how a second crystal cancels the blur, for any motion in the plane |
| [3. Moving in 3D](tutorials/3_moving_in_3d.ipynb) | using the same effect on purpose to move up and down |
| [4. Staying up](tutorials/4_staying_up.ipynb) | tunes that rise for ever, ghost tweezers, and arrays |

![An AODL pair moves a tweezer without blur](docs/figures/tutorial_pair.gif)

Then read **[Limits](docs/limits.md)**: how high, how many, which ghosts appear, and how steady a moving array is.

## Install

```
pip install -e .[plot]
```

Python 3.10 or newer, numpy and scipy. Matplotlib is only needed for figures.

## Make a waveform

```python
import aodlkit as ak

path = ak.line(start=(0, 0, 0), stop=(30, -10, 8), duration=200)  # um, us
rf = ak.make_waveforms(path)
rf.save("move.npz")  # or .csv, or .bin (interleaved int16) for an AWG card
```

`rf.samples` has one row per channel, in the order `Ax, Bx, Ay, By`. `rf.t0` is negative: the RF starts before the path does, because sound must first fill the crystals.

Paths can be lines, helices, waypoints, sequences joined with `+`, your own samples (`from_samples`) or any function of time (`parametric`). Add `array=4, site_spacing=20` to move a 4 x 4 grid.

**Only want the waveform function?** Copy [`standalone/aodl_waveform.py`](standalone/aodl_waveform.py) into your project. It is one file and needs only numpy.

Units are micrometres, microseconds and megahertz everywhere.

## Calibrate

On a simulated bench with random hidden errors:

```
aodlkit calibrate --seed 4 --verify --report calibration.png
```

On your own bench, copy [`examples/my_rig_template.py`](examples/my_rig_template.py), fill in the calls to your drivers, and run

```
aodlkit calibrate --rig my_rig.py --verify --report calibration.png
```

| Equipment | |
|---|---|
| Four-channel AWG, camera, z stage for the camera | required |
| Fast shutter (AOM) on the AWG trigger | optional; without it the delay shared by all four channels stays unknown |
| XY stage under each AOD pair | optional; without it the crystals are not centred, but their timing is still corrected |

Then pass the result to any waveform:

```python
cal = ak.Calibration.load("calibration.json")
rf = ak.make_waveforms(path, config, cal)
```

![Before and after](docs/figures/before_after.png)

## How well does it work?

In simulation only. **It has not been run on real hardware.** On four random simulated benches (delays up to 1.5 us, magnification errors up to 3%, crystals up to 0.8 mm off centre, camera noise included; one of them had neither shutter nor XY stages, so its shared delay is left out):

| | before | after |
|---|---|---|
| position error, static grid (RMS) | 1.5 to 11 um | under 0.05 um |
| sideways drift of tweezers held out of plane (RMS) | 12 to 27 um | under 0.25 um |
| delay error | up to 1.6 us | under 15 ns |
| B/A frequency-range error | up to 3% | under 0.003% |

Lengths are for the 100 mm camera lens, where the tweezer radius is 17 um. A calibration takes about 460 camera frames. The calibration runs leave out intermodulation, lens aberrations and roll of one pair about the beam; see [limits](docs/calibration.md#limits).

## Documentation

- [Quick guide](docs/guide.md): recipes for the common jobs, and what error messages mean
- [Overview](docs/overview.md): diagrams of what it does and how the code is organised
- [Tutorials](tutorials): the concepts, step by step
- [Limits](docs/limits.md): what the device cannot do, with numbers
- [Theory](docs/theory.md): the formulas, sign conventions and design choices
- [Calibration](docs/calibration.md): what each step measures and why, and how to connect hardware
- [`examples/`](examples): runnable scripts, numbered in reading order

## Layout

```
src/aodlkit/
  config.py        device parameters, units, channel order and signs
  trajectory.py    paths
  waveform.py      path -> tones -> samples
  calibration.py   the correction, and its JSON file
  optics.py        a perfect microscope: see the light any waveforms make
  limits.py        range and array-size formulas
  hardware/        interfaces to equipment, and a simulated bench behind them
  calibrate/       the measurements, using only those interfaces
  report.py cli.py
standalone/        the waveform function as a single file
web/               the interactive page (edit src/, then run build.py)
tutorials/         notebooks
tests/ examples/ docs/
legacy/            the earlier `aodl` planner, simulator and web app, kept for reference
```

## Develop

```
pip install -e .[dev]
pytest
ruff check . && ruff format --check .
```

The full suite takes about two minutes; `pytest --ignore tests/test_calibrate.py` takes about 40 seconds.

## Earlier version

[`legacy/`](legacy) holds the previous contents of this repository, unchanged: the `aodl` package (SI units, closed-form simulator, independent FFT checker) and the AODL Studio web app. It is also tagged `legacy-aodl`. It assumes a perfectly aligned device. Install it from its own folder; the two packages have different names and can be used side by side.

## Licence

None has been chosen yet.
