# Overview

Three pictures of the project, from the outside in. To start using it, go to the [quick guide](guide.md).

## What it does

![From path to tweezer, and the calibration loop](figures/overview_what.png)

**Top row:** you describe a path, `make_waveforms` turns it into RF, and your AWG plays it.

**Bottom row:** real devices have cable delays, imperfect magnification and off-centre crystals. `auto_calibrate` plays test tunes, looks at the camera, and writes what it finds to `calibration.json`. Pass that file to `make_waveforms` and every later waveform is corrected.

The two rows are independent. You can make waveforms without ever calibrating.

## How the code is organised

![Which part of the code is built on which](figures/overview_code.png)

Read it from the bottom up. Nothing below knows about anything above it, so making waveforms never needs the calibration code, and calibration never needs the command line. Arrows implied by others are left out: `calibrate/`, for example, also uses `waveform.py` directly.

| To change | Look in |
|---|---|
| the device: lens, crystal, RF band | `AODLConfig` in [`config.py`](../src/aodlkit/config.py) |
| the kinds of path | [`trajectory.py`](../src/aodlkit/trajectory.py) |
| how notes are chosen | `plan` in [`waveform.py`](../src/aodlkit/waveform.py) |
| a file format for your AWG | `Waveforms.save` in [`waveform.py`](../src/aodlkit/waveform.py) |
| one calibration measurement | [`calibrate/steps.py`](../src/aodlkit/calibrate/steps.py) |
| the order of the measurements | [`calibrate/run.py`](../src/aodlkit/calibrate/run.py) |
| how simulated atoms move | [`atoms.py`](../src/aodlkit/atoms.py) |
| the errors the simulated bench hides | `HiddenErrors` in [`hardware/simulated.py`](../src/aodlkit/hardware/simulated.py) |

`standalone/aodl_waveform.py` repeats the core of `waveform.py` in one file so that it can be copied elsewhere. If you change one, change the other; a test compares them.

## How calibration meets your hardware

![Four measurements, one interface, two benches](figures/overview_calibration.png)

`Rig` is the only thing the calibration talks to. The simulated bench and your lab both fill in the same few methods. [Calibration](calibration.md) explains each measurement.
