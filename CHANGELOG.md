# Changelog

## Unreleased

- Quick guide (`docs/guide.md`) and overview diagrams (`docs/overview.md`).
- Tutorial animations now trace the laser through the crystals and lenses, run slower and pause on the key moment.
- Seven more tutorials: the endless tune, the paper's equations, routes, arrays, atoms, the rig and auto-alignment.
- Eight experiments with new waveforms in `experiments/` (simulation only). Four of them are about keeping ghosts off other atoms while an array lifts, turns and stretches.
- Nine more animations, and longer explanations, in the tutorials on 3D motion, staying up and arrays.
- `aodlkit.atoms` flies classical atoms through the light of any waveforms.
- `Tone` and `from_tones` play any list of notes on each crystal.
- `carry(..., storage=1)` shows what a passing array does to an atom at rest in its own tweezer.
- The simulated camera is about three times faster, with the same pictures.
- Fixed: the simulated bench dimmed high notes by a fraction of a percent when it read between samples.

## 0.2.0

- Four tutorial notebooks with animations, and a "core idea" view on the web page.
- `docs/limits.md`, `aodlkit.limits`, and the measurements behind them.
- `aodlkit.optics.Microscope` shows the light made by any waveforms.
- `from_frequencies` plays hand-drawn frequency curves.
- The simulator can include mixing between tones (`HiddenErrors.saturation`).
- Fixed: array tones on B switched abruptly, which kicked neighbouring sites by a few percent at each hand-over.

## 0.1.0

First version: waveforms for arbitrary 3D paths, automatic calibration, a simulated bench, a standalone waveform file and an interactive page.
