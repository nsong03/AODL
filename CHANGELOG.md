# Changelog

## Unreleased

- Quick guide (`docs/guide.md`) and overview diagrams (`docs/overview.md`).
- Tutorial animations now trace the laser through the crystals and lenses, run slower and pause on the key moment.

## 0.2.0

- Four tutorial notebooks with animations, and a "core idea" view on the web page.
- `docs/limits.md`, `aodlkit.limits`, and the measurements behind them.
- `aodlkit.optics.Microscope` shows the light made by any waveforms.
- `from_frequencies` plays hand-drawn frequency curves.
- The simulator can include mixing between tones (`HiddenErrors.saturation`).
- Fixed: array tones on B switched abruptly, which kicked neighbouring sites by a few percent at each hand-over.

## 0.1.0

First version: waveforms for arbitrary 3D paths, automatic calibration, a simulated bench, a standalone waveform file and an interactive page.
