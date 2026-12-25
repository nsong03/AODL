# Quick guide

Short recipes for the common jobs. The [overview](overview.md) shows how the pieces fit, and the [tutorials](../tutorials) explain why they work.

Everywhere: **micrometres, microseconds, megahertz.** Channels are always in the order `Ax, Bx, Ay, By`.

## 1. Install

```
git clone https://github.com/nsong03/AODL.git
cd AODL
pip install -e .[plot]
```

## 2. Make your first waveform

```python
import aodlkit as ak

path = ak.line(start=(0, 0, 0), stop=(30, -10, 8), duration=200)
rf = ak.make_waveforms(path)
rf.save("move.npz")
```

`rf.samples` holds four rows of numbers between -1 and 1. `rf.t0` is negative: start playing that much *before* the move, because sound must first fill the crystals.

Or from the command line:

```
aodlkit waveform --start 0 0 0 --stop 30 -10 8 --duration 200 --out move.npz --plot move.png
```

## 3. Describe your device

The defaults are the device of the paper. Change what differs:

```python
device = ak.AODLConfig(focal_length=6500, beam_radius=1520, band=(90, 110), sample_rate=625)
print(f"{device.lateral_scale:.1f} um per MHz, tweezer radius {device.waist:.2f} um")
rf = ak.make_waveforms(path, device)
```

## 4. Choose a path

| I want to | Use |
|---|---|
| go straight from one point to another | `ak.line(start, stop, duration)` |
| wait | `ak.hold(point, duration)` |
| visit several points | `ak.waypoints(points, durations)` |
| do one thing after another | `first + second` |
| follow a formula | `ak.parametric(function_of_t, duration)` |
| follow my own data | `ak.from_samples(times, points)` |
| climb a spiral | `ak.helix(radius, height, turns, duration)` |

```python
trip = (
    ak.line((0, 0, 0), (0, 0, 8), 150)  # lift
    + ak.line((0, 0, 8), (25, 0, 8), 100)  # carry
    + ak.line((25, 0, 8), (25, 0, 0), 150)  # set down
)
rf = ak.make_waveforms(trip, device)
```

## 5. Move an array

```python
rf = ak.make_waveforms(ak.line((0, 0, 0), (5, 5, 4), 300), device, array=4, site_spacing=20)
```

This is a 4 x 4 grid, 20 um apart, moving as one. The path is that of its centre.

## 6. Check before you play

Ask whether it fits, and whether the planner has a complaint:

```python
from aodlkit import limits

print(f"a height of 10 um lasts {limits.hold_time(device, 10):.0f} us on one sweep")
for eta in (0.25, 0.5):  # share of the time spent handing over; 0.25 is the default
    print(f"eta={eta}: stay for ever up to {limits.sustained_height(device, eta=eta):.0f} um")

plan = ak.plan(trip, device)  # add eta=0.5 to go higher, with longer-lasting ghosts
print("fading notes" if plan.fading else "plain sweep", plan.warnings)
```

Look at the light it would make:

```python
import numpy as np
from aodlkit.optics import Microscope

t = np.linspace(0, trip.duration, 41)
seen = Microscope(plan.render(), device).track(t, trip(t))
print(f"lowest trap depth along the way: {seen.depth.min():.2f}")
```

## 7. Calibrate

Practise on a simulated bench with hidden errors. Any seed gives a different bench:

```
aodlkit calibrate --seed 4 --verify --report calibration.png
```

Then your own:

1. Copy [`examples/my_rig_template.py`](../examples/my_rig_template.py) to `my_rig.py`.
2. Fill in each `NotImplementedError` with a call to your driver.
3. Set the stage `limits` to what is safe on your table. They are checked before every move.
4. Try each instrument by itself, at low RF and laser power.
5. Run `aodlkit calibrate --rig my_rig.py --verify --report calibration.png`.

This has only been run in simulation, so watch the first run.

Use the result everywhere:

```
cal = ak.Calibration.load("calibration.json")
rf = ak.make_waveforms(path, device, cal)
```

If you calibrate with one final lens and then swap it for another, load the file with `ak.Calibration.load("calibration.json").for_new_lens()`: see [changing the final lens](calibration.md#changing-the-final-lens).

## 8. When something goes wrong

| Message | Meaning | Try |
|---|---|---|
| `RangeError: without fading this needs ...` | the sweep runs out of band, and you passed `fading=False` | drop that option, or spend less time out of plane |
| `RangeError: ... fading tone(s) ...` | too much sideways travel, or too many sites | a shorter move, fewer sites, closer spacing |
| warning: `fades last ... us` | too high for this spacing; the trap will flicker | less height, `eta=0.5`, wider spacing |
| warning: `rests at Z = 0 in the middle of a fade` | a ghost sits next to a waiting tweezer | leave `ladder_offset` alone, or change the pause |
| `no focus within reach of the z stage` | the camera is too far from the focus | move it closer by hand |
| `cannot reach the edges of the crystal` | XY stage travel is too short | leave out `stage_a` and `stage_b`; timing still works |
| `do not deflect in opposite directions` | two cables are swapped, or a wrong diffraction order | check the wiring: `Ax, Bx, Ay, By` |
| `camera saturated` | too bright even at the shortest exposure | add a neutral density filter |

For what the device cannot do, see [limits](limits.md). For ideas that push some of them back, see the [experiments](../experiments/README.md).
