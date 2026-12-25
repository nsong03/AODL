# Calibration

Four measurements, one camera. Each step uses the results of the ones before it.

```mermaid
flowchart LR
  F["1. Focus<br/>scan camera z"] --> C["2. Centre crystals<br/>scan XY stages<br/>(optional)"]
  C --> S["3. Frequency scale<br/>step each channel<br/>across its band"]
  S --> T["4. Timing<br/>collide pulses<br/>of sound"]
  T --> J[("calibration.json")]
  J --> W["make_waveforms(path, config, cal)"]
  W --> V["verify: play real<br/>waveforms, measure"]
```

```mermaid
flowchart TB
  subgraph same["Identical code for simulation and lab"]
    R["auto_calibrate / verify"] --> P["Rig: AWG, Camera, Stage, Shutter interfaces"]
  end
  P --> Sim["simulated_rig()<br/>optics driven by sampled RF,<br/>hidden errors, camera noise"]
  P --> Lab["your build_rig()<br/>vendor drivers"]
```

The calibration code sees only images and stage readings. The simulator starts from the RF samples themselves, so an error in the waveform code cannot hide in it.

![All scans of one run](figures/calibration.png)

## 1. Focus

All channels play the band centre. The spot radius against camera position gives the focal plane, separately for the two directions of the sensor.

## 2. Centre the crystals (needs XY stages)

Each pair is carried across the beam. Power against stage position is a plateau whose edges are the edges of the crystal; the midpoint is the centre.

This comes before timing on purpose. Moving a crystal by `d` along its sound axis changes its delay by `d / v` (1.5 us per mm), so **a sideways offset and a delay look identical to the drive**. Without stages, the timing step measures their sum, which is all the waveforms need. What stages add is less clipping at the crystal edge.

If a stage cannot reach both edges, the step stops and says so. After any failure the stage returns to where it was.

## 3. Frequency scale

One channel at a time steps across its band while the others hold still. The displacement per MHz gives `K` for each channel, and therefore:

- the stretch of the B frequency range that cancels relay magnification, separately for x and y;
- the axial scale, since the lens strength is `K^2 / lambda` ([theory](theory.md#steering-and-focusing));
- the camera's orientation, including a mirrored image;
- swapped cables, which are reported as an error;
- the diffracted power across the band, from which an amplitude correction is built.

The absolute scale relies on the camera's pixel size and the wavelength in `AODLConfig`.

## 4. Timing

![Why it works](figures/timing.png)

Play a short pulse on A and on B. They cross the beam from opposite sides, and light reaches the camera only where they overlap. They always meet somewhere; the flash is brightest when they meet at the centre of the beam. This is the paper's method, automated and extended to all four channels:

| Scan | Finds |
|---|---|
| Ax against Bx | relative delay within x |
| Ay against By | relative delay within y |
| x pair against y pair | relative delay between axes |
| shutter against the flash | delay common to all channels |

The first three need only a slow camera. The last needs a shutter that shares the AWG trigger; its own latency is included in the result, so times refer to the shutter clock. Each scan covers +/-6 us and stops with a message if the peak lies outside.

## Connect your hardware

Copy [`my_rig_template.py`](../examples/my_rig_template.py). Any object with these members works; there is no base class.

| Object | Members |
|---|---|
| `awg` | `play(waveforms)`: load four channels, replay on every trigger |
| `camera` | `grab()`, `exposure` (settable, us), `exposure_limits`, `pixel_size` (um), `full_scale` |
| `z_stage`, `stage_a`, `stage_b` | `move_to(um)` that returns once settled, `position`, `limits` |
| `shutter` | `gate(start, width)` in us after sample 0, `open()` |

Before the first run:

- Block the undiffracted light and other orders, so the tweezer is the brightest thing on the sensor.
- Set stage `limits` to what is safe. They are checked before every move.
- Limit the RF amplifier power. Waveforms use the full range of the AWG.
- Try each class by itself. `aodlkit.hardware.check_rig(rig)` checks the interface without moving or playing anything.

Exposure is adjusted automatically, and power readings are divided by exposure time.

## Changing the final lens

Calibrate on a bare camera behind a long lens, then swap in the objective. Delays and the ratio between A and B carry over. The overall scale does not, because it includes the error of the old lens's focal length:

```python
cal = ak.Calibration.load("calibration.json").for_new_lens()
rf = ak.make_waveforms(path, ak.AODLConfig(focal_length=6500), cal)
```

## Limits

- Tested only against the simulator.
- The simulated runs omit intermodulation from strong RF (available as `HiddenErrors(saturation=...)`), and the simulator omits lens aberrations, polarisation, and roll of one pair about the beam.
- Its laser power and trigger are perfectly stable. Slow drift during a scan would bias the real result; a reference photodiode would remove it.
- Quoted uncertainties are statistical. In simulation, delays were sometimes off by 2 to 3 times the quoted value, though always by less than 15 ns.
