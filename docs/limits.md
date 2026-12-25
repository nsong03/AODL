# Limits

What a 3D-AODL cannot do, why, and how close you can get. Numbers are for the device of [arXiv:2510.11451](https://arxiv.org/abs/2510.11451) as configured in this package: 20 MHz band, 7.5 mm crystals, 1.52 mm beam radius, 6.5 mm effective focal length. That gives a 1.10 um tweezer radius, a 4.70 um Rayleigh range and 8.08 um of travel per MHz.

> **Where the numbers come from.** Unless a line cites the paper, it is a formula or a simulation that starts from the sampled RF. Real hardware adds its own errors: the paper measured +/-9% intensity variation, against a fraction of a percent here. Treat these as ceilings. [`make_limits.py`](figures/make_limits.py) reproduces every measured value.

**In short**

| Question | Answer |
|---|---|
| How high for ever? | about 47 um for one tweezer, 8.7 um for a 4 x 4 grid 20 um apart |
| How high for a moment? | height x time is at most 3200 um us, e.g. 65 um for 50 us |
| How many tweezers? | about 17 x 17 at 10 um spacing at rest, fewer if they must move or rise |
| Are there ghosts? | yes: half depth beside a single tweezer, nearly full depth beside an array, during hand-overs |
| Does a moving array stay steady? | yes if it moves rigidly; stretching it defocuses the outer columns |

Everything traces back to one fact: **the RF band is finite, and the sound in the crystal is slow.** Check your own device with `aodlkit.limits`:

```python
import aodlkit as ak
from aodlkit import limits

device = ak.AODLConfig(band=(85, 115))
limits.sustained_height(device, array=4, site_spacing=20, eta=0.5)  # um
limits.sites_per_side(device, site_spacing=10, lateral=40, z=4, eta=0.5)
```

## How high can a tweezer go?

Height is set by how *fast* the tones sweep ([tutorial 3](../tutorials/3_moving_in_3d.ipynb)). There are four ceilings, and the lowest one wins.

**1. One sweep: a budget of height x time.** A plain chirp ends when it has crossed the band:

```
|Z| x time  <=  2 lambda F^2 B / v^2  =  3200 um us
```

That is 320 us at 10 um and 48 us at 68 um. Equal time above and below the plane refunds the budget.

**2. For ever, with fading tones.** Each hand-over must last at least about two aperture fill times (2 x 11.5 us), or the two sides of the beam see different stages of the fade and the trap dips ([experiment 2](../experiments/2_quicker_hand_overs.ipynb) pushes this further):

```
|Z|  <=  lambda F^2 / v^2  x  eta D / tau          D <= (B - |x|/K) / (M + eta)
```

`D` is the tone spacing, `M` the tones on B, `eta` the fraction of a step spent fading (at most 0.5), and `|x|` the largest sideways distance.

![Height limits](figures/limits_height.png)

This limit is soft. Beyond it the depth ripple rises steeply but nothing breaks at once (`eta=0.5`, `taper="minjerk"`):

![Ripple against height](figures/limits_ripple.png)

The paper drove 68 um lifts this way, 1.5 times past the rule, and showed a total axial span of 136 um. `plan()` warns when you cross it.

**3. The sweep must fit across the beam.** Even for an instant, the band must hold all the notes that are inside the crystal. The limit is 280 um if the whole aperture is counted. It seldom matters.

**4. The objective.** The crystals make a parabolic lens, but a high-NA focus needs a spherical one. The error is about `Z NA^4 / 8`: one wavelength at 2 mm for the NA of 0.23 used here, but at only 0.25 mm for NA 0.4. Not simulated.

**What helps.** A larger crystal. The paper notes that at fixed NA, `F/v` grows with crystal size. Doubling the crystal doubles the sideways range and quadruples the height x time budget. The height that can be held for ever only doubles, because sound also takes twice as long to cross. More bandwidth helps in proportion. Staying near the axis helps too: at 80 um off axis, half the height is gone.

## How many tweezers?

**The band is shared by three things**: the size of the array, how far it moves, and the ladder that holds it up.

```
(M - 1) D  +  |x| / K        <=  B     in the plane
(M + eta) D  +  |x| / K      <=  B     held out of the plane
```

Sites per side that fit, for `eta=0.5`:

| Spacing | At rest | Moving +/-40 um | Held at 2 um | Held at 4 um | Held at 8 um | Moving +/-40 um at 4 um |
|---|---|---|---|---|---|---|
| 5 um | 33 | 25 | 31 | no | no | no |
| 8 um | 21 | 16 | 19 | no | no | no |
| 10 um | 17 | 13 | 15 | 15 | no | 11 |
| 20 um | 9 | 7 | 7 | 7 | 7 | 5 |

"No" is not about the number of sites. Tight spacing means a short ladder step, so hand-overs come too fast at that height. **Dense arrays cannot be held high.** Short excursions are different, because they need no hand-over: the paper moved a 25 x 25 array at 8.125 um spacing along small 3D knots with plain sweeps. (That array spans 24 MHz, wider than the band assumed here.)

Before the band runs out you may meet these:

- **Grids only.** Every column crosses every row. You cannot leave out a site, or move one site on its own.
- **Laser power is split `M^2` ways**, after four crystals. Assuming 75% efficiency per crystal and 70% optics, 22% of the laser arrives. A 1 mK trap for Rb at 808 nm needs about 1.3 mW, so about 6 mW of laser each, or 0.6 W for 10 x 10. These efficiencies are assumptions; measure yours.
- **RF headroom.** Tones add up to peaks that the AWG and amplifier must pass. With the phases used here each of 4 tones can have 13% of the power of a single full-scale tone, and each of 8 tones 7%. A single tweezer also pays when it fades: two tones per channel leave 35% each. `Waveforms.meta["tone_level"]` holds the amplitude for your case.
- **Neighbours beat.** Adjacent sites differ in optical frequency by `spacing / K`. Keep this far above twice the trap frequency (about 0.2 MHz for 1 mK Rb here): 0.6 MHz at 5 um is fine, and 2 um would not be.
- **The first crystal has less usable band than the second**, because its steering changes the angle at which light enters the second (paper, "Limited first AOD bandwidth"). Set `band` to what you measure.

## Ghost tweezers

There are two kinds, with different causes and cures.

### Hand-over ghosts

While a tone hands over, the old tone on A also pairs with the new tone on B, and the other way round. Those pairs land one ladder step away.

![Hand-over ghosts](figures/limits_ghosts.png)

| | Where | Peak depth | When |
|---|---|---|---|
| One tweezer | `K D` to either side, 129 um here | 0.5 of the tweezer | during hand-overs |
| Array | one extra column or row on each side, **one site spacing out** | up to 0.95 of a site | during hand-overs |

For an array with equally loud tones this is unavoidable: the entering B tone must already be on when the new A tone appears, and until then it pairs with the old one. ([Experiment 3](../experiments/3_fewer_ghosts.ipynb) makes the ghosts fainter by giving up the equal loudness.) They last a fraction `eta` of the time for x and again for y, so with `eta=0.5` one is always present. If the target array has the same spacing as a static one, the ghosts fall exactly on its sites.

What to do:

- Keep atoms two spacings away from the edge of a lifted array.
- Avoid hand-overs altogether if the move fits in one sweep. The planner does this by default.
- Otherwise start, stop, pick up and drop off between hand-overs. The planner avoids pausing at Z = 0 inside one, and warns if it cannot; use `ladder_offset` to choose the timing.
- Lower `eta` for fewer ghosts, at the cost of height.
- For one tweezer, leave `tone_spacing` alone: the default pushes ghosts as far out as they go.

In simulation, other waveforms do much better: swap [half the array at once](../experiments/5_swap_half_the_array.ipynb) (ghosts at a quarter, not 0.95), [aim the ghosts](../experiments/6_aim_the_ghosts.ipynb) between other atoms, or [pick the moment](../experiments/7_pick_the_moment.ipynb) of each swap. [Experiment 8](../experiments/8_a_busy_flight.ipynb) does this for an array that lifts, turns, stretches and lands on an occupied upper floor.

*A note on the paper:* the text of its supplement puts the ghosts at `+/-2 lambda F D / v`. Its Table I, and this simulation, give half that, `+/-lambda F D / v`.

### Mixing ghosts

A crystal driven hard is not linear. Tones `f1` and `f2` also make `2 f1 - f2` and so on. With evenly spaced tones these land on the same grid: some outside the array as ghosts, the rest on top of your sites, making them uneven.

![Mixing ghosts](figures/limits_mixing.png)

- They grow about as the fourth power of the drive per tone. Halving the diffracted power per tone makes them, relative to the sites, four times weaker.
- The phases of the tones matter greatly. For 8 tones at 0.4 rad each, the brightest ghost is 0.85 of a site with equal phases, 0.03 with random ones, and 0.004 with the Schroeder phases that this package uses. Unevenness among sites falls from 96% to 9%.
- The rest can be removed by adjusting amplitudes with a camera, as the paper suggests. This package does not do that yet.

The simulation is a thin grating (`HiddenErrors(saturation=...)`). Thick crystals filter some of the far ghosts, so equal phases may look less bad in practice.

There is also light that is simply not deflected, or deflected by only some of the crystals. It lands far from the array and must be blocked.

## How steady is a moving array?

![Moving arrays](figures/limits_moving.png)

**Moving rigidly is safe.** All columns share the same A tone, so the lens cancels for all of them. In a 60 um slide in 100 us, all five columns stay in focus to within 0.01 um and mixing ghosts do not change.

**Acceleration sets the speed limit.** What does not cancel is the change of speed while sound crosses the beam. It has two effects:

- The array lags by `a (w / 2v)^2`: 0.05 um in that slide, the same for every column.
- The spot grows a comet tail (coma). At 1.9 x 10^5 m/s^2 the wavefront bends by 1/20 wave. A 60 um move keeps 96% of its depth in 60 us, 90% in 45 us and 74% in 30 us. Ordinary deflectors keep 24% in 60 us.

For comparison, a 1 mK trap for Rb with this radius cannot hold an atom beyond about 1 x 10^5 m/s^2. The atom gives up before the optics do.

**Stretching defocuses the edges.** The A tone can cancel the lens for only one velocity. A column that moves relative to it is lifted by

```
F / v  x  relative speed      (10 um per m/s)
```

Spreading five columns from 8 to 20 um in 100 us lifts the outer ones by +4.5 and -4.5 um, a full Rayleigh range. Only x is affected if only x is stretched, so it is astigmatism again. To stay within half a Rayleigh range, keep the outer columns below 0.24 m/s relative to the centre.

**Moving columns one at a time scrambles the phases.** Mixing ghosts grow about fivefold (0.004 to 0.023) and *stay* after the array stops, because the tones no longer have their designed phases. Spreading evenly does not do this. Prefer moves in which every column follows the same schedule.

This package plans rigid arrays only. For the other two, build the tones yourself and check them with `aodlkit.optics.Microscope`, as [`make_limits.py`](figures/make_limits.py) does.

**Lifted arrays flicker slightly at each hand-over.**

- *Fast fades* dip the depth. `flatten=True` with `taper="minjerk"` and `eta=0.5` keeps the ripple below 0.4% up to the height limit.
- *Abrupt tones* used to scatter light onto neighbouring sites as the edge crossed the beam: a kick of `w0 / (sqrt(pi) x spacing)`, or 3% at 20 um. Since version 0.2 the B tones switch on over two beats of the tone spacing, which brings 2.9% down to 0.2%.
- *Unequal delays or magnification* make the hand-over miss: the two copies are not in the same place. The paper names these as causes of its jitter and intensity variation. This is what [calibration](calibration.md) removes.

## Not covered

Bragg efficiency against angle, amplifier distortion, heating of the crystals (which moves the beam slowly), and light polarisation. None is in the simulator. Atom heating and loss are not simulated either; the paper has Monte Carlo results.
