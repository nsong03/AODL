# Theory

Formulas follow Lu et al., arXiv:2510.11451, extended to channels with unequal effective sound speeds. Units are um, us and MHz, so 1 um/us = 1 m/s.

## Signs

| Channel | Sound travels, as seen by the light | Raising its frequency |
|---|---|---|
| `Ax`, `Ay` | towards -x, -y | moves the tweezer to -x, -y |
| `Bx`, `By` | towards +x, +y | moves the tweezer to +x, +y |

A positive chirp on any channel moves the focus to +z. These live in [`config.py`](../src/aodlkit/config.py) and nowhere else.

## Steering and focusing

A drive with phase `phi(t)` appears in the pupil as `phi(t -/+ q/v)`. Expanding in the pupil coordinate `q`, the linear term is a tilt and the quadratic term is a lens. With `K = lambda F / v` (um of displacement per MHz),

```
x   = K_B f_B - K_A f_A
z_x = (K_A^2 f_A' + K_B^2 f_B') / lambda
```

and the same for y. The lens strength involves `F` and `v` only through `K`. **Measuring displacement per MHz therefore calibrates the axial scale too**, without knowing `F` or `v`.

## Inverting for unequal channels

Let `r = v_eff / v_nominal` be the velocity ratio of a channel, so `K = K0 / r`. Each channel plays

```
f = f_c + r * ( +/- Q / (2 K0) + G )        G' = lambda Z / ( K0^2 (1/r_A + 1/r_B) ) - skew
```

Both terms scale with `r`, not `r^2`. This is the paper's correction, stretching the whole B range about its centre (for example 90.2 to 109.8 MHz), and it is what makes `K_A f_A' = K_B f_B'`, so that focusing produces no sideways drift. Scaling each chirp by its own `r^2` gives the right focus but a drift of `Z (v_B - v_A) / (2F)`.

`skew = (1/r_B - 1/r_A) / (1/r_A + 1/r_B) * Q' / (2 K0)` cancels a small lens that sideways velocity would otherwise create when `r_A` and `r_B` differ.

## Staying in the band

Holding a tweezer at `Z` needs a chirp that never ends. A single sweep fits only while `G` stays inside the band; `plan` uses one whenever it can, because it has no side effects. Otherwise it uses fading-Shepard waveforms: tones on a ladder with spacing `D` climb together, and each fades out near the top of the band as another fades in below.

![Tones](figures/tones.png)

- **Constant power.** With `theta` running from 0 to 90 degrees through a fade, a single tweezer uses amplitude `sqrt(cos theta)` on both A and B, and an array uses `cos theta` on A with `M` full-strength tones on B. The B tones switch on over two beats of the tone spacing, inside the fade, because an abrupt edge would scatter light onto neighbouring sites. The powers of old and new tweezers then sum to one.
- **Turns.** x and y fade half a ladder step apart.
- **Shadows.** During a fade, the new tone on A also pairs with the old tone on B. These shadow tweezers sit `K0 D` away, so the default for one tweezer is the widest `D` that fits.
- **Pauses.** At Z = 0 the ladder stops. The planner picks a starting offset so that it does not stop mid-fade, and warns if it cannot.

## Depth during a fade

Sound takes time to cross the beam, so its two halves see different moments of the fade. The trap depth dips to

```
1 - kappa (w/v)^2 (theta_x'^2 + theta_y'^2)       kappa = 1 (one tweezer), 1/2 (array)
```

`flatten=True` (the default) pre-compensates this on `Ax`. In the simulator, for one tweezer held out of plane under the 100 mm lens (Rayleigh range 1110 um):

| Taper, eta | Z (um) | Ripple without | Ripple with `flatten` |
|---|---|---|---|
| linear, 0.25 | 3000 | 0.6% | 0.2% |
| min-jerk, 0.25 | 3000 | 1.9% | 0.1% |
| linear, 0.25 | 6000 | 2.3% | 0.7% |
| linear, 0.5 | 6000 | 0.5% | 0.5% |
| min-jerk, 0.5 | 6000 | 2.7% | 0.1% |

Use the min-jerk taper only together with `flatten`. If a fade lasts less than twice the aperture fill time `tau = L/v`, `plan` warns.

## Timing

A sample leaving the AWG acts at the beam centre `tau/2 + delay` later. `render` sends each channel early by that amount, so path time 0 is when the tweezer is at the start of the path.
