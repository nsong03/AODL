# Experiments

Eight ideas for getting more out of the same hardware. Each changes only what the waveform generator plays: the path, the loudness of the notes, or their phases.

**All of this is simulation.** Nothing here has been tried on a real device. Each notebook gives the idea, the mathematics, a test on the simulated light, and what it costs or cannot do.

| | idea | today | with the idea |
|---|---|---|---|
| [1. Lead the atom](1_lead_the_atom.ipynb) | put the tweezer slightly ahead of where the atom should be | 65 um in about 75 us | the same in **66 us**, 99% of atoms kept |
| [2. Quicker hand-overs](2_quicker_hand_overs.ipynb) | shape each fade for the light that comes out | light swings by 6% at 94 um height | **1%**, and slightly brighter |
| [3. Fewer ghosts](3_fewer_ghosts.ipynb) | during a swap, light each site by one route instead of two | worst ghost 95% of a tweezer, 38% on average | **34%**, and **8%** on average (four columns) |
| [4. More light](4_more_light.ipynb) | better phases, then undo the crystal's bending of loud passages | 15.7% of the light in eight tweezers | **19.7%**, or 18.7% with stray spots 20 times weaker |

**Ghosts, when arrays climb and turn.** Three handles: how bright a ghost is, where it lands, and when it appears.

| | idea | today | with the idea |
|---|---|---|---|
| [5. Swap half the array](5_swap_half_the_array.ipynb) | pass on half the array at once, not one site at a time | worst ghost 95% of a tweezer | **25%**, for any even number of columns, and steadier light high up |
| [6. Aim the ghosts](6_aim_the_ghosts.ipynb) | choose the ladder step so that ghosts fall between atoms | 50% on resting atoms with an unlucky step | **under 0.1%**, for any shape, at half the light per axis |
| [7. Pick the moment](7_pick_the_moment.ipynb) | a planner swaps when the array is high up, or avoids swaps altogether | a hop over a lattice puts a 64% ghost on resting atoms | **about 1%**, or none on a route that weaves over and under |
| [8. A busy flight](8_a_busy_flight.ipynb) | all of it: lift, turn, stretch, land on an occupied upper floor | about 10% with a fixed step, 50% with an unlucky one | **about 1.5%**, and steady traps on board |

![Ghosts, today and paired](../docs/figures/idea_ghosts_swap.gif)

What did *not* work, or matters less than expected:

- Quick fades do not throw atoms out, at least not within 300 us. The usual rule about slow fades is about steady light, not about losing atoms.
- Above about 120 um height no fade shape helps. The sound is simply too slow.
- A single tweezer cannot use the tricks of experiments 3 and 5. They need an even number of columns. It can use those of 6 and 7.
- Ghosts are a nuisance more than a catastrophe. A passing ghost at 64% of full depth more than doubled the energy of an atom at rest, but did not throw it out.
- Flickering old and new notes so that they never meet does not remove ghosts. The two sounds run in opposite directions, so somewhere in the beam they always meet.
- The best phases do not suit an array that is climbing. Keep the usual ones there.

The code is in [`recipes.py`](recipes.py) (1 to 4) and [`flights.py`](flights.py) (5 to 8). To use it, copy the files next to your script:

```python
import aodlkit as ak
import recipes

path = (
    ak.hold((0, 0, 0), 12)
    + ak.line((0, 0, 0), (65, 0, 0), 70, recipes.soft_push())
    + ak.hold((65, 0, 0), 12)
)
rf = ak.make_waveforms(recipes.lead(path))
```

For an array on a route of its own, with swaps planned around resting atoms:

```python
import flights

route = flights.hop()  # or flights.Route(columns, rows, height, duration, atoms)
flight = flights.fly(*route.path, *route.swaps(half=True, fade=32))
flight.rf.save("hop.npz")
```

New to this? The [tutorials](../tutorials) come first, above all [5](../tutorials/5_the_endless_tune.ipynb) and [9](../tutorials/9_carrying_an_atom.ipynb).
