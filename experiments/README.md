# Experiments

Four ideas for getting more out of the same hardware. Each changes only what the waveform generator plays: the path, the loudness of the notes, or their phases.

**All of this is simulation.** Nothing here has been tried on a real device. Each notebook gives the idea, the mathematics, a test on the simulated light, and what it costs or cannot do.

| | idea | today | with the idea |
|---|---|---|---|
| [1. Lead the atom](1_lead_the_atom.ipynb) | put the tweezer slightly ahead of where the atom should be | 65 um in about 75 us | the same in **66 us**, 99% of atoms kept |
| [2. Quicker hand-overs](2_quicker_hand_overs.ipynb) | shape each fade for the light that comes out | light swings by 6% at 94 um height | **1%**, and slightly brighter |
| [3. Fewer ghosts](3_fewer_ghosts.ipynb) | during a swap, light each site by one route instead of two | worst ghost 95% of a tweezer, 38% on average | **34%**, and **8%** on average (four columns) |
| [4. More light](4_more_light.ipynb) | better phases, then undo the crystal's bending of loud passages | 15.7% of the light in eight tweezers | **19.7%**, or 18.7% with stray spots 20 times weaker |

![Ghosts, today and paired](../docs/figures/idea_ghosts_swap.gif)

What did *not* work, or matters less than expected:

- Quick fades do not throw atoms out, at least not within 300 us. The usual rule about slow fades is about steady light, not about losing atoms.
- Above about 120 um height no fade shape helps. The sound is simply too slow.
- A single tweezer cannot use the ghost trick. It needs an even number of columns.
- The best phases do not suit an array that is climbing. Keep the usual ones there.

The code is in [`recipes.py`](recipes.py), one section per notebook. To use it, copy the file next to your script:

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

New to this? The [tutorials](../tutorials) come first, above all [5](../tutorials/5_the_endless_tune.ipynb) and [9](../tutorials/9_carrying_an_atom.ipynb).
