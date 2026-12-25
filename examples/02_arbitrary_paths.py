"""Paths of any shape: helices, functions, measured samples, sequences and arrays."""

import numpy as np

import aodlkit as ak

paths = {
    "helix": ak.helix(radius=12, height=8, turns=2, duration=500),
    "function": ak.parametric(
        lambda t: (15 * np.sin(2 * np.pi * t / 400), 10 * np.sin(4 * np.pi * t / 400), 0), 400
    ),
    "samples": ak.from_samples([0, 50, 100, 150], [(0, 0, 0), (5, 2, 1), (12, 3, 3), (20, 0, 4)]),
    # Lift, carry over an obstacle, set down.
    "sequence": ak.line((0, 0, 0), (0, 0, 8), 150)
    + ak.line((0, 0, 8), (25, 0, 8), 100)
    + ak.line((25, 0, 8), (25, 0, 0), 150),
}
for name, path in paths.items():
    plan = ak.plan(path)
    kind = "fading-Shepard" if plan.fading else "plain chirp"
    print(f"{name:<9} {path.duration:4.0f} us, {kind}", *plan.warnings, sep="\n  warning: ")
    plan.render().save(f"{name}.npz")

plan = ak.plan(ak.line((0, 0, 0), (5, 5, 4), 300), array=4, site_spacing=20)
plan.render().save("array.npz")
print(f"4 x 4 array: B plays {plan.n_tones[1]} tones, {plan.spacing:.2f} MHz apart")
