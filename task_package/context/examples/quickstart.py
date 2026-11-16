"""First run: drive the four channels, look at the focal volume, write a waveform file.

    python examples/quickstart.py

Each channel gets a constant-frequency sine wave at the AOD centre frequency, which
produces a single stationary spot on the optical axis.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aodstack import CHANNELS, RFDrive, Simulator, default_config, um, us  # noqa: E402
from aodstack.measure import locate_spot  # noqa: E402

cfg = default_config()
print(f"focal radius of the input beam   {cfg.focal_waist / um:.4f} um")
print(f"Rayleigh range                   {cfg.rayleigh_range / um:.4f} um")

# --- 1. the RF waveforms: four real sample arrays on the DAC clock --------------------
duration = 80 * us
n = int(duration * cfg.sample_rate)
t = np.arange(n) / cfg.sample_rate
tone = 0.2 * np.cos(2.0 * np.pi * cfg.center_frequency * t)
drive = RFDrive({name: tone for name in CHANNELS})
print("peak |sample| per channel       ", drive.peak())

# the same thing from functions of time
drive = RFDrive.from_functions(
    {name: (lambda tt: 0.2 * np.cos(2.0 * np.pi * cfg.center_frequency * tt)) for name in CHANNELS},
    duration,
)

# --- 2. simulate ------------------------------------------------------------------------
sim = Simulator(drive)
x = np.arange(-4, 4.01, 0.2) * um
y = np.arange(-4, 4.01, 0.2) * um
z = np.arange(-8, 8.01, 1.0) * um

print(f"power behind the stack / input   {sim.diffracted_power(40 * us)[0]:.3e}")

field = sim.field(40 * us, x, y, z)                              # complex U[z, y, x]
snapshot = sim.intensity(40 * us, x, y, z)                       # |U|^2 at one instant
averaged = sim.intensity(40 * us, x, y, z, exposure=10 * us)     # mean over an exposure
print("field array shape [z, y, x]     ", field.shape)
print("snapshot vs. exposure, max diff ", float(np.abs(snapshot - averaged).max() / averaged.max()))

spot = locate_spot(averaged, x, y, z)
print("spot position (x, y, z) [um]    ", [round(spot[k] / um, 4) for k in ("x", "y", "z")])
print("spot radii (wx, wy) [um]        ", [round(spot[k] / um, 4) for k in ("wx", "wy")])
print(f"spot power / input power         {spot['power']:.3e}")

# --- 3. the AOD plane ---------------------------------------------------------------------
px, py = sim.pupil(40 * us)                                      # shape (1, len(sim.u)) each
print("pupil samples per axis          ", px.shape[1], f"over +-{sim.u[-1] * 1e3:.2f} mm")

# --- 4. write / read a waveform file --------------------------------------------------------
path = drive.save(Path(__file__).with_name("quickstart_drive.npz"))
again = RFDrive.load(path)
print("saved and reloaded              ", path.name, again.n_samples, "samples per channel")
