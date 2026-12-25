"""Calibrate a bench with unknown misalignments, then check it. Takes about 80 seconds."""

import aodlkit as ak
from aodlkit.calibrate import auto_calibrate, verify
from aodlkit.hardware import simulated_rig
from aodlkit.report import plot_calibration

config = ak.AODLConfig.camera_bench()
rig = simulated_rig(config, seed=4)  # each seed is a differently misaligned bench

run = auto_calibrate(rig, config, log=print)
print(run.summary())
run.calibration.save("calibration.json")
plot_calibration(run, "calibration.png")

for name, calibration in (("before", ak.Calibration()), ("after", run.calibration)):
    check = verify(rig, config, calibration, run.calibration)
    print(f"{name}: RMS position error during a 3D move {check.moving_rms:.2f} um")

# Use it: the same path, corrected for this device.
path = ak.line((0, 0, 0), (300, -100, 2000), 200)
ak.make_waveforms(path, config, run.calibration).save("move_calibrated.npz")
