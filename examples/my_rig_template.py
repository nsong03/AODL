"""Connect the calibration to your own equipment.

Fill in the marked lines with calls to your drivers, then run

    aodlkit calibrate --rig my_rig.py --verify --report calibration.png

Nothing here has been run against real instruments. Test each class by itself, at low RF and
laser power, before starting a calibration. Units are um and us throughout.
"""

import aodlkit as ak
from aodlkit.hardware import Rig


class MyAWG:
    """Four outputs, wired Ax, Bx, Ay, By, clocked at AODLConfig.sample_rate."""

    def play(self, waveforms):
        # waveforms.to_int16() has shape (samples, 4) and a full scale of +/-32767.
        raise NotImplementedError("load the samples; replay once per trigger; 0 V in between")


class MyCamera:
    pixel_size = 3.45  # um
    full_scale = 1023  # counts at saturation
    exposure_limits = (40.0, 500_000.0)  # us

    def __init__(self):
        self._exposure = 1000.0

    @property
    def exposure(self):
        return self._exposure

    @exposure.setter
    def exposure(self, microseconds):
        self._exposure = microseconds
        raise NotImplementedError("set the exposure on the camera")

    def grab(self):
        raise NotImplementedError("return one new frame as a 2D numpy array")


class MyStage:
    """One axis. `limits` are enforced before every move: set them to what is safe."""

    def __init__(self, serial_number, limits):
        self.serial_number, self.limits = serial_number, limits

    @property
    def position(self):
        raise NotImplementedError("return the reading in um")

    def move_to(self, position):
        raise NotImplementedError("move, and return only once the stage has settled")


class MyShutter:
    """An AOM gated by a delay generator that shares the AWG trigger."""

    def gate(self, start, width):
        raise NotImplementedError("open `start` us after sample 0, for `width` us")

    def open(self):
        raise NotImplementedError("leave the light on")


def build_rig():
    """Called by `aodlkit calibrate --rig`."""
    config = ak.AODLConfig.camera_bench(focal_length=100_000.0, sample_rate=625.0)
    rig = Rig(
        awg=MyAWG(),
        camera=MyCamera(),
        z_stage=MyStage("z", limits=(-20_000, 20_000)),
        # Optional equipment. Remove a line if you do not have it.
        shutter=MyShutter(),
        stage_a=(MyStage("ax", (-6000, 6000)), MyStage("ay", (-6000, 6000))),
        stage_b=(MyStage("bx", (-6000, 6000)), MyStage("by", (-6000, 6000))),
    )
    return rig, config
