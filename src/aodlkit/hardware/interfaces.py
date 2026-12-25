"""The small set of methods the calibration needs from real equipment.

These are structural protocols: any object with these methods works, no base class needed.
``examples/my_rig_template.py`` is a starting point for wrapping vendor drivers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..waveform import Waveforms


@runtime_checkable
class AWG(Protocol):
    """Four synchronous RF outputs wired in the order Ax, Bx, Ay, By."""

    def play(self, waveforms: Waveforms) -> None:
        """Load a record and replay it on every trigger until the next call."""


@runtime_checkable
class Camera(Protocol):
    """A bare sensor at the focus of the final lens."""

    pixel_size: float  #: [um]
    full_scale: float  #: counts at saturation
    exposure: float  #: exposure time [us]; settable
    exposure_limits: tuple[float, float]  #: shortest and longest exposure [us]

    def grab(self) -> np.ndarray:
        """Return one frame, indexed ``[row, column]``."""


@runtime_checkable
class Stage(Protocol):
    """One motorised axis."""

    limits: tuple[float, float]  #: safe travel [um]
    position: float  #: current reading [um]

    def move_to(self, position: float) -> None:
        """Move and return once settled."""


@runtime_checkable
class Shutter(Protocol):
    """A fast optical gate (for example an AOM) timed from the AWG trigger."""

    def gate(self, start: float, width: float) -> None:
        """Pass light only from ``start`` to ``start + width`` us after sample 0."""

    def open(self) -> None:
        """Pass light all the time."""


class SaturationError(RuntimeError):
    """The image is saturated even at the shortest exposure."""


@dataclass
class Rig:
    """Everything the calibration drives. Only the first three are required."""

    awg: AWG
    camera: Camera
    z_stage: Stage
    shutter: Shutter | None = None
    #: ``(x, y)`` stages carrying the first and the second AOD pair.
    stage_a: tuple[Stage, Stage] | None = None
    stage_b: tuple[Stage, Stage] | None = None
    shots: int = field(default=0, init=False)  #: frames taken so far

    def move(self, stage: Stage, position: float) -> None:
        """Move a stage, refusing to leave its limits."""
        lo, hi = stage.limits
        if not lo <= position <= hi:
            raise ValueError(f"{position:.0f} um is outside the stage limits {stage.limits}")
        stage.move_to(position)

    def image(self, waveforms: Waveforms, gate: tuple[float, float] | None = None) -> np.ndarray:
        """Play ``waveforms`` and return a background-free image in counts per ms.

        The exposure is adjusted until the brightest pixel uses a good part of the range.
        ``gate`` is ``(start, width)`` on the clock of the waveform path [us].
        """
        self.awg.play(waveforms)
        if self.shutter is not None:
            if gate is None:
                self.shutter.open()
            else:
                self.shutter.gate(gate[0] - waveforms.t0, gate[1])
        elif gate is not None:
            raise ValueError("a gated image needs a shutter")

        cam = self.camera
        lo, hi = cam.exposure_limits
        for _ in range(12):
            frame = np.asarray(cam.grab(), float)
            self.shots += 1
            background = float(np.median(frame[::3, ::3]))
            fill = (float(frame.max()) - background) / (cam.full_scale - background)
            saturated = frame.max() >= cam.full_scale
            if not saturated and (fill > 0.3 or cam.exposure >= hi):
                return (frame - background) / (cam.exposure * 1e-3)
            if saturated and cam.exposure <= lo:
                raise SaturationError("camera saturated at its shortest exposure; add an ND filter")
            factor = 0.1 if saturated else min(0.7 / max(fill, 0.01), 30.0)
            cam.exposure = float(np.clip(cam.exposure * factor, lo, hi))
        raise SaturationError("could not find a usable exposure; is the light level drifting?")


def check_rig(rig: Rig) -> list[str]:
    """Return a list of interface problems. Nothing is moved or played."""
    problems = []
    if not isinstance(rig.awg, AWG):
        problems.append("awg needs play(waveforms)")
    cam = rig.camera
    if not isinstance(cam, Camera):
        problems.append("camera needs pixel_size, full_scale, exposure, exposure_limits and grab()")
    elif not (cam.pixel_size > 0 and cam.exposure_limits[0] < cam.exposure_limits[1]):
        problems.append("camera pixel_size or exposure_limits make no sense")
    if rig.shutter is not None and not isinstance(rig.shutter, Shutter):
        problems.append("shutter needs gate(start, width) and open()")
    stages = {"z_stage": (rig.z_stage,), "stage_a": rig.stage_a, "stage_b": rig.stage_b}
    for name, axes in stages.items():
        if axes is None:
            continue
        if name != "z_stage" and len(axes) != 2:
            problems.append(f"{name} must be an (x, y) pair")
        for stage in axes:
            if not isinstance(stage, Stage):
                problems.append(f"{name} needs limits, position and move_to(position)")
            elif not stage.limits[0] <= stage.position <= stage.limits[1]:
                problems.append(f"{name} reads {stage.position}, outside its limits {stage.limits}")
    return problems
