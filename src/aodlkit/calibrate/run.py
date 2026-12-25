"""Run every calibration step in the order that keeps them independent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..calibration import Calibration
from ..config import CHANNELS, AODLConfig
from ..hardware.interfaces import Rig, check_rig
from .steps import (
    ApertureScan,
    CalibrationError,
    FocusResult,
    TimingResult,
    ToneScan,
    center_apertures,
    find_focus,
    measure_timing,
    scan_tones,
)


@dataclass(frozen=True)
class CalibrationRun:
    """The calibration, with the raw data behind it."""

    config: AODLConfig
    calibration: Calibration
    focus: FocusResult
    apertures: list[ApertureScan]
    tones: ToneScan
    timing: TimingResult
    shots: int

    def summary(self) -> str:
        """Readable table of results."""
        cal = self.calibration
        rows = [f"{'channel':<9}{'delay [ns]':>16}{'velocity ratio':>22}"]
        for ch, name in enumerate(CHANNELS):
            delay = f"{1e3 * cal.delay[ch]:.0f} +/- {1e3 * cal.delay_sigma[ch]:.0f}"
            ratio = f"{cal.velocity_ratio[ch]:.5f} +/- {cal.velocity_ratio_sigma[ch]:.5f}"
            rows.append(f"{name:<9}{delay:>16}{ratio:>22}")
        for axis, name in enumerate("xy"):
            half = 0.5 * self.config.bandwidth * cal.dilation[axis]
            f0 = self.config.f_center
            rows.append(
                f"{name}: B range / A range = {cal.dilation[axis]:.4f} "
                f"(A {self.config.band[0]:g}-{self.config.band[1]:g} MHz, "
                f"B {f0 - half:.2f}-{f0 + half:.2f} MHz)"
            )
        for name, stage in (("A", cal.stage_a), ("B", cal.stage_b)):
            if stage is not None:
                rows.append(f"pair {name} centred at x = {stage[0]:.0f}, y = {stage[1]:.0f} um")
        rows.append(f"camera focus at z = {cal.focus_z:.0f} um; {self.shots} frames taken")
        if not cal.common_delay_known:
            rows.append("no shutter: the delay common to all four channels was not measured")
        return "\n".join(rows)


def auto_calibrate(
    rig: Rig, config: AODLConfig | None = None, log: Callable[[str], None] | None = None
) -> CalibrationRun:
    """Calibrate an AODL without human input.

    The order matters. Focus comes first so that the spot is sharp. Crystals are centred
    before timing because moving a crystal along its sound axis changes its delay.
    """
    config = config or AODLConfig.camera_bench()
    say = log or (lambda message: None)
    problems = check_rig(rig)
    if problems:
        raise CalibrationError("the rig is not ready: " + "; ".join(problems))
    first_shot = rig.shots

    say("1/4 focus: scanning the camera along z")
    focus = find_focus(rig, config)
    rig.move(rig.z_stage, focus.z0)

    if rig.stage_a is None and rig.stage_b is None:
        say("2/4 apertures: skipped, no XY stages")
    else:
        say("2/4 apertures: carrying each AOD pair across the beam")
    apertures = center_apertures(rig, config, focus.spot)

    say("3/4 frequency scale: stepping each channel across the band")
    tones = scan_tones(rig, config)

    say("4/4 timing: colliding pulses of sound")
    timing = measure_timing(rig, config, focus.spot)

    def reading(stages):
        return None if stages is None else (float(stages[0].position), float(stages[1].position))

    calibration = Calibration(
        delay=timing.delay,
        delay_sigma=timing.sigma,
        common_delay_known=timing.common_known,
        velocity_ratio=tones.velocity_ratio,
        velocity_ratio_sigma=tones.velocity_ratio_sigma,
        gain_freq=tones.gain_freq,
        gain=tones.gain,
        camera_origin=tones.origin,
        camera_axes=tones.axes,
        focus_z=focus.z0,
        stage_a=reading(rig.stage_a),
        stage_b=reading(rig.stage_b),
    )
    return CalibrationRun(
        config, calibration, focus, apertures, tones, timing, rig.shots - first_shot
    )
