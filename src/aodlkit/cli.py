"""Command line: ``aodlkit waveform`` and ``aodlkit calibrate``."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

from .calibrate import CalibrationError, auto_calibrate, verify
from .calibration import Calibration
from .config import AODLConfig
from .hardware import Rig, simulated_rig
from .trajectory import PROFILES, line
from .waveform import RangeError, plan


def _load_rig(path: str) -> tuple[Rig, AODLConfig]:
    """Import a user's Python file and call its ``build_rig()``."""
    spec = importlib.util.spec_from_file_location("user_rig", path)
    if spec is None or spec.loader is None or not Path(path).is_file():
        raise ValueError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_rig"):
        raise ValueError(f"{path} must define build_rig() returning (Rig, AODLConfig)")
    return module.build_rig()


def _waveform(args) -> None:
    calibration = Calibration.load(args.calibration) if args.calibration else None
    config = AODLConfig(focal_length=args.focal_length)
    tones = plan(
        line(args.start, args.stop, args.duration, args.profile),
        config,
        calibration,
        array=args.array,
        site_spacing=args.site_spacing,
    )
    for note in tones.warnings:
        print("warning:", note, file=sys.stderr)
    record = tones.render()
    record.save(args.out)
    kind = "fading-Shepard" if tones.fading else "plain chirp"
    print(f"{args.out}: {record.duration:.1f} us at {record.sample_rate:g} MS/s, {kind}")
    if args.plot:
        from .report import plot_plan

        plot_plan(tones, args.plot)


def _calibrate(args) -> None:
    if args.rig:
        rig, config = _load_rig(args.rig)
    else:
        config = AODLConfig.camera_bench()
        rig = simulated_rig(
            config, seed=args.seed, shutter=not args.no_shutter, stages=not args.no_stages
        )
        print(f"simulated bench, seed {args.seed}")
    run = auto_calibrate(rig, config, log=lambda message: print(message, flush=True))
    print("\n" + run.summary())
    run.calibration.save(args.out)
    print(f"\nsaved {args.out}")
    if args.report:
        from .report import plot_calibration

        plot_calibration(run, args.report)
        print(f"saved {args.report}")
    if args.verify:
        print("\nchecking with real waveforms (RMS error, um)")
        for name, cal in (("before", Calibration()), ("after", run.calibration)):
            v = verify(rig, config, cal, run.calibration)
            print(
                f"  {name:<7} grid {v.lateral_rms:7.2f}   focus {v.axial_rms:7.1f}   "
                f"drift out of plane {v.axial_drift_rms:7.2f}   in motion {v.moving_rms:7.2f}",
                flush=True,
            )


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(prog="aodlkit", description=__doc__)
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("waveform", help="RF for a straight 3D move")
    p.add_argument("--start", type=float, nargs=3, default=(0, 0, 0), metavar=("X", "Y", "Z"))
    p.add_argument("--stop", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    p.add_argument("--duration", type=float, required=True, help="us")
    p.add_argument("--profile", choices=sorted(PROFILES), default="minjerk")
    p.add_argument("--focal-length", type=float, default=6500.0, help="um (default 6500)")
    p.add_argument("--array", type=int, default=1, help="sites per side")
    p.add_argument("--site-spacing", type=float, help="um")
    p.add_argument("--calibration", help="JSON from 'aodlkit calibrate'")
    p.add_argument("--out", default="waveform.npz", help=".npz, .csv or .bin")
    p.add_argument("--plot", help="also save a figure of the tones")
    p.set_defaults(run=_waveform)

    p = commands.add_parser("calibrate", help="calibrate a real or simulated AODL")
    p.add_argument("--rig", help="Python file with build_rig(); default is the simulator")
    p.add_argument("--seed", type=int, default=0, help="which simulated bench")
    p.add_argument("--no-shutter", action="store_true", help="simulate a bench with no shutter")
    p.add_argument("--no-stages", action="store_true", help="simulate a bench with no XY stages")
    p.add_argument("--out", default="calibration.json")
    p.add_argument("--report", help="save a figure of every scan")
    p.add_argument("--verify", action="store_true", help="measure tweezers before and after")
    p.set_defaults(run=_calibrate)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (RangeError, CalibrationError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
