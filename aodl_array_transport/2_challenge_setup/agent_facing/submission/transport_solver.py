"""Transport solver -- SKELETON.  This is the one file you submit.

Contract (identical in PROMPT.md and enforced by the environment)
-----------------------------------------------------------------
File name     ``transport_solver.py``
Entry point   ``solve(env) -> None``; called once per instance, in a fresh process.
              Return values are ignored.  Only standard library, ``numpy``, ``scipy``
              and the ``tweezerlab`` package may be imported.

``env`` has exactly three methods.

``env.public_info() -> dict``  (plain JSON types, SI units)
    ``["datasheet"]``  wavelength, focal_length, beam_radius, aperture, sound_speed,
                       center_frequency, passband_flat, passband_stop, full_scale_index,
                       sample_rate, max_sample, channels, geometry, tolerances
    ``["camera"]``     n_x, n_y, pixel_pitch, adc_bits, gain, offset_level, read_noise,
                       full_well, sensitivity, shot_jitter, nd_values, gate_min,
                       gate_max, z_range
    ``["request"]``    kind, n_x, n_y, pitch_x, pitch_y, z_target, waypoints
                       ``[[t, x, y], ...]``, window ``[t_start, t_end]``, min_duration,
                       max_duration
    ``["budget"]``     max_probes, max_exposures, max_gate_time,
                       max_exposures_per_probe, max_probe_duration, wall_clock

``env.probe(waveforms, exposures, nd=0.0, roi=None) -> dict``
    Plays ``waveforms`` on the installed unit and records camera exposures.
    ``waveforms``  dict with exactly the keys ``"Ax", "Bx", "Ay", "By"``; each value a
                   1-D ``float32``/``float64`` numpy array, all of the same length
                   ``N >= 16``; sample ``k`` is applied at ``t = k / sample_rate``;
                   ``|sample| <= max_sample``; duration ``(N - 1) / sample_rate`` at most
                   ``max_probe_duration``.  Samples are transmitted as ``float32``.
    ``exposures``  ``float64`` array of shape ``(n, 3)``, rows ``(z_stage [m],
                   t_start [s], duration [s])``; ``1 <= n <= max_exposures_per_probe``;
                   ``|z_stage| <= z_range``; ``0 <= t_start <= 2 * max_probe_duration``;
                   ``gate_min <= duration <= gate_max``.
    ``nd``         one of ``nd_values``.
    ``roi``        ``None`` or ``(ix0, iy0, nx, ny)`` in pixels.
    Returns ``{"images": uint16 (n, ny, nx) indexed [exposure, row (y), column (x)],
    "x": float64 (nx,), "y": float64 (ny,)`` (camera coordinates of the pixel centres
    [m]), ``"saturated": bool (n,), "remaining": {"probes", "exposures", "gate_time"}}``.

``env.submit(waveforms) -> None``
    Hands in the final waveforms: same format, duration within ``[min_duration,
    max_duration]`` of the request.  Accepted once; ends the session.

A refused request raises ``tweezerlab.boundary.RemoteError`` (``.kind`` is ``"contract"``
or ``"budget"``) and changes nothing.  A session that ends without accepted final
waveforms, or that exceeds ``wall_clock`` seconds, scores zero for that instance.

Frames: request coordinates are measured from the optical axis (the focus produced when
all four channels are driven at exactly ``center_frequency``) and from the focal plane of
the objective (``z > 0`` toward the objective); ``t = 0`` is the first sample of the
waveforms.  Camera coordinates and the focus-stage setting are offset from those by
unknown constants.

THE ONE RULE: everything you learn about the installed unit, you learn from camera
frames returned by ``env.probe``.

As shipped, this skeleton runs end to end and hands in a placeholder (a single weak focus
on the axis), which scores close to zero.
"""

from __future__ import annotations

import numpy as np

CHANNELS = ("Ax", "Bx", "Ay", "By")


# --------------------------------------------------------------------------- helpers
def sample_times(sample_rate: float, duration: float) -> np.ndarray:
    """Times ``k / sample_rate`` of the samples of a waveform lasting ``duration`` [s]."""
    return np.arange(int(np.floor(duration * sample_rate)) + 1, dtype=np.float64) / sample_rate


def smooth_step(q: np.ndarray) -> np.ndarray:
    """``s(q) = 10 q^3 - 15 q^4 + 6 q^5`` on [0, 1], 0 below and 1 above."""
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    return q**3 * (10.0 + q * (-15.0 + 6.0 * q))


def target_center(request: dict, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Target position ``(x_c, y_c)`` of the array centre at times ``t`` [m]."""
    t = np.asarray(t, dtype=np.float64)
    points = request["waypoints"]
    x = np.full(t.shape, points[0][1])
    y = np.full(t.shape, points[0][2])
    for (t0, x0, y0), (t1, x1, y1) in zip(points[:-1], points[1:]):
        s = smooth_step((t - t0) / (t1 - t0))
        x = x + (x1 - x0) * s
        y = y + (y1 - y0) * s
    return x, y


def site_offsets(request: dict) -> tuple[np.ndarray, np.ndarray]:
    """Offsets of the columns (x) and rows (y) from the array centre [m]."""
    ox = (np.arange(request["n_x"]) - 0.5 * (request["n_x"] - 1)) * request["pitch_x"]
    oy = (np.arange(request["n_y"]) - 0.5 * (request["n_y"] - 1)) * request["pitch_y"]
    return ox, oy


def clip_to_full_scale(waveforms: dict, max_sample: float) -> dict:
    """Return the waveforms as ``float32`` with every sample inside full scale."""
    return {
        name: np.clip(np.asarray(waveforms[name], dtype=np.float64), -max_sample, max_sample).astype(np.float32)
        for name in CHANNELS
    }


# --------------------------------------------------------------------------- solver
def solve(env) -> None:
    info = env.public_info()
    sheet = info["datasheet"]
    request = info["request"]

    # ===== COMPLETE ME (1/3) =====================================================
    # Characterise the installed unit.  The datasheet gives nominal values and
    # tolerances; the unit in front of you differs from it within those tolerances.
    # Use env.probe(...) to play waveforms of your choice and look at the focal region
    # with the camera, within the budgets of info["budget"].
    unit = {}
    # ===== END COMPLETE ME (1/3) =================================================

    # ===== COMPLETE ME (2/3) =====================================================
    # Compute the four RF waveforms that make the requested array follow the requested
    # path on this unit: n_x by n_y tweezers at the requested pitch, centre on
    # target_center(request, t), every tweezer at z = request["z_target"], for the whole
    # graded window request["window"].
    duration = request["min_duration"]
    t = sample_times(sheet["sample_rate"], duration)
    placeholder = 0.1 * np.cos(2.0 * np.pi * sheet["center_frequency"] * t)
    waveforms = {name: placeholder for name in CHANNELS}
    # ===== END COMPLETE ME (2/3) =================================================

    # ===== COMPLETE ME (3/3) =====================================================
    # Optionally verify the result on the unit with further probes and refine it, then
    # hand it in.  env.submit must be called exactly once with valid waveforms.
    env.submit(clip_to_full_scale(waveforms, sheet["max_sample"]))
    # ===== END COMPLETE ME (3/3) =================================================
