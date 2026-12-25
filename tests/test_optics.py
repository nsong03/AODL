import numpy as np
import pytest

import aodlkit as ak
from aodlkit import limits
from aodlkit.optics import Microscope

CONFIG = ak.AODLConfig()


def ease(t, duration):
    u = np.clip(t / duration, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


def test_track_finds_a_tweezer_moving_in_3d():
    path = ak.line((0, 0, 0), (10, -5, 20), 80)
    t = np.linspace(0, 80, 9)
    seen = Microscope(ak.make_waveforms(path, CONFIG), CONFIG).track(t, path(t))
    assert np.abs(seen.position - path(t)[:2]).max() < 0.03
    assert np.abs(seen.focus - path(t)[2]).max() < 0.1
    assert seen.depth.min() > 0.99


def test_one_deflector_per_axis_is_astigmatic_and_a_pair_is_not():
    duration, distance = 60, 40

    def x(t):
        return distance * (ease(t, duration) - 0.5)

    def curves(t):
        return 100, 100 + x(t) / CONFIG.lateral_scale, 100, 100

    t = np.linspace(0, duration, 13)
    near = np.stack([x(t), 0 * t, 0 * t])
    lone = Microscope(ak.from_frequencies(curves, duration, CONFIG), CONFIG).track(t, near)
    # A lone deflector focuses at (F/v) dx/dt on the axis that moves.
    speed = 1.875 * distance / duration
    expected = CONFIG.focal_length / CONFIG.sound_speed * speed
    assert np.abs(lone.astigmatism).max() == pytest.approx(expected, rel=0.03)

    path = ak.line((-distance / 2, 0, 0), (distance / 2, 0, 0), duration)
    pair = Microscope(ak.make_waveforms(path, CONFIG), CONFIG).track(t, near)
    assert np.abs(pair.astigmatism).max() < 0.05


def test_from_frequencies_needs_four_curves():
    with pytest.raises(ValueError, match="four"):
        ak.from_frequencies(lambda t: (100, 100), 10)


def test_array_sites_stay_steady_through_handovers():
    z, spacing = 3.0, 20.0
    path = ak.hold((0, 0, z), 140)
    plan = ak.plan(path, CONFIG, array=4, site_spacing=spacing, fading=True, eta=0.5)
    scope = Microscope(plan.render(), CONFIG, average=1.2)
    t = np.linspace(0, 140, 70)
    for site in (-30.0, 10.0):
        depth = scope.line(0, t, [site], z)[:, 0]
        assert np.ptp(depth) / depth.mean() < 0.01  # an abrupt B gate gives 3%


def test_limits_match_the_planner():
    # The tallest hold the formula allows must plan without a warning, and 10% more must not.
    options = {"array": 4, "site_spacing": 15, "eta": 0.5}
    top = limits.sustained_height(CONFIG, **options)
    for factor, warns in ((0.99, False), (1.1, True)):
        plan = ak.plan(ak.hold((0, 0, factor * top), 300), CONFIG, fading=True, **options)
        assert any("fades last" in w for w in plan.warnings) is warns

    side = limits.sites_per_side(CONFIG, 10, z=2, eta=0.5)
    ak.plan(ak.hold((0, 0, 2), 300), CONFIG, array=side, site_spacing=10, eta=0.5, fading=True)
    with pytest.raises(ak.RangeError):
        ak.plan(
            ak.hold((0, 0, 2), 300), CONFIG, array=side + 1, site_spacing=10, eta=0.5, fading=True
        )
    assert limits.hold_time(CONFIG, 34) == pytest.approx(95, abs=1)
