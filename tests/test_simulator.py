"""The optics engine sees only sampled RF, so these check the waveforms independently."""

import numpy as np
import pytest
from conftest import centroid
from scipy.ndimage import maximum_filter

import aodlkit as ak
from aodlkit.hardware import HiddenErrors, SaturationError, check_rig, simulated_rig


@pytest.mark.parametrize("fading", [False, True])
def test_tweezer_follows_a_3d_path(bench, fading):
    rig = simulated_rig(bench, HiddenErrors(), noise=False, sensor=(400, 400))
    path = ak.line((-100, 80, 0), (150, -60, 2500), 200)
    record = ak.make_waveforms(path, bench, fading=fading)
    for t in (0.0, 60.0, 100.0, 140.0, 200.0):
        x, y, z = path(t)[:, 0]
        rig.z_stage.move_to(z)
        image = rig.image(record, (t - 0.1, 0.2))
        assert np.allclose(centroid(image) * 3.45, (x, y), atol=1.0)


def test_tweezer_focuses_at_the_commanded_height(bench):
    rig = simulated_rig(bench, HiddenErrors(), noise=False, sensor=(300, 300))
    record = ak.make_waveforms(ak.hold((0, 0, 3000), 100), bench)
    heights = np.array([1500, 2250, 3000, 3750, 4500.0])
    peak = []
    for z in heights:
        rig.z_stage.move_to(z)
        peak.append(rig.image(record, (50, 0.5)).max())
    assert np.argmax(peak) == 2 and peak[1] == pytest.approx(peak[3], rel=0.05)


def test_opposite_chirps_cancel_the_lens_of_a_fast_move(bench):
    """One AOD alone defocuses by F x' / v while it moves; a pair does not."""
    rig = simulated_rig(bench, HiddenErrors(), noise=False, sensor=(300, 300))
    path = ak.line((-300, 0, 0), (300, 0, 0), 40, "linear")
    moving = rig.image(ak.make_waveforms(path, bench), (20 - 0.01, 0.02))
    still = rig.image(ak.make_waveforms(ak.hold((0, 0, 0), 40), bench), (20 - 0.01, 0.02))
    assert moving.max() == pytest.approx(still.max(), rel=0.02)


@pytest.mark.parametrize("array", [2, 3])
def test_array_sites(bench, array):
    rig = simulated_rig(bench, HiddenErrors(), noise=False, sensor=(500, 500))
    record = ak.make_waveforms(ak.hold((0, 0, 0), 60), bench, array=array, site_spacing=250)
    image = rig.image(record, (10, 3.0))
    peaks = np.argwhere((image == maximum_filter(image, 25)) & (image > 0.3 * image.max()))
    where = np.sort(np.unique(np.round((peaks[:, 1] - 250) * 3.45 / 250 * 2)))
    assert len(peaks) == array**2
    assert np.array_equal(where, np.arange(-(array - 1), array, 2))


def trap_depth(rig, z, times, average=0.25):
    """Focal intensity straight from the pupil field, averaged over tone beats."""
    camera_bench = rig.camera._bench
    c = camera_bench.config
    out = []
    for t0 in times:
        t = t0 + average * (np.arange(64) + 0.5) / 64
        depth = 1.0
        for axis in (0, 1):
            q, field = camera_bench.pupil(axis, t)
            lens = np.exp(1j * np.pi * z * q**2 / (c.wavelength * c.focal_length**2))
            depth = depth * np.abs((field * lens).sum(axis=1)) ** 2
        out.append(depth.mean())
    return np.array(out)


def test_depth_model_and_flattening(bench):
    """The predicted fade dip matches diffraction, and `flatten` removes most of it."""
    rig = simulated_rig(bench, HiddenErrors(), noise=False)
    path, times = ak.hold((0, 0, 3000), 120), np.arange(0, 120, 2.0)
    ripple = {}
    for flatten in (False, True):
        plan = ak.plan(path, bench, fading=True, taper="minjerk", flatten=flatten)
        record = plan.render()
        rig.awg.play(record)
        # spacing is 16 MHz here, so the beats repeat within the 0.25 us average
        depth = trap_depth(rig, 3000, times - record.t0)
        ripple[flatten] = np.ptp(depth) / depth.mean()
        if not flatten:
            predicted = plan.predicted_depth(times + 0.125)
            assert np.allclose(depth / depth.max(), predicted, atol=3e-3)
    assert ripple[False] > 0.015 and ripple[True] < 0.003


def test_known_errors_are_cancelled_by_their_calibration(bench):
    errors = HiddenErrors(
        delay=(0.9, -0.7, 0.3, -1.1),
        magnification=(1.025, 0.98),
        offset_a=(300, -200),
        offset_b=(-250, 150),
        sound_speed=1.006,
        focal_length=0.995,
    )
    rig = simulated_rig(bench, errors, noise=False, sensor=(400, 400))
    cal = ak.Calibration(
        delay=errors.equivalent_delay(bench), velocity_ratio=errors.equivalent_velocity_ratio()
    )
    path = ak.line((-100, 50, 0), (150, -100, 3000), 300)
    worst = {}
    for name, used in (("raw", None), ("calibrated", cal)):
        record = ak.make_waveforms(path, bench, used, fading=True)
        miss = []
        for t in np.linspace(0, 300, 7):
            x, y, z = path(t)[:, 0]
            rig.z_stage.move_to(z)
            miss.append(np.hypot(*(centroid(rig.image(record, (t - 0.1, 0.2))) * 3.45 - (x, y))))
        worst[name] = max(miss)
    assert worst["raw"] > 10 and worst["calibrated"] < 1.0


def test_rig_guards(bench):
    rig = simulated_rig(bench, HiddenErrors(), sensor=(200, 200))
    assert check_rig(rig) == []
    with pytest.raises(ValueError, match="limits"):
        rig.move(rig.z_stage, 1e6)
    rig.camera.brightness = 1e6
    with pytest.raises(SaturationError):
        rig.image(ak.make_waveforms(ak.hold((0, 0, 0), 20), bench))
    rig.camera = object()
    assert "camera" in check_rig(rig)[0]
