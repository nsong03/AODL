"""Calibration must find hidden errors from images alone."""

import numpy as np
import pytest
from conftest import SENSOR

from aodlkit import Calibration
from aodlkit.calibrate import (
    CalibrationError,
    auto_calibrate,
    find_focus,
    measure_timing,
    scan_tones,
    verify,
)
from aodlkit.calibrate.analysis import find_spot
from aodlkit.hardware import HiddenErrors, simulated_rig


@pytest.fixture(scope="module")
def full(bench):
    errors = HiddenErrors.random(11)
    rig = simulated_rig(bench, errors, seed=11, sensor=SENSOR)
    return rig, errors, auto_calibrate(rig, bench)


def test_recovers_every_hidden_error(bench, full):
    _, errors, run = full
    cal = run.calibration
    assert np.allclose(cal.stage_a, np.negative(errors.offset_a), atol=40)
    assert np.allclose(cal.stage_b, np.negative(errors.offset_b), atol=40)
    truth = errors.equivalent_delay(bench, cal.stage_a, cal.stage_b)
    assert np.allclose(cal.delay, truth, atol=0.03)
    assert np.allclose(cal.velocity_ratio, errors.equivalent_velocity_ratio(), rtol=2e-4)
    assert cal.focus_z == pytest.approx(errors.focus_z, abs=30)
    assert np.arctan2(*cal.camera_axes[0][::-1]) == pytest.approx(errors.camera_angle, abs=1e-3)
    assert "Ax" in run.summary() and run.shots < 1000


def test_gain_flattens_the_measured_response(bench, full):
    _, errors, run = full
    f = np.array(run.calibration.gain_freq)
    x = (f - bench.f_center) / (bench.bandwidth / 2)
    for ch in range(4):
        flat = np.array(run.calibration.gain[ch]) ** 2 * (1 - errors.rolloff[ch] * x**2)
        assert np.ptp(flat) / flat.mean() < 0.05


def test_calibration_improves_real_tweezers(bench, full):
    rig, _, run = full
    before = verify(rig, bench, Calibration(), run.calibration)
    after = verify(rig, bench, run.calibration)
    assert after.lateral_rms < 0.3 and after.lateral_rms < before.lateral_rms / 5
    assert after.axial_drift_rms < 1.0 and after.axial_drift_rms < before.axial_drift_rms / 5
    assert after.moving_rms < 1.0 and after.moving_rms < before.moving_rms / 5
    assert after.axial_rms < 0.02 * bench.rayleigh_range


def test_only_a_camera_and_a_z_stage(bench):
    errors = HiddenErrors.random(5)
    rig = simulated_rig(bench, errors, seed=5, shutter=False, stages=False, sensor=SENSOR)
    cal = auto_calibrate(rig, bench).calibration
    assert not cal.common_delay_known and cal.stage_a is None
    miss = np.subtract(cal.delay, errors.equivalent_delay(bench))
    assert np.ptp(miss) < 0.06  # correct up to a delay shared by all channels
    assert np.allclose(cal.velocity_ratio, errors.equivalent_velocity_ratio(), rtol=2e-4)


class _Swapped:
    """An AWG with two of its cables exchanged."""

    def __init__(self, awg, order):
        self.awg, self.order = awg, order

    def play(self, waveforms):
        from dataclasses import replace

        self.awg.play(replace(waveforms, samples=waveforms.samples[list(self.order)]))


def test_miswired_channels_are_reported(bench):
    rig = simulated_rig(bench, HiddenErrors(), sensor=SENSOR)
    rig.awg = _Swapped(rig.awg, (0, 2, 1, 3))
    with pytest.raises(CalibrationError, match="RF wiring"):
        scan_tones(rig, bench, points=3)


def test_failures_are_reported(bench):
    rig = simulated_rig(bench, HiddenErrors(), sensor=(200, 200))
    rig.camera.brightness = 1e-9
    with pytest.raises(CalibrationError, match="no tweezer"):
        find_focus(rig, bench)
    rig = simulated_rig(bench, HiddenErrors(delay=(4, -4, 0, 0)), sensor=(300, 300))
    spot = find_focus(rig, bench).spot
    with pytest.raises(CalibrationError, match="outside the scan"):
        measure_timing(rig, bench, spot)


def test_spot_finder_is_unbiased():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[:200, :240]
    clean = 500 * np.exp(-2 * ((x - 91.3) / 7) ** 2 - 2 * ((y - 120.7) / 11) ** 2)
    spot = find_spot(clean + rng.normal(0, 2, clean.shape))
    assert (spot.column, spot.row) == pytest.approx((91.3, 120.7), abs=0.03)
    assert spot.radius == pytest.approx((7, 11), rel=0.02)
