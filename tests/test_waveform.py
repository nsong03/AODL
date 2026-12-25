import json

import numpy as np
import pytest
from aodl_waveform import aodl_waveform

import aodlkit as ak
from aodlkit.config import SIGN
from aodlkit.optics import Microscope


def test_paper_numbers():
    c = ak.AODLConfig()
    assert c.lateral_scale == pytest.approx(8.08)
    assert c.waist == pytest.approx(1.10, abs=0.01)
    assert c.rayleigh_range == pytest.approx(4.70, abs=0.03)
    assert c.fill_time == pytest.approx(11.54, abs=0.01)


def lens(plan, t, dt=0.01):
    """Position (x, y, zx, zy) implied by the first audible tone of each channel."""
    c, r = plan.config, np.array(plan.calibration.velocity_ratio)
    f, rate = np.empty(4), np.empty(4)
    for ch in range(4):
        slots = plan.slots(ch)
        loud = max(slots, key=lambda s: plan.amplitude(ch, s, t))
        lo, mid, hi = plan.frequency(ch, loud, np.array([t - dt, t, t + dt]))
        # Remove the ladder rung, which A and B share.
        f[ch] = mid - c.f_center - r[ch] * (loud + plan.offsets[ch]) * plan.spacing
        rate[ch] = (hi - lo) / (2 * dt)
    k = c.lateral_scale / r
    x, y = (k[1] * f[1] - k[0] * f[0], k[3] * f[3] - k[2] * f[2])
    zx, zy = ((k[a] ** 2 * rate[a] + k[a + 1] ** 2 * rate[a + 1]) / c.wavelength for a in (0, 2))
    return np.array([x, y, zx, zy])


@pytest.mark.parametrize("ratio", [(1, 1, 1, 1), (1.01, 0.98, 0.99, 1.03)])
def test_tones_encode_the_path(ratio):
    """Table I of the paper, generalised to unequal effective sound speeds."""
    path = ak.line((-20, 10, 0), (25, -15, 9), 200)
    plan = ak.plan(path, calibration=ak.Calibration(velocity_ratio=ratio), fading=True)
    for t in (30.0, 77.0, 120.0, 190.0):
        x, y, z = path(t)[:, 0]
        assert np.allclose(lens(plan, t), (x, y, z, z), atol=2e-3)


def test_axial_chirp_has_no_sideways_component():
    """K f' must match between A and B, or a focusing tweezer drifts sideways."""
    ratio = (1.0, 0.98, 1.0, 1.02)
    plan = ak.plan(ak.hold((0, 0, 5), 50), calibration=ak.Calibration(velocity_ratio=ratio))
    rate = [np.ptp(plan.frequency(c, plan.slots(c)[0], np.array([10, 20.0]))) for c in range(4)]
    assert rate[1] / ratio[1] == pytest.approx(rate[0] / ratio[0])
    assert rate[3] / ratio[3] == pytest.approx(rate[2] / ratio[2])


@pytest.mark.parametrize("array", [1, 2, 3, 4])
@pytest.mark.parametrize("taper", ["linear", "minjerk"])
def test_fades_conserve_power_and_stay_in_band(array, taper):
    path = ak.hold((0, 0, 6), 400)
    plan = ak.plan(
        path, array=array, site_spacing=20 if array > 1 else None, fading=True, taper=taper
    )
    t = np.linspace(0, 400, 2000)
    for a, b in ((0, 1), (2, 3)):
        power_a = sum(plan.amplitude(a, s, t) ** 2 for s in plan.slots(a))
        if array == 1:
            both = sum(
                (plan.amplitude(a, s, t) * plan.amplitude(b, s, t)) ** 2 for s in plan.slots(a)
            )
            assert np.allclose(both, 1)
        else:
            assert np.allclose(power_a, 1)
            count = sum(plan.amplitude(b, s, t) for s in plan.slots(b))
            assert count.min() == array and count.max() == array + 1
    lo, hi = plan.config.band
    for ch in range(4):
        for s in plan.slots(ch):
            f = plan.frequency(ch, s, t)[plan.amplitude(ch, s, t) > 1e-6]
            assert f.size == 0 or (f.min() >= lo - 1e-6 and f.max() <= hi + 1e-6)


def test_every_array_site_exists_throughout_a_fade():
    plan = ak.plan(ak.hold((0, 0, 6), 300), array=4, site_spacing=20, fading=True)
    for t in np.linspace(0, 300, 200):
        a = [s for s in plan.slots(0) if plan.amplitude(0, s, t) > 1e-6]
        b = {s for s in plan.slots(1) if plan.amplitude(1, s, t) > 0}
        shift = plan.offsets[1] - plan.offsets[0]
        sites = [{round(2 * (sb - sa + shift)) for sb in b} for sa in a]
        assert all({-3, -1, 1, 3} <= s for s in sites)


def test_fading_is_used_only_when_needed():
    assert not ak.plan(ak.line((0, 0, 0), (10, 0, 2), 60)).fading
    assert ak.plan(ak.hold((0, 0, 10), 1000)).fading


def test_impossible_requests_explain_themselves():
    with pytest.raises(ak.RangeError, match="band"):
        ak.plan(ak.line((0, 0, 0), (200, 0, 0), 60))
    with pytest.raises(ak.RangeError, match="without fading"):
        ak.plan(ak.hold((0, 0, 10), 1000), fading=False)
    with pytest.raises(ValueError, match="site_spacing"):
        ak.plan(ak.hold((0, 0, 0), 10), array=3)
    assert "fill time" in " ".join(ak.plan(ak.hold((0, 0, 60), 100)).warnings)


def test_pauses_in_the_plane_avoid_fades():
    path = ak.waypoints([(0, 0, 0), (0, 0, 8), (0, 0, 0), (9, 0, 0)], [150, 150, 100])
    plan = ak.plan(path, fading=True)
    assert not plan.warnings
    for t in (0.0, 310.0, 399.0):
        for ch in range(4):
            levels = [float(plan.amplitude(ch, s, t)) for s in plan.slots(ch)]
            assert max(levels) == 1 and sum(levels) == pytest.approx(1, abs=1e-6)


def test_delay_only_shifts_the_drive():
    path = ak.line((0, 0, 0), (10, 5, 0), 60)
    shift = 80  # samples
    base = ak.plan(path).render()
    late = ak.plan(path, calibration=ak.Calibration(delay=(0, shift / 625, 0, 0))).render()
    start = round((base.t0 - late.t0) * 625)
    n = 30_000
    assert np.allclose(
        late.samples[1, start - shift + 200 : start - shift + 200 + n],
        base.samples[1, 200 : 200 + n],
        atol=2e-2,
    )
    assert np.allclose(late.samples[0, start : start + n], base.samples[0, :n], atol=2e-2)


def test_gain_flattens_the_drive():
    cal = ak.Calibration(gain_freq=(90, 110), gain=((0.5, 1.0),) + ((1.0, 1.0),) * 3)
    assert cal.gain_at(0, 100.0) == pytest.approx(0.75) and cal.gain_at(1, 95.0) == 1
    w = ak.plan(ak.line((60, 0, 0), (-60, 0, 0), 60), calibration=cal).render()
    early, late = np.abs(w.samples[0, :3000]).max(), np.abs(w.samples[0, -3000:]).max()
    f_early = 100 - 60 / (2 * 8.08)
    assert SIGN[0] == -1 and early / late == pytest.approx(
        cal.gain_at(0, f_early) / cal.gain_at(0, 200 - f_early), rel=0.01
    )


@pytest.mark.parametrize("array", [1, 3, 4])
def test_standalone_file_matches_the_package(array):
    path = ak.line((-5, 3, 0), (8, -6, 7), 80)
    cal = ak.Calibration(delay=(0.1, -0.2, 0.3, 0.05), velocity_ratio=(1.0, 0.98, 1.01, 0.99))
    spacing = 9.0 if array == 1 else 3.0
    options = (
        {"tone_spacing": spacing}
        if array == 1
        else {"array": array, "site_spacing": spacing * ak.AODLConfig().lateral_scale}
    )
    ours = ak.plan(
        path, calibration=cal, fading=True, flatten=False, ladder_offset=-0.25, **options
    ).render()
    rf, t0 = aodl_waveform(
        path,
        80,
        array=array,
        tone_spacing=spacing,
        delay=cal.delay,
        velocity_ratio=cal.velocity_ratio,
    )
    assert t0 == pytest.approx(ours.t0) and rf.shape == ours.samples.shape
    assert np.abs(rf - ours.samples).max() < 2e-3


def test_files_round_trip(tmp_path):
    w = ak.make_waveforms(ak.line((0, 0, 0), (5, 0, 0), 5))
    back = ak.Waveforms.load(w.save(tmp_path / "w.npz"))
    assert np.array_equal(back.samples, w.samples) and back.t0 == w.t0 and back.meta == w.meta
    raw = np.fromfile(w.save(tmp_path / "w.bin"), "<i2").reshape(-1, 4)
    assert np.abs(raw.T / 32767 - w.samples).max() < 1e-4
    side = json.loads((tmp_path / "w.json").read_text())
    assert side["channels"] == ["Ax", "Bx", "Ay", "By"]
    table = np.loadtxt(w.save(tmp_path / "w.csv"), delimiter=",", skiprows=1)
    assert np.allclose(table[:, 1:], w.samples.T, atol=1e-6)
    assert np.allclose(table[:, 0], w.time, atol=1e-5)
    with pytest.raises(ValueError):
        w.save(tmp_path / "w.wav")


def test_calibration_file_round_trip(tmp_path):
    cal = ak.Calibration(
        delay=(1, 2, 3, 4), gain_freq=(90, 110), gain=((1.0, 0.9),) * 4, stage_a=(1.0, 2.0)
    )
    assert ak.Calibration.load(cal.save(tmp_path / "c.json")) == cal
    (tmp_path / "bad.json").write_text("{}")
    with pytest.raises(ValueError, match="not an"):
        ak.Calibration.load(tmp_path / "bad.json")


def test_changing_the_lens_keeps_only_relative_scale():
    cal = ak.Calibration(velocity_ratio=(1.02, 1.00, 1.02, 1.04)).for_new_lens()
    assert np.mean(cal.velocity_ratio) == pytest.approx(1)
    assert cal.dilation[0] == pytest.approx(1.00 / 1.02)


def test_from_tones_matches_from_frequencies():
    def rise(t):
        return 100 + 0.02 * np.asarray(t, float)

    tones = [[ak.Tone(rise)], [ak.Tone(101.0)], [ak.Tone(100.0)], [ak.Tone(100.0)]]
    one = ak.from_tones(tones, 40)
    other = ak.from_frequencies(lambda t: (rise(t), 101, 100, 100), 40)
    assert one.t0 == other.t0
    assert one.samples.shape == other.samples.shape
    # The phase origins differ, so compare the light.
    config = ak.AODLConfig()
    t, u = np.linspace(0, 40, 5), np.linspace(0, 10, 21)
    seen = [Microscope(rf, config).line(0, t, u) for rf in (one, other)]
    assert np.allclose(*seen, atol=2e-3)


def test_from_tones_reports_the_level_of_one_tone():
    quiet = [ak.Tone(100.0)]
    pair = [ak.Tone(99.0, 1.0, 0.0), ak.Tone(101.0, lambda t: 0.5 + 0 * t, 0.25)]
    rf = ak.from_tones([quiet, pair, quiet, quiet], 30)
    assert np.abs(rf.samples).max() == pytest.approx(1)
    light = Microscope(rf, ak.AODLConfig(), average=2.0).line(0, 15, [-8.08, 8.08])[0]
    assert light == pytest.approx([1.0, 0.25], abs=0.01)
    with pytest.raises(ValueError, match="Ax, Bx"):
        ak.from_tones([quiet, quiet], 10)
