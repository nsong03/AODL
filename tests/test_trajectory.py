import numpy as np
import pytest

import aodlkit as ak


@pytest.mark.parametrize("name", sorted(ak.PROFILES))
def test_profiles_run_from_zero_to_one_without_backtracking(name):
    s = ak.PROFILES[name](np.linspace(0, 1, 501))
    assert s[0] == pytest.approx(0) and s[-1] == pytest.approx(1)
    assert np.all(np.diff(s) >= -1e-12)


def test_path_holds_its_ends():
    path = ak.line((0, 0, 0), (3, 4, 5), 10)
    assert np.allclose(path([-5, 0]).T, 0)
    assert np.allclose(path([10, 99]).T, (3, 4, 5))


def test_joining_requires_contact():
    a = ak.line((0, 0, 0), (1, 0, 0), 5)
    joined = a + ak.hold((1, 0, 0), 5)
    assert joined.duration == 10 and np.allclose(joined.end, (1, 0, 0))
    with pytest.raises(ValueError, match="do not meet"):
        a + ak.hold((2, 0, 0), 5)


def test_other_constructors():
    path = ak.waypoints([(0, 0, 0), (1, 0, 0), (1, 1, 1)], [10, 20])
    assert np.allclose(path(10)[:, 0], (1, 0, 0)) and path.duration == 30
    turn = ak.helix(5, 8, 2, 100)
    assert np.allclose(np.hypot(*turn(np.linspace(0, 100, 50))[:2]), 5)
    assert np.allclose(turn.end, (5, 0, 8))
    flat = ak.parametric(lambda t: (t, 0, 2.0), 4)
    assert np.allclose(flat.end, (4, 0, 2))
    t = np.linspace(0, 1, 20)
    fit = ak.from_samples(t, np.column_stack([t**2, t, 0 * t]))
    assert np.allclose(fit(0.35)[:, 0], (0.1225, 0.35, 0), atol=1e-6)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: ak.hold((0, 0), 1),
        lambda: ak.hold((0, 0, 0), 0),
        lambda: ak.line((0, 0, 0), (1, 1, 1), 5, "bogus"),
        lambda: ak.from_samples([0, 0], [(0, 0, 0), (1, 1, 1)]),
        lambda: ak.parametric(lambda t: (np.nan, 0, 0), 1)(0),
    ],
)
def test_bad_paths_are_rejected(bad):
    with pytest.raises(ValueError):
        bad()
