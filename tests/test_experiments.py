"""The claims the experiments rest on, checked quickly without the notebooks."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def recipes():
    import sys
    from pathlib import Path

    folder = str(Path(__file__).parents[1] / "experiments")
    sys.path.insert(0, folder)
    import recipes

    yield recipes
    sys.path.remove(folder)


def test_lead_is_small_smooth_and_gone_at_the_ends(recipes):
    import aodlkit as ak

    a, b = (-32.5, 0, 0), (32.5, 0, 0)
    path = ak.hold(a, 12) + ak.line(a, b, 66, recipes.soft_push()) + ak.hold(b, 12)
    t = np.linspace(0, path.duration, 2000)
    ahead = (recipes.lead(path)(t) - path(t))[0]
    assert 0.1 < np.abs(ahead).max() < 0.5  # um
    assert np.abs(ahead[[0, -1]]).max() < 1e-3
    assert np.median(ahead[(t > 25) & (t < 35)]) > 0.1  # in front while speeding up
    assert np.median(ahead[(t > 55) & (t < 65)]) < -0.1  # and behind while braking


def test_designed_fade_keeps_the_light_level(recipes):
    t = np.linspace(-9, 14, 200)
    swing = {
        name: np.ptp(recipes.swap_light(fade, t))
        for name, fade in (("paper", recipes.paper_fade(11.54)), ("new", recipes.quick_fade(11.54)))
    }
    assert swing["paper"] > 0.08
    assert swing["new"] < 0.01


@pytest.mark.parametrize("columns", [2, 4, 6])
def test_paired_swap_is_level_and_has_the_least_ghosts(recipes, columns):
    old, new, b = recipes.paired_powers(np.linspace(0, 1, 201), columns)
    sites = old * b[1:] + new * b[:-1]
    np.testing.assert_allclose(sites, 1, atol=1e-9)
    assert b.min() > -1e-12
    ghost = np.maximum(old * b[0], new * b[-1])
    best = max(recipes.least_ghost(columns, r) for r in np.linspace(0.02, 1, 50))
    assert ghost.max() == pytest.approx(best, abs=0.01)
    assert ghost[100] == pytest.approx(0, abs=1e-9)  # half-way there is none


def test_searched_phases_have_lower_crests(recipes):
    assert recipes.loudest(recipes.best_phases(8)) < 0.9 * recipes.loudest(
        recipes.quadratic_phases(8)
    )
