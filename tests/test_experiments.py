"""The claims the experiments rest on, checked quickly without the notebooks."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def folder():
    import sys
    from pathlib import Path

    path = str(Path(__file__).parents[1] / "experiments")
    sys.path.insert(0, path)
    yield path
    sys.path.remove(path)


@pytest.fixture(scope="module")
def recipes(folder):
    import recipes

    return recipes


@pytest.fixture(scope="module")
def flights(folder):
    pytest.importorskip("scipy")
    import flights

    return flights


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


def test_half_array_swaps_cross_a_lower_pass(flights):
    way = np.linspace(0, 1, 21)
    one = max(flights.least_ghost((1 - w, w), (0, 1), 4) for w in way)
    two = max(flights.least_ghost((1 - w, w), (0, 2), 4) for w in way)
    assert one == pytest.approx(0.33, abs=0.01)
    assert two == pytest.approx(0.25, abs=0.01)
    assert flights.least_ghost((1 / 3, 1 / 3, 1 / 3), (0, 1, 2), 3) < 1e-6  # the lake


@pytest.mark.parametrize(("style", "least", "most"), [("usual", 0.9, 1.0), ("half", 0.2, 0.27)])
def test_half_array_swaps_in_simulated_light(flights, style, least, most):
    rf, duration = flights.hold_array(style, 4, 20.0, 4.0)
    scope = flights.Microscope(rf, flights.DEVICE, average=1.6)
    t = np.linspace(0, duration, 31)
    light = scope.line(0, t, np.arange(-70, 71, 20.0), 4.0) * scope.line(1, t, [0.0], 4.0)
    assert least < np.delete(light, np.s_[2:6], 1).max() < most
    assert np.abs(light[:, 2:6] - 1).max() < 0.02


def test_ghosts_land_one_ladder_step_away(flights):
    def still(t):
        return np.zeros((1, np.size(t)))

    swap = flights.Swap(60.0, 45 / flights.K, 40.0)
    flight = flights.fly(still, still, lambda t: 6 + 0 * np.asarray(t, float), 120.0, ((swap,), ()))
    scope = flight.scope(0.8)
    light = scope.line(0, [60.0], [-50, -45, -40, 0, 40, 45, 50.0], 6.0)[0]
    np.testing.assert_allclose(light, [0, 0.5, 0, 1, 0, 0.5, 0], atol=0.02)


@pytest.mark.parametrize(
    ("name", "options", "ghost"),
    [("hop", {"half": True, "fade": 32.0}, 0.03), ("hop", {}, 0.03), ("upstairs", {}, 0.04)],
)
def test_planned_flights_spare_resting_atoms(flights, name, options, ghost):
    route = getattr(flights, name)()
    flight = flights.fly(*route.path, *route.swaps(**options))
    low, high = flight.band()
    assert low > 89.9
    assert high < 110.1
    t = np.linspace(0, route.duration, 90)
    scope = flight.scope(0.4)
    extra = flights.light_on(scope, route.atoms, t) - route.own_light(t)
    assert extra.max() < ghost
    board = flights.light_on_board(scope, route, t)
    assert board.min() > 0.9
    assert board.max() < 1.1


def test_weaving_needs_no_swaps(flights):
    route = flights.weave()
    low, high = flights.fly(*route.path).band()
    assert low > 90
    assert high < 110
    assert flights.climb(route.height, route.duration)(route.duration) == pytest.approx(0, abs=0.1)
