import numpy as np
import pytest

import aodlkit as ak
from aodlkit.atoms import Atom, carry
from aodlkit.optics import Microscope


def test_trap_frequencies_of_rubidium():
    across, along = Atom().trap_frequency(ak.AODLConfig())
    assert 1e3 * across / (2 * np.pi) == pytest.approx(87.7, abs=0.2)  # kHz
    assert along < across / 5


def test_a_still_tweezer_does_not_heat():
    path = ak.hold((0, 0, 0), 100)
    scope = Microscope(ak.make_waveforms(path), ak.AODLConfig())
    flight = carry(scope, path, 100, atoms=100)
    assert flight.survival == 1
    assert flight.heating == pytest.approx(0.05, abs=0.003)
    assert np.abs(flight.offset[:, 0].mean()) < 0.05


def test_an_atom_oscillates_at_the_trap_frequency():
    config, atom = ak.AODLConfig(), Atom()
    path = ak.hold((0, 0, 0), 60)
    scope = Microscope(ak.make_waveforms(path), config)
    flight = carry(scope, path, 60, atom=atom, atoms=1, start_energy=0.002, step=0.02)
    x = flight.offset[:, 0, 0]
    turns = np.count_nonzero(np.diff(np.sign(x))) / 2
    assert turns == pytest.approx(60 * atom.trap_frequency(config)[0] / (2 * np.pi), abs=0.6)


def test_only_the_aodl_keeps_atoms_on_a_fast_move():
    config, time, tail = ak.AODLConfig(), 80.0, 8.0
    end = (32.5, 0, 0)
    path = ak.line((-32.5, 0, 0), end, time) + ak.hold(end, tail)

    def lone(t):
        return 100, 100 + path(t)[0] / config.lateral_scale, 100, 100

    aodl = carry(Microscope(ak.make_waveforms(path), config), path, time + tail, atoms=100)
    ordinary = Microscope(ak.from_frequencies(lone, time + tail), config)
    assert aodl.survival > 0.95
    assert carry(ordinary, path, time + tail, atoms=100).survival < 0.05


def test_a_far_tweezer_does_not_touch_an_atom_at_rest():
    config = ak.AODLConfig()
    path = ak.hold((0, 0, 0), 60)
    scope = Microscope(ak.make_waveforms(path), config)
    for far in (60.0, 91.0, 108.0):  # 91 um is where a coarse grid would fold it back

        def rest(t, x=far):
            return np.stack([x + 0 * np.asarray(t, float), 0 * t, 0 * t])

        flight = carry(scope, rest, 60, atoms=40, storage=1.0)
        assert flight.energy.max() < 0.06
