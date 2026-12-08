"""The MOCK simulator: reproducible, paired runs, the planted signal's size, the repo's watch numbers. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit

from wristnet import simulate as sim
from wristnet.windows import GYRO_FULL_SCALE_DPS

SMALL = dict(blocks=("normal", "early", "late"), hits_per_block=6)


def test_same_seed_same_session_and_everything_is_mock():
    a, b = sim.simulate_session(5, **SMALL), sim.simulate_session(5, **SMALL)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.scalars, b.scalars) and np.array_equal(a.camera, b.camera)
    assert a.label == "MOCK" and all(h.window.label == "MOCK" for h in a.hits)
    assert not np.array_equal(a.X, sim.simulate_session(6, **SMALL).X)


def test_misaligned_and_clipped_runs_keep_the_same_swings():
    s = sim.simulate_session(7, **SMALL)
    m = sim.paired(s, misalign_ms=10.0)
    assert np.array_equal(m.truth("tau_ms"), s.truth("tau_ms"))
    deltas = np.array([h.delta_ms for h in m.hits])
    assert np.all(np.abs(deltas) <= 10.0) and deltas.std() > 2.0
    assert not np.array_equal(m.X, s.X)


def test_watch_numbers_follow_the_motion_in_the_watch_frame():
    s = sim.simulate_session(8, **SMALL)
    w = s.world
    for h in s.hits:
        t = h.truth
        wobble = 2.0 * np.sin(2 * np.pi * 0.23 * h.t_contact_s + 1)
        recover = t["roll_deg"] * expit(-1.2 / 0.25)
        expected = t["r0_deg"] + t["roll_deg"] * expit(-t["tau_ms"] / 1000 / w.roll_width_s) + wobble - recover
        assert abs(h.scalars["forearm_roll_deg"] - expected) < 0.3


def test_planted_signal_has_the_stated_size():
    s = sim.simulate_session(9, **SMALL)
    rng = np.random.default_rng(0)
    y = sim.planted_wall(s, 1.0, rng)  # all of the within-block spread on tau: exact 0.02 m per ms
    tau, g = s.truth("tau_ms"), s.groups
    for block in np.unique(g):
        m = g == block
        assert np.allclose(y[m] - y[m].mean(), 0.02 * (tau[m] - tau[m].mean()))
    with pytest.raises(sim.SimulationError):
        sim.planted_wall(s, 1.5, rng)
    early, late = tau[g == "early"].mean(), tau[g == "late"].mean()
    assert early > late  # the blocks' timing shifts are there


def test_fast_world_clips_and_flags_and_stays_finite():
    f = sim.simulate_session(2000, world=sim.FAST, blocks=("hard",), hits_per_block=8, clip=True)
    over = [h for h in f.hits if h.raw_peak_dps >= GYRO_FULL_SCALE_DPS]
    assert over and all(h.window.clipped_samples > 0 for h in over)
    assert np.isfinite(f.X).all() and np.isfinite(f.scalars).all()
    assert np.abs(np.degrees(f.X[:, :3])).max() <= GYRO_FULL_SCALE_DPS + 1e-9
