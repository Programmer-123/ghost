"""Tests for causal.sim: the MOCK simulator plants what it says it plants. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from model import synthetic
from model.data import FEATURES, dataset

from causal import sim
from causal import stats as cs
from causal.core import CausalError


def test_slopes_agree_with_the_repo_generator():
    """Each planted slope's effect per spread of its feature matches least squares on model.synthetic.session
    to within 15% of one ball's own noise, and no other feature moves an outcome by more than that."""
    ds = dataset(synthetic.session(seed=0, per_block=30), min_rows=2)
    A = np.column_stack([np.ones(len(ds.X)), ds.X])
    for k, o in enumerate(ds.outcomes):
        coef, *_ = np.linalg.lstsq(A, ds.Y[:, k], rcond=None)
        for j, f in enumerate(ds.features):
            gap = abs(coef[1 + j] - sim.SLOPES[o].get(f, 0.0)) * synthetic.BASE[f][1]
            assert gap <= 0.15 * sim.HIT_NOISE[o], (o, f, coef[1 + j])


def test_same_seed_same_session_and_label():
    a, _ = sim.simulate(sim.world(per_block=6), seed=1)
    b, _ = sim.simulate(sim.world(per_block=6), seed=1)
    c, _ = sim.simulate(sim.world(per_block=6), seed=2)
    assert np.array_equal(a.X, b.X) and np.array_equal(a.Y, b.Y) and not np.array_equal(a.X, c.X)
    assert a.label == "MOCK" and a.n == 60 and a.n_blocks == 10


def test_planted_within_bias_appears_with_many_hits():
    w = sim.world(per_block=600)
    hits, tr = sim.simulate(w, seed=0)
    j = hits.features.index(w.confound_x)
    fit = cs.within_fit(hits.X, hits.y(w.confound_y), hits.block, hits.n_blocks)
    b = tr.slopes[w.confound_y][w.confound_x]
    assert tr.within_plim == pytest.approx((1.0 + w.planted_bias) * b)
    assert fit.coef[j] == pytest.approx(tr.within_plim, rel=0.08)
    clean = sim.truth(sim.clean_world())
    assert clean.mishit_y == 0.0 and clean.within_plim == pytest.approx(b)


def test_spill_over_and_weak_instructions():
    shifts = sim.planned_shifts(sim.world(spill=0.5))
    b = sim.World().blocks.index("open")
    assert shifts[b, FEATURES.index("forearm_roll_deg")] == pytest.approx(-15.0)
    assert shifts[b, FEATURES.index("contact_height_m")] == pytest.approx(0.5 * synthetic.BASE["contact_height_m"][1])
    weak = sim.planned_shifts(sim.world(weak={"open": 0.2}, spill=0.0))
    assert weak[b, FEATURES.index("forearm_roll_deg")] == pytest.approx(-0.2 * 5.0)
    with pytest.raises(CausalError):
        sim.truth(sim.world(mishit_x=0.0))


def test_iv_limit_moves_only_with_a_spill_over():
    targets = ("hand_speed_mps", "hand_vs_front_foot_m", "forearm_roll_deg", "shoulder_turn_deg")
    b = sim.SLOPES["wall_y_m"]["forearm_roll_deg"]
    clean = sim.iv_plim(sim.world(spill=0.0), "wall_y_m", targets)
    assert clean[2] == pytest.approx(b, rel=1e-9)
    spilled = sim.iv_plim(sim.world(), "wall_y_m", targets)
    assert spilled[2] / b - 1.0 == pytest.approx(0.0475 / 0.336, rel=0.01)
