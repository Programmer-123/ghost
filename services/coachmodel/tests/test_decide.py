"""The decision rule and the try/keep loop: hard limits, bars, grades, KEEP, no change, stricter bars. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import params as P
from coachmodel import protocol as L
from coachmodel import validate as V
from coachmodel.baselines import Predictor, make_inputs


class Fixed(Predictor):
    """A forecast that ignores the context: mean mu(candidate), sd sd."""
    name = "fixed"

    def __init__(self, mu, sd):
        self.mu, self.sd = np.broadcast_to(np.asarray(mu, float), (P.N_CAND,)), sd

    def predict(self, x):
        return np.tile(self.mu, (len(x), 1)), np.full((len(x), P.N_CAND), self.sd)


def test_guards_never_let_a_violation_through():
    assert V.check_guards()[0]["status"] == "PASS"


def test_bars_and_utility():
    lv = np.array([0, 2])
    mu, sd = np.array([[0.3, 0.06, 0.12]] * 2), np.array([[0.1, 0.02, 0.05]] * 2)
    t, f = D.try_bar(mu, sd, lv), D.full_bar(mu, sd, lv)
    assert t[0].tolist() == [True, True, True] and f[0].tolist() == [True, False, True]
    assert f[1].tolist() == [True, True, True]
    u = D.utility(np.zeros((1, P.N_CAND)), np.array([2]))
    assert np.allclose(u[0], -0.10 * F.CAND_DOSE)


def test_elite_and_style_picks_are_never_confident():
    assert D.grade(True, True, 0) == "confident" and D.grade(True, True, 1) == "confident"
    assert D.grade(True, True, 2) == "trial" and D.grade(True, False, 0) == "trial"
    assert D.grade(False, True, 0) == "trial"


def _check_loop(recs, w):
    g = L.guard_inputs(w, np.arange(len(w)))
    allowed = D.guards(g)["all"]
    for i, r in enumerate(recs):
        assert r.tests <= P.MAX_TESTS[P.LEVELS[w.level[i]]]
        assert len(r.blocks) <= P.MAX_DISTINCT_TESTED and all(len(b) <= P.MAX_BLOCKS_PER_CANDIDATE
                                                            for b in r.blocks.values())
        assert all(allowed[i, c] for c in r.picks)
        forb = w.packs[0].forbidden
        assert not any(F.CAND_SLOT[c] == forb[0] and F.CAND_SIGN[c] == forb[1] for c in r.picks)
        if r.grades and (w.level[i] == 2 or not g.shared[i, F.CAND_SLOT[r.picks[0]]]):
            assert r.grades[0] == "trial"


def test_keep_needs_own_z_and_full_bar(test_world):
    w = test_world
    recs = L.run_loop(Fixed(0.5, 0.05), w)
    _check_loop(recs, w)
    assert any(r.picks for r in recs)
    for i, r in enumerate(recs):
        if r.kept >= 0:
            rec = L._context(w, i, r)
            z = rec[1][list(rec[0]).index(r.kept), -1]
            assert z >= P.OWN_Z_KEEP and r.picks[-1] == r.kept


def test_no_change_when_nothing_passes(test_world):
    recs = L.run_loop(Fixed(-0.5, 0.05), test_world)
    assert all(r.kept == -1 and r.tests == 0 and not r.picks for r in recs)
    rows = L.summarise(recs, test_world, 1)
    assert rows[0]["mean_G"] == 0.0 and rows[0]["keep_rate"] == 0.0


def test_stricter_bars_never_increase_keeps(test_world):
    mu = 0.11 + 0.02 * (F.CAND_SLOT % 3) - 0.005 * F.CAND_DOSE
    base = L.run_loop(Fixed(mu, 0.05), test_world)
    strict = replace(D.DEFAULT, p_advise=np.full(3, 0.995), g_min=D.DEFAULT.g_min * 1.5)
    tight = L.run_loop(Fixed(mu, 0.05), test_world, rules=strict)
    for a, b in zip(base, tight):
        assert b.kept == -1 or b.kept == a.kept
    assert sum(r.kept >= 0 for r in tight) <= sum(r.kept >= 0 for r in base)


def test_policies_run_and_inputs_have_no_truth_unless_asked(test_world):
    w = test_world
    for recs in (L.run_m0(w), L.run_untested(w, False), L.run_untested(w, True)):
        assert len(recs) == len(w) and all(r.tests <= P.MAX_TESTS["elite"] for r in recs)
    assert make_inputs(w, ctx="k0").truth_G is None
