"""Features: observables only, ridge slopes, block records, query flags, the stage-2 tail replay. Owner: aryan."""

from __future__ import annotations

import numpy as np

from coachmodel import features as F
from coachmodel import params as P
from coachmodel import sim
from coachmodel import validate as V
from coachmodel.packs import make_named_pack, prior


def _player(level="club", seed=(1, 2)):
    pack = make_named_pack("wall_drive")
    pl, _ = sim.make_player(pack, seed, "nominal", level, 60)
    sh = sim.observed_baseline(pack, pl)
    return pack, pl, sh, F.player_features(F.Observed(sh, pl.z, pl.level, sim.r_obs(pl), prior(pack)))


def test_features_are_functions_of_observables_only():
    row = V.check_features()[0]
    assert row["status"] == "PASS", row
    assert F.NP_ == 21 and F.NS_ == 14 and F.NSL == 16 and F.NQ == 31 and F.NT == 77


def test_ridge_matches_least_squares_without_penalty():
    r = np.random.default_rng(0)
    X = r.normal(size=(60, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + r.normal(0, 0.1, 60)
    b, se = F._ridge(X, y[:, None], lam=0.0)
    Xc = np.column_stack([np.ones(60), X])
    beta, res, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    s2 = res[0] / (60 - 5)
    se_ols = np.sqrt(np.diag(np.linalg.inv(Xc.T @ Xc)) * s2)[1:]
    assert np.allclose(b[:, 0], beta[1:], atol=1e-9) and np.allclose(se[:, 0], se_ols, rtol=1e-6)


def test_block_record_sees_a_big_cue_and_query_flags_pool_tests():
    pack, pl, sh, pf = _player("rec", (3, 3))
    c = sim.cand_index(4, 1, 3.0)
    blocks = [sim.run_block(pack, pl, c, np.random.default_rng(k)) for k in range(4)]
    rec = F.block_record(pf, prior(pack), c, blocks)
    assert rec.vec[F.BLOCK_NAMES.index(f"shift_{4}")] > 1.0 and rec.n_blocks == 4
    one = F.block_record(pf, prior(pack), c, blocks[:1])
    assert rec.vec[F.BLOCK_NAMES.index("se_sd")] < one.vec[F.BLOCK_NAMES.index("se_sd")]
    cand, vec = F.stack_blocks([rec])
    S = pack.S[None]
    q = F.query_features(pf.f_slots[None], S, pf.sd[None], pf.R_obs[None], cand[None], vec[None])[0]
    same = (F.CAND_SLOT == 4) & (F.CAND_SIGN > 0)
    assert np.all(q[same, 27] == 1) and np.all(q[~same, 27] == 0) and q[c, 30] == 1 and q[:, 30].sum() == 1
    assert np.allclose(q[same, 28], rec.gain_sd / 3.0)
    summ = F.block_summaries(cand[None], vec[None])[0]
    assert summ[0] == 4 and summ[1] > 0.3


def test_tail_replay_is_zero_at_no_change_and_monotone_in_speed():
    pack, pl, sh, pf = _player()
    mean = np.zeros((2, 6))
    mean[1, 0] = 0.03
    tm, ts = F.tail_replay(sh, prior(pack), mean, np.full((2, 6), 0.01))
    assert abs(tm[0]) < 1e-12 and np.all(ts > 0)
    sens = F.sensitivities(sh, prior(pack))
    assert np.isclose(tm[1] * pf.score_sd, sens[0])


def test_tabular_row_layout():
    pack, pl, sh, pf = _player()
    cand, vec = F.stack_blocks([])
    q = F.query_features(pf.f_slots[None], pack.S[None], pf.sd[None], pf.R_obs[None], cand[None], vec[None])
    t = F.tabular(pf.f_player[None], pf.f_sens[None], q, F.block_summaries(cand[None], vec[None]))
    assert t.shape == (1, P.N_CAND, F.NT) and len(set(F.TAB_NAMES)) == F.NT
    assert np.all(t[0, :, F.TAB_NAMES.index("is_slot_3")] == (F.CAND_SLOT == 3))
