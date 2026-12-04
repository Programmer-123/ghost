"""Held-out evaluation: folds, shuffles, small W1, W2 and W3, the W9 sanity check and leaks (W8). Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from wristnet import evaluate as ev
from wristnet import ridge
from wristnet import simulate as sim

CONFIG = ev.Config(num_features=1008, seed=0)


@pytest.fixture(scope="module")
def session() -> sim.Session:
    return sim.simulate_session(321, blocks=sim.BLOCKS[:6], hits_per_block=10)


@pytest.fixture(scope="module")
def engine(session: sim.Session) -> ev.Engine:
    return ev.Engine(ev.Data(X=session.X, scalars=session.scalars, groups=session.groups, nine=session.nine), CONFIG)


@pytest.fixture(scope="module")
def full_size_gains() -> tuple[float, float]:
    """Mean gain over five strong plants (share 0.5) on one 200-hit session, read aligned and with +-10 ms jitter.

    The easy case of W1 and W3 (share 0.5, twice validate's planted share) with the spec's own bars. validate holds
    the real ones: share 0.25 and 50 draws, where W3 passes on seed set 0 and fails on set 1.
    """
    s = sim.simulate_session(2026)
    m = sim.paired(s, misalign_ms=10.0)
    rng = np.random.default_rng(7)
    Y = np.column_stack([sim.planted_wall(s, 0.5, rng) for _ in range(5)])
    gains = []
    for x in (s, m):
        eng = ev.Engine(ev.Data(X=x.X, scalars=x.scalars, groups=x.groups, nine=x.nine), CONFIG)
        gains.append(float(ev.gain_test(eng, Y, 0, np.random.default_rng(0)).gain.mean()))
    return gains[0], gains[1]


def test_shuffles_stay_inside_blocks():
    groups = np.array(list("aaabbbbcc"))
    perms = ev.within_block_permutations(groups, 20, np.random.default_rng(0))
    for perm in perms:
        assert sorted(perm.tolist()) == list(range(9))
        assert np.array_equal(groups[perm], groups)


def test_folds_hold_out_each_block_once_and_bad_inputs_are_refused(session: sim.Session):
    folds = ev.block_folds(session.groups)
    held = np.sort(np.concatenate([te for _, te, _ in folds]))
    assert len(folds) == 6 and np.array_equal(held, np.arange(session.n))
    assert all(np.intersect1d(tr, te).size == 0 for tr, te, _ in folds)
    with pytest.raises(ev.EvaluationError):
        ev.session_fold(np.zeros(5, dtype=bool))
    with pytest.raises(ev.EvaluationError):
        ev.Data(X=session.X, scalars=session.scalars[:5], groups=session.groups)


def test_watch_alone_learns_what_is_in_the_motion_and_not_what_is_not(session: sim.Session, engine: ev.Engine):
    cols = [sim.CAMERA_COLUMNS.index(c) for c in ("hand_speed_mps", "contact_height_m")]
    res = ev.gain_test(engine, session.camera[:, cols], 0, np.random.default_rng(1), report=("summary", "pca"))
    assert res.r2["minirocket"][0] > 0.5  # hand speed is in the wrist motion
    assert res.r2["minirocket"][1] < 0.1  # contact height is not
    assert np.isnan(res.p).all() and res.n_held_out == session.n


def test_w2_small_null_rejects_rarely(session: sim.Session, engine: ev.Engine):
    rng = np.random.default_rng(2)
    Y = np.column_stack([sim.planted_wall(session, 0.0, rng) for _ in range(30)])
    res = ev.gain_test(engine, Y, 19, rng)
    assert np.all((res.p >= 1 / 20) & (res.p <= 1.0))
    assert int((res.p <= 0.05).sum()) <= 5  # 30 draws at an exact 5% level


def test_nine_plus_window_runs_and_is_finite(session: sim.Session, engine: ev.Engine):
    y = sim.planted_wall(session, 0.25, np.random.default_rng(3))
    pred = engine.predict(y, ["nine", "nine+window"])
    assert np.isfinite(pred["nine"]).all() and np.isfinite(pred["nine+window"]).all()


def test_w8_leaks_change_the_score_and_the_fold_fit_ignores_held_out_rows(session: sim.Session,
                                                                          engine: ev.Engine):
    y = sim.planted_wall(session, 0.25, np.random.default_rng(4))
    rows = engine.held_out_rows()
    proper = ev.r2_columns(y[:, None], engine.predict(y, ["minirocket"])["minirocket"], rows)[0]
    for leak in ("biases", "scaling"):
        leaky = ev.r2_columns(y[:, None], ev.leaky_minirocket(engine, y[:, None], leak), rows)[0]
        assert leaky != proper
    train, test, _ = engine.folds[0]
    X2, y2 = session.X.copy(), y.copy()
    X2[test] = np.random.default_rng(5).normal(size=X2[test].shape) * 5
    y2[test] = 99.0
    t1, r1 = ev.fold_fit(session.X, y, session.groups, train, CONFIG)
    t2, r2 = ev.fold_fit(X2, y2, session.groups, train, CONFIG)
    assert np.array_equal(t1.biases, t2.biases) and np.array_equal(r1.weights, r2.weights)
    assert r1.alpha == r2.alpha and np.array_equal(r1.scaler.mean, r2.scaler.mean)
    with pytest.raises(ev.EvaluationError):
        ev.leaky_minirocket(engine, y[:, None], "targets")


def test_w1_easy_case_share_half_beats_the_three_numbers(full_size_gains: tuple[float, float]):
    aligned, _ = full_size_gains
    assert aligned >= 0.10


def test_w3_easy_case_share_half_ten_ms_misalignment_costs_at_most_a_fifth(full_size_gains: tuple[float, float]):
    aligned, misaligned = full_size_gains
    assert aligned > 0 and 1.0 - misaligned / aligned <= 0.20


def test_w8_engine_path_ignores_held_out_rows_and_targets(session: sim.Session, engine: ev.Engine):
    """The scoring path itself (not fold_fit, its copy): training kernel, penalty and held-out predictions."""
    y = sim.planted_wall(session, 0.25, np.random.default_rng(4))
    folds = ev.block_folds(session.groups)
    train, test, _ = folds[0]
    X2, y2 = session.X.copy(), y.copy()
    X2[test] = np.random.default_rng(5).normal(size=X2[test].shape) * 5
    y2[test] = 99.0
    for name in ("minirocket", "pca", "summary"):
        e1 = ev.Engine(ev.Data(X=session.X, scalars=session.scalars, groups=session.groups), CONFIG, [folds[0]])
        e2 = ev.Engine(ev.Data(X=X2, scalars=session.scalars, groups=session.groups), CONFIG, [folds[0]])
        d1, d2 = e1.decomposition(name, 0), e2.decomposition(name, 0)
        assert np.array_equal(d1.U, d2.U) and np.array_equal(d1.s, d2.s) and d1.level == d2.level
        c1 = ridge.cross_validate(d1, y[train], CONFIG.grid)
        c2 = ridge.cross_validate(d2, y2[train], CONFIG.grid)
        assert np.array_equal(c1.alpha, c2.alpha)
    models = ["minirocket", "scalar", "pca"]
    p1 = engine.predict(y, models)
    for k, (_, test_k, _) in enumerate(folds):
        yy = y.copy()
        yy[test_k] = -50.0
        one = ev.Engine(ev.Data(X=session.X, scalars=session.scalars, groups=session.groups), CONFIG, [folds[k]])
        p2 = one.predict(yy, models)
        assert all(np.array_equal(p1[m][test_k], p2[m][test_k]) for m in models)


def test_one_training_block_is_refused_for_the_penalty_search(session: sim.Session, engine: ev.Engine):
    train, test, _ = engine.folds[0]
    F = engine.prepared.features(engine.prepared.fit(train))
    with pytest.raises(ridge.RidgeError, match="at least 2 blocks"):
        ridge.decompose(F[train], np.zeros(train.size, dtype=int), F[test])
