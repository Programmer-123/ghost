"""The vectorised ridge against brute-force leave-one-block-out refits. Owner: aryan."""

from __future__ import annotations

import numpy as np

from wristnet import ridge


def _data(seed: int = 0, n: int = 48, p: int = 6):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, p)) * rng.uniform(0.5, 3.0, size=p) + rng.normal(size=p)
    groups = np.repeat(np.arange(n // 8), 8)
    y = Z @ rng.normal(size=p) + rng.normal(size=n) * 2.0 + 5.0
    return Z, y, groups


def _primal(Z, y, alpha, Znew, scaler):
    Zs = scaler.apply(Z)
    m = Zs.mean(axis=0)
    w = np.linalg.solve((Zs - m).T @ (Zs - m) + alpha * np.eye(Z.shape[1]), (Zs - m).T @ (y - y.mean()))
    return y.mean() + (scaler.apply(Znew) - m) @ w


def test_inner_cv_and_predictions_match_brute_force_refits():
    Z, y, groups = _data()
    tr = groups < 5
    res = ridge.fit_predict(Z[tr], y[tr], groups[tr], Z[~tr])
    scaler = ridge.fit_scaler(Z[tr])
    Zs = scaler.apply(Z[tr])
    level = np.trace(Zs @ Zs.T) / tr.sum()
    for a, g in enumerate(ridge.GRID):
        sse = 0.0
        for b in range(5):
            inner = groups[tr] != b
            pred = _primal(Z[tr][inner], y[tr][inner], g * level, Z[tr][~inner], scaler)
            sse += float(((y[tr][~inner] - pred) ** 2).sum())
        assert abs(sse / tr.sum() - res.cv_mse[a]) <= 1e-9 * max(1.0, sse)
    best = int(res.alpha_index[0])
    assert np.allclose(res.pred_new, _primal(Z[tr], y[tr], ridge.GRID[best] * level, Z[~tr], scaler), atol=1e-10)


def test_many_columns_give_the_same_answers_as_one_at_a_time():
    Z, y, groups = _data(1)
    Y = np.column_stack([y, -2 * y + 1, np.random.default_rng(2).normal(size=y.size)])
    dec, _ = ridge.decompose(Z[:40], groups[:40], Z[40:])
    together = ridge.cross_validate(dec, Y[:40])
    for j in range(3):
        alone = ridge.cross_validate(dec, Y[:40, j])
        assert np.allclose(together.pred_new[:, j], alone.pred_new, atol=1e-12)
        assert together.alpha_index[j] == alone.alpha_index[0]


def test_intercept_is_not_penalised_and_constant_columns_are_harmless():
    Z, y, groups = _data(3)
    Z = np.column_stack([Z, np.full(len(Z), 7.0)])
    a = ridge.fit_predict(Z[:40], y[:40], groups[:40], Z[40:])
    b = ridge.fit_predict(Z[:40], y[:40] + 100.0, groups[:40], Z[40:])
    assert np.allclose(b.pred_new - a.pred_new, 100.0) and np.isfinite(a.pred_new).all()


def test_fitted_model_predicts_what_cross_validate_predicts():
    Z, y, groups = _data(4)
    model = ridge.fit_model(Z[:40], y[:40], groups[:40])
    res = ridge.fit_predict(Z[:40], y[:40], groups[:40], Z[40:])
    assert np.allclose(model.predict(Z[40:]), res.pred_new, atol=1e-10)


def test_inner_predictions_match_brute_force_at_the_chosen_penalty():
    Z, y, groups = _data(5)
    dec, scaler = ridge.decompose(Z[:40], groups[:40])
    res = ridge.cross_validate(dec, y[:40], inner_pred=True)
    alpha = float(res.alpha[0])
    for b in range(5):
        inner = groups[:40] != b
        pred = _primal(Z[:40][inner], y[:40][inner], alpha, Z[:40][~inner], scaler)
        assert np.allclose(res.inner_pred[~inner], pred, atol=1e-9)
