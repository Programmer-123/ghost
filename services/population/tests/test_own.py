"""The own-data-only learner: the batched ridge is the repo's Ridge, and the pooled fit is plain least squares."""

from __future__ import annotations

import numpy as np
import pytest

from population import own


def test_batched_ridge_matches_the_repo_ridge():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 15, 5))
    Y = X @ rng.normal(size=(5, 2)) + 0.4 * rng.normal(size=(4, 15, 2))
    fits = own.ridge(X, Y)
    Xnew = rng.normal(size=(4, 6, 5))
    pred = fits.predict(Xnew)
    for p in range(4):
        for k in range(2):
            ref = own.repo_ridge(X[p], Y[p, :, k])
            assert fits.alpha[p, k] == pytest.approx(ref.alpha)
            assert np.allclose(fits.coef[p, k], ref.coef, atol=1e-8)
            assert np.allclose(pred[p, :, k], ref.mean(Xnew[p]), atol=1e-8)
            assert fits.loo_mse[p, k] == pytest.approx(float(np.mean(ref.loo_resid ** 2)), rel=1e-6)


def test_bayes_cov_and_pooled_fit():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 3))
    y = X @ np.array([1.0, -0.5, 0.2]) + 0.1 * rng.normal(size=30)
    cov = own.bayes_cov(own.repo_ridge(X, y), X)
    assert cov.shape == (4, 4) and np.all(np.linalg.eigvalsh(cov) > 0)
    D = np.concatenate([np.ones((30, 1)), X], axis=1)
    coef = own.pooled(D.T @ D, D.T @ y)
    assert np.allclose(coef, np.linalg.lstsq(D, y, rcond=None)[0], atol=1e-6)


def test_too_few_hits_are_refused():
    with pytest.raises(own.OwnError):
        own.repo_ridge(np.ones((2, 3)), np.ones(2))
    with pytest.raises(own.OwnError):
        own.ridge(np.ones((1, 3)), np.ones((1, 1)))
