"""The factor model: EM, likelihood, rank choice, latent distance, closed-form conditioning. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from ghostgen import factor as fa


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(3)
    d, q = 120, 2
    b = rng.normal(size=(d, q)) * 0.3
    psi = rng.uniform(0.5, 2.0, d) * 1e-2
    mu = rng.normal(size=d)

    def draw(n: int, seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        return mu + r.normal(size=(n, q)) @ b.T + r.normal(size=(n, d)) * np.sqrt(psi)

    return b, psi, mu, draw


def test_em_finds_the_planted_subspace_and_noise(toy):
    b, psi, _, draw = toy
    m = fa.fit(draw(300, 0), 2)
    assert fa.principal_angles_deg(m.B, b).max() < 3.0
    assert np.median(m.psi / psi) == pytest.approx(1.0, abs=0.1)


def test_loglik_and_products_match_the_dense_formulas(toy):
    _, _, _, draw = toy
    x = draw(40, 1)
    m = fa.fit(x, 2)
    sigma = m.B @ m.B.T + np.diag(m.psi)
    assert np.allclose(m.loglik(x[:5]), stats.multivariate_normal(m.mu, sigma).logpdf(x[:5]), atol=1e-8)
    v = np.random.default_rng(2).normal(size=(120, 3))
    assert np.allclose(m.sigma_times(v), sigma @ v) and np.allclose(m.sigma_inv_times(v), np.linalg.solve(sigma, v))
    z = m.latent(x)
    assert np.allclose(np.cov(z.T, bias=True), m.latent_cov(), atol=0.05)  # training latents have the model's spread


def test_em_never_lowers_the_likelihood(toy):
    _, _, _, draw = toy
    x = draw(50, 4)
    lls = [float(fa.fit(x, 2, iters=k, tol=0.0).loglik(x).sum()) for k in (1, 2, 5, 20)]
    assert all(b2 >= a - 1e-6 for a, b2 in zip(lls, lls[1:]))


def test_rank_is_chosen_by_held_out_likelihood(toy):
    _, _, _, draw = toy
    x = draw(60, 5)
    choice = fa.select_rank(x, seed=0)
    assert choice.rank == 2
    assert [r["rank"] for r in choice.table()][:2] == [1, 2]
    groups = np.repeat(np.arange(6), 10)
    fold = fa.folds_for(60, 5, 0, groups)
    assert all(len(set(fold[groups == g])) == 1 for g in range(6))


def test_outer_ranks_never_let_a_held_out_swing_vote(toy, monkeypatch):
    _, _, _, draw = toy
    x = draw(40, 6)
    outer = fa.folds_for(40, 5, 0)
    seen: list[np.ndarray] = []
    real = fa.select_rank

    def spy(xs, **kw):
        seen.append(np.asarray(xs))
        return real(xs, **kw)

    monkeypatch.setattr(fa, "select_rank", spy)
    ranks = fa.outer_ranks(x, outer)
    assert sorted(ranks) == [0, 1, 2, 3, 4] and all(1 <= r <= 8 for r in ranks.values())
    for f, xs in zip(sorted(ranks), seen):
        held = x[outer == f]
        assert len(xs) == 40 - len(held) and not any(np.any(np.all(xs == h, axis=1)) for h in held)


def test_contour_is_the_prediction_region_and_tends_to_chi_square():
    assert fa.contour(3, 10 ** 7) == pytest.approx(stats.chi2.ppf(0.9, 3), rel=1e-4)
    assert fa.contour(3, 60) == pytest.approx(3 * 61 * 59 / (60 * 57) * stats.f.ppf(0.9, 3, 57))
    assert fa.contour(0, 60) == 0.0
    with pytest.raises(fa.FactorError, match="too few"):
        fa.contour(3, 3)


def test_closed_form_edit_meets_its_targets_and_is_the_nearest_such_point(toy):
    _, _, _, draw = toy
    m = fa.fit(draw(60, 6), 2)
    rng = np.random.default_rng(7)
    a, delta, w0 = rng.normal(size=(3, 120)), np.array([0.1, -0.2, 0.05]), m.mu + 0.1
    w = fa.condition(m, a, delta, w0)
    assert np.allclose(a @ (w - w0), delta)
    cost = lambda v: float((v - w0) @ m.sigma_inv_times(v - w0))  # noqa: E731
    null = np.linalg.svd(a)[2][3:]  # moves that leave the features alone
    for k in range(5):
        other = w + 0.01 * rng.normal(size=len(null)) @ null
        assert np.allclose(a @ (other - w0), delta) and cost(other) > cost(w)


def test_fit_errors_say_what_to_do():
    with pytest.raises(fa.FactorError, match="three or more swings"):
        fa.fit(np.zeros((2, 5)), 1)
    with pytest.raises(fa.FactorError, match="rank 9 can't be fitted from 10 swings"):
        fa.fit(np.random.default_rng(0).normal(size=(10, 30)), 9)
    with pytest.raises(fa.FactorError, match="too few to choose a rank"):
        fa.select_rank(np.random.default_rng(0).normal(size=(3, 30)))
