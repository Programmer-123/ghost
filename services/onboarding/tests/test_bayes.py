"""The regression, the design scores and the information gain (O2, fast version). Owner: aryan."""

from __future__ import annotations

import numpy as np

from onboarding import bayes
from onboarding.validate import o2_check


def test_the_posterior_is_the_conjugate_update():
    rng = np.random.default_rng(0)
    D = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    y = D @ np.array([1.0, 0.5, -0.2, 0.1]) + rng.normal(0, 0.1, 30)
    post = bayes.fit(D, y)
    P = bayes.prior_precision(4) + D.T @ D
    assert np.allclose(post.m, np.linalg.solve(P, D.T @ y))
    assert np.allclose(post.V, np.linalg.inv(P))
    assert post.a == bayes.NOISE_PRIOR_A + 15


def test_the_closed_form_agrees_with_monte_carlo():  # O2, small
    row = o2_check(configs=3, seed=1, outer=20000, inner=256, now=100_000)[0]
    assert row.status == "PASS", row.value


def test_entropy_bits_with_the_miller_madow_correction():
    h = bayes.entropy_bits(np.array([[0], [1], [0], [1]]), 2)
    assert abs(h[0] - (1.0 + 1 / (2 * 4 * np.log(2)))) < 1e-12
    assert bayes.entropy_bits(np.zeros((10, 1), int), 2)[0] == 0.0


def test_more_spread_gives_more_d_optimal_gain():
    V = np.linalg.inv(bayes.prior_precision(3) + 5 * np.eye(3))
    z = np.random.default_rng(1).normal(size=(10, 2))
    small = np.column_stack([np.ones(10), 0.1 * z])[None]
    big = np.column_stack([np.ones(10), 2.0 * z])[None]
    assert bayes.d_optimal_gain(V, big) > bayes.d_optimal_gain(V, small) > 0


def test_a_block_that_moves_the_decisive_feature_is_worth_more_bits():
    """Two options decided by the sign of feature 1's slope: a block that spreads feature 1 must be worth several
    times the bits of one that mostly spreads feature 2, in the Monte Carlo and in the closed form."""
    rng = np.random.default_rng(4)
    D0 = np.column_stack([np.ones(10), 0.05 * rng.normal(size=(10, 2))])
    V = np.linalg.inv(bayes.prior_precision(3) + D0.T @ D0)
    post = bayes.Posterior(m=np.array([0.0, 0.02, 0.0]), V=V, a=10.0, b=9.0 * 0.01)
    c = np.array([0.0, 1.0, 0.0])
    z = rng.normal(size=(19, 2))
    spread1 = np.column_stack([np.ones(19), 2.0 * z[:, 0], 0.05 * z[:, 1]])
    spread2 = np.column_stack([np.ones(19), 0.05 * z[:, 0], 2.0 * z[:, 1]])

    def decide(beta, c=c):
        return (beta @ c > 0).astype(int)[..., None]

    gains = {name: bayes.decision_information([post], D[None], decide, 2, np.random.default_rng(5), outer=2000,
                                              inner=256, now_draws=50_000)
             for name, D in (("spread1", spread1), ("spread2", spread2))}
    closed = {name: bayes.two_option_gain(post.m, post.cov, c, D, post.s2)
              for name, D in (("spread1", spread1), ("spread2", spread2))}
    assert gains["spread1"] > 0.5 and gains["spread1"] > 3 * gains["spread2"]
    assert closed["spread1"] > 3 * closed["spread2"]
