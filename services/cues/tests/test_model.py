"""Tests for cues.model: the empirical Bayes response model. Owner: aryan."""

from __future__ import annotations

import numpy as np

from cues import model as md


def test_no_data_gives_the_prior_and_even_chances():
    post = md.posterior(md.empty_stats(3, 4))
    assert np.allclose(post.mean, 0.0)
    assert post.tau_at_floor.all()
    pb = md.best_probability(post, np.random.default_rng(0), 4000)
    assert np.allclose(pb.sum(axis=1), 1.0)
    assert np.abs(pb - 0.25).max() < 0.05


def test_posterior_matches_the_normal_normal_formula_at_the_chosen_tau():
    rng = np.random.default_rng(1)
    cue = np.repeat([0, 1, 2, 3], 8)
    z = np.array([1.5, 0.2, -0.8, 0.1])[cue] + 0.8 * rng.standard_normal(len(cue))
    stats = md.stats_from_rows(cue, z, 4)
    post = md.posterior(stats)
    n, s, _ = stats
    tau, mu, sig2 = post.tau[0], post.mu[0], post.sigma[0] ** 2
    prec = 1 / tau ** 2 + n[0] / sig2
    assert np.allclose(post.mean[0], (mu / tau ** 2 + s[0] / sig2) / prec)
    assert np.allclose(post.sd[0], np.sqrt(1 / prec))
    assert not post.tau_at_floor[0] and not post.tau_at_ceiling[0]
    assert np.argmax(post.mean[0]) == 0
    assert md.best_probability(post, np.random.default_rng(2), 4000)[0, 0] > 0.9


def test_a_players_posterior_never_moves_with_another_players_rows():
    stats = md.empty_stats(2, 4)
    md.add(stats, np.array([0, 1]), np.array([0.5, -0.3]))
    md.add(stats, np.array([2, 1]), np.array([0.1, 0.4]))
    a = md.posterior(stats)
    md.add(stats, np.array([0, 3]), np.array([0.0, 50.0]), mask=np.array([False, True]))
    b = md.posterior(stats)
    assert np.array_equal(a.mean[0], b.mean[0]) and np.array_equal(a.sd[0], b.sd[0])
    assert not np.array_equal(a.mean[1], b.mean[1])


def test_equal_cues_shrink_hard_to_one_mean():
    rng = np.random.default_rng(3)
    cue = np.repeat([0, 1, 2, 3], 15)
    z = 0.3 + 0.8 * rng.standard_normal(len(cue))
    post = md.posterior(md.stats_from_rows(cue, z, 4))
    raw = np.array([z[cue == j].mean() for j in range(4)])
    assert np.ptp(post.mean[0]) < 0.5 * np.ptp(raw)
