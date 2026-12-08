"""The population model: EM against closed forms, a likelihood that never drops, the new player's posterior."""

from __future__ import annotations

import numpy as np
import pytest

from population import model
from population import simulate as sim


def _pop(world: sim.World, players: int, hits: int, seed: int) -> sim.Population:
    return sim.draw(world, players, hits, np.random.default_rng(seed))


def test_u5_balanced_scalar_case_matches_the_closed_form_ml():
    rng = np.random.default_rng(5)
    P, n = 25, 6
    Y = 2.0 + 0.6 * rng.normal(size=(P, 1)) + 0.8 * rng.normal(size=(P, n))
    ref = model.oneway_ml(Y)
    st = model.Stats(n=np.full(P, float(n)), A=np.full((P, 1, 1), float(n)), b=Y.sum(1)[:, None], c=(Y ** 2).sum(1))
    for accelerate in (True, False):
        f = model.fit(st, shared_noise=True, accelerate=accelerate, tol=0.0, max_steps=20000 if accelerate else 4000)
        assert abs(float(f.W[0, 0]) - ref["w"]) < 1e-6
        assert abs(float(f.tau2[0]) - ref["tau2"]) < 1e-6
        assert abs(float(f.noise2[0]) - ref["s2"]) < 1e-6
        assert abs(float(f.loglik) - ref["loglik"]) < 1e-6


def test_closed_form_is_the_maximum_of_the_direct_likelihood():
    rng = np.random.default_rng(1)
    P, n = 8, 5
    Y = 0.5 * rng.normal(size=(P, 1)) + rng.normal(size=(P, n))
    ref = model.oneway_ml(Y)
    designs, ys = [np.ones((n, 1))] * P, list(Y)
    best = model.loglik_direct(designs, ys, np.ones((P, 1)), np.array([[ref["w"]]]), np.array([ref["tau2"]]),
                               np.full(P, ref["s2"]))
    assert best == pytest.approx(ref["loglik"], abs=1e-8)
    for dt, ds in ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05)):
        other = model.loglik_direct(designs, ys, np.ones((P, 1)), np.array([[ref["w"]]]),
                                    np.array([max(ref["tau2"] + dt, 1e-9)]), np.full(P, ref["s2"] + ds))
        assert other < best


@pytest.mark.parametrize("shrink", [True, False])
def test_fast_loglik_matches_the_slow_full_covariance_one(shrink):
    world = sim.body_world(0.6, metrics=2, seed=3)
    pop = _pop(world, 6, 7, seed=4)
    d = world.W.shape[0]
    st = sim.stats_of(pop)
    rng = np.random.default_rng(0)
    W = rng.normal(size=world.W.shape) * 0.3
    tau2, noise2 = rng.uniform(0.05, 0.3, size=d), rng.uniform(0.05, 0.2, size=6)
    shrunk = (1, 2) if shrink else ()
    omega2 = np.array([0.04, 0.09]) if shrink else None
    fast = model.loglik(st, pop.Z, W, tau2, noise2, omega2, shrunk)
    slow = model.loglik_direct(list(pop.X), list(pop.y), pop.Z, W, tau2, noise2, omega2, shrunk)
    assert float(fast) == pytest.approx(slow, rel=1e-10)


@pytest.mark.parametrize("case", ["related", "unrelated", "body-shrunk", "body-plain", "slow-em"])
def test_u8_em_loglik_never_drops(case):
    worlds = {"related": (sim.related_world(), False), "unrelated": (sim.unrelated_world(), False),
              "body-shrunk": (sim.body_world(0.7, seed=1), True), "body-plain": (sim.body_world(0.7, seed=1), True),
              "slow-em": (sim.related_world(), False)}
    world, metrics = worlds[case]
    pop = _pop(world, 30, 25, seed=11)
    Z = pop.Z if metrics else None
    f = model.fit(sim.stats_of(pop), Z, shrink=case != "body-plain", accelerate=case != "slow-em", tol=1e-12,
                  max_steps=400)
    assert f.trace.shape[0] > 3
    assert f.max_decrease <= 1e-9
    assert np.all(np.diff(f.trace) >= -1e-9)


def test_u8_a_broken_m_step_is_caught(monkeypatch):
    """The likelihood check can fail: an M step that overshoots the variances makes the trace drop."""
    pop = _pop(sim.related_world(), 30, 25, seed=12)
    real = model._m_step

    def broken(*args, **kwargs):
        par = real(*args, **kwargs)
        return model.Params(par.Wf, par.tau2 * 3.0, par.omega2, par.s2 * 0.3)

    monkeypatch.setattr(model, "_m_step", broken)
    f = model.fit(sim.stats_of(pop), accelerate=False, tol=0.0, max_steps=30)
    assert f.max_decrease > 1e-6


def test_u1_small_recovery_of_w_and_sigma_u():
    world = sim.body_world(0.5, metrics=2, seed=2)
    pop = _pop(world, 120, 40, seed=21)
    f = model.fit(sim.stats_of(pop), pop.Z, shrink=False, accelerate=True, tol=1e-10, max_steps=3000)
    assert np.linalg.norm(f.W - world.W) / np.linalg.norm(world.W) < 0.15
    assert np.linalg.norm(f.tau2 - world.tau ** 2) / np.linalg.norm(world.tau ** 2) < 0.25


def test_fast_and_plain_em_reach_the_same_answer():
    pop = _pop(sim.related_world(), 15, 20, seed=31)
    st = sim.stats_of(pop)
    a = model.fit(st, accelerate=True, tol=1e-13, max_steps=3000)
    b = model.fit(st, accelerate=False, tol=1e-13, max_steps=6000)
    assert float(a.loglik) == pytest.approx(float(b.loglik), abs=1e-5)
    assert np.allclose(a.W, b.W, atol=1e-3)


def test_unrelated_players_make_sigma_u_grow():
    rel = model.fit(sim.stats_of(_pop(sim.related_world(), 25, 30, seed=41)), accelerate=True, tol=1e-9)
    unr = model.fit(sim.stats_of(_pop(sim.unrelated_world(), 25, 30, seed=41)), accelerate=True, tol=1e-9)
    assert unr.tau2.sum() > 3.0 * rel.tau2.sum()


def test_posterior_with_a_known_noise_is_the_conjugate_answer():
    rng = np.random.default_rng(7)
    d, n = 4, 12
    m0, S0 = rng.normal(size=d), np.diag(rng.uniform(0.1, 1.0, size=d))
    X = rng.normal(size=(n, d))
    y = X @ rng.normal(size=d) + 0.3 * rng.normal(size=n)
    s2 = 0.09
    m, V, _, _ = model.posterior(m0, S0, X.T @ X, X.T @ y, float(y @ y), float(n), np.array(model.NU_MAX * 1e6),
                                 np.array(s2), passes=1)
    Vc = np.linalg.inv(np.linalg.inv(S0) + X.T @ X / s2)
    mc = Vc @ (np.linalg.solve(S0, m0) + X.T @ y / s2)
    assert np.allclose(V, Vc, atol=1e-10)
    assert np.allclose(m, mc, atol=1e-10)


def test_posterior_with_no_hits_is_the_prior_and_a_singular_prior_is_fine():
    m0, S0 = np.array([1.0, -1.0, 0.5]), np.diag([0.2, 0.0, 0.4])
    m, V, s2, nu = model.posterior(m0, S0, np.zeros((3, 3)), np.zeros(3), 0.0, 0.0, np.array(5.0), np.array(0.1))
    assert np.allclose(m, m0) and np.allclose(V, S0)
    assert float(s2) == pytest.approx(0.1) and float(nu) == pytest.approx(5.0)


def test_noise_prior_and_predictive_interval_shapes():
    nu, s0 = model.noise_prior(np.array([0.09, 0.1, 0.11, 0.08]), np.full(4, 50.0), 3)
    assert float(nu) >= model.NU_MIN and float(s0) > 0
    mean, lo, hi = model.predictive(np.zeros(2), np.eye(2) * 0.01, np.ones((5, 2)), np.array(0.1), np.array(10.0))
    assert mean.shape == (5,) and np.all(lo < mean) and np.all(hi > mean)


def test_bad_input_is_refused_in_plain_words():
    pop = _pop(sim.related_world(), 4, 5, seed=1)
    with pytest.raises(model.PopulationError, match="column 0"):
        model.fit(sim.stats_of(pop), np.zeros((4, 1)))
    with pytest.raises(model.PopulationError, match="rows"):
        model.fit(sim.stats_of(pop), np.ones((3, 1)))
    with pytest.raises(model.PopulationError):
        model.oneway_ml(np.ones((1, 4)))


def test_u8_a_broken_m_step_is_caught_in_the_fast_fit_too(monkeypatch):
    pop = _pop(sim.related_world(), 30, 25, seed=13)
    real = model._m_step

    def broken(*args, **kwargs):
        par = real(*args, **kwargs)
        return model.Params(par.Wf, par.tau2 * 3.0, par.omega2, par.s2 * 0.3)

    monkeypatch.setattr(model, "_m_step", broken)
    f = model.fit(sim.stats_of(pop), accelerate=True, tol=0.0, max_steps=30)
    assert f.max_decrease > 1e-6
