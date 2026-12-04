"""fusion.noise: the likelihoods against textbook covariances, and the scales found on swings. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from fusion import noise, synth
from fusion.config import SOLVED, FusionConfig, FusionError

SOLVED_LIST = list(SOLVED)


def swing_like_times() -> np.ndarray:
    """22 frame times with a swing file's two frame rates."""
    return 7.0 + np.cumsum(np.concatenate([[0.0], np.full(6, 1 / 60), np.full(10, 1 / 240), np.full(5, 1 / 60)]))


def wnoa_covariance(t: np.ndarray, q: float) -> np.ndarray:
    """The covariance of positions under white noise on acceleration of strength q, started at rest at t[0]:
    q * integral of (t_i - s)(t_j - s) ds from 0 to the smaller of the two times."""
    tau = t - t[0]
    lo, hi = np.minimum.outer(tau, tau), np.maximum.outer(tau, tau)
    return q * lo * lo * (3.0 * hi - lo) / 6.0


def wander_covariance(t: np.ndarray, sd: float, tau: float) -> np.ndarray:
    """The covariance of a first-order Markov error: sd^2 exp(-|t_i - t_j| / tau)."""
    return sd * sd * np.exp(-np.abs(np.subtract.outer(t, t)) / tau)


def restricted(t: np.ndarray, z: np.ndarray, cov: np.ndarray) -> float:
    """-2 log p of z with its level and slope left free: the likelihood of everything in z but a straight line."""
    line = np.column_stack([np.ones(len(t)), t - t.mean()])
    A = np.linalg.qr(line, mode="complete")[0][:, 2:]
    S, y = A.T @ cov @ A, A.T @ z
    return float(np.linalg.slogdet(S)[1] + y @ np.linalg.solve(S, y))


def chains(seed: int = 0, count: int = 3) -> tuple[np.ndarray, np.ndarray]:
    t = swing_like_times()
    rng = np.random.default_rng(seed)
    z = 0.3 * np.sin(4.0 * (t - t[0]))[:, None] + rng.normal(size=(len(t), count)) * 0.03 + rng.normal(size=count)
    return t, z


SETTINGS = [(1e-4, 1e-4 * 1e3), (4e-4, 4e-4 * 10**5.5), (2.5e-3, 2.5e-3 * 1e2), (9e-4, 9e-4 * 1e7)]  # (sd^2, q)


def test_the_tables_are_the_restricted_likelihood() -> None:
    t, z = chains()
    look = noise.Lookup.build(noise.likelihood_tables(t, z, np.ones_like(z)), np.full(z.shape[1], len(t)))
    every = np.arange(z.shape[1])
    got = [float(look.cost(np.full((1, len(every)), var), np.full((1, len(every)), q), every)[0])
           for var, q in SETTINGS]
    want = [sum(restricted(t, z[:, c], wnoa_covariance(t, q) + var * np.eye(len(t))) for c in every)
            for var, q in SETTINGS]
    assert np.allclose(np.diff(got), np.diff(want), rtol=1e-7, atol=1e-6)


def test_the_tables_skip_missing_frames() -> None:
    t, z = chains(1, count=1)
    weight = np.ones_like(z)
    weight[[3, 4, 11], 0] = 0.0
    seen = weight[:, 0] > 0
    look = noise.Lookup.build(noise.likelihood_tables(t, z, weight), np.array([seen.sum()]))
    got = [float(look.cost(np.full((1, 1), var), np.full((1, 1), q), np.arange(1))[0]) for var, q in SETTINGS]
    want = [restricted(t[seen], z[seen, 0], wnoa_covariance(t, q)[np.ix_(seen, seen)] + var * np.eye(seen.sum()))
            for var, q in SETTINGS]
    assert np.allclose(np.diff(got), np.diff(want), rtol=1e-7, atol=1e-6)


def test_the_wandering_error_likelihood_matches_its_covariance_and_the_tables() -> None:
    t, z = chains(2)
    C = z.shape[1]
    weight = np.ones_like(z)
    q = np.array([40.0, 2.0, 0.3])
    sd_w, sd_b, tau = np.array([0.01, 0.02, 0.035]), np.array([0.05, 0.02, 0.004]), np.array([0.04, 0.02, 0.125])
    got = noise.bias_likelihood(t, z, weight, q, sd_w, sd_b, tau)
    want = [sum(restricted(t, z[:, c], wnoa_covariance(t, q[c]) + sd_w[g] ** 2 * np.eye(len(t))
                           + wander_covariance(t, sd_b[g], tau[g])) for c in range(C)) for g in range(3)]
    assert np.allclose(np.diff(got), np.diff(want), rtol=1e-7, atol=1e-6)
    # ... and it is on the same footing as the tables: the gain over white noise alone is the textbook gain.
    var = 0.03**2
    r = 10.0 ** np.array([4.0, 3.0, 2.5])  # on the tables' grid, so that nothing is interpolated
    look = noise.Lookup.build(noise.likelihood_tables(t, z, weight), np.full(C, len(t)))
    plain = float(look.cost(np.full((1, C), var), (var * r)[None, :], np.arange(C))[0])
    plain_want = sum(restricted(t, z[:, c], wnoa_covariance(t, var * r[c]) + var * np.eye(len(t))) for c in range(C))
    with_wander = noise.bias_likelihood(t, z, weight, var * r, sd_w[:1], sd_b[:1], tau[:1])[0]
    wander_want = sum(restricted(t, z[:, c], wnoa_covariance(t, var * r[c]) + sd_w[0] ** 2 * np.eye(len(t))
                                 + wander_covariance(t, sd_b[0], tau[0])) for c in range(C))
    assert np.isclose(plain - with_wander, plain_want - wander_want, rtol=1e-7, atol=1e-6)


def test_a_wandering_error_of_no_size_changes_nothing() -> None:
    t, z = chains(3)
    C = z.shape[1]
    var = 0.02**2
    r = 10.0 ** np.array([5.0, 3.5, 2.0])
    look = noise.Lookup.build(noise.likelihood_tables(t, z, np.ones_like(z)), np.full(C, len(t)))
    plain = float(look.cost(np.full((1, C), var), (var * r)[None, :], np.arange(C))[0])
    tiny = noise.bias_likelihood(t, z, np.ones_like(z), var * r, np.array([0.02]), np.array([1e-6]), np.array([0.05]))
    assert np.isclose(tiny[0], plain, rtol=1e-6, atol=1e-4)


def test_smooth_chains_is_the_most_probable_path() -> None:
    t, z = chains(4, count=2)
    weight = np.ones_like(z) / 0.03**2
    weight[5, 1] = 0.0
    q = np.array([30.0, 0.5])
    P, V = noise.smooth_chains(t, z, weight, q)
    K = len(t)
    for c in range(2):
        info = np.zeros((2 * K, 2 * K))
        for k, dt in enumerate(np.diff(t)):
            phi = np.array([[1.0, dt], [0.0, 1.0]])
            Q = q[c] * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
            step = np.hstack([-phi, np.eye(2)])
            info[2 * k:2 * k + 4, 2 * k:2 * k + 4] += step.T @ np.linalg.solve(Q, step)
        info[np.arange(K) * 2, np.arange(K) * 2] += weight[:, c]
        rhs = np.zeros(2 * K)
        rhs[::2] = weight[:, c] * z[:, c]
        x = np.linalg.solve(info, rhs)
        assert np.allclose(P[:, c], x[::2], atol=1e-9) and np.allclose(V[:, c], x[1::2], atol=1e-6)


# ---- the scales found on simulated swings -----------------------------------------------------------------------

def fitted(seed: int, sim: synth.SynthConfig = synth.SynthConfig(), config: FusionConfig = FusionConfig()
           ) -> tuple[synth.SynthSwing, noise.NoiseScales, np.ndarray, np.ndarray]:
    swing = synth.make_swing(seed, sim)
    z = swing.joints[:, SOLVED_LIST]
    seen = np.isfinite(z).all(axis=2)
    return (swing,) + noise.estimate(swing.times, z, seen, np.ones(seen.shape), config)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_white_noise_is_found_at_its_size(seed: int) -> None:
    swing, scales, P0, V0 = fitted(seed)
    assert np.isclose(scales.sd_plane, 0.015, rtol=0.12)
    assert np.isclose(scales.sd_depth, 0.06, rtol=0.15)
    assert scales.depth_bias_sd == 0.0  # the wandering error was tried and not kept
    assert scales.q["arm"] > 5 * scales.q["trunk"] > 5 * scales.q["leg"] > 0
    assert set(scales.source.values()) == {"estimated"}
    # The start it hands the solver has every joint in every frame, and is already closer than the raw joints.
    truth = swing.motion.joints(swing.rel)
    raw = swing.joints[:, SOLVED_LIST]
    assert np.isfinite(P0).all() and np.isfinite(V0).all()
    assert np.sqrt(np.mean((P0 - truth) ** 2)) < 0.4 * np.sqrt(np.nanmean((raw - truth) ** 2))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_markov_depth_noise_is_found_as_a_wandering_error(seed: int) -> None:
    sim = synth.SynthConfig(markov_depth=True)
    _, scales, _, _ = fitted(seed, sim)
    true_tau = -(1 / sim.rate_hz) / np.log(sim.markov_rho)
    assert np.isclose(scales.sd_plane, 0.015, rtol=0.12)
    assert np.isclose(scales.depth_bias_sd, sim.sd_depth, rtol=0.3)
    assert true_tau / 2.5 <= scales.depth_bias_tau_s <= true_tau * 2.5
    assert scales.sd_depth < 0.3 * scales.depth_bias_sd  # hardly any white noise is left in depth
    assert scales.depth_bias_gain > 100.0
    _, plain, _, _ = fitted(seed, sim, FusionConfig(depth_bias=False))
    assert plain.depth_bias_sd == 0.0 and plain.depth_bias_gain == 0.0


def test_scales_that_are_given_are_used_as_given() -> None:
    q = {"arm": 80.0, "trunk": 3.0, "leg": 0.5}
    _, scales, _, _ = fitted(0, config=FusionConfig(sd_plane=0.02, kappa=3.0, q=q, depth_bias=False))
    assert np.isclose(scales.sd_plane, 0.02) and np.isclose(scales.sd_depth, 0.06) and np.isclose(scales.kappa, 3.0)
    assert all(np.isclose(scales.q[g], q[g]) for g in q)
    assert set(scales.source.values()) == {"given"}
    assert scales.as_dict()["sd_plane_source"] == "given"


def test_q_can_be_fitted_per_joint_and_over_every_frame() -> None:
    _, group, _, _ = fitted(0)
    _, joint, _, _ = fitted(0, config=FusionConfig(q_per="joint"))
    _, whole, _, _ = fitted(0, config=FusionConfig(q_frames="all"))
    assert len(joint.q_joint) == 12
    assert len(set(np.round(group.q_per_joint(), 9))) == 3 and len(set(np.round(joint.q_per_joint(), 9))) > 3
    assert whole.q["arm"] != group.q["arm"]


def test_the_scales_are_fitted_on_the_full_rate_stretch() -> None:
    for seed in range(4):
        swing = synth.make_swing(seed)
        run = noise.dense_run(swing.times)
        first, last = swing.full_rate
        assert run.start in (first - 1, first) and run.stop - 1 in (last, last + 1)
    even = noise.dense_run(np.arange(30) / 120.0)
    assert (even.start, even.stop) == (0, 30)


def test_too_few_frames_are_refused() -> None:
    with pytest.raises(FusionError, match="at least 4 frames"):
        noise.estimate(np.arange(3.0), np.zeros((3, 12, 3)), np.ones((3, 12), bool), np.ones((3, 12)), FusionConfig())
