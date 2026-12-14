"""Tests for the smoother: its Jacobian, a noiseless recovery and the swap test. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from bodymesh.compare import bone_spread, joint_errors
from bodymesh.core import BONES, N_JOINTS
from bodymesh.refine import SETTINGS, Problem, WatchRates, initial, median_lengths, refine
from bodymesh.sim import WORLD, make_clip

TINY = replace(WORLD, window_s=(-0.02, 0.02), mesh_every=4)
CLEAN = replace(WORLD, mesh_sd=0.0, mesh_depth_scale=1.0, mesh_root_bias=0.0, mesh_swap_rate=0.0, uv_sd_px=0.0,
                uv_outliers=0.0, uv_missing=0.0)


def test_jacobian_matches_finite_differences():
    s = make_clip(50_200, TINY)
    T = len(s.clip.times)
    rates = WatchRates(t=s.clip.times[:-1] + 0.001, rate=np.full(T - 1, 5.0), sd=np.ones(T - 1), hand="R")
    plain = replace(SETTINGS, smooth_huber=0.0)  # Huber's reweighting off: the weights then do not move with x
    p = Problem(s.clip, plain, s.clip.mesh, median_lengths(s.clip.mesh), huber=1e9, rates=rates)
    x = np.concatenate([initial(s.clip, s.clip.mesh).ravel(), median_lengths(s.clip.mesh) + 0.01, [0.9]])
    x = x + np.random.default_rng(1).normal(size=x.shape) * 1e-3
    _, _, J, r = p.evaluate(x)
    h = 1e-6
    rng = np.random.default_rng(2)
    for col in list(rng.choice(p.nX, 40, replace=False)) + list(range(p.nX, p.n)):
        xp, xm = x.copy(), x.copy()
        xp[col] += h
        xm[col] -= h
        num = (p.evaluate(xp)[3] - p.evaluate(xm)[3]) / (2 * h)
        assert np.allclose(J[:, col].toarray().ravel(), num, atol=1e-4 * max(1.0, np.abs(num).max())), col


def test_noiseless_inputs_are_recovered():
    s = make_clip(50_201, CLEAN)
    r = refine(s.clip)
    assert np.median(joint_errors(r.X, s.truth)) < 0.004  # 4 mm: the smoothness prior's small pull at contact
    assert np.allclose(r.lengths, s.lengths, atol=0.005)  # the priors' pull: a MAP estimate, not an exact solve
    assert not r.swaps.any()


def test_refined_bones_hold_and_planted_swaps_are_found(clips, refined):
    for s, r in zip(clips, refined):
        assert np.nanmax(bone_spread(r.X)) <= 0.01
        assert r.X.shape == (len(s.clip.times), N_JOINTS, 3) and r.lengths.shape == (len(BONES),)
    s = make_clip(50_202, replace(WORLD, mesh_swap_rate=0.3))
    r = refine(s.clip)
    assert s.planted.any()
    assert (r.swaps == s.planted).all(axis=1).mean() >= 0.8


def test_same_seed_same_answer():
    a, b = make_clip(50_203, TINY), make_clip(50_203, TINY)
    assert np.array_equal(a.clip.mesh, b.clip.mesh) and np.array_equal(a.clip.uv, b.clip.uv, equal_nan=True)


def test_the_solver_says_why_it_stopped():
    # added after the review: a stall (no step accepted) is no longer counted as converged
    from bodymesh.refine import solve

    s = make_clip(50_204, TINY)
    p = Problem(s.clip, SETTINGS, s.clip.mesh, median_lengths(s.clip.mesh), huber=SETTINGS.huber)
    x0 = np.concatenate([initial(s.clip, s.clip.mesh).ravel(), median_lengths(s.clip.mesh), [1.0]])
    _, short = solve(p, x0, 1)
    assert short["stop"] == "step_limit" and short["steps"] == 1 and not short["converged"]
    x, long = solve(p, x0, 200, tries=25)
    assert long["stop"] == "converged" and long["converged"] and long["cost"] < short["cost"]
    _, again = solve(p, x, 5, tries=1)  # from the minimum one damping try finds no lower cost, or a negligible one
    assert again["stop"] in ("stalled", "converged")
    assert (again["stop"] == "stalled") == (again["steps"] == 0)
