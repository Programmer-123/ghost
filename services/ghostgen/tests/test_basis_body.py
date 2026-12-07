"""The time basis and the body coordinates. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from ghostgen import body
from ghostgen.basis import Basis, BasisError, grid, max_gap_s
from physics.skeleton import BONES


def test_basis_is_orthonormal_over_the_window_and_draws_a_constant(basis):
    fine = np.linspace(basis.tau_min, basis.tau_max, 1301)
    phi = basis.phi(fine)
    assert np.allclose(phi.T @ phi / len(fine), np.eye(basis.k), atol=1e-8)
    w = basis.fit(fine, np.ones((len(fine), 1)))
    assert np.max(np.abs(phi @ w - 1.0)) < 0.005


def test_fit_copes_with_uneven_frames_and_slow_movement(basis):
    rng = np.random.default_rng(0)
    tau = np.sort(np.concatenate([np.linspace(-0.4, -0.15, 15), np.linspace(-0.15, 0.1, 61), np.linspace(0.1, 0.25, 9),
                                  rng.uniform(-0.4, 0.25, 5)]))
    y = np.sin(2 * np.pi * 3.0 * tau)[:, None]
    g = grid()
    assert np.max(np.abs(basis.phi(g) @ basis.fit(tau, y) - np.sin(2 * np.pi * 3.0 * g)[:, None])) < 0.02


def test_fit_at_broadcast_frame_rate_follows_the_frames(basis):
    tau = np.arange(-0.4, 0.2501, 1 / 25)
    y = np.sin(2 * np.pi * 2.0 * tau)[:, None]
    assert np.max(np.abs(basis.phi(tau) @ basis.fit(tau, y) - y)) < 0.05


def test_basis_errors_say_what_is_wrong(basis):
    with pytest.raises(BasisError, match="at least"):
        Basis(k=3)
    with pytest.raises(BasisError, match="one row of values per frame"):
        basis.fit(np.linspace(-0.4, 0.25, 30), np.ones((29, 1)))
    with pytest.raises(BasisError, match="two or more"):
        basis.lam(np.array([0.0]))


def test_grid_has_contact_on_a_frame_and_gaps_count_the_ends():
    g = grid()
    assert len(g) == 157 and np.min(np.abs(g)) == 0.0
    assert max_gap_s(np.array([-0.3, 0.0, 0.2])) == pytest.approx(0.3)
    assert max_gap_s(np.array([])) == pytest.approx(0.65)


def test_points_and_joints_round_trip_with_one_hip_point(preps):
    p = preps[0]
    J = body.to_joints(p.points, p.torso_m)
    joints = list(body.MODEL_JOINTS)
    assert np.allclose(J[:, joints], p.P[:, joints], atol=1e-12)
    assert np.allclose(J[:, 23], -J[:, 24]) and np.isnan(J[:, 1]).all()
    assert body.BODY_WEIGHT.sum() == pytest.approx(1.0) and body.BODY_WEIGHT[body.HIP_POINT] == pytest.approx(2 / 12)
    assert p.w.shape == (body.N_PTS * 3 * 16,)


def test_prepare_refuses_swings_it_cannot_fit(swings, basis):
    s = swings[0]
    t_hit = s["metadata"]["t_hit_s"]
    with pytest.raises(body.BodyError, match="frames inside the window"):
        body.prepare(dict(s, frames=s["frames"][:8]), t_hit, basis)
    holed = dict(s, frames=[dict(f, joints=[[0.0, 0.0, 0.0] if j == 16 and 20 < i < 60 else xyz
                                             for j, xyz in enumerate(f["joints"])]) for i, f in enumerate(s["frames"])])
    with pytest.raises(body.BodyError, match="right wrist is missing"):
        body.prepare(holed, t_hit, basis)
    with pytest.raises(body.BodyError, match="no moment of contact"):
        body.prepare(s, float("nan"), basis)


def test_a_joint_missing_in_a_few_frames_is_fitted_from_the_rest(swings, basis):
    s = swings[1]
    holed = dict(s, frames=[dict(f, joints=[[0.0, 0.0, 0.0] if j == 13 and i in (30, 31, 32) else xyz
                                             for j, xyz in enumerate(f["joints"])]) for i, f in enumerate(s["frames"])])
    a, b = body.prepare(s, s["metadata"]["t_hit_s"], basis), body.prepare(holed, s["metadata"]["t_hit_s"], basis)
    assert np.isnan(b.points[30, 3]).all() and np.max(np.abs(a.w - b.w)) < 0.02


def test_projection_puts_every_bone_on_the_players_length_and_carried_joints_follow(preps, gm):
    P = body.project_bones(preps[2].P, gm.bones, "R")
    assert set(gm.bones) == set(BONES) and body.bone_error_m(P, gm.bones) < 1e-9
    moved = preps[2].P.copy()
    moved[:, 16] += np.array([0.03, 0.0, 0.01])
    out = body.carry(moved, preps[2].P, "R")
    assert np.allclose(out[:, 20] - out[:, 16], preps[2].P[:, 20] - preps[2].P[:, 16])
    assert np.allclose(out[:, 5], preps[2].P[:, 5])
