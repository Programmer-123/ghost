"""Tests for feasible.sim: the MOCK players, the mirror and the planted ghosts. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from feasible import envelope as envm
from feasible import sim
from feasible.check import bone_change, joint_excess
from feasible.core import BONE_TOL, JOINTS
from feasible.signals import joint_angles, swing_signals
from feasible.validate import JOINT_FIXES, planted_ghost
from physics.ghost import apply_fix
from physics.skeleton import bone_lengths, to_array


def _one(seed: int = 7):
    rng = np.random.default_rng(seed)
    player = sim.draw_player(rng)
    motions = sim.draw_swing(player, rng)
    P, contact = sim.swing_array(motions, player.body)
    return player, motions, P, contact


def test_the_skeleton_keeps_every_bone_length():
    _, _, P, _ = _one()
    L = bone_lengths(P, "R")
    assert np.nanmax(np.ptp(L, axis=0)) < 1e-9


def test_the_left_handed_mirror_reads_like_the_right_hander():
    _, _, P, contact = _one()
    right = joint_angles(P, "R", contact)
    left = joint_angles(sim.mirror_array(P), "L", contact)
    for j in JOINTS:
        assert np.allclose(right[j], left[j], atol=1e-9), j


def test_every_joint_fix_runs_on_a_mock_swing_and_keeps_the_bones():
    _, _, P, contact = _one()
    base = swing_signals(P, sim.FPS, contact, "R")
    sizes = {"elbow_bend": 5.0, "shoulder_turn": 5.0, "wrist_early": 15.0, "stance_open": 5.0, "contact_shift": 0.02}
    from physics.ghost import FIXES
    for fix in JOINT_FIXES:
        G = to_array(apply_fix(sim.to_swing(P, contact, "t"), fix, sizes[FIXES[fix][0]]))
        g = swing_signals(G, sim.FPS, contact, "R")
        assert bone_change(g, base) <= BONE_TOL, fix


def test_a_planted_ghost_sits_at_its_target_on_one_joint_only():
    player, _, _, contact = _one(11)
    rng = np.random.default_rng(12)
    planted = envm.support([swing_signals(sim.swing_array(sim.draw_swing(player, rng), player.body)[0], sim.FPS,
                                          contact, "R") for _ in range(150)])
    for joint, mode in (("elbow", "speed"), ("knee", "amount")):
        P, why = planted_ghost(player, sim.draw_swing(player, np.random.default_rng(13)), planted, joint, mode, 0.3,
                               contact)
        assert P is not None, why
        ex = joint_excess(swing_signals(P, sim.FPS, contact, "R"), planted)
        assert abs(ex[joint] - 0.3) < 2e-3
        assert max(v for j, v in ex.items() if j != joint) <= 0
    # Speeding the elbow of this base swing also pushes another joint past: refused, and it says so.
    P, why = planted_ghost(player, sim.draw_swing(player, np.random.default_rng(14)), planted, "elbow", "speed", 0.3,
                           contact)
    assert P is None and "another joint" in why


def test_noise_is_three_times_larger_along_depth():
    P = np.zeros((2000, 35, 3))
    N = sim.add_noise(P, np.random.default_rng(0))
    sd = N.reshape(-1, 3).std(axis=0)
    assert abs(sd[2] / sd[0] - 3.0) < 0.1 and abs(sd[0] - 0.005) < 2e-4


def test_the_bone_rule_catches_a_planted_forearm_stretch():
    from feasible.check import verdict
    from feasible.envelope import population
    from feasible.signals import swing_signals
    from physics import skeleton as sk
    rng = np.random.default_rng(21)
    player = sim.draw_player(rng)
    P, contact = sim.swing_array(sim.draw_swing(player, rng), player.body)
    G = P.copy()
    shift = 0.05 * (G[:, sk.R_WR] - G[:, sk.R_EL])  # the forearm 5% longer in every frame
    for k in (sk.R_WR, sk.R_INDEX, sk.R_PINKY, sk.R_THUMB, sk.RACKET_TIP, sk.RACKET_THROAT):
        G[:, k] = G[:, k] + shift
    base, ghost = swing_signals(P, sim.FPS, contact, "R"), swing_signals(G, sim.FPS, contact, "R")
    assert bone_change(ghost, base) == pytest.approx(0.05, abs=0.002)
    v = verdict(ghost, population(), base)
    assert v.verdict == "INFEASIBLE" and v.binding_joint == "bones" and v.excess_pct == pytest.approx(3.0, abs=0.2)


def test_a_committed_real_swings_contact_shift_ghosts_keep_their_bones():
    from feasible import io
    from feasible.check import bone_change_registered
    from feasible.signals import swing_signals
    from physics.ghost import apply_fix
    swing = io.read_swing(io.REPO_ROOT / io.COMMITTED_SWINGS[0])
    P, fps, c, hand = io.even_run(swing)
    base = swing_signals(P, fps, c, hand)
    old = []
    for fix, size in (("contact_forward", 0.025), ("contact_back", 0.05)):
        G, gfps, gc, _ = io.even_run(apply_fix(swing, fix, size, hand=hand))
        ghost = swing_signals(G, gfps, gc, hand)
        assert bone_change(ghost, base) <= BONE_TOL, fix
        old.append(bone_change_registered(ghost, base))
    assert max(old) > BONE_TOL  # the registered rule misfired on these, which is why it was replaced
