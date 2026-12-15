"""ChainSim at small sizes: packs, player invariants, the shot model, the truth, the tails. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from coachmodel import features as F
from coachmodel import params as P
from coachmodel import sim
from coachmodel import tails
from coachmodel import validate as V
from coachmodel.packs import make_named_pack, make_random_pack


def test_packs_follow_the_generator_rules():
    for pack in [make_named_pack(n) for n in P.NAMED_PACKS] + [make_random_pack(10000 + i) for i in range(5)]:
        assert pack.shared.sum() == 4
        assert np.allclose(pack.Q, pack.Q.T) and np.linalg.eigvalsh(pack.Q).min() > 0
        cos = pack.A[0] @ pack.A[1] / np.linalg.norm(pack.A[0]) / np.linalg.norm(pack.A[1])
        assert abs(cos) <= 0.95 and all(4 <= (pack.A[r] != 0).sum() <= 5 for r in (0, 1))
        assert np.all(np.diag(pack.S) == 0) and np.all(((pack.S != 0).sum(0) >= 1) & ((pack.S != 0).sum(0) <= 2))
    wd, tp = make_named_pack("wall_drive"), make_named_pack("target_pitch")
    assert wd.geom["D"] == 6.0 and wd.chi == 0.6 and wd.geom["tin"] == 0.43 and tp.chi == 0.0
    assert make_named_pack("net_serve").physics == "box"
    with pytest.raises(P.CoachModelError):
        make_random_pack(101)


def test_player_invariants_hold():
    rows = V.check_simulator(n_players=1)
    assert [r["status"] for r in rows] == ["PASS"] * len(rows), [r for r in rows if r["status"] != "PASS"]


def test_noise_model_cancels_at_the_target():
    pack = make_named_pack("wall_drive")
    pl, dr = sim.make_player(pack, (3, 3), "nominal", "elite", 50)
    assert np.allclose(pl.Pi @ pl.Pi, pl.Pi) and np.allclose((pl.A_p * pl.d) @ pl.Pi, pl.A_p * pl.d)
    eps = (dr.xi - pl.gamma * dr.xi @ pl.Pi) * pl.d
    assert np.allclose(eps @ pl.A_p.T, (1 - pl.gamma) * (dr.xi * pl.d) @ pl.A_p.T)


def test_determinism_by_seed():
    pack = make_named_pack("net_serve")
    a = sim.truth(pack, *sim.make_player(pack, (5, 1), "nominal", "rec", 60))
    b = sim.truth(pack, *sim.make_player(pack, (5, 1), "nominal", "rec", 60))
    c = sim.truth(pack, *sim.make_player(pack, (5, 2), "nominal", "rec", 60))
    assert np.array_equal(a.G, b.G) and not np.array_equal(a.G, c.G)


def test_warp_keeps_the_baseline_mean_aim():
    pack = make_named_pack("wall_drive")
    pl, dr = sim.make_player(pack, (9, 9), "warp", "club", 40)
    big = sim.make_draws(np.random.default_rng(1), 200_000, "warp")
    sh = sim.shots(pack, pl, big)
    assert abs(sh["a"].mean() - pl.tau[0] - pl.beta[0]) < 0.02 and abs(sh["b"].mean() - pl.tau[1] - pl.beta[1]) < 0.02


def test_instructed_shift_moves_the_cued_slot_and_reaims():
    pack = make_named_pack("wall_drive")
    pl, _ = sim.make_player(pack, (4, 4), "nominal", "club", 60)
    shift, g = sim.cue_shifts(pack, pl)
    assert np.allclose(shift[np.arange(P.N_CAND), F.CAND_SLOT], g)
    raw_aim = (g[:, None] * (np.eye(P.K)[F.CAND_SLOT] + pl.S_p[:, F.CAND_SLOT].T)) @ pl.A_p.T
    assert np.allclose(shift @ pl.A_p.T, (1 - pl.rho) * raw_aim, atol=1e-9)
    assert np.all(np.sign(g) == F.CAND_SIGN)


def test_tails_floor_and_slow_reference():
    wg = P.NAMED_SETTINGS["wall_drive"]["geom"]
    out = tails.wall(np.array([0.5, 30.0]), np.array([0.0, 4.0]), np.array([0.0, 0.0]), wg)
    assert np.all(np.isfinite(out.score)) and out.score[0] > -20 and out.miss_v[0] == -wg["y_t"]
    x_ref, y_ref = V.slow_wall(30.0, 4.0, 3.0, wg)
    fast = tails.wall(np.array([30.0]), np.array([4.0]), np.array([3.0]), wg)
    assert abs(fast.miss_u[0] - x_ref) < 1e-3 and abs(fast.miss_v[0] + wg["y_t"] - y_ref) < 1e-3
    bg = P.NAMED_SETTINGS["net_serve"]["geom"]
    X, Z, hn = V.slow_box(42.0, -6.0, 2.0, bg)
    fb = tails.box(np.array([42.0]), np.array([-6.0]), np.array([2.0]), bg)
    assert abs(fb.miss_v[0] + bg["x_t"] - X) < 1e-2 and abs(fb.miss_u[0] + bg["z_t"] - Z) < 1e-2
    a0, b0 = tails.aim_angles("box", bg, 42.0)
    hit = tails.box(np.array([42.0]), np.array([a0]), np.array([b0]), bg)
    assert np.hypot(hit.miss_u[0], hit.miss_v[0]) < 1e-6 and bool(hit.inn[0])
    assert tails.aim_angles("wall", P.NAMED_SETTINGS["target_pitch"]["geom"], 3.0) is None


def test_test_block_and_observation_shapes():
    pack = make_named_pack("wall_drive")
    pl, _ = sim.make_player(pack, (6, 6), "nominal", "rec", 60)
    inst, ctrl = sim.run_block(pack, pl, sim.cand_index(2, 1, 2.0), np.random.default_rng(0))
    assert len(inst) == len(ctrl) == P.TEST_SHOTS and inst.w.shape == (P.TEST_SHOTS, P.K)
    assert sim.cand_text(sim.cand_index(2, 1, 2.0)) == "arm_lag +2 sd"
