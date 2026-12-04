"""The toy worlds (MOCK): their physics, their null variants, and small versions of K3. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np

from strike.checks import k3_null, k3_planted, null_runs, planted
from strike.kernel.event import MOCK
from strike.packs import golf_iron, squash, tennis_serve
from strike.packs.golf_iron_world import FEATURES as GOLF_FEATURES
from strike.packs.golf_iron_world import flight
from strike.packs.tennis_serve_world import AIM, K_PER_M, NET_HEIGHT_M, serve, usual_serve
from strike.packs.tennis_serve_world import FEATURES as TENNIS_FEATURES


def test_sessions_are_mock_seeded_and_have_ten_blocks() -> None:
    for pack in (golf_iron.PACK, tennis_serve.PACK):
        a, b = pack.world.session(3), pack.world.session(3)
        assert len(a) == 150 and len({e.block for e in a}) == 10 and {e.label for e in a} == {MOCK}
        assert [e.features for e in a] == [e.features for e in b] and [e.outcomes for e in a] == [e.outcomes for e in b]


def test_null_sessions_keep_the_strikes_and_shuffle_the_outcomes() -> None:
    for pack in (golf_iron.PACK, tennis_serve.PACK):
        real, null = pack.world.session(4), pack.world.session(4, null=True)
        assert [e.features for e in real] == [e.features for e in null]
        for c in pack.outcome_names:
            assert sorted(e.outcomes[c] for e in real) == sorted(e.outcomes[c] for e in null)
        assert [e.outcomes for e in real] != [e.outcomes for e in null]


def test_golf_d_plane() -> None:
    def offline(face: float, path: float) -> float:
        f = {c: np.array([0.0]) for c in GOLF_FEATURES}
        f.update(club_speed_mps=np.array([38.0]), face_angle_deg=np.array([face]), club_path_deg=np.array([path]),
                 attack_angle_deg=np.array([-3.0]))
        out = flight(f)
        return float(out["offline_m"][0]), float(out["carry_m"][0])
    straight, carry = offline(2.0, 2.0)
    assert math.isclose(straight, carry * math.tan(math.radians(2.0)), rel_tol=1e-12)  # face = path: no curve
    assert offline(2.0, 0.0)[0] > 0 > offline(0.0, 2.0)[0]  # it starts along the face and curves away from the path


def test_tennis_drag_and_aim() -> None:
    assert abs(K_PER_M - 0.0203) < 1e-4  # rho C_d pi r^2 / (2 m) for 1.21 kg/m^3, 0.55, 33.5 mm, 57.7 g
    u = usual_serve(np.random.default_rng(0))
    out = serve({c: np.array([u[c]]) for c in TENNIS_FEATURES})
    assert abs(out["landing_depth_m"][0] - AIM["landing_depth_m"]) < 0.01
    assert abs(out["landing_side_m"][0] - AIM["landing_side_m"]) < 0.01
    assert out["net_clearance_m"][0] > 0 and out["in_box"][0] == 1.0 and NET_HEIGHT_M == 0.914


def test_k3_small_planted_relations_are_found() -> None:
    result, strikes = planted(golf_iron.PACK, shuffles=120)  # the fewest shuffles that can reach p < 0.01
    check = k3_planted("golf_iron", result, strikes, "K3b")
    assert check.status == "PASS" and all(p == 1 / 121 for p in check.data["p"].values())


def test_k3_small_null_p_values_look_uniform() -> None:
    runs = null_runs(golf_iron.PACK, runs=20, per_block=5, shuffles=49)
    p = np.array([r["p"] for r in runs])
    assert ((p > 0) & (p <= 1)).all() and 0.3 < p.mean() < 0.7
    assert k3_null(golf_iron.PACK, runs, "K3d").data["runs"] == 20


def test_k3_small_squash_null_runs() -> None:
    runs = null_runs(squash.PACK, runs=3, per_block=3, shuffles=19)
    assert [r["outcome"] for r in runs] == list(squash.PACK.outcome_names)
    assert all(0 < r["p"] <= 1 and r["strikes"] > 20 for r in runs)
    assert "squash null world" in k3_null(squash.PACK, runs, "K3f").what
