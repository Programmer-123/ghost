"""The five newer packs (MOCK): their worlds' physics, sessions, determinism, small versions of K3 and K4, and the
measurability table. Owner: aryan."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from strike import sports
from strike.checks import fix_trials, k3_planted, kd, planted
from strike.kernel.event import MOCK
from strike.kernel.lint import lint
from strike.packs import NEW, badminton_smash_world, boxing_punch_world, cricket_bowling_world, javelin_throw_world
from strike.packs import packs, tennis_forehand_world

NEW_PACKS = [packs()[n] for n in NEW]


def test_the_five_are_registered_after_the_first_three() -> None:
    assert list(packs()) == ["squash", "golf_iron", "tennis_serve", *NEW]
    assert len(NEW) == 5 and all(lint(p) == [] for p in NEW_PACKS)


@pytest.mark.parametrize("pack", NEW_PACKS, ids=NEW)
def test_sessions_are_mock_seeded_and_null_shuffles_only_the_outcomes(pack) -> None:
    a, b = pack.world.session(3), pack.world.session(3)
    assert len(a) == 150 and len({e.block for e in a}) == 10 and {e.label for e in a} == {MOCK}
    assert [e.features for e in a] == [e.features for e in b] and [e.outcomes for e in a] == [e.outcomes for e in b]
    null = pack.world.session(3, null=True)
    assert [e.features for e in a] == [e.features for e in null]
    assert [e.outcomes for e in a] != [e.outcomes for e in null]
    for c in pack.outcome_names:
        assert sorted(e.outcomes[c] for e in a) == sorted(e.outcomes[c] for e in null)
    assert all(math.isfinite(v) for e in a for v in (*e.features.values(), *e.outcomes.values()))


@pytest.mark.parametrize("pack", NEW_PACKS, ids=NEW)
def test_kd_determinism(pack) -> None:
    check = kd(pack, "KD", draws=50)
    assert check.status == "PASS", check.line()


@pytest.mark.parametrize("pack", NEW_PACKS, ids=NEW)
def test_k3_small_planted_relations_are_found_on_held_out_blocks(pack) -> None:
    result, strikes = planted(pack, shuffles=120)  # the fewest shuffles that can reach p < 0.01
    check = k3_planted(pack.name, result, strikes, "K3")
    assert check.status == "PASS", check.line()


# Seed 0's misses, which validate's K4 counts among its own (K4bp 28/30, K4jt 8/10): for the boxer the perfect
# predictor also picks the elbow (it reaches the pad as well); the thrower's GP picks the knee. Both still help.
SEED_0_MISSES = {("boxing_punch", "step-short"): "elbow_deg +", ("javelin_throw", "aim-left"): "front_knee_deg +"}


@pytest.mark.parametrize("pack", NEW_PACKS, ids=NEW)
def test_k4_small_the_fix_undoes_each_planted_fault_and_really_helps(pack) -> None:
    trials = fix_trials(pack, per_fault=1, oracle_per_fault=1, draws=100)
    for t in trials:
        assert t["found"] == SEED_0_MISSES.get((pack.name, t["fault"]), t["planted"]), t
        assert t["gain"]["low"] > 0 and t["found_true_gain"] > 0  # predicted to help, and it does (MOCK)
        assert t["found_true_gain"] <= t["best_true_gain"] + 1e-9


@pytest.mark.parametrize("pack", NEW_PACKS, ids=NEW)
def test_every_usual_strike_hits_its_own_aim_and_the_safe_ranges_hold_it(pack) -> None:
    player = pack.world.player(5, pack.world.faults[0])
    assert player.target.loss({c: np.array([v]) for c, v in player.target.aim.items()})[0] == pytest.approx(0.0)
    for f in pack.features:
        if f.changeable:
            values = [e.features[f.name] for e in player.training]
            low, high = f.safe_range
            assert low <= float(np.median(values)) <= high, f.name


def test_forehand_topspin_dips_and_the_court_is_the_itf_one() -> None:
    assert tennis_forehand_world.NET_HEIGHT_M == 0.914
    u = tennis_forehand_world.usual_drive(np.random.default_rng(0))
    f = {c: np.array([u[c], u[c]]) for c in tennis_forehand_world.FEATURES}
    f["swing_path_deg"] = np.array([u["swing_path_deg"], u["swing_path_deg"] + 8.0])
    f["face_tilt_deg"] = np.array([u["face_tilt_deg"], u["face_tilt_deg"] - 0.3 * 8.0 / 0.7])  # same launch angle
    out = tennis_forehand_world.drive(f)
    assert out["spin_rpm"][1] > out["spin_rpm"][0] and out["landing_depth_m"][1] < out["landing_depth_m"][0]
    assert out["landing_depth_m"][0] == pytest.approx(tennis_forehand_world.AIM["landing_depth_m"], abs=0.01)


def test_shuttle_drag_and_the_bwf_net() -> None:
    assert badminton_smash_world.K_PER_M == pytest.approx(9.81 / 6.7 ** 2)
    assert badminton_smash_world.NET_HEIGHT_M == 1.524
    u = badminton_smash_world.usual_smash(np.random.default_rng(1))
    out = badminton_smash_world.smash({c: np.array([u[c]]) for c in badminton_smash_world.FEATURES})
    assert out["net_clearance_m"][0] > 0 and out["landing_side_m"][0] == pytest.approx(0.8, abs=0.01)
    assert out["landing_depth_m"][0] == pytest.approx(badminton_smash_world.AIM["landing_depth_m"], abs=0.01)


def test_bowling_a_firmer_front_knee_is_faster_and_lands_fuller() -> None:
    u = cricket_bowling_world.usual_ball(np.random.default_rng(2))
    f = {c: np.array([u[c], u[c]]) for c in cricket_bowling_world.FEATURES}
    f["front_knee_deg"] = np.array([u["front_knee_deg"], u["front_knee_deg"] + 10.0])
    out = cricket_bowling_world.bowl(f)
    assert out["release_speed_mps"][1] - out["release_speed_mps"][0] == pytest.approx(1.5)
    assert out["length_m"][1] < out["length_m"][0]  # a faster ball at the same angle bounces nearer the batter
    assert out["length_m"][0] == pytest.approx(cricket_bowling_world.AIM["length_m"], abs=0.01)


def test_punch_chord_and_impact_proxy() -> None:
    w = boxing_punch_world
    assert float(w.chord(np.array(180.0))) == pytest.approx(w.UPPER_ARM_M + w.FOREARM_M)
    u = w.usual_punch(np.random.default_rng(3))
    out = w.punch({c: np.array([u[c]]) for c in w.FEATURES})
    mass = w.ARM_KG + w.STEP_KG_PER_M * u["step_m"] + w.ELBOW_KG_PER_DEG * (u["elbow_deg"] - 90.0)
    assert out["impact_kgms"][0] == pytest.approx(mass * out["hand_speed_mps"][0])
    assert out["depth_error_cm"][0] == pytest.approx(0.0, abs=1e-9)
    moved = dict(u, guard_height_cm=u["guard_height_cm"] + 10.0)  # guard changes nothing, on purpose
    again = w.punch({c: np.array([moved[c]]) for c in w.FEATURES})
    assert all(np.array_equal(again[c], out[c]) for c in out)


def test_javelin_lift_lowers_the_best_release_angle_below_45() -> None:
    w = javelin_throw_world
    angles = np.arange(20.0, 50.0, 1.0)
    f = {c: np.full(angles.shape, v) for c, v in w.usual_throw(np.random.default_rng(4)).items()}
    f["release_angle_deg"] = angles
    best = float(angles[np.argmax(w.throw(f)["distance_m"])])
    assert 30.0 <= best < 45.0


def test_the_measurability_table_covers_every_number_of_every_pack() -> None:
    cells = sports.table()
    for name, pack in packs().items():
        mine = {c.name for c in cells if c.pack == name and c.kind != "extra"}
        assert mine == set(pack.feature_names) | set(pack.outcome_names)
    assert all(c.status in sports.STATUSES and c.reason.strip() and c.label == "ASSUMED" for c in cells)
    assert all(bool(c.kit) == (c.status != sports.MEASURABLE) for c in cells)
    shuttle = next(c for c in cells if c.name == "shuttle_speed_mps")
    assert shuttle.status == sports.NOT_MEASURABLE and "42 cm a frame" in shuttle.reason
    assert sports.per_frame_cm(100.0) == pytest.approx(41.67, abs=0.01)
    force = next(c for c in cells if c.pack == "boxing_punch" and c.name == "impact_force_n")
    assert force.kind == "extra" and "force sensor" in force.kit


def test_the_measurability_command_writes_a_report(tmp_path: Path, capsys) -> None:
    path = tmp_path / "sports.json"
    assert sports.main(["--json", str(path)]) == 0
    assert "ASSUMED" in capsys.readouterr().out.splitlines()[0]
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["report_only"] is True and data["label"] == "ASSUMED" and set(data["summary"]) == set(packs())
