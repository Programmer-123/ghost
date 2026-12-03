"""The smallest fix on the made-up session (MOCK): edits in physics/ghost.py, sizes inside the player's own
range, the GP's predicted gain, and nothing returned when no low end is above zero."""

from __future__ import annotations

import shutil
import statistics
from pathlib import Path

import pytest

from coach.hits import REPO_ROOT
from coach.rules_fix import FIX_COLUMNS
from measure.hit_files import swing_path
from model import fix, store, synthetic
from model.data import dataset
from model.evaluate import evaluate, lobo

SWING = REPO_ROOT / "public" / "swings" / "swing_fh_over_rotation.json"


@pytest.fixture(scope="module")
def table():
    return synthetic.session(seed=0)


@pytest.fixture(scope="module")
def model(table):
    ds = dataset(table)
    return store.build(ds, evaluate(ds, lobo(ds), shuffles=0, models=("average", "gp"), do_ablation=False), "player1")


def block(table, name):
    return [r for r in table.rows if r["block"] == name]


def test_closed_face_hits_get_a_wrist_fix_from_the_watch_number(table, model) -> None:
    res = fix.search(model, table, block(table, "closed"), draws=200)
    best = res["best"]
    assert best is not None and best["fix"] in ("firm_wrist", "open_face")
    assert best["method"] == fix.ROLL and best["gain"]["low"] > 0
    lows = [c["gain"]["low"] for c in res["fixes"]]
    assert lows == sorted(lows, reverse=True) and all(lo > 0 for lo in lows)
    lo, hi = best["own_range"]
    assert lo - 1e-9 <= best["column_after"] <= hi + 1e-9
    assert res["not_checked"]["hold_wrist_cock"] == "it changes nothing the hit table measures"
    assert [h for h, _ in res["left_out"]] == [r["hit_id"] for r in block(table, "closed") if r["forearm_roll_deg"] is None]


def test_early_hits_get_contact_back_shifted_directly_without_skeletons(table, model) -> None:
    res = fix.search(model, table, block(table, "early"), draws=200)
    assert res["best"]["fix"] == "contact_back" and res["best"]["method"] == fix.SHIFTED
    assert res["best"]["changes"] == {"hand_vs_front_foot_m": pytest.approx(-res["best"]["size"])}
    assert "contact_forward" in res["not_checked"]  # already at the front of the own range


def test_sizes_stay_inside_the_own_range_and_the_edit_limit(table, model) -> None:
    hits = fix.Hits(model, table, block(table, "normal"))
    for name in ("contact_forward", "straighten_elbow", "firm_wrist"):
        sizes, own, why = fix.sizes_for(hits, name)
        assert why is None and len(sizes) == len(fix.SIZE_STEPS) and sizes == sorted(sizes)
        column, sign = FIX_COLUMNS[name]
        now = statistics.median(float(r[column]) for r in hits.rows)
        assert own[0] - 1e-6 <= now + sign * sizes[-1] <= own[1] + 1e-6


def test_nothing_is_returned_when_no_low_end_is_above_zero(table, model) -> None:
    rows = [dict(r) for r in block(table, "normal")]
    tx, ty = fix.Hits(model, table, rows).target
    for r in rows:  # every ball already on the target: any change can only move it away
        r["wall_x_m"], r["wall_y_m"] = tx, ty
    res = fix.search(model, table, rows, draws=200)
    assert res["tried"] and res["fixes"] == [] and res["best"] is None
    assert all(c["gain"]["low"] <= 0 for c in res["tried"])


def test_hits_with_no_wall_point_or_feature_are_left_out(table, model) -> None:
    rows = [dict(r) for r in block(table, "normal") if r["forearm_roll_deg"] is not None][:4]
    rows[0]["wall_y_m"] = None
    rows[1]["elbow_deg"] = None
    hits = fix.Hits(model, table, rows)
    assert dict(hits.left_out) == {rows[0]["hit_id"]: "no measured wall point",
                                   rows[1]["hit_id"]: "a model feature is missing"}
    res = fix.evaluate_change(fix.Hits(model, table, rows[:2]), "firm_wrist", 1.0)
    assert res["available"] is False and "no hit can be predicted" in res["why"]


def test_a_skeleton_is_edited_and_re_measured_with_the_real_measuring_code(table, model, tmp_path: Path) -> None:
    rows = [r for r in block(table, "early") if r["forearm_roll_deg"] is not None][:6]
    for r in rows:
        p = swing_path(table.session, r["hit_id"], tmp_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(SWING, p)
    hits = fix.Hits(model, table, rows, tmp_path)
    assert all(hits.skeletons[r["hit_id"]] is not None for r in rows)
    base = hits.base(rows[0]["hit_id"])
    assert base["elbow_deg"] is not None and base["hand_vs_front_foot_m"] is not None
    res = fix.search(model, table, rows, tmp_path, draws=200)
    by_fix = {c["fix"]: c for c in res["tried"]}
    back = by_fix["contact_back"]
    assert back["method"] == fix.SKELETON
    assert back["changes"]["hand_vs_front_foot_m"] < 0 and len(back["changes"]) > 1  # the whole body re-measured
    assert by_fix["firm_wrist"]["method"] == fix.ROLL  # no joint for the roll: the watch number is shifted
    assert "can't be re-measured" in res["not_checked"]["turn_shoulders_more"]  # this skeleton has no turn


def test_the_gain_range_is_ordered_and_reproducible(table, model) -> None:
    hits = fix.Hits(model, table, block(table, "closed"))
    a = fix.evaluate_change(hits, "firm_wrist", 10.0, draws=300)
    b = fix.evaluate_change(hits, "firm_wrist", 10.0, draws=300)
    g = a["gain"]
    assert g["low"] <= g["mid"] <= g["high"] and a == b
    assert g["miss_after_m"] < g["miss_now_m"] and "speed_change_mps" in g


def test_a_skeleton_file_is_re_measured_at_its_moment_of_contact_with_its_visibility() -> None:
    import numpy as np

    from coach.own_swing import demo_swing

    s = demo_swing(np.random.default_rng(2), "h", t_contact_s=0.5)
    s["metadata"] = {"t_contact_s": 0.5146, "sound_travel_s": 0.0146, "t_hit_s": 0.5}  # measure.build's file
    assert fix.contact_time(s) == 0.5  # the moment of contact, not when the racket's sound reached the phone
    s["metadata"] = {"t_contact_s": 0.5146}  # a file from before 3 Dec 2026
    assert fix.contact_time(s) == 0.5146
    s["metadata"] = {}
    assert fix.contact_time(s) == pytest.approx(s["frames"][s["contactFrame"]]["t"])
    for f in s["frames"]:
        f["visibility"] = [0.9] * 33
        f["visibility"][16] = 0.2  # a wrist the pose model hardly saw stays a guess (measure.body's VIS_MIN)
    pose = fix.swing_pose(s)
    assert pose.vis[0, 16] == pytest.approx(0.2) and pose.vis[0, 0] == pytest.approx(0.9)
    nums = fix.remeasure(s, "R", None)
    assert nums["elbow_deg"] is None and nums["hand_speed_mps"] is None  # the hitting wrist isn't measured
