"""The RULES fix finder's contact and face fixes on the MOCK hit table (no API, no real data).

Meeting the ball further in front (contact_forward) sends a forehand drive cross-court and
letting it come further back (contact_back) sends it towards the forehand wall. Closing the
face (close_face) lowers the launch and opening it (open_face, or firm_wrist) raises it. Every
slope here is ASSUMED, and the tests check directions and sizes, not that the slopes are right.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import statistics

import pytest

from coach.baseline import Noise
from coach.hits import HitTable, finite, load_mock
from coach.rules_fix import (
    AIM_MODELS, CONTACT_AIM_DEG_PER_M, ELEV_MODELS, FIX_COLUMNS, ROLL_CLOSES, FixError, _aim_error_deg,
    ball_model, change_for, contact_point, fly_to_front_wall, hit_prediction, side_of, smallest_fix,
)
from physics.wrist_face import FACE_PER_ROLL_DEG


def measured(table: HitTable) -> list[dict]:
    return [r for r in table.rows
            if all(finite(r.get(c)) is not None for c in
                   ("speed_launch_mps", "launch_elev_deg", "launch_dir_deg", "wall_x_m", "wall_y_m"))]


def shaped_table(aim_error_deg: float, height_error_m: float, hand: str = "right") -> HitTable:
    """The MOCK table with every measured hit relaunched so it misses the target by exactly
    aim_error_deg (+ = towards the forehand wall) and height_error_m (+ = too high), its wall point
    where ball.py's flight puts it, and its elbow bent enough that no fault rule fires."""
    base = load_mock()
    table = HitTable(session=base.session, rows=copy.deepcopy(base.rows), source=base.source, mock=True,
                     geometry=dataclasses.replace(base.geometry, hand=hand), geometry_label=base.geometry_label,
                     player=base.player)
    g, side = table.geometry, side_of(table)
    for r in measured(table):
        p0 = contact_point(table, r)
        az = math.degrees(math.atan2(g.target[0] - p0[0], p0[2])) + side * aim_error_deg
        speed, elev = r["speed_launch_mps"], r["launch_elev_deg"]
        for _ in range(6):  # Newton steps on the launch angle until the wall height is right
            y0 = fly_to_front_wall(p0, speed, elev, az)[1]
            y1 = fly_to_front_wall(p0, speed, elev + 1.0, az)[1]
            elev -= (y0 - (g.target[1] + height_error_m)) / (y1 - y0)
        wall = fly_to_front_wall(p0, speed, elev, az)
        r.update(launch_dir_deg=az, launch_elev_deg=elev, wall_x_m=g.forehand_x(wall[0]), wall_y_m=wall[1],
                 elbow_deg=150.0)
    return table


def fixes_offered(result: dict) -> set[str]:
    return {c["fix"] for c in result["candidates"]}


# ---- the ASSUMED ball models ------------------------------------------------------------------

def test_the_contact_point_turns_the_aim_and_the_forearm_roll_tilts_the_launch():
    k_aim, k_elev, basis = ball_model("hand_vs_front_foot_m")
    assert (k_aim, k_elev) == (-CONTACT_AIM_DEG_PER_M, 0.0) and basis.startswith("ASSUMED")
    k_aim, k_elev, basis = ball_model("forearm_roll_deg")
    assert (k_aim, k_elev) == (0.0, -ROLL_CLOSES * FACE_PER_ROLL_DEG) and basis.startswith("ASSUMED")
    assert ball_model("elbow_deg") is None  # no ball model: the learned model adds one
    assert set(AIM_MODELS).isdisjoint(ELEV_MODELS)


@pytest.mark.parametrize("hand", ["right", "left"])
@pytest.mark.parametrize("fix,way", [("contact_forward", -1), ("contact_back", +1)])
def test_meeting_the_ball_further_in_front_sends_it_cross_court(hand, fix, way):
    table = shaped_table(0.0, 0.0, hand)
    row = measured(table)[0]
    p = hit_prediction(table, row, change_for(fix, 0.1))
    turn = side_of(table) * (p["mid_k"]["launch_dir_deg"] - p["launch_dir_now_deg"])  # + = towards the forehand wall
    assert turn == pytest.approx(way * CONTACT_AIM_DEG_PER_M * 0.1)
    assert p["mid_k"]["launch_elev_deg"] == p["launch_elev_now_deg"]  # aim only


@pytest.mark.parametrize("fix,way", [("close_face", -1), ("open_face", +1), ("firm_wrist", +1)])
def test_closing_the_face_lowers_the_launch_and_opening_it_raises_it(fix, way):
    table = shaped_table(0.0, 0.0)
    row = measured(table)[0]
    p = hit_prediction(table, row, change_for(fix, 10))
    assert p["mid_k"]["launch_elev_deg"] - p["launch_elev_now_deg"] == pytest.approx(way * 10 * FACE_PER_ROLL_DEG)
    assert p["mid_k"]["launch_dir_deg"] == p["launch_dir_now_deg"]  # height only
    assert way * (p["mid_k"]["wall"][1] - p["wall_now"][1]) > 0  # the ball hits the front wall higher or lower


def test_firm_wrist_is_the_same_change_as_open_face():
    table = shaped_table(0.0, 0.2)
    row = measured(table)[0]
    a = hit_prediction(table, row, change_for("firm_wrist", 8))
    b = hit_prediction(table, row, change_for("open_face", 8))
    assert FIX_COLUMNS["firm_wrist"] == FIX_COLUMNS["open_face"]
    for k in ("low_k", "mid_k", "high_k"):
        assert a[k]["gain_cm"] == pytest.approx(b[k]["gain_cm"])


# ---- the rules that pick a fix ----------------------------------------------------------------

def test_a_ball_aimed_into_the_forehand_wall_gets_a_cross_court_fix():
    table = shaped_table(+3.0, 0.0)
    out = smallest_fix(table, table.rows)
    assert {"turn_shoulders_less", "contact_forward"} <= fixes_offered(out)
    assert fixes_offered(out).isdisjoint({"turn_shoulders_more", "contact_back", "close_face", "open_face"})
    contact = next(c for c in out["candidates"] if c["fix"] == "contact_forward")
    assert contact["aim_error_deg"] == pytest.approx(3.0, abs=0.01)
    assert contact["size"] == pytest.approx(3.0 / CONTACT_AIM_DEG_PER_M, abs=1e-3)  # 5 cm
    assert contact["clears_zero"] and contact["gain"]["mid"] > 0


def test_a_ball_aimed_cross_court_gets_a_fix_towards_the_forehand_wall():
    table = shaped_table(-3.0, 0.0)
    out = smallest_fix(table, table.rows)
    assert {"turn_shoulders_more", "contact_back"} <= fixes_offered(out)
    assert fixes_offered(out).isdisjoint({"turn_shoulders_less", "contact_forward"})


@pytest.mark.parametrize("height,fix", [(+0.3, "close_face"), (-0.3, "open_face")])
def test_a_ball_hit_too_high_gets_the_face_closed_and_too_low_gets_it_opened(height, fix):
    table = shaped_table(0.0, height)
    out = smallest_fix(table, table.rows, noise=Noise(0.05, "ASSUMED", "a quiet player, for the test"))
    assert fixes_offered(out) == {fix}  # on line, so no aim fix
    c = out["candidates"][0]
    assert math.copysign(1, c["height_error_deg"]) == math.copysign(1, height)
    assert c["column"] == "forearm_roll_deg"
    assert c["clears_zero"] and out["recommended"]["fix"] == fix


def test_a_ball_on_target_gets_no_fix():
    table = shaped_table(0.0, 0.0)
    out = smallest_fix(table, table.rows)
    assert out["candidates"] == [] and out["recommended"] is None


def test_contact_sizes_stay_inside_the_players_own_range():
    table = shaped_table(+20.0, 0.0)  # would need 33 cm further in front
    out = smallest_fix(table, table.rows)
    c = next(c for c in out["candidates"] if c["fix"] == "contact_forward")
    lo, hi = table.own_range("hand_vs_front_foot_m")
    now = statistics.median(v for v in (finite(r.get("hand_vs_front_foot_m")) for r in table.rows) if v is not None)
    assert c["capped_by_own_range"] and c["size"] < 20.0 / CONTACT_AIM_DEG_PER_M
    assert c["size"] == pytest.approx(hi - now, abs=1e-9)  # up to the top of the own range, no further
    assert lo < now < hi


def test_the_aim_error_the_tests_build_is_the_one_the_rule_reads():
    table = shaped_table(+2.5, 0.0)
    assert all(_aim_error_deg(table, r) == pytest.approx(2.5, abs=1e-9) for r in measured(table))


# ---- sizes the ghost can show -----------------------------------------------------------------

def test_contact_changes_are_in_metres_and_stop_at_half_a_metre():
    ch = change_for("contact_forward", 0.5)
    assert (ch.column, ch.delta) == ("hand_vs_front_foot_m", 0.5)
    assert change_for("contact_back", 0.2).delta == -0.2
    with pytest.raises(FixError, match="at most 0.5"):
        change_for("contact_forward", 0.51)
    with pytest.raises(FixError, match="above 0"):
        change_for("contact_back", 0)


def test_face_changes_move_the_forearm_roll_their_way():
    assert change_for("close_face", 10).delta == 10 * ROLL_CLOSES
    assert change_for("open_face", 10).delta == -10 * ROLL_CLOSES
