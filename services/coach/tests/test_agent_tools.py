"""The coach agent's nine tools on the MOCK hit table (no API, no real data)."""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from coach import trial_log
from coach.baseline import for_table as baseline_for_table
from coach.hits import HitTable, load_mock
from coach.rules_fix import _aim_error_deg
from coach.tools import PREDICTIONS_FILE, CoachTools, ToolContext, ToolInputError

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]
RETEST = [f"mock-2026-12-05-{i:03d}" for i in range(17, 22)]
LABELS = {"MEASURED", "PREDICTED", "MOCK", "ASSUMED"}
COUNT_KEYS = {"hits", "auto", "hand", "failed", "clean_hits", "hit_no", "contact_frame", "rank", "hits_used",
              "hits_before", "hits_after", "hits_returned", "notes_in_notebook", "change_made_share", "clean_drives",
              "retest_balls", "balls_before", "balls_after", "training_drives_near", "needed"}
UNIT_SUFFIXES = ("_m", "_deg", "_mps", "_dps", "_ms", "_s")


def fixed_clock() -> datetime:
    return datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)


def make_tools(tmp_path: Path, table: HitTable | None = None) -> CoachTools:
    ctx = ToolContext(table=table or load_mock(), trials_dir=tmp_path / "trials",
                      players_dir=tmp_path / "players", clock=fixed_clock)
    return CoachTools(ctx)


def call(tools: CoachTools, name: str, **kwargs: Any) -> dict[str, Any]:
    """Call a tool the way the agent does: its numbers join this turn's allowed numbers."""
    result = getattr(tools, name)(**kwargs)
    json.dumps(result)  # plain JSON
    tools.ctx.allowed.add_result(result)
    return result


def on_target_table() -> HitTable:
    """Every launch aimed exactly at the target and every wall point on the target: nothing for the aim
    rule or the height rule to fix, and every change can only move the ball away."""
    table = copy.deepcopy(load_mock())
    for r in table.rows:
        if r["launch_dir_deg"] is not None:
            r["launch_dir_deg"] -= _aim_error_deg(table, r)
        if r["wall_y_m"] is not None:
            r["wall_y_m"] = float(table.geometry.target[1])
            r["wall_x_m"] = table.geometry.forehand_x(float(table.geometry.target[0]))
        r["elbow_deg"] = 150.0
    return HitTable(session=table.session, rows=table.rows, source=table.source, mock=True,
                    geometry=table.geometry, geometry_label=table.geometry_label, player=table.player)


def loose_numbers(x: Any, path: str = "") -> list[str]:
    """Paths of numbers that carry no unit and no label (counts and UI coordinates excepted)."""
    out: list[str] = []
    if isinstance(x, dict):
        if "value" in x and isinstance(x["value"], (int, float)) and not isinstance(x["value"], bool):
            if "unit" not in x or x.get("label") not in LABELS:
                out.append(path)
            return out
        for k, v in x.items():
            p = f"{path}.{k}"
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if k not in COUNT_KEYS and not (".display" in p and k.endswith(UNIT_SUFFIXES)):
                    out.append(p)
            elif isinstance(v, list) and k.startswith("range"):
                continue  # the ends of a labelled number's range
            else:
                out.extend(loose_numbers(v, p))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.extend(loose_numbers(v, f"{path}[{i}]"))
    return out


def labels_in(x: Any) -> set[str]:
    if isinstance(x, dict):
        found = {x["label"]} if isinstance(x.get("label"), str) else set()
        for v in x.values():
            found |= labels_in(v)
        return found
    if isinstance(x, list):
        return set().union(*(labels_in(v) for v in x)) if x else set()
    return set()


# ---- every number has a unit and a label --------------------------------------------------

def full_session(tools: CoachTools) -> list[dict[str, Any]]:
    out = [call(tools, "get_session"), call(tools, "get_history", n=12), call(tools, "get_swing", hit_id=LATE[3]),
           call(tools, "find_smallest_fix", hit_ids=LATE),
           call(tools, "simulate", hit_id=LATE[1], change="turn_shoulders_more", size=12.5),
           call(tools, "show", view="both", hit_id=LATE[1], caption="Hold the turn through contact",
                fix="turn_shoulders_more", size=12.5),
           call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5,
                hypothesis="Holding the turn at contact should bring the ball back towards the target")]
    out.append(call(tools, "compare_retest", prediction_id=out[-1]["prediction_id"], hit_ids=RETEST))
    out.append(call(tools, "remember", note="The late block came back once the turn was held at contact"))
    return out


def test_every_number_has_a_unit_and_a_label(tmp_path: Path) -> None:
    assert loose_numbers({"a": 1.0, "b": {"value": 2, "unit": "m"}}) == [".a", ".b"]  # the check bites
    for result in full_session(make_tools(tmp_path)):
        assert loose_numbers(result) == [], result


def test_nothing_from_the_mock_table_is_labelled_measured(tmp_path: Path) -> None:
    results = full_session(make_tools(tmp_path))
    assert all(r["mock"] is True and "MOCK" in r["warning"] for r in results)
    found = set().union(*(labels_in(r) for r in results))
    assert "MEASURED" not in found
    assert {"MOCK", "PREDICTED", "ASSUMED"} <= found


# ---- reading -------------------------------------------------------------------------------

def test_get_session_says_what_to_trust(tmp_path: Path) -> None:
    s = call(make_tools(tmp_path), "get_session")
    assert s["player"] == "player1" and s["hand"] == "right"
    assert s["trust"]["wall_time"]["failed"] == 1 and s["trust"]["contact_time"]["hand"] == 1
    assert [b["block"] for b in s["blocks"]] == ["normal", "late", "retest"]
    assert s["blocks"][1]["first_hit_id"] == LATE[0] and s["blocks"][1]["last_hit_id"] == LATE[-1]
    assert s["fix_finder"] == "RULES, not learned"


def test_get_swing_lists_what_was_not_measured(tmp_path: Path) -> None:
    s = call(make_tools(tmp_path), "get_swing", hit_id="mock-2026-12-05-012")
    assert s["quality"]["src_wall_time"] == "failed" and s["quality"]["clean"] is False
    assert s["ball"]["speed_launch_mps"] is None
    assert {"speed_launch_mps", "flight_time_s", "launch_dir_deg"} <= set(s["not_measured"])
    good = call(make_tools(tmp_path), "get_swing", hit_id=LATE[0])
    kmh, mps = good["ball"]["speed_launch_kmh"], good["ball"]["speed_launch_mps"]
    assert abs(kmh["value"] - 3.6 * mps["value"]) < 1 and kmh["unit"] == "km/h"
    assert mps["unc"] > 0


def test_unknown_hits_come_back_as_tool_errors(tmp_path: Path) -> None:
    with pytest.raises(ToolInputError, match="no hit"):
        call(make_tools(tmp_path), "get_swing", hit_id="h999")
    with pytest.raises(ToolInputError, match="between 1 and 200"):
        call(make_tools(tmp_path), "get_history", n=0)


# ---- the fix finder and the simulator -------------------------------------------------------

def test_the_late_block_gets_a_backed_fix(tmp_path: Path) -> None:
    f = call(make_tools(tmp_path), "find_smallest_fix", hit_ids=LATE)
    assert f["basis"] == "RULES, not learned" and f["decline"] is None
    assert f["recommended"]["fix"] == "turn_shoulders_more" and f["recommended"]["rank"] == 1
    assert set(f["not_checked"]) == {"early_wrist_snap", "over_rotation", "under_rotation", "stance_too_open",
                                     "rolled_wrist"}
    top = f["candidates"][0]
    assert top["size"]["label"] == "PREDICTED" and top["own_range"]["p90"]["label"] == "MOCK"
    # The late block turned less than the Normal block, so the change back to Normal comes first...
    assert top["change_from_usual"]["spreads_from_usual"]["value"] < -2
    assert top["size"]["value"] == pytest.approx(top["change_from_usual"]["usual"]["value"]
                                                 - top["change_from_usual"]["now"]["value"], abs=0.1)
    # ...because its gain beats what 5 retest balls can see.
    r = top["retest"]
    assert top["backed"] and r["beats_noise"] and r["balls_after"] == 5
    assert top["gain"]["low"]["value"] > r["detectable"]["value"] and r["detectable"]["label"] == "MOCK"
    assert r["measured_range"]["low"]["value"] < top["gain"]["low"]["value"]  # the balls' noise widens it
    assert r["measured_range"]["high"]["value"] > top["gain"]["high"]["value"]
    # Backed changes first, then by the low end among the rest.
    backed = [c["backed"] for c in f["candidates"]]
    assert backed == sorted(backed, reverse=True)
    rest = [c["gain"]["low"]["value"] for c in f["candidates"] if c["gain"] and not c["backed"]]
    assert rest == sorted(rest, reverse=True)
    assert f["baseline"]["label"] == "MOCK" and f["retest_noise"]["miss_spread"]["label"] == "MOCK"


@pytest.mark.parametrize("block", [range(1, 9), range(17, 22)], ids=["normal", "retest"])
def test_a_block_played_normally_gets_no_fix(tmp_path: Path, block: range) -> None:
    ids = [f"mock-2026-12-05-{i:03d}" for i in block]
    f = call(make_tools(tmp_path), "find_smallest_fix", hit_ids=ids)
    assert f["recommended"] is None and "no fix" in f["decline"].lower()
    assert all(not c["backed"] for c in f["candidates"])


def test_without_a_baseline_the_miss_spread_is_assumed(tmp_path: Path) -> None:
    ctx = ToolContext(table=load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                      clock=fixed_clock, baseline=None)
    f = call(CoachTools(ctx), "find_smallest_fix", hit_ids=LATE)
    assert f["baseline"]["frozen"] is False and f["retest_noise"]["miss_spread"] == {
        "value": 30, "unit": "cm", "label": "ASSUMED", "note": f["retest_noise"]["miss_spread"]["note"]}
    assert all("change_from_usual" not in c for c in f["candidates"])  # no usual swing to compare with
    assert f["recommended"]["fix"] == "turn_shoulders_more"


def test_no_fix_is_offered_when_nothing_clears_zero(tmp_path: Path) -> None:
    f = call(make_tools(tmp_path, on_target_table()), "find_smallest_fix", hit_ids=LATE)
    assert f["recommended"] is None
    assert "no fix" in f["decline"].lower() or "no change" in f["decline"].lower()


def test_simulate_returns_a_predicted_ball_with_a_range(tmp_path: Path) -> None:
    sim = call(make_tools(tmp_path), "simulate", hit_id=LATE[1], change="turn_shoulders_more", size=12.5)
    assert sim["available"] is True and sim["label"] == "PREDICTED"
    g = sim["gain"]
    assert g["low"]["value"] <= g["middle"]["value"] <= g["high"]["value"] and g["clears_zero"]
    assert sim["change"]["from"]["label"] == "MOCK" and sim["change"]["to"]["label"] == "PREDICTED"
    assert sim["ball_after"]["miss"]["value"] < sim["ball_now"]["miss"]["value"]


@pytest.mark.parametrize("change, size, message", [
    ("swing_harder", 5.0, "unknown fix"),
    ("turn_shoulders_more", 0.0, "above 0"),
    ("turn_shoulders_more", 500.0, "at most"),
    ("hold_wrist_cock", 5.0, "cannot be simulated"),
])
def test_simulate_refuses_bad_changes(tmp_path: Path, change: str, size: float, message: str) -> None:
    with pytest.raises(ToolInputError, match=message):
        call(make_tools(tmp_path), "simulate", hit_id=LATE[1], change=change, size=size)


def test_a_change_with_no_ball_model_says_so(tmp_path: Path) -> None:
    sim = call(make_tools(tmp_path), "simulate", hit_id=LATE[1], change="bend_elbow", size=5.0)
    assert sim["available"] is False and "no ball model" in sim["why"]


# ---- show ----------------------------------------------------------------------------------

def test_show_puts_the_predicted_point_on_the_wall_panel(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    out = call(tools, "show", view="wall", hit_id=LATE[1], caption="Hold the turn", fix="turn_shoulders_more",
               size=12.5)
    wall = out["display"]["wall"]
    assert wall["predicted"]["label"] == "PREDICTED"
    assert wall["target"] == {"wall_x_m": 0.8, "wall_y_m": 1.78, "label": "MOCK"}
    assert len(wall["same_block"]) == 7 and "ghost" not in out["display"]


def test_show_refuses_captions_with_numbers_no_tool_returned(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    with pytest.raises(ToolInputError, match="99"):
        call(tools, "show", view="wall", hit_id=LATE[1], caption="Turn 99 degrees more")
    call(tools, "find_smallest_fix", hit_ids=LATE)
    size = tools.ctx.fix_search_this_turn["recommended"]["size"]["value"]
    call(tools, "show", view="wall", hit_id=LATE[1], caption=f"The ghost turns {size} degrees more")
    with pytest.raises(ToolInputError, match="both fix and size"):
        call(tools, "show", view="ghost", hit_id=LATE[1], caption="x", fix="turn_shoulders_more")


# ---- the trial log -------------------------------------------------------------------------

def test_log_prediction_writes_a_chained_line(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    out = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5,
               hypothesis="Holding the turn at contact should bring the ball back")
    path = tmp_path / "trials" / PREDICTIONS_FILE
    assert trial_log.verify_chain(path) == 1
    entry = trial_log.find(path, out["prediction_id"])
    assert entry["time"] == "2026-12-05T10:30:00+00:00" and entry["mock"] is True
    assert entry["prev_hash"] == trial_log.GENESIS and entry["hash"].startswith(out["hash"])
    assert entry["gain_cm"]["low"] > 0 and entry["basis"] == "RULES, not learned"
    assert entry["speed_change_mps"] is None


def test_one_prediction_per_turn_and_only_when_a_retest_could_see_it(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    with pytest.raises(ToolInputError, match="could make things worse"):
        call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_less", size=5.0, hypothesis="less turn")
    with pytest.raises(ToolInputError, match="can only tell"):  # a low end above zero, but too small for 5 balls
        call(tools, "log_prediction", hit_ids=LATE, fix="firm_wrist", size=5.0, hypothesis="firm wrist")
    call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5, hypothesis="hold the turn")
    with pytest.raises(ToolInputError, match="one prediction per turn"):
        call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0, hypothesis="turn")
    tools.ctx.new_turn()
    call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0, hypothesis="turn")
    assert trial_log.verify_chain(tmp_path / "trials" / PREDICTIONS_FILE) == 2


def test_a_change_to_a_swing_never_played_is_not_offered_or_logged(tmp_path: Path) -> None:
    table = load_mock()
    tight = dataclasses.replace(baseline_for_table(table), near_radius=0.01)  # no training drive is near anything
    tools = CoachTools(ToolContext(table=table, trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                                   clock=fixed_clock, baseline=tight))
    f = call(tools, "find_smallest_fix", hit_ids=LATE)
    assert f["recommended"] is None
    top = f["candidates"][0]
    assert top["near_swings"]["training_drives_near"] == 0 and top["near_swings"]["needed"] == 6
    assert top["retest"]["beats_noise"] and not top["backed"]
    with pytest.raises(ToolInputError, match="never played"):
        call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.4, hypothesis="turn")


def test_the_logged_line_carries_the_retest_range_and_the_noise(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    out = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.4, hypothesis="turn")
    entry = trial_log.find(tmp_path / "trials" / PREDICTIONS_FILE, out["prediction_id"])
    n, g, rg = entry["noise"], entry["gain_cm"], entry["retest_gain_cm"]
    assert n["label"] == "MOCK" and n["balls_after"] == 5 and n["balls_before"] == out["predicted_gain"]["hits_used"]
    assert n["detectable_cm"] == pytest.approx(2 * n["se_cm"], abs=0.11) and g["low"] > n["detectable_cm"]
    assert rg["low"] < g["low"] < g["high"] < rg["high"]
    assert entry["near_hits"] >= 6 and entry["baseline"]["mock"] is True
    assert out["retest_range"]["low"]["value"] == round(rg["low"])


def test_the_hypothesis_is_number_checked(tmp_path: Path) -> None:
    with pytest.raises(ToolInputError, match="77"):
        call(make_tools(tmp_path), "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5,
             hypothesis="The ball lands 77 cm closer")


def test_the_hypothesis_must_say_the_gain_the_right_way_round(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    call(tools, "find_smallest_fix", hit_ids=LATE)
    with pytest.raises(ToolInputError, match=r"84 cm \(the tool says closer\)"):
        call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.4,
             hypothesis="Turning back to the usual swing lands it 84 cm further away")
    call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.4,
         hypothesis="Turning back to the usual swing lands it 84 cm closer")


# ---- direction words (audit H6) --------------------------------------------------------------

def test_signed_numbers_carry_the_word_they_are_quoted_with(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    found = call(tools, "find_smallest_fix", hit_ids=LATE)
    by_fix = {c["fix"]: c for c in found["candidates"]}
    top = found["candidates"][0]
    assert top["size"]["direction"] == "more" and top["gain"]["middle"]["direction"] == "closer"
    assert top["change_from_usual"]["spreads_from_usual"] == {**top["change_from_usual"]["spreads_from_usual"],
                                                              "value": -4.3, "direction": "less"}
    assert top["retest"]["measured_range"]["low"]["direction"] == "closer"
    assert by_fix["contact_back"]["size"]["direction"] == "further back"  # the fix's way, though size is positive
    assert by_fix["contact_back"]["own_range"]["p10"]["direction"] == "in front"
    assert by_fix["open_face"]["size"]["direction"] == "opens the face"
    assert by_fix["open_face"]["height_error"]["direction"] == "lower"
    assert by_fix["contact_back"]["aim_error"]["direction"] == "to the left"
    swing = call(tools, "get_swing", hit_id=LATE[1])
    assert swing["ball"]["launch_dir_deg"]["direction"] == "to the left"
    assert swing["body_at_contact"]["hand_vs_front_foot_m"]["direction"] == "in front"
    assert "direction" not in swing["ball"]["speed_launch_mps"]  # a speed has no way round
    trends = call(tools, "get_history", n=8)["trends"]
    assert trends["speed_launch_mps"]["change"]["direction"] == "less"
    assert trends["elbow_deg"]["change"]["direction"] == "more bent"
    assert trends["wall_y_m"]["change"]["direction"] == "lower"
    assert trends["launch_dir_deg"]["mean"]["direction"] == "to the left"
    assert "direction" not in trends["speed_launch_mps"]["sd"]
    sim = call(tools, "simulate", hit_id=LATE[1], change="contact_back", size=0.1)
    assert sim["change"]["size"]["direction"] == "further back"


def test_a_zero_has_no_direction(tmp_path: Path) -> None:
    from coach.tools import q

    assert "direction" not in q(0.004, "cm", "PREDICTED", sense="closer")  # rounds to 0 cm
    assert q(-12, "cm", "PREDICTED", sense="closer")["direction"] == "further away"
    assert q(5, "deg", "PREDICTED", sense="more", size_sign=-1.0)["direction"] == "less"


def test_an_edited_log_is_caught_and_never_written_onto(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    out = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5, hypothesis="hold it")
    path = tmp_path / "trials" / PREDICTIONS_FILE
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["gain_cm"]["middle"] = 5.0  # someone edits the prediction after the result is known
    path.write_text(json.dumps(entry, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(trial_log.TrialLogError, match="changed after it was written"):
        trial_log.verify_chain(path)
    tools.ctx.new_turn()
    with pytest.raises(ToolInputError, match="broken"):
        call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=10.0, hypothesis="turn")
    with pytest.raises(ToolInputError, match="changed after"):
        call(tools, "compare_retest", prediction_id=out["prediction_id"], hit_ids=RETEST)


def test_a_removed_line_breaks_the_chain(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    for fix, size in (("turn_shoulders_more", 12.5), ("turn_shoulders_more", 10.0)):
        call(tools, "log_prediction", hit_ids=LATE, fix=fix, size=size, hypothesis="test")
        tools.ctx.new_turn()
    path = tmp_path / "trials" / PREDICTIONS_FILE
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(lines[1] + "\n", encoding="utf-8")
    with pytest.raises(trial_log.TrialLogError, match="does not follow"):
        trial_log.verify_chain(path)


def test_compare_retest_scores_the_logged_prediction(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    pid = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5,
               hypothesis="hold it")["prediction_id"]
    tools.ctx.new_turn()
    out = call(tools, "compare_retest", prediction_id=pid, hit_ids=RETEST)
    m, v = out["measured"], out["verdict"]
    assert m["gain"]["label"] == "MOCK" and m["gain"]["unc"] > 0
    assert m["miss_after"]["value"] < m["miss_before"]["value"]
    assert v["direction_correct"] is True and 0 < v["change_made_share"] < 1
    entries = trial_log.read_log(tmp_path / "trials" / PREDICTIONS_FILE)
    assert [e["kind"] for e in entries] == ["prediction", "retest"]
    assert entries[1]["prediction_id"] == pid and entries[1]["prev_hash"] == entries[0]["hash"]


def test_compare_retest_takes_only_the_retest_the_code_picks_and_a_known_prediction(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    pid = call(tools, "log_prediction", hit_ids=LATE, fix="turn_shoulders_more", size=12.5,
               hypothesis="hold it")["prediction_id"]
    with pytest.raises(ToolInputError, match="picked by the code"):
        call(tools, "compare_retest", prediction_id=pid, hit_ids=LATE[:3])
    with pytest.raises(ToolInputError, match="no prediction"):
        call(tools, "compare_retest", prediction_id="pred-0000", hit_ids=RETEST)


# ---- the notebook --------------------------------------------------------------------------

def test_remember_keeps_one_line_for_next_session(tmp_path: Path) -> None:
    tools = make_tools(tmp_path)
    out = call(tools, "remember", note="Turn held at contact\n drops when tired")
    assert out["saved"] and out["notes_in_notebook"] == 1
    book = json.loads((tmp_path / "players" / "player1.json").read_text(encoding="utf-8"))
    assert book["notes"][0]["note"] == "Turn held at contact drops when tired"  # one line
    history = call(make_tools(tmp_path), "get_history", n=4)
    assert history["notebook"][0]["note"] == "Turn held at contact drops when tired"
    with pytest.raises(ToolInputError, match="limit is 200"):
        call(tools, "remember", note="x" * 201)
    with pytest.raises(ToolInputError, match="31"):
        call(tools, "remember", note="Lost 31 cm when tired")


def test_practice_on_the_mock_table_never_writes_the_real_trial_log() -> None:
    from coach.tools import MOCK_DIR, PLAYERS_DIR, TRIALS_DIR

    ctx = ToolContext.for_table(load_mock())
    assert ctx.trials_dir == MOCK_DIR / "trials" and ctx.players_dir == MOCK_DIR / "players"
    assert ctx.trials_dir != TRIALS_DIR and ctx.players_dir != PLAYERS_DIR
    real = copy.copy(load_mock())
    real.mock = False
    assert ToolContext.for_table(real).trials_dir == TRIALS_DIR
