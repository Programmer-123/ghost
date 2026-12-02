"""The reference tools as the coach agent sees them (coach/reference_tools.py). MOCK DATA, no API calls.

Each tool runs on the MOCK hit table against the MOCK reference set, through the same wrapper the agent uses
where it matters (JSON out, numbers the checker can vouch for, pictures as image blocks).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coach import reference_tools as rt
from coach.baseline import for_table as baseline_for_table
from coach.hits import HitTableError, load_mock
from coach.numbers import AllowedNumbers
from coach.session_agent import SessionAgent, system_prompt
from coach.tests.test_blind_trials import clock, dressed
from coach.tests.test_session_agent import FakeClient, kinds, reply, text, tool
from coach.tools import CoachTools, ToolContext, ToolInputError, q
from proshape import PHASES as PRO_PHASES
from proshape.template import MIN_GROUP_SWINGS, build
from proshape.tests.test_proshape import _record, _write_groups, swing_gl, swing_json
from reference.compare import CANNOT
from reference.difference import NOT_SUPPORTED, SUPPORTED
from reference.features import FEATURE_NAMES

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]
MOCK_SESSION = "mock-2026-12-05"


def context(tmp_path: Path, table: Any = None, **kw: Any) -> ToolContext:
    return ToolContext(table=table if table is not None else load_mock(), trials_dir=tmp_path / "trials",
                       players_dir=tmp_path / "players", clock=clock, **kw)


def tools(tmp_path: Path, ctx: ToolContext | None = None, source: rt.ReferenceSource | None = None,
          **kw: Any) -> rt.ReferenceTools:
    ctx = ctx if ctx is not None else context(tmp_path)
    kw.setdefault("pro_template", None)
    kw.setdefault("results_path", tmp_path / "no-results.json")  # no virtual watch check yet: trusted is None
    return rt.ReferenceTools(ctx, CoachTools(ctx), source or rt.ReferenceSource.mock_set(),
                             sheets_dir=tmp_path / "sheets", **kw)


def run_json(call: Any) -> str:
    return json.dumps(call(), ensure_ascii=False)


def feature(result: dict[str, Any], name: str) -> dict[str, Any]:
    return next(f for f in result["features"] if f["feature"] == name)


@pytest.fixture(autouse=True)
def _no_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (rt.REFERENCE_ENV, rt.SESSION_ENV, rt.PLAYER_ENV):
        monkeypatch.delenv(name, raising=False)


# ---- when the tools are on ---------------------------------------------------------------------

def test_on_the_mock_table_the_tools_are_off_until_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    table = load_mock()
    assert rt.source_for(table) is None  # the MOCK coaching demo keeps its tools and prompt
    assert rt.source_for(table, asked=True).mock  # watch-both asks for them
    monkeypatch.setenv(rt.REFERENCE_ENV, "1")
    assert rt.source_for(table).mock and rt.reference_available(table)
    monkeypatch.setenv(rt.REFERENCE_ENV, "0")
    assert rt.source_for(table, asked=True) is None and not rt.reference_available(table, asked=True)


def _template_file(sessions: Path, session: str, player: str) -> Path:
    path = sessions / session / "reference" / f"template-{player}.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    return path


def test_a_real_session_uses_the_newest_template_on_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = tmp_path / "sessions"
    assert rt.find_template(sessions) is None
    _template_file(sessions, "2026-12-05-data1", "ref1")
    _template_file(sessions, "2026-12-07-data2", "ref1")
    assert rt.find_template(sessions) == ("2026-12-07-data2", "ref1")
    monkeypatch.setenv(rt.SESSION_ENV, "2026-12-05-data1")
    assert rt.find_template(sessions) == ("2026-12-05-data1", "ref1")
    monkeypatch.delenv(rt.SESSION_ENV)
    (sessions / "2026-12-07-data2" / "reference" / "template-lefty.json").write_text("{}", encoding="utf-8")
    with pytest.raises(HitTableError, match=rt.PLAYER_ENV):
        rt.find_template(sessions)
    monkeypatch.setenv(rt.PLAYER_ENV, "lefty")
    assert rt.find_template(sessions) == ("2026-12-07-data2", "lefty")


# ---- 1 and 2: list_references, compare_to_reference ------------------------------------------------

def test_list_references_says_whose_hits_the_template_holds(tmp_path: Path) -> None:
    out = tools(tmp_path).list_references()
    assert out["label"] == "MOCK" and out["mock"] is True and "MOCK data" in out["warning"]
    assert out["shown_as"] == "REFERENCE" and out["in_use"]["player_id"] == "ref1"
    assert out["in_use"]["clean_hits"] >= 15 and out["in_use"]["template_skeleton"] is True
    assert out["reference_sets"][0]["player_id"] == "ref1" and "never the fix" in out["note"]


def test_compare_to_reference_gives_every_feature_with_numbers_the_checker_can_vouch_for(tmp_path: Path) -> None:
    out = tools(tmp_path).compare_to_reference(LATE)
    assert [f["feature"] for f in out["features"]] == list(FEATURE_NAMES)
    assert out["hit_ids"] == LATE and out["label"] == "MOCK"
    elbow = feature(out, "elbow_at_contact_deg")
    d = elbow["difference"]
    assert d["unit"] == "deg" and d["direction"] in ("straighter", "more bent") and len(d["range"]) == 2
    assert elbow["reference"]["median"]["who"] == "reference" and elbow["reference"]["shown_as"] == "REFERENCE"
    assert feature(out, "forearm_roll_range_150ms_deg")["status"] == CANNOT  # no watch samples in the MOCK set
    allowed = AllowedNumbers()
    allowed.add_result(out)
    size = abs(d["value"])
    assert allowed.unsourced(f"At contact your elbow is {size} degrees {d['direction']} than the reference's.") == []
    wrong = "more bent" if d["direction"] == "straighter" else "straighter"
    assert allowed.unsourced(f"At contact your elbow is {size} degrees {wrong} than the reference's.")
    per_leg = feature(out, "hand_vs_front_foot_per_leg")["difference"]
    assert per_leg["unit"] == "" and per_leg["in"] == "leg lengths"  # quotable as a plain number
    assert allowed.unsourced(f"That is {abs(per_leg['value'])} leg lengths {per_leg['direction']}.") == []


def test_compare_to_reference_refuses_an_unknown_feature_or_hit(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    with pytest.raises(ToolInputError, match="fixed list"):
        ref.compare_to_reference(LATE, "racket_speed")
    with pytest.raises(ToolInputError):
        ref.compare_to_reference(["mock-2026-12-05-999"])


def test_every_signed_difference_goes_out_with_a_direction_word() -> None:
    assert set(rt.DIFF_SENSE) == set(FEATURE_NAMES)
    for name, sense in rt.DIFF_SENSE.items():
        assert q(1.5, "deg", "MOCK", sense=sense)["direction"], name


# ---- 3 and 4: the contact sheet and zoom -------------------------------------------------------------

def test_the_contact_sheet_is_a_picture_beside_the_reference_hit_nearest_the_median_speed(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    out = ref.get_contact_sheet(LATE[0])
    assert out["you"]["hit_id"] == LATE[0] and out["you"]["colour"] == "orange"
    assert out["reference"]["colour"] == "violet" and "nearest the reference median" in out["reference"]["chosen"]
    speeds = {str(r["hit_id"]): r["speed_launch_mps"] for r in ref.source.ref.rows
              if r.get("clean") is True and r.get("speed_launch_mps") is not None}
    median = ref.source.template["features"]["speed_launch_mps"]["median"]
    nearest = min(speeds, key=lambda h: abs(speeds[h] - median))
    assert out["reference"]["hit_id"] == nearest
    assert out["phases"] == ["backswing", "top", "forward", "contact", "finish"] and "never read a number" in out["look_only"]
    assert (tmp_path / "sheets" / f"{out['sheet_id']}.png").is_file()
    assert ref.images[out["sheet_id"]][:2] == b"\xff\xd8"  # JPEG, waiting for the tool wrapper
    named = ref.get_contact_sheet(LATE[0], nearest)
    assert named["reference"]["chosen"] == "the reference hit you named"
    with pytest.raises(ToolInputError, match="not one of the reference player's hits"):
        ref.get_contact_sheet(LATE[0], "mock-2026-12-05-ref-99")


def test_picture_tools_reach_claude_as_text_and_an_image_block(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    by_name = {t.name: t for t in rt.build_reference_tools(ref, run_json)}
    assert set(by_name) == set(rt.TOOL_NAMES)
    blocks = by_name["get_contact_sheet"].call({"hit_id": LATE[0]})
    assert [b["type"] for b in blocks] == ["text", "image"]
    assert blocks[1]["source"]["media_type"] == "image/jpeg"
    sid = json.loads(blocks[0]["text"])["sheet_id"]
    zoomed = by_name["zoom"].call({"sheet_id": sid, "panel": "you:contact", "box": [0.2, 0.2, 0.8, 0.8]})
    assert [b["type"] for b in zoomed] == ["text", "image"] and json.loads(zoomed[0]["text"])["enlarged"] == 2.0
    assert ref.images == {}  # each picture went out once
    schema = by_name["zoom"].to_dict()["input_schema"]
    assert "you:contact" in schema["properties"]["panel"]["enum"] and len(schema["properties"]["panel"]["enum"]) == 10


def test_zoom_refuses_a_bad_box_or_sheet(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    sid = ref.get_contact_sheet(LATE[0])["sheet_id"]
    with pytest.raises(ToolInputError, match="at least"):
        ref.zoom(sid, "you:contact", [0.1, 0.1, 0.15, 0.9])
    with pytest.raises(ToolInputError, match="not a sheet id"):
        ref.zoom("../../secrets", "you:contact")


# ---- 5: check_difference ---------------------------------------------------------------------------

def test_check_difference_measures_what_claude_saw_on_this_turns_hits(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    with pytest.raises(ToolInputError, match="give hit_ids"):
        ref.check_difference("elbow_at_contact_deg", "contact", "more")
    compared = ref.compare_to_reference(LATE)
    elbow = feature(compared, "elbow_at_contact_deg")
    lo, hi = elbow["difference"]["range"]
    claim = "more" if lo > 0 else "less"
    v = ref.check_difference("elbow_at_contact_deg", "contact", claim)  # this turn's hits
    expected = SUPPORTED if (lo > 0 or hi < 0) else NOT_SUPPORTED
    assert v["verdict"] == expected and v["hits_given"] == len(LATE) and v["against"] == "reference"
    assert v["difference"] == elbow["difference"] and v["reference_player"] == "ref1"
    assert v["on_screen"] == rt.ON_SCREEN[expected]
    other = ref.check_difference("elbow_at_contact_deg", "contact", "less" if claim == "more" else "more")
    assert other["verdict"] == NOT_SUPPORTED and other["on_screen"] == "looked different, measurement says no"
    at_top = ref.check_difference("elbow_at_contact_deg", "top", "more")
    assert at_top["verdict"] == CANNOT and "elbow_top_deg" in at_top["why"] and "difference" not in at_top
    assert len(ref.checks) == 3
    ref.new_turn()
    assert ref.checks == [] and ref.turn_hits is None


def test_check_difference_refuses_bad_input_and_points_pro_features_to_against_pro(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    with pytest.raises(ToolInputError, match="against='pro'"):
        ref.check_difference("elbow_deg", "contact", "more", hit_ids=LATE)
    with pytest.raises(ToolInputError, match="direction must be one of"):
        ref.check_difference("elbow_at_contact_deg", "contact", "sideways", hit_ids=LATE)
    with pytest.raises(ToolInputError, match="phase must be one of"):
        ref.check_difference("elbow_at_contact_deg", "impact", "more", hit_ids=LATE)
    v = ref.check_difference("elbow_deg", "contact", "more", "pro", hit_ids=LATE)
    assert v["verdict"] == CANNOT and "no PRO SHAPE template" in v["why"]


def test_a_look_names_at_most_three_differences(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    ref.look_hits, ref.max_checks = LATE, 3
    for name in ("elbow_at_contact_deg", "shoulder_turn_top_deg", "speed_launch_mps"):
        phase = "top" if name == "shoulder_turn_top_deg" else "contact"
        ref.check_difference(name, phase, "more")
    with pytest.raises(ToolInputError, match="at most 3"):
        ref.check_difference("wall_y_m", "contact", "more")


# ---- toward_reference beside each fix ----------------------------------------------------------------

def test_toward_reference_is_shown_beside_each_fix_and_never_changes_the_pick(tmp_path: Path) -> None:
    ref = tools(tmp_path)
    found = ref.impl.find_smallest_fix(LATE)
    kept = json.dumps(ref.ctx.fix_search_this_turn, sort_keys=True, default=str)
    out = ref.annotate_fixes(found)
    assert out["recommended"] == found["recommended"] and out["decline"] == found["decline"]
    assert [c["fix"] for c in out["candidates"]] == [c["fix"] for c in found["candidates"]]
    assert [c["backed"] for c in out["candidates"]] == [c["backed"] for c in found["candidates"]]
    assert json.dumps(ref.ctx.fix_search_this_turn, sort_keys=True, default=str) == kept  # untouched
    marks = [c["toward_reference"] for c in out["candidates"]]
    assert marks and all(m["shown_only"] and m["verdict"] in ("toward", "away", "neither") for m in marks)
    assert all("never changes which fix is picked" in m["rule"] for m in marks)


def test_the_find_smallest_fix_tool_carries_toward_reference(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    ref = tools(tmp_path, ctx=ctx)
    agent = SessionAgent(ctx=ctx, client=FakeClient(), record=False, reference=ref)
    by_name = {t.name: t for t in agent.tools}
    out = json.loads(by_name["find_smallest_fix"].call({"hit_ids": LATE}))
    assert all("toward_reference" in c for c in out["candidates"])
    assert set(rt.TOOL_NAMES) <= set(by_name)


@pytest.fixture(scope="module")
def baseline() -> Any:
    return baseline_for_table(load_mock())


def test_in_a_blind_trial_the_reference_tools_return_no_condition_word(tmp_path: Path, baseline: Any) -> None:
    ctx = context(tmp_path, table=dressed(load_mock()), baseline=baseline)
    assert ctx.blind
    ref = tools(tmp_path, ctx=ctx)
    out = ref.compare_to_reference(LATE)  # the trial's own hits
    assert out["hit_ids"] == LATE
    sheet = ref.get_contact_sheet(LATE[0])
    assert sheet["sheet_id"]
    v = ref.check_difference("forearm_roll_at_contact_deg", "contact", "more_open")
    assert v["verdict"] in (SUPPORTED, NOT_SUPPORTED, CANNOT)
    marked = ref.annotate_fixes(ref.impl.find_smallest_fix(LATE))
    assert all("toward_reference" in c for c in marked["candidates"])


def test_in_a_blind_trial_a_reference_result_that_could_name_the_condition_is_withheld(
        tmp_path: Path, baseline: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = context(tmp_path, table=dressed(load_mock()), baseline=baseline)
    src = rt.ReferenceSource.mock_set()
    leaky = rt.ReferenceSource(dataclasses.replace(src.ref, player="late-starter"), src.template,
                               skeletons=dict(src._skeletons))
    with pytest.raises(ToolInputError, match="withheld"):
        tools(tmp_path, ctx=ctx, source=leaky).list_references()
    ref = tools(tmp_path, ctx=ctx)

    def says_late(fix: str, rows: Any, template: Any, size: Any = None) -> dict[str, Any]:
        return {"fix": fix, "feature": None, "verdict": "neither", "why": "contact is late", "shown_only": True,
                "rule": "shown beside the fix; it never changes which fix is picked"}

    monkeypatch.setattr(rt, "toward_reference", says_late)
    found = ref.impl.find_smallest_fix(LATE)
    out = ref.annotate_fixes(found)
    assert out["toward_reference"] == "withheld in a blind trial"
    assert not any("toward_reference" in c for c in out["candidates"])
    assert out["recommended"] == found["recommended"]


# ---- PRO SHAPE ----------------------------------------------------------------------------------

def _swing_files(sessions: Path, hit_ids: list[str]) -> None:
    fps = 240.0
    swing = swing_json(swing_gl(np.arange(int(1.2 * fps)) / fps), fps)
    folder = sessions / MOCK_SESSION / "swings"
    folder.mkdir(parents=True)
    for h in hit_ids:
        (folder / f"{h}.json").write_text(json.dumps(swing), encoding="utf-8")


def test_pro_shape_uses_the_players_group_and_a_hit_id_never_a_path(tmp_path: Path) -> None:
    all_path = _write_groups(tmp_path, n_men=MIN_GROUP_SWINGS, n_women=2)
    sessions = tmp_path / "sessions"
    _swing_files(sessions, LATE)
    ref = tools(tmp_path, sessions_dir=sessions, pro_template=all_path)
    assert ref.pro is not None and set(rt.PRO_TOOL_NAMES) <= set(ref.tool_names())
    assert ref.list_pro_sources()["compare_me_with"] == "all"
    ref.set_pro_group("women")
    sources = ref.list_pro_sources()
    assert sources["compare_me_with"] == "women" and sources["note"].startswith("Only 2 women's")
    shape = ref.get_pro_shape("contact")
    elbow = shape["features"]["elbow_deg"]
    assert elbow["median"]["unit"] == "deg" and elbow["median"]["who"] == "pro shape"
    out = ref.compare_to_pro_shape(LATE[0])
    assert out["compare_me_with"] == "women" and out["group_note"].startswith("Only 2 women's")
    assert "sources" not in out["template"] and out["template"]["n_swings"] == MIN_GROUP_SWINGS + 3
    row = next(r for r in out["rows"] if r["phase"] == "contact" and r["feature"] == "knee_racket_deg")
    assert row["you"]["unit"] == "deg" and row["pros"]["median"]["who"] == "pro shape"
    fast = next(r for r in out["rows"] if r["phase"] == "contact" and r["feature"] == "elbow_deg")
    assert fast["verdict"] == "YOUR CLIP TOO SLOW" and fast["you"] is None  # no number Claude could quote
    assert "marks" not in out and "overlay_mediapipe_axes" not in out
    with pytest.raises(ToolInputError, match=r"swings/<hit_id>\.json") as err:
        ref.compare_to_pro_shape(RETEST_HIT)
    assert str(tmp_path) not in str(err.value)  # no file path goes back to Claude
    with pytest.raises(ValueError, match="compare-me-with"):
        ref.set_pro_group("juniors")


RETEST_HIT = "mock-2026-12-05-020"  # a hit with no swing file in these tests


def test_check_difference_against_the_pros(tmp_path: Path) -> None:
    all_path = _write_groups(tmp_path, n_men=MIN_GROUP_SWINGS, n_women=2)
    sessions = tmp_path / "sessions"
    _swing_files(sessions, LATE)
    ref = tools(tmp_path, sessions_dir=sessions, pro_template=all_path)
    you = ref.compare_to_pro_shape(LATE[0])
    row = next(r for r in you["rows"] if r["phase"] == "contact" and r["feature"] == "knee_racket_deg")
    claim = "more" if row["you"]["value"] > row["pros"]["p90"]["value"] else "less"
    v = ref.check_difference("knee_racket_deg", "contact", claim, "pro", hit_ids=LATE)
    assert v["verdict"] == SUPPORTED and v["pro_label"] == "PRO SHAPE · shape only"
    assert v["pros"]["shown_as"] == "PRO SHAPE · SHAPE ONLY" and v["you"]["hits"] == len(LATE)
    assert ref.check_difference("knee_racket_deg", "contact", "less" if claim == "more" else "more", "pro",
                                hit_ids=LATE)["verdict"] == NOT_SUPPORTED
    assert ref.check_difference("knee_racket_deg", "backswing", claim, "pro", hit_ids=LATE)["verdict"] == CANNOT
    few = ref.check_difference("knee_racket_deg", "contact", claim, "pro", hit_ids=LATE[:2] + [RETEST_HIT])
    assert few["verdict"] == CANNOT and few["left_out"] == {"no PRO SHAPE comparison for this hit": [RETEST_HIT]}
    slow = ref.check_difference("elbow_deg", "contact", "more", "pro", hit_ids=LATE)  # 240 fps is too slow for it
    assert slow["verdict"] == CANNOT and slow["left_out"] == {"your clip too slow for it": LATE}


def test_a_pro_feature_the_template_marks_not_measurable_cannot_be_measured(tmp_path: Path) -> None:
    path = tmp_path / "pro_template.json"
    path.write_text(json.dumps(build([_record(100.0, safe=False, rid=f"c{i}") for i in range(5)])), encoding="utf-8")
    sessions = tmp_path / "sessions"
    _swing_files(sessions, LATE)
    v = tools(tmp_path, sessions_dir=sessions, pro_template=path).check_difference(
        "elbow_deg", "contact", "more", "pro", hit_ids=LATE)
    assert v["verdict"] == CANNOT and "not measurable" in v["why"]


def test_pro_shape_tools_reach_claude_without_a_group_argument(tmp_path: Path) -> None:
    all_path = _write_groups(tmp_path, n_men=MIN_GROUP_SWINGS, n_women=2)
    ref = tools(tmp_path, pro_template=all_path)
    by_name = {t.name: t.to_dict() for t in rt.build_reference_tools(ref, run_json)}
    assert set(by_name) == set(rt.TOOL_NAMES) | set(rt.PRO_TOOL_NAMES)
    shape = by_name["get_pro_shape"]
    assert list(shape["input_schema"]["properties"]) == ["phase"]
    assert shape["input_schema"]["properties"]["phase"]["enum"] == list(PRO_PHASES)
    assert "compare me with" in shape["description"] and "fell back to all pros" in shape["description"]
    assert list(by_name["compare_to_pro_shape"]["input_schema"]["properties"]) == ["hit_id"]
    assert rt.prompt_for(ref).endswith(rt.PRO_SHAPE_PROMPT)


# ---- in the coach agent ----------------------------------------------------------------------------

def test_the_coach_offers_the_reference_tools_and_their_paragraph_only_when_they_are_on(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    plain = SessionAgent(ctx=ctx, client=FakeClient(), record=False)  # the MOCK table, nothing asked: off
    assert plain.reference is None and not set(rt.TOOL_NAMES) & {t.name for t in plain.tools}
    assert plain._system_prompt() == system_prompt(ctx)
    ref = tools(tmp_path, ctx=ctx)
    agent = SessionAgent(ctx=ctx, client=FakeClient(), record=False, reference=ref)
    assert set(rt.TOOL_NAMES) <= {t.name for t in agent.tools}
    assert agent._system_prompt() == system_prompt(ctx) + rt.REFERENCE_PROMPT
    assert agent.session_event()["reference"]["player_id"] == "ref1"


def test_a_coaching_turn_shows_the_sheet_and_each_difference_as_events(tmp_path: Path) -> None:
    ctx = context(tmp_path)
    ref = tools(tmp_path, ctx=ctx)
    client = FakeClient([
        reply(tool("compare_to_reference", hit_ids=LATE), tool("get_contact_sheet", hit_id=LATE[0])),
        reply(tool("check_difference", feature="elbow_at_contact_deg", phase="top", direction="more")),
        reply(text("The elbow at the top of the backswing can't be checked against the reference that way.")),
    ])
    agent = SessionAgent(ctx=ctx, client=client, record=False, reference=ref)
    events = list(agent.run_turn("How do I compare with the reference?"))
    assert "sheet" in kinds(events) and "difference" in kinds(events)
    sheet = next(e for e in events if e["type"] == "sheet")
    assert sheet["url"] == f"/agent/reference/sheets/{sheet['sheet_id']}"
    diff = next(e for e in events if e["type"] == "difference")["difference"]
    assert diff["verdict"] == CANNOT and diff["on_screen"] == "looked different, can't be measured"
    sent = client.calls[0]["system"]
    assert sent.endswith(rt.REFERENCE_PROMPT)
    assert events[-1]["type"] == "done" and events[-1]["ok"]
