"""Add-on 3: Claude checks the tracking by eye (coach/vision_check.py and its two tools). No API, no real data."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from coach import vision_check as vc
from coach.hits import HitTable, load_mock
from coach.session_agent import SYSTEM_PROMPT, VISION_PROMPT, build_tools, system_prompt
from coach.tools import TOOL_NAMES, VISION_TOOL_NAMES, CoachTools, ToolContext, ToolInputError

cv2 = pytest.importorskip("cv2")

LATE = [f"mock-2026-12-05-{i:03d}" for i in range(9, 17)]


def clock() -> datetime:
    return datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)


def tools(tmp_path: Path, mode: str = "exclude", vision: bool = True, table: HitTable | None = None) -> CoachTools:
    ctx = ToolContext(table=table or load_mock(), trials_dir=tmp_path / "trials", players_dir=tmp_path / "players",
                      clock=clock, vision=vision, vision_mode=mode)
    return CoachTools(ctx)


def as_real(table: HitTable, session: str = "2026-12-05-sat") -> HitTable:
    rows = [{**r, "session": session} for r in table.rows]
    return HitTable(session=session, rows=rows, source="hits.parquet", mock=False, geometry=table.geometry,
                    geometry_label="MEASURED", player=table.player)


# ---- the picture ---------------------------------------------------------------------------------

def test_render_is_two_panels_at_most_1200_px_wide() -> None:
    table = load_mock()
    img = vc.render(vc.load_overlay(table, table.rows[0]["hit_id"]))
    assert img.ndim == 3 and img.shape[2] == 3
    assert img.shape[1] <= vc.MAX_WIDTH_PX
    data = vc.jpeg(img)
    assert data[:2] == b"\xff\xd8"  # a JPEG
    block = vc.image_block(data)
    assert block["type"] == "image" and block["source"]["media_type"] == "image/jpeg"


def test_render_shrinks_wide_frames_to_the_limit() -> None:
    ov = vc.mock_overlay(load_mock().rows[0])
    ov.contact_image = np.zeros((400, 2000, 3), np.uint8)
    ov.wall_image = np.zeros((400, 2000, 3), np.uint8)
    assert vc.render(ov).shape[1] == vc.MAX_WIDTH_PX


def test_mock_overlay_is_wrong_exactly_on_the_hand_fixed_and_failed_hits() -> None:
    rows = load_mock().rows
    for r in rows:
        ov = vc.mock_overlay(r)
        bad = any(r[k] != "auto" for k in ("src_contact", "src_wall_time", "src_wall_point"))
        on_body = ov.skeleton_px[11] == vc._stick_figure()[11]
        assert on_body == (not bad), r["hit_id"]
        assert ov.mock


def test_overlay_file_with_images(tmp_path: Path) -> None:
    table = as_real(load_mock())
    hid = table.rows[0]["hit_id"]
    d = vc.overlay_dir(table.session, tmp_path)
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "c.jpg"), np.full((960, 720, 3), 90, np.uint8))
    cv2.imwrite(str(d / "w.jpg"), np.full((960, 720, 3), 90, np.uint8))
    skel = [[300.0 + j, 400.0] for j in range(33)]
    skel[5] = [0, 0]  # a lost joint is written as [0, 0]
    (d / f"{hid}.json").write_text(json.dumps({
        "hit_id": hid, "auto": True,
        "contact": {"frame": 3120, "image": "c.jpg", "skeleton_px": skel, "racket_px": [[1, 2], [3, 4]],
                    "ball_px": [600, 300]},
        "wall": {"frame": 3150, "image": "w.jpg", "ball_px": [200, 400], "wall_point_px": [205, 410]},
    }))
    assert vc.has_overlays(table, tmp_path)
    ov = vc.load_overlay(table, hid, tmp_path, raw_dir=tmp_path / "raw")
    assert ov.contact_frame == 3120 and ov.wall_frame == 3150
    assert ov.skeleton_px[5] is None and ov.skeleton_px[0] == [300.0, 400.0]
    assert ov.racket_px == [[1.0, 2.0], [3.0, 4.0]]
    assert vc.render(ov).shape[1] <= vc.MAX_WIDTH_PX


def test_overlay_errors(tmp_path: Path) -> None:
    table = as_real(load_mock())
    hid = table.rows[0]["hit_id"]
    with pytest.raises(vc.VisionCheckError, match="no tracking overlay"):
        vc.load_overlay(table, hid, tmp_path)
    d = vc.overlay_dir(table.session, tmp_path)
    d.mkdir(parents=True)
    (d / f"{hid}.json").write_text(json.dumps({"contact": {"image": "../../../../etc/passwd"}, "wall": {}}))
    with pytest.raises(vc.VisionCheckError, match="outside"):
        vc.load_overlay(table, hid, tmp_path)
    (d / f"{hid}.json").write_text(json.dumps({"contact": {}, "wall": {}}))
    with pytest.raises(vc.VisionCheckError, match="neither an image nor a clip frame"):
        vc.load_overlay(table, hid, tmp_path, raw_dir=tmp_path / "raw")
    assert not vc.has_overlays(load_mock(), tmp_path)  # the MOCK table never has overlay files


# ---- verdicts, the mode and the score ----------------------------------------------------------------

def test_verdict_takes_only_true_or_false() -> None:
    v = vc.verdict_from("h1", {"skeleton_on_body": True, "hitting_arm_tracked": False, "ball_mark_on_ball": True,
                               "note": "  arm   on the wall "})
    assert not v.clean and v.failed == ["hitting_arm_tracked"] and v.note == "arm on the wall"
    with pytest.raises(vc.VisionCheckError):
        vc.verdict_from("h1", {"skeleton_on_body": "yes", "hitting_arm_tracked": True, "ball_mark_on_ball": True})
    with pytest.raises(vc.VisionCheckError):
        vc.verdict_from("h1", {"skeleton_on_body": True, "hitting_arm_tracked": True})


def test_mode_excludes_only_with_a_measured_score_at_the_bar() -> None:
    assert vc.mode_from(None) == "advise"
    assert vc.mode_from({"label": "MOCK", "caught": 4, "of": 4}) == "advise"
    assert vc.mode_from({"label": "MEASURED", "caught": 1, "of": 4}) == "advise"
    assert vc.mode_from({"label": "MEASURED", "caught": 2, "of": 4}) == "exclude"
    assert vc.mode_from({"label": "MEASURED", "caught": 0, "of": 0}) == "advise"


def _v(hid: str, ok: bool) -> vc.Verdict:
    return vc.Verdict(hid, ok, ok, True)


def test_score_counts_caught_and_false_flags() -> None:
    rows = [
        {"hit_id": "a", "src_contact": "hand", "src_wall_time": "auto", "src_wall_point": "auto"},
        {"hit_id": "b", "src_contact": "auto", "src_wall_time": "auto", "src_wall_point": "hand"},
        {"hit_id": "c", "src_contact": "auto", "src_wall_time": "auto", "src_wall_point": "auto"},
        {"hit_id": "d", "src_contact": "auto", "src_wall_time": "auto", "src_wall_point": "auto"},
        {"hit_id": "e", "src_contact": "auto", "src_wall_time": "failed", "src_wall_point": "auto"},
    ]
    verdicts = {"a": _v("a", False), "b": _v("b", True), "c": _v("c", False), "d": _v("d", True),
                "e": _v("e", False)}
    e = vc.score(rows, verdicts, label="MEASURED", session="s")
    assert (e["caught"], e["of"], e["false_flags"], e["of_good"]) == (1, 2, 1, 2)
    assert e["mode"] == "exclude"  # 1 of 2 is half: at the bar
    rows[1]["src_contact"] = "hand"
    rows.append({"hit_id": "f", "src_contact": "hand", "src_wall_time": "auto", "src_wall_point": "auto"})
    verdicts["f"] = _v("f", True)
    e = vc.score(rows, verdicts, label="MEASURED", session="s")
    assert (e["caught"], e["of"]) == (1, 3) and e["mode"] == "advise" and "fewer than half" in e["limits"]
    e = vc.score(rows, verdicts, label="MOCK", session="s")
    assert e["mode"] == "advise"  # a MOCK score never lets the check exclude a hit
    none = vc.score([rows[2]], {"c": verdicts["c"]}, label="MEASURED", session="s")
    assert none["of"] == 0 and none["mode"] == "advise" and "can't be scored" in none["result"]


def test_write_results_keeps_the_other_entries(tmp_path: Path) -> None:
    p = tmp_path / "results.json"
    p.write_text(json.dumps({"c1": {"result": "x"}}))
    vc.write_results({"caught": 1, "of": 2}, p)
    d = json.loads(p.read_text())
    assert d["c1"] == {"result": "x"} and d["vision_qa"] == {"caught": 1, "of": 2}
    assert vc.vision_mode(p) == "advise"  # no MEASURED label


def test_check_all_on_the_mock_table_asks_once_per_picture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    table = load_mock()
    asked: list[str] = []

    def fake_ask(client: Any, data: bytes, hit_id: str) -> vc.Verdict:
        asked.append(hit_id)
        bad = vc._mock_wrong(table.row(hit_id))
        return vc.Verdict(hit_id, not bad, not bad, not bad, image_sha256=vc.hashlib.sha256(data).hexdigest())

    monkeypatch.setattr(vc, "ask_claude", fake_ask)
    monkeypatch.setattr(vc, "cache_path", lambda t, d=None: tmp_path / "checks.jsonl")
    verdicts = vc.check_all(table, client=None, log=lambda *_: None)
    assert len(asked) == len(table.rows) == len(verdicts)
    e = vc.score(table.rows, verdicts, label="MOCK", session=table.session)
    assert (e["caught"], e["of"], e["false_flags"]) == (2, 2, 0)
    asked.clear()
    again = vc.check_all(table, client=None, log=lambda *_: None)  # cached by picture hash
    assert asked == [] and {k: v.clean for k, v in again.items()} == {k: v.clean for k, v in verdicts.items()}


def test_ask_claude_reads_the_structured_answer() -> None:
    class Block:
        type = "text"
        text = json.dumps({"skeleton_on_body": True, "hitting_arm_tracked": True, "ball_mark_on_ball": False,
                           "note": "mark on the racket"})

    class Resp:
        stop_reason = "end_turn"
        content = [Block()]

    sent: dict[str, Any] = {}

    class Messages:
        def create(self, **kw: Any) -> Resp:
            sent.update(kw)
            return Resp()

    class Client:
        messages = Messages()

    v = vc.ask_claude(Client(), b"\xff\xd8jpeg", "h9")
    assert v.failed == ["ball_mark_on_ball"] and v.image_sha256
    assert sent["model"] == vc.MODEL
    assert sent["output_config"]["format"]["schema"] == vc.VERDICT_SCHEMA
    assert "tool_choice" not in sent  # forced tool choice is refused by the model; structured output instead
    assert sent["messages"][0]["content"][0]["type"] == "image"


# ---- the two tools ---------------------------------------------------------------------------------------

def test_tools_are_offered_only_with_overlays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(vc.VISION_ENV, raising=False)
    off = tools(tmp_path, vision=False)
    assert [t.name for t in build_tools(off)] == list(TOOL_NAMES)
    assert system_prompt(off.ctx) == SYSTEM_PROMPT
    on = tools(tmp_path)
    assert [t.name for t in build_tools(on)] == [*TOOL_NAMES, *VISION_TOOL_NAMES]
    assert system_prompt(on.ctx) == SYSTEM_PROMPT + VISION_PROMPT
    auto = ToolContext(table=load_mock(), trials_dir=tmp_path / "t", players_dir=tmp_path / "p")
    assert auto.vision is False and auto.vision_mode == "advise"  # MOCK default: the demo's tool list is unchanged
    monkeypatch.setenv(vc.VISION_ENV, "1")
    assert ToolContext(table=load_mock(), trials_dir=tmp_path / "t", players_dir=tmp_path / "p").vision is True
    with pytest.raises(ToolInputError, match="off"):
        off.check_tracking(LATE[0])


def test_check_tracking_tool_returns_the_picture(tmp_path: Path) -> None:
    impl = tools(tmp_path)
    tool = next(t for t in build_tools(impl) if t.name == "check_tracking")
    blocks = tool.call({"hit_id": LATE[0]})
    assert [b["type"] for b in blocks] == ["text", "image"]
    result = json.loads(blocks[0]["text"])
    assert result["hit_id"] == LATE[0] and result["mock"] is True
    assert impl.ctx.vision_images == {}  # handed over, not kept
    assert LATE[0] in impl.ctx.vision_shown


def test_a_no_leaves_the_hit_out_of_this_turn(tmp_path: Path) -> None:
    impl = tools(tmp_path, mode="exclude")
    with pytest.raises(ToolInputError, match="look first"):
        impl.record_tracking_check(LATE[0], True, True, True)
    impl.check_tracking(LATE[0])
    r = impl.record_tracking_check(LATE[0], True, False, True)
    assert r["left_out_this_turn"] is True and r["failed"] == ["hitting_arm_tracked"]
    with pytest.raises(ToolInputError, match="failed the tracking check"):
        impl.get_swing(LATE[0])
    found = impl.find_smallest_fix(LATE)
    assert found["left_out_by_tracking_check"] == [LATE[0]]
    assert LATE[0] not in found["hit_ids"]
    log = (tmp_path / "trials" / "vision_checks.jsonl").read_text().splitlines()
    assert json.loads(log[-1])["excluded"] is True
    impl.ctx.new_turn()  # the next turn may use it again
    assert impl.get_swing(LATE[0])["hit_id"] == LATE[0]
    assert "left_out_by_tracking_check" not in impl.find_smallest_fix(LATE)


def test_advise_mode_keeps_the_hit_in(tmp_path: Path) -> None:
    impl = tools(tmp_path, mode="advise")
    impl.check_tracking(LATE[1])
    r = impl.record_tracking_check(LATE[1], False, True, True)
    assert r["tracking_ok"] is False and r["left_out_this_turn"] is False and "advises only" in r["meaning"]
    assert impl.get_swing(LATE[1])["hit_id"] == LATE[1]
    assert "left_out_by_tracking_check" not in impl.find_smallest_fix(LATE)


def test_every_hit_failing_is_refused(tmp_path: Path) -> None:
    impl = tools(tmp_path)
    for h in LATE[:2]:
        impl.check_tracking(h)
        impl.record_tracking_check(h, False, False, False)
    with pytest.raises(ToolInputError, match="every one of these hits"):
        impl.find_smallest_fix(LATE[:2])
    impl.check_tracking(LATE[2])
    impl.record_tracking_check(LATE[2], True, True, True)  # a yes after a no puts it back
    assert impl.ctx.vision_unclean.keys() == set(LATE[:2])


def test_mode_must_be_known(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        tools(tmp_path, mode="maybe")
