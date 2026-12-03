"""measure.fixes: the click-to-fix page's fixes, how measure.build applies them, and the page's routes.

Everything here is synthetic: a tiny lossless video written in the test (each frame carries its own
number as a white block), made-up rows, and the synthetic sound sessions test_build.py uses.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from acoustic.geometry import load_geometry
from coach.hit_table import SOURCE_VALUES
from coach.hits import read_parquet
from measure import build, fixes
from measure.build import build_session, empty_row, format_summary, write_table
from measure.fixes import (HAND, FixError, apply_one, in_force, map_ball, match_rows, processed_dir_for,
                           read_records, spot_for, travel_s, wall_map)
from measure.frames import FrameClock
from measure.tests.test_build import SESSION_YAML, _add_clip

cv2 = pytest.importorskip("cv2")

NAME = "2026-12-03-synth"
W, H, BLOCK = 160, 96, 8  # 20 x 12 blocks: frame i lights block i
FPS = 240.0
# Front wall pixels as an affine map of (metres from the left wall, height): x = 10 + 22 m, y = 90 - 40 m.
WALL_PX = {"tin_left": [10.0, 70.8], "tin_right": [150.8, 70.8], "service_left": [10.0, 18.8],
           "service_right": [150.8, 18.8]}
EYE = "wall_px:\n  A:\n" + "".join(f"    {k}: [{v[0]}, {v[1]}]\n" for k, v in WALL_PX.items())
HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def _px(x_left_m: float, height_m: float) -> list[float]:
    return [10.0 + 22.0 * x_left_m, 90.0 - 40.0 * height_m]


def _video(path: Path, n: int = 240) -> Path:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), FPS, (W, H))
    if not out.isOpened():
        pytest.skip("this OpenCV can't write FFV1")
    for i in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        x, y = (i % (W // BLOCK)) * BLOCK, (i // (W // BLOCK)) * BLOCK
        img[y:y + BLOCK, x:x + BLOCK] = 255
        out.write(img)
    out.release()
    return path


def _which(jpeg: bytes) -> int:
    """The frame number a frame of _video carries: which block is lit."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(img > 128)
    return int(ys.mean() // BLOCK) * (W // BLOCK) + int(xs.mean() // BLOCK)


def _fix(fid: str, t: float, clip: str = "a.mov", contact: int | None = 10, wall: dict | None = None,
         hit_id: str = "s-001") -> dict:
    return {"v": 1, "id": fid, "at": "2026-12-03T20:00:00Z", "action": "fix", "session": NAME, "hit_id": hit_id,
            "clip": clip, "sound_t_contact_s": t, "contact": None if contact is None else {"frame": contact},
            "wall": wall, "changed": [], "old": {}}


def _geo(tmp_path: Path):
    p = tmp_path / "session.yaml"
    p.write_text(SESSION_YAML)
    return load_geometry(p)


# ---- fixes.jsonl ---------------------------------------------------------------------------------------

def test_the_contract_already_has_hand():
    assert HAND in SOURCE_VALUES


def test_processed_dir_is_beside_the_raw_session_only(tmp_path):
    raw = tmp_path / "data" / "raw" / "sessions" / NAME
    assert processed_dir_for(raw) == (tmp_path / "data" / "processed" / "sessions" / NAME).resolve()
    assert processed_dir_for(tmp_path / "raw" / NAME) is None  # a folder kept elsewhere reads no fixes


def test_latest_fix_per_hit_wins_and_undo_takes_it_back(tmp_path):
    path = tmp_path / "fixes.jsonl"
    recs = [_fix("f1", 1.000, contact=10), _fix("f2", 1.010, contact=11), _fix("g1", 5.0, contact=40, hit_id="s-002"),
            _fix("h1", 1.0, clip="b.mov", contact=3, hit_id="s-003")]
    for r in recs:
        fixes.append_record(path, r)
    with path.open("a") as f:
        f.write("not json\n{\"action\": \"fix\"}\n\n")
    records, bad = read_records(path)
    assert [r["id"] for r in records] == ["f1", "f2", "g1", "h1"] and bad == 2
    assert [f["id"] for f in in_force(records)] == ["f2", "g1", "h1"]  # same clip within 50 ms is the same hit
    fixes.append_record(path, {"v": 1, "id": "u1", "at": "x", "action": "undo", "undoes": "f2", "clip": "a.mov",
                               "sound_t_contact_s": 1.0})
    records, _ = read_records(path)
    assert [f["id"] for f in in_force(records)] == ["f1", "g1", "h1"]
    with pytest.raises(FixError):
        fixes.append_record(path, {"action": "fix", "id": "x"})


def test_fixes_find_their_rows_by_clip_and_sound_time():
    rows = [{"clip": "a.mov", "t_contact_s": 1.0}, {"clip": "a.mov", "t_contact_s": 2.0},
            {"clip": "b.mov", "t_contact_s": 1.0}]
    pairs, missed = match_rows(rows, [_fix("f", 2.03), _fix("g", 1.0, clip="B.MOV"), _fix("h", 3.0)])
    assert [(r["t_contact_s"], r["clip"], f["id"]) for r, f in pairs] == [(2.0, "a.mov", "f"), (1.0, "b.mov", "g")]
    assert [f["id"] for f in missed] == ["h"]


# ---- the wall mapping ------------------------------------------------------------------------------------

def test_a_click_maps_to_the_front_wall_from_the_forehand_side(tmp_path):
    geo = _geo(tmp_path)  # right-handed
    wm, why = wall_map({"wall_px": {"a": WALL_PX}}, "A")
    assert wm is not None and why == "" and "hand-clicked" in wm.basis
    m = map_ball(wm, _px(5.4, 1.5), geo)
    assert m["on_wall"] and m["wall_x_m"] == pytest.approx(1.0, abs=1e-6) and m["wall_y_m"] == pytest.approx(1.5, abs=1e-6)
    target = geo.target
    assert m["miss_m"] == pytest.approx(math.hypot(5.4 - target[0], 1.5 - target[1]), abs=1e-4)
    assert not map_ball(wm, _px(5.4, 7.0), geo)["on_wall"]
    left = dataclasses.replace(geo, hand="left")
    assert map_ball(wm, _px(5.4, 1.5), left)["wall_x_m"] == pytest.approx(5.4, abs=1e-6)
    assert wall_map({}, "A")[0] is None and "no wall clicks for spot A" in wall_map({}, "A")[1]
    assert wall_map({"wall_px": {"A": WALL_PX}}, None)[0] is None
    bad = {"wall_px": {"A": {**WALL_PX, "tin_right": [10.0, 70.8], "service_right": [10.0, 18.8]}}}
    assert wall_map(bad, "A")[0] is None


def test_a_clip_s_spot_comes_from_its_pilot_recording():
    raw = {"pilot": {"recordings": {1: "IMG_1.MOV", 2: "IMG_2.MOV", 3: "IMG_3.MOV"}, "spot_rest": "A"}}
    assert spot_for(raw, "IMG_2.mov", "A") == "B"
    assert spot_for(raw, "IMG_3.MOV", "B") == "A"
    assert spot_for({}, "x.mov", "b") == "B" and spot_for({}, "x.mov", None) is None


# ---- applying a fix ----------------------------------------------------------------------------------------

def _row(t_contact: float, t_wall: float | None) -> dict:
    row = empty_row()
    row.update(clip="a.mov", t_contact_s=t_contact, contact_frame=int(round(t_contact * FPS)), src_contact="auto",
               cam_spot="A", block="A1")
    reasons = []
    if t_wall is None:
        row["src_wall_time"] = "failed"
        reasons.append("no wall sound")
    else:
        row.update(t_wall_s=t_wall, src_wall_time="auto")
    row["_reasons"] = reasons
    return row


def test_a_hand_contact_and_wall_click_set_the_row_and_its_speed(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS + 0.002, fps=FPS, source="test")
    wm, _ = wall_map({"wall_px": {"A": WALL_PX}}, "A")
    row = _row(1.0, None)
    fix = _fix("f", 1.0, contact=236, wall={"frame": 266, "ball_px": _px(5.4, 1.5), "time": HAND})
    changed = apply_one(row, fix, frames, geo, wm, "")
    t2, _ = travel_s(geo)
    _, t3 = travel_s(geo, np.array([5.4, 1.5, 0.0]))
    assert row["contact_frame"] == 236 and row["src_contact"] == HAND
    assert row["t_contact_s"] == pytest.approx(frames.t[236] + t2, abs=1e-6)
    assert row["t_wall_s"] == pytest.approx(frames.t[266] + t3, abs=1e-6) and row["src_wall_time"] == HAND
    assert row["wall_x_m"] == pytest.approx(1.0, abs=1e-4) and row["src_wall_point"] == HAND
    assert row["flight_time_s"] == pytest.approx(30 / FPS, abs=2e-6)  # exactly the frames' time difference
    assert 10 < row["speed_launch_mps"] < 80 and row["speed_launch_unc_mps"] > 0
    assert {"contact_frame", "wall_x_m", "t_wall_s", "speed_launch_mps"} <= set(changed)
    r = row["_reasons"]
    assert "no wall sound" not in r and "speed assumes the ball hit the target" not in r
    assert {"contact frame hand-clicked", "wall point hand-clicked", "wall time hand-clicked"} <= set(r)


def test_a_click_with_no_mapping_keeps_the_sound_and_says_why(tmp_path):
    geo = _geo(tmp_path)
    frames = FrameClock(t=np.arange(600) / FPS, fps=FPS, source="test")
    row = _row(1.0, 1.15)
    row["_reasons"].append("speed assumes the ball hit the target")
    before = dict(row)
    apply_one(row, _fix("f", 1.0, contact=None, wall={"frame": 270, "ball_px": [5.0, 5.0], "time": "sound"}),
              frames, geo, None, "no wall clicks for spot A in pilot_eye.yaml (wall_px)")
    assert row["wall_x_m"] is None and row["src_wall_point"] is None and row["t_wall_s"] == before["t_wall_s"]
    assert row["src_wall_time"] == "auto"
    assert "wall point clicked, not mapped: no wall clicks for spot A in pilot_eye.yaml (wall_px)" in row["_reasons"]
    # A frame outside the video is never applied.
    row2 = _row(1.0, None)
    apply_one(row2, _fix("g", 1.0, contact=9999), frames, geo, None, "")
    assert row2["src_contact"] == "auto" and "hand contact not applied: frame outside the video" in row2["_reasons"]


def _data_session(tmp_path: Path, yaml: str = SESSION_YAML) -> Path:
    folder = tmp_path / "data" / "raw" / "sessions" / NAME
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(yaml)
    return folder


def test_measure_build_applies_the_fix_in_force_on_every_rebuild(tmp_path):
    folder = _data_session(tmp_path)
    _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=3)
    (folder / "pilot_eye.yaml").write_text(EYE)
    rows, _ = build_session(folder, pose=False)
    assert all(r["src_wall_point"] == "failed" for r in rows)
    r0 = rows[1]
    path = tmp_path / "data" / "processed" / "sessions" / NAME / "fixes.jsonl"
    wall = {"frame": 100, "ball_px": _px(5.4, 1.5), "time": "sound"}
    fixes.append_record(path, _fix("f1", r0["t_contact_s"], clip=r0["clip"], contact=None, wall=wall, hit_id=r0["hit_id"]))

    rows2, summary = build_session(folder, pose=False)
    fixed = [r for r in rows2 if r["src_wall_point"] == HAND]
    assert [r["hit_id"] for r in fixed] == [r0["hit_id"]]
    f = fixed[0]
    assert f["wall_x_m"] == pytest.approx(1.0, abs=1e-4) and f["wall_y_m"] == pytest.approx(1.5, abs=1e-4)
    assert f["t_wall_s"] == r0["t_wall_s"] and f["src_wall_time"] == "auto"  # a .wav has no frames: the sound's time
    assert f["speed_launch_mps"] != r0["speed_launch_mps"]  # solved again with the clicked wall point
    flags = f["flags"].split("; ")
    assert "wall point hand-clicked" in flags and "speed assumes the ball hit the target" not in flags
    assert "wall point not measured yet" not in flags
    others = [r for r in rows2 if r["hit_id"] != r0["hit_id"]]
    assert all(r["src_wall_point"] == "failed" for r in others)
    rep = summary["recordings"][0]["hand_fixes"]
    assert rep["applied"] == 1 and rep["not_matched"] == [] and "wall_px A" in rep["wall_mapping"]
    assert "1 hand fix(es) from fixes.jsonl" in format_summary(summary, rows2)

    out = tmp_path / "out"
    write_table(rows2, out / "hits.parquet")
    back = [r for r in read_parquet(out / "hits.parquet") if r["hit_id"] == r0["hit_id"]][0]
    assert back["src_wall_point"] == HAND  # the mark is in the table every reader loads

    fixes.append_record(path, {"v": 1, "id": "u1", "at": "x", "action": "undo", "undoes": "f1", "clip": r0["clip"],
                               "sound_t_contact_s": r0["t_contact_s"]})
    rows3, summary3 = build_session(folder, pose=False)
    assert all(r["src_wall_point"] == "failed" for r in rows3) and "hand_fixes" not in summary3["recordings"][0]


def test_a_session_folder_outside_data_raw_reads_no_fixes(tmp_path):
    folder = tmp_path / "raw" / NAME
    (folder / "phone").mkdir(parents=True)
    (folder / "session.yaml").write_text(SESSION_YAML)
    _add_clip(folder, "GC_20261203-101500_A1", "A1", seed=6, n_hits=1)
    rows, summary = build_session(folder, pose=False)
    assert "hand_fixes" not in summary["recordings"][0] and rows[0]["src_wall_point"] == "failed"


# ---- frames ------------------------------------------------------------------------------------------------

@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg and ffprobe are not installed")
def test_ffmpeg_cuts_exactly_the_frames_asked_for(tmp_path):
    from measure.frames import _container_times

    clip = _video(tmp_path / "clip.avi")
    pts = _container_times(clip)
    for a, b in ((0, 4), (37, 45), (230, 239)):
        got = fixes.decode_ffmpeg(clip, pts, a, b)
        assert sorted(got) == list(range(a, b + 1))
        assert all(_which(j) == i for i, j in got.items())


def test_opencv_reads_forward_to_exactly_the_frames_asked_for(tmp_path):
    clip = _video(tmp_path / "clip.avi", n=60)
    got = fixes.decode_cv2(clip, 41, 47)
    assert sorted(got) == list(range(41, 48)) and all(_which(j) == i for i, j in got.items())
    with pytest.raises(FixError):
        fixes.decode_cv2(clip, 70, 72)


# ---- the page's routes ---------------------------------------------------------------------------------------

def _page_session(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    raw = _data_session(tmp_path)
    _video(raw / "phone" / "clip.avi")
    (raw / "pilot_eye.yaml").write_text(EYE)
    processed = tmp_path / "data" / "processed" / "sessions" / NAME
    rows = []
    for n, (tc, tw, src_wp, clean) in enumerate([(0.30, 0.44, "auto", True), (0.40, None, "failed", False),
                                                 (0.55, 0.69, "failed", False)], start=1):
        r = empty_row()
        r.update(hit_id=f"{NAME}-{n:03d}", session=NAME, player_id="player1", block="A1", hit_no=n, event="drive",
                 clip="clip.avi", contact_frame=int(round(tc * FPS)), fps_real=FPS, cam_spot="A", feed="none",
                 t_contact_s=tc, t_wall_s=tw, src_contact="auto", src_wall_time="auto" if tw else "failed",
                 src_wall_point=src_wp, side_wall_first=False, clean=clean,
                 flags=None if clean else "no wall sound" if tw is None else "wall point not measured yet")
        if src_wp == "auto":
            r.update(wall_x_m=1.0, wall_y_m=1.5)
        rows.append(r)
    write_table(rows, processed / "hits.parquet")
    (processed / "summary.json").write_text(json.dumps({"session": NAME, "label": "MEASURED"}))
    monkeypatch.setattr(fixes, "PROCESSED_SESSIONS", processed.parent)
    monkeypatch.setattr(fixes, "RAW_SESSIONS", raw.parent)
    return raw, processed


@pytest.mark.skipif(not HAVE_FFMPEG, reason="frame times of a clip with no sidecar need ffprobe")
def test_the_page_lists_shows_saves_and_undoes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import pipeline.server as server

    raw, processed = _page_session(tmp_path, monkeypatch)
    client = TestClient(server.app)
    assert client.get("/fix/sessions").json() == {"sessions": [NAME]}

    view = client.get(f"/fix/{NAME}/hits").json()
    assert view["hits"] == 3 and view["label"] == "MEASURED" and view["fixed"] == 0
    hits = {h["hit_id"]: h for h in view["flagged"]}
    assert sorted(hits) == [f"{NAME}-002", f"{NAME}-003"]  # the clean hit isn't listed
    geo = load_geometry(raw / "session.yaml")
    t2, t3 = travel_s(geo)
    h2, h3 = hits[f"{NAME}-002"], hits[f"{NAME}-003"]
    assert h2["contact"]["start"] == int(round((0.40 - t2) * FPS))  # where the racket sound was made
    assert h2["contact"]["table_frame"] == 96 and h2["contact"]["travel_ms"] == pytest.approx(1000 * t2, abs=0.01)
    assert h2["wall"]["has_sound"] is False and "a guess" in h2["wall"]["basis"]  # the table has no flight time
    assert h3["wall"]["start"] == int(round((0.69 - t3) * FPS)) and h3["wall"]["has_sound"] is True
    assert h3["mapping"] == {"spot": "A", "ok": True, "basis": "pilot_eye.yaml wall_px A: four hand-clicked wall points"}
    w = h3["contact"]["window"]
    assert w["first"] == h3["contact"]["start"] - 60 and len(w["t_s"]) == w["last"] - w["first"] + 1

    jpg = client.get(f"/fix/{NAME}/frame", params={"hit": h3["hit_id"], "frame": 123})
    assert jpg.status_code == 200 and jpg.headers["content-type"] == "image/jpeg" and _which(jpg.content) == 123
    assert _which(client.get(f"/fix/{NAME}/frame", params={"hit": h3["hit_id"], "frame": 122}).content) == 122
    assert client.get(f"/fix/{NAME}/frame", params={"hit": h3["hit_id"], "frame": 240}).status_code == 422
    assert client.get(f"/fix/{NAME}/frame", params={"hit": "../../etc/passwd", "frame": 1}).status_code == 404
    assert client.get("/fix/..%2F..%2Fetc/hits").status_code in (404, 422)
    assert client.get("/fix/2026-12-03-nope/hits").status_code == 404

    cf, wf = h3["contact"]["start"] - 1, h3["wall"]["start"] + 2
    body = {"hit_id": h3["hit_id"], "contact_frame": cf, "wall_frame": wf, "ball_px": _px(5.4, 1.5)}
    for bad in ({**body, "ball_px": None}, {**body, "ball_px": [500.0, 5.0]}, {**body, "contact_frame": cf - 200},
                {**body, "wall_frame": cf}, {**body, "extra": 1}, {"hit_id": h3["hit_id"]}, {**body, "hit_id": "nope"}):
        assert client.post(f"/fix/{NAME}/save", json=bad).status_code in (404, 422), bad
    assert not (processed / "fixes.jsonl").exists()

    saved = client.post(f"/fix/{NAME}/save", json=body)
    assert saved.status_code == 200, saved.text
    out = saved.json()
    assert out["saved"]["changed"] == ["contact_frame", "wall_point", "wall_time"]  # moved off the wall sound's frame
    assert out["saved"]["mapped"]["ok"] and out["saved"]["mapped"]["wall_x_m"] == pytest.approx(1.0, abs=1e-3)
    assert out["hit"]["hand"]["contact_frame"] == cf and out["hit"]["hand"]["wall_time"] == HAND
    records, bad = read_records(processed / "fixes.jsonl")
    assert bad == 0 and len(records) == 1
    rec = records[0]
    assert rec["hit_id"] == h3["hit_id"] and rec["sound_t_contact_s"] == 0.55 and rec["contact"]["moved_frames"] == -1
    assert rec["old"]["src_wall_point"] == "failed" and rec["old"]["contact_frame"] == 132
    assert rec["wall"]["frame_size"] == [W, H] and rec["wall"]["spot"] == "A"
    again = client.get(f"/fix/{NAME}/hits").json()
    assert again["fixed"] == 1

    # A click on the wall sound's own frame keeps the sound's wall time.
    keep = client.post(f"/fix/{NAME}/save", json={**body, "wall_frame": h3["wall"]["start"]}).json()
    assert keep["saved"]["changed"] == ["contact_frame", "wall_point"] and keep["hit"]["hand"]["wall_time"] == "sound"

    undone = client.post(f"/fix/{NAME}/undo", json={"hit_id": h3["hit_id"]})
    assert undone.status_code == 200 and undone.json()["hit"]["hand"]["wall_time"] == HAND  # back to the first fix
    client.post(f"/fix/{NAME}/undo", json={"hit_id": h3["hit_id"]})
    assert client.post(f"/fix/{NAME}/undo", json={"hit_id": h3["hit_id"]}).status_code == 409
    records, _ = read_records(processed / "fixes.jsonl")
    assert [r["action"] for r in records] == ["fix", "fix", "undo", "undo"] and in_force(records) == []


def test_a_session_name_is_never_a_path(tmp_path, monkeypatch):
    _page_session(tmp_path, monkeypatch)
    for bad in ("../x", "2026-12-03-synth/../../etc", "", "x"):
        with pytest.raises(FixError) as e:
            fixes.get_session(bad)
        assert e.value.status in (404, 422)
    assert fixes.get_session(NAME).name == NAME
