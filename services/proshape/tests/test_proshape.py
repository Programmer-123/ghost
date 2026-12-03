"""Synthetic swings and fake files only: no clips, no network, no pose model."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from proshape import PHASES
from proshape import fetch as fetch_mod
from proshape.compare import _verdict, compare
from proshape.joints import (L_AN, L_EL, L_HIP, L_KN, L_SH, L_WR, MIRROR, R_AN, R_EL, R_HIP, R_IDX,
                             R_KN, R_SH, R_WR, from_gl, mirror, normalise, place, to_gl)
from proshape.manifest import load as load_manifest
from proshape.manifest import parse_row
from proshape.phases import phase_frames, phase_marks
from proshape.shape import FEATURES, band, is_safe, load_sensitivity, measure, series
from proshape.skeleton import Y_UP_FILE, from_swing_json, guess_hand, is_y_up
from proshape.swings import analyse, snap_slowdown
from proshape.template import MIN_GROUP_SWINGS, build, choose, swing_record, template_path
from proshape.tools import ProShapeTools


def _s(x):
    return 1 / (1 + np.exp(-x))


def swing_gl(t: np.ndarray, contacts=(0.6,), elbow_drop=0.08) -> np.ndarray:
    """A right-handed forehand in GL axes. The player faces away from the camera (-z)."""
    P = np.zeros((len(t), 33, 3))
    base = {L_HIP: (-.15, 0, 0), R_HIP: (.15, 0, 0), L_SH: (-.2, .5, 0), R_SH: (.2, .5, 0),
            L_EL: (-.3, .25, 0), L_WR: (-.35, .05, 0), L_KN: (-.18, -.45, -.05), R_KN: (.2, -.45, -.05),
            L_AN: (-.28, -.9, 0), R_AN: (.3, -.9, .02), 0: (0, .7, -.1), 7: (-.07, .7, 0), 8: (.07, .7, 0)}
    for j in range(33):
        P[:, j] = base.get(j, (0, .6, 0))
    phi = np.zeros(len(t))
    for tc in contacts:
        phi += (np.radians(100) * _s((t - (tc - .3)) / .05) - np.radians(230) * _s((t - tc) / .035)
                + np.radians(130) * _s((t - (tc + .5)) / .08))   # back to ready
    hand = P[:, R_SH] + np.stack([.55 * np.cos(phi), -.25 + 0 * phi, .55 * np.sin(phi)], axis=1)
    P[:, R_WR] = hand
    P[:, R_EL] = (P[:, R_SH] + hand) / 2 + np.array([0, -elbow_drop, 0])
    d = hand - P[:, R_EL]
    P[:, R_IDX] = hand + .08 * d / np.linalg.norm(d, axis=1, keepdims=True)
    return P


def raw_from_gl(P: np.ndarray, fps: float) -> dict:
    world = from_gl(P)
    img = np.zeros_like(world)
    img[..., 0] = 640 + 400 * P[..., 0]
    img[..., 1] = 360 - 400 * P[..., 1]
    return {"fps": fps, "size": (1280, 720), "t": np.arange(len(P)) / fps, "world": world,
            "img": img, "vis": np.ones(P.shape[:2])}


def swing_json(P: np.ndarray, fps: float) -> dict:
    world = from_gl(P)
    return {"fps": fps, "frames": [{"t": i / fps, "joints": w.tolist()} for i, w in enumerate(world)]}


@pytest.fixture(scope="module")
def sens():
    return load_sensitivity()


def test_mirror_is_its_own_inverse():
    P = np.random.default_rng(0).normal(size=(4, 33, 3))
    assert np.allclose(mirror(mirror(P)), P)
    assert MIRROR[11] == 12 and MIRROR[28] == 27 and MIRROR[0] == 0


def test_gl_round_trip():
    P = np.random.default_rng(1).normal(size=(3, 33, 3))
    assert np.allclose(from_gl(to_gl(P)), P)


def test_left_hander_measures_like_right_hander(sens):
    fps = 120
    t = np.arange(int(1.2 * fps)) / fps
    P = swing_gl(t)
    right = from_swing_json(swing_json(P, fps), hand="R")
    left = from_swing_json(swing_json(mirror(P), fps), hand="L")
    assert guess_hand(from_gl(mirror(P))) == "L" and guess_hand(from_gl(P)) == "R"
    a = measure(right.world, phase_frames(phase_marks(right)), fps, sens)
    b = measure(left.world, phase_frames(phase_marks(left)), fps, sens)
    for p in PHASES:
        for f in FEATURES:
            assert a[p][f]["value"] == pytest.approx(b[p][f]["value"], abs=1e-6)


def y_up_copy(swing: dict, turn=(-1.0, -1.0, 1.0)) -> dict:
    """The same swing written y up. The default turn is the Ghost pipeline's (MediaPipe's axes turned half a turn
    about z, pipeline/stereo.py normalise); (1, -1, -1) is the Ghost page's and physics' (half a turn about x)."""
    return {**swing, "frames": [{**f, "joints": (np.asarray(f["joints"], dtype=float) * turn).tolist()}
                                for f in swing["frames"]]}


def test_a_y_up_pipeline_file_reads_the_same_as_the_mediapipe_file_it_came_from(sens):
    fps = 120
    t = np.arange(int(1.2 * fps)) / fps
    mp = swing_json(swing_gl(t), fps)
    up = y_up_copy(mp)
    assert not is_y_up(np.array([f["joints"] for f in mp["frames"]]))
    assert is_y_up(np.array([f["joints"] for f in up["frames"]]))
    a, b = from_swing_json(mp, hand="R"), from_swing_json(up, hand="R")
    assert a.meta["file_axes"] == "mediapipe" and b.meta["file_axes"] == "y-up"
    assert np.allclose(a.world, b.world, atol=1e-12)          # the same track, the right way up
    assert np.allclose(np.asarray(up["frames"][0]["joints"]) * Y_UP_FILE, mp["frames"][0]["joints"])
    # Upright: the nose above the hips, the ankles below them.
    assert (b.world[:, 0, 1] > 0).all() and (b.world[:, L_AN, 1] < 0).all()
    # Another y-up convention (half a turn about x) stands upright too and measures the same: every PRO SHAPE
    # number is in the body's own frame, so turning the player about the vertical changes none of them.
    c = from_swing_json(y_up_copy(mp, turn=(1.0, -1.0, -1.0)), hand="R")
    assert c.meta["file_axes"] == "y-up" and (c.world[:, 0, 1] > 0).all()
    m_a = measure(a.world, phase_frames(phase_marks(a)), fps, sens)
    m_c = measure(c.world, phase_frames(phase_marks(c)), fps, sens)
    for ph in PHASES:
        for f in FEATURES:
            assert m_c[ph][f]["value"] == pytest.approx(m_a[ph][f]["value"], abs=1e-6)


def test_y_up_is_decided_by_shoulders_over_hips_when_the_nose_or_ankles_are_missing():
    fps = 120
    t = np.arange(int(0.5 * fps)) / fps
    up = y_up_copy(swing_json(swing_gl(t), fps))
    for f in up["frames"]:
        f["joints"][0] = f["joints"][L_AN] = f["joints"][R_AN] = [None, None, None]
    W = np.array([f["joints"] for f in up["frames"]], dtype=float)
    assert np.isnan(W[:, 0]).all() and is_y_up(W)
    assert not is_y_up(W * Y_UP_FILE)
    assert not is_y_up(np.full((3, 33, 3), np.nan))           # nothing to go on: MediaPipe's axes, as before


def test_phase_marks_ordered_with_contact_at_peak_speed():
    fps = 120
    t = np.arange(int(1.2 * fps)) / fps
    tr = from_swing_json(swing_json(swing_gl(t), fps), hand="R")
    m = phase_marks(tr)
    assert m["ordered"]
    assert abs(tr.t[m["contact"]] - 0.6) <= 2 / fps
    assert tr.t[m["top"]] < 0.6 - 0.1


def test_finish_pose_is_stable_when_frame_rate_drops(sens):
    t_hi = np.arange(int(1.2 * 120)) / 120
    hi = from_swing_json(swing_json(swing_gl(t_hi), 120), hand="R")
    t_lo = np.arange(int(1.2 * 30)) / 30
    lo = from_swing_json(swing_json(swing_gl(t_lo), 30), hand="R")
    a = series(hi.world)["elbow_deg"][phase_marks(hi)["finish"]]
    b = series(lo.world)["elbow_deg"][phase_marks(lo)["finish"]]
    assert abs(a - b) < 5


def test_features_have_expected_signs():
    fps = 120
    t = np.arange(int(1.2 * fps)) / fps
    tr = from_swing_json(swing_json(swing_gl(t), fps), hand="R")
    s = series(tr.world)
    m = phase_marks(tr)
    assert 140 < s["knee_racket_deg"][m["contact"]] < 180
    assert s["hand_height_ratio"][m["contact"]] < 0          # hand below the shoulders
    assert 0.4 < s["stance_width_ratio"][m["contact"]] < 1.0


def test_band_rules():
    sens = {"rates": {"contact": {"elbow_deg": 600.0, "wrist_hand_deg": 10.0}},
            "checked": {"25": {"contact": {"elbow_deg": 1.0, "wrist_hand_deg": 0.1}},
                        "60": {"contact": {"elbow_deg": 9.0, "wrist_hand_deg": 0.1}}}}
    assert band("elbow_deg", "contact", 240, sens) == pytest.approx(2.5)
    assert is_safe("elbow_deg", "contact", 240, sens)
    assert not is_safe("elbow_deg", "contact", 30, sens)          # 600/30 = 20 degrees
    assert band("elbow_deg", "contact", 60, sens) == pytest.approx(10.0)   # rate band 10 > measured 9
    assert band("elbow_deg", "contact", 100, sens) == pytest.approx(9.0)   # measured error at 60 wins
    assert not is_safe("wrist_hand_deg", "contact", 60, sens)     # hand landmarks need 100 fps
    assert not is_safe("elbow_deg", "contact", 20, sens)          # below the tested range


def test_snap_slowdown():
    assert snap_slowdown(7.6) == (8.0, True)
    assert snap_slowdown(1.1) == (1.0, True)
    assert snap_slowdown(3.0) == (3.0, False)
    assert snap_slowdown(float("nan")) == (1.0, False)


def _record(value: float, safe: bool = True, rid: str = "r", group: str = "unknown") -> dict:
    pose = np.zeros((33, 3)).tolist()
    feats = {p: {f: {"value": value, "band": 1.0, "safe": safe} for f in FEATURES} for p in PHASES}
    return {"id": rid, "clip": rid, "hand": "R", "shot": "forehand", "fps_real": 240.0, "slowdown": 8.0,
            "features": feats, "marks": {}, "poses": {p: pose for p in PHASES}, "group": group,
            "source": {"id": rid, "url": f"https://example.com/{rid}", "player": "P", "credit": "C",
                       "group": group}}


def _write_groups(tmp_path, n_men: int, n_women: int) -> Path:
    """An all-pros template plus men's and women's ones, as run.py writes them."""
    men = [_record(100 + i, rid=f"m{i}", group="men") for i in range(n_men)]
    women = [_record(80 + i, rid=f"w{i}", group="women") for i in range(n_women)]
    every = men + women + [_record(90, rid="u0")]
    all_path = tmp_path / "pro_template.json"
    all_path.write_text(json.dumps(build(every)))
    for g, recs in (("men", men), ("women", women)):
        if recs:
            template_path(all_path, g).write_text(json.dumps(build(recs, group=g)))
    return all_path


def test_template_uses_medians_and_needs_enough_safe_swings():
    recs = [_record(v, rid=f"c{i}") for i, v in enumerate([100, 102, 104, 106, 500])]
    tpl = build(recs)
    f = tpl["phases"]["top"]["features"]["elbow_deg"]
    assert f["median"] == 104 and f["measurable"] and f["n"] == 5
    few = build([_record(1, rid="a"), _record(2, rid="b"), _record(3, safe=False, rid="c")])
    assert few["phases"]["top"]["features"]["elbow_deg"] == {"n": 2, "measurable": False}
    assert tpl["n_clips"] == 5 and tpl["label"].startswith("PRO SHAPE")


def test_verdicts():
    pro = {"measurable": True, "p10": 10.0, "p90": 20.0, "median": 15.0}
    assert _verdict({"value": 15, "safe": True}, pro, "deg") == ("INSIDE PRO RANGE", 0.0)
    assert _verdict({"value": 25, "safe": True}, pro, "deg") == ("ABOVE PRO RANGE", 5.0)
    assert _verdict({"value": 5, "safe": True}, pro, "deg") == ("BELOW PRO RANGE", -5.0)
    assert _verdict({"value": 15, "safe": False}, pro, "deg")[0] == "YOUR CLIP TOO SLOW"
    assert _verdict({"value": 15, "safe": True}, {"measurable": False}, "deg")[0] == "PROS NOT MEASURED"


def test_analyse_finds_both_forehands_in_a_clip(sens):
    fps = 60
    t = np.arange(int(2.6 * fps)) / fps
    raw = raw_from_gl(swing_gl(t, contacts=(0.8, 1.9)), fps)
    res = analyse(raw, sens, hand="auto", slowdown=1.0, clip_id="synthetic")
    fh = [s for s in res["swings"] if s.get("shot") == "forehand" and s.get("ok")]
    assert len(fh) == 2
    assert {s["hand"] for s in fh} == {"R"}


def test_compare_end_to_end(sens):
    fps = 120
    t = np.arange(int(1.4 * fps)) / fps
    recs = []
    for k, drop in enumerate((.06, .08, .10)):
        raw = raw_from_gl(swing_gl(t, contacts=(0.7,), elbow_drop=drop), fps)
        res = analyse(raw, sens, hand="R", slowdown=1.0, clip_id=f"c{k}")
        s = next(s for s in res["swings"] if s.get("ok"))
        recs.append(swing_record(s, {"id": f"c{k}", "url": "https://example.com", "player": "P", "credit": "C"}))
    tpl = build(recs)
    you = from_swing_json(swing_json(swing_gl(t, contacts=(0.7,)), fps), hand="R")
    out = compare(you, tpl, sens)
    assert out["label"].startswith("PRO SHAPE")
    assert len(out["rows"]) == len(PHASES) * len(FEATURES)
    assert all(len(out["overlay_mediapipe_axes"][p]) == 33 for p in PHASES)
    verdicts = {r["verdict"] for r in out["rows"]}
    assert verdicts <= {"INSIDE PRO RANGE", "ABOVE PRO RANGE", "BELOW PRO RANGE",
                        "PROS NOT MEASURED", "YOUR CLIP TOO SLOW"}
    assert "INSIDE PRO RANGE" in verdicts


def test_place_puts_a_pose_back_on_the_same_frame():
    fps = 120
    t = np.arange(int(1.2 * fps)) / fps
    tr = from_swing_json(swing_json(swing_gl(t), fps), hand="R")
    body = normalise(tr.world, 40)
    assert np.allclose(place(body, tr.world, 40), tr.world[40], atol=1e-9)


def test_manifest_rules(tmp_path):
    good = {"id": "farag-1", "url": "https://www.youtube.com/watch?v=x", "hand": "auto", "slowdown": "auto",
            "view": "behind", "people": "2"}
    clip = parse_row(good)
    assert clip.slowdown is None and clip.people == 2 and clip.group == "unknown"
    assert parse_row({**good, "group": "women"}).group == "women"
    for bad in ({"hand": "X"}, {"url": "http://x"}, {"url": "", "file": ""}, {"id": "Bad Id"},
                {"start_s": "5", "end_s": "4"}, {"view": "sideways"}, {"group": "female"}):
        with pytest.raises(ValueError):
            parse_row({**good, **bad})
    path = tmp_path / "c.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(good))
        w.writeheader()
        w.writerow(good)
        w.writerow(good)
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(path)


def test_manifest_reads_the_json_list(tmp_path):
    good = {"id": "a1", "url": "https://www.youtube.com/watch?v=x", "start_s": "", "people": "1"}
    path = tmp_path / "clips.json"
    path.write_text(json.dumps([good, {**good, "id": "b2", "start_s": None}]), encoding="utf-8")
    assert [c.id for c in load_manifest(path)] == ["a1", "b2"]
    assert load_manifest(path)[1].start_s is None
    path.write_text(json.dumps([good, good]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_manifest(path)
    path.write_text(json.dumps({"clips": [good]}), encoding="utf-8")
    with pytest.raises(ValueError, match="list of clip objects"):
        load_manifest(path)


def test_shipped_clip_list_is_valid():
    clips = load_manifest()
    assert 15 <= len(clips) <= 60          # curated tens, not a crawl
    assert all(c.url.startswith("https://") for c in clips)
    assert {c.group for c in clips} <= {"men", "women", "unknown"}
    assert any(c.group == "men" for c in clips) and any(c.group == "women" for c in clips)


def test_fetch_commands_and_risk_line(tmp_path, monkeypatch):
    clip = parse_row({"id": "a1", "url": "https://www.youtube.com/watch?v=x", "start_s": "12.5", "end_s": "20"})
    cmd = fetch_mod.ytdlp_cmd(clip, tmp_path)
    assert cmd[1:3] == ["-m", "yt_dlp"] and "*12.5-20" in cmd and cmd[-1] == clip.url
    untimed = fetch_mod.ytdlp_cmd(parse_row({"id": "b1", "url": "https://www.youtube.com/watch?v=y"}), tmp_path)
    assert f"*0-{fetch_mod.MAX_UNTIMED_S}" in untimed
    assert "terms of service" in fetch_mod.RISK
    (tmp_path / "a1.mp4").write_bytes(b"x")

    def boom(*a, **k):
        raise AssertionError("must not run yt-dlp")

    monkeypatch.setattr(fetch_mod.subprocess, "run", boom)
    other = parse_row({"id": "c1", "url": "https://www.youtube.com/watch?v=z"})
    status = fetch_mod.fetch([clip, other], clip_dir=tmp_path, dry_run=True)
    assert status == {"a1": "have", "c1": "dry run"}


def test_write_source_keeps_credits_and_drops_info(tmp_path):
    clip = parse_row({"id": "a1", "url": "https://www.youtube.com/watch?v=x", "credit": "Channel X"})
    (tmp_path / "a1.info.json").write_text(json.dumps({"title": "T", "channel": "X", "license": "CC BY",
                                                        "fps": 60, "formats": ["big"]}))
    src = fetch_mod.write_source(clip, tmp_path)
    assert src["license"] == "CC BY" and src["fps"] == 60 and "formats" not in src
    assert not (tmp_path / "a1.info.json").exists()


def test_unique_frames_counts_repeats(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from proshape.video_check import unique_frames
    path = str(tmp_path / "rep.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 50, (96, 54))
    rng = np.random.default_rng(0)
    for _ in range(20):
        frame = rng.integers(0, 255, (54, 96, 3), dtype=np.uint8)
        out.write(frame)
        out.write(frame)
    out.release()
    r = unique_frames(path)
    assert r["frames"] == 40 and r["unique_fraction"] == pytest.approx(0.5, abs=0.05)
    assert r["fps_unique"] == pytest.approx(25, abs=2.5)


def test_tools_guard_inputs(tmp_path):
    tpl = build([_record(v, rid=f"c{i}") for i, v in enumerate([1, 2, 3])])
    path = tmp_path / "t.json"
    path.write_text(json.dumps(tpl))
    tools = ProShapeTools(path, swing_root=tmp_path / "swings")
    assert "error" in tools.run("get_pro_shape", {"phase": "nope"})
    assert tools.run("get_pro_shape", {"phase": "top"})["label"].startswith("PRO SHAPE")
    assert "error" in tools.run("compare_to_pro_shape", {"swing_path": "/etc/passwd"})
    assert tools.run("list_pro_sources", {})["sources"][0]["url"].startswith("https://")


def test_render_writes_png(tmp_path, sens):
    pytest.importorskip("matplotlib")
    from proshape.render import draw
    fps = 120
    t = np.arange(int(1.2 * fps)) / fps
    tpl = build([_record(1, rid=f"c{i}") for i in range(3)])
    you = from_swing_json(swing_json(swing_gl(t), fps), hand="R")
    out = tmp_path / "c.png"
    draw(you, tpl, compare(you, tpl, sens), str(out))
    assert out.stat().st_size > 10_000


def test_swapped_left_right_is_rejected(sens):
    fps = 60
    t = np.arange(int(1.6 * fps)) / fps
    P = swing_gl(t, contacts=(0.8,))
    P[:, 0, 2] = .1                      # face points backwards: labels and depth disagree
    res = analyse(raw_from_gl(P, fps), sens, hand="R", slowdown=1.0, clip_id="swapped")
    assert res["swings"] and not any(s.get("ok") for s in res["swings"])
    assert any("swapped" in r for s in res["swings"] for r in s.get("reasons", []))


def test_group_template_used_when_big_enough(tmp_path):
    all_path = _write_groups(tmp_path, n_men=MIN_GROUP_SWINGS, n_women=2)
    men, note = choose(all_path, "men")
    assert men["group"] == "men" and men["n_swings"] == MIN_GROUP_SWINGS and note == ""
    assert all(s["id"].startswith("m") for s in men["sources"])
    every, note = choose(all_path, "all")
    assert every["group"] == "all" and every["n_swings"] == MIN_GROUP_SWINGS + 3 and note == ""


def test_small_group_falls_back_to_all_pros_and_says_so(tmp_path):
    all_path = _write_groups(tmp_path, n_men=MIN_GROUP_SWINGS, n_women=2)
    t, note = choose(all_path, "women")
    assert t["group"] == "all" and "Only 2 women's pro swings" in note and "all 9 pro swings" in note
    template_path(all_path, "women").unlink()
    t, note = choose(all_path, "women")
    assert t["group"] == "all" and "Only 0 women's" in note
    with pytest.raises(ValueError):
        choose(all_path, "female")


def test_swing_record_carries_the_group(sens):
    fps = 240.0
    t = np.arange(0, 1.4, 1 / fps)
    res = analyse(raw_from_gl(swing_gl(t), fps), sens, hand="R", slowdown=1.0, fps_unique=None, clip_id="g")
    s = next(s for s in res["swings"] if s.get("ok"))
    rec = swing_record(s, {"id": "g", "url": "https://example.com", "player": "P", "credit": "C", "group": "women"})
    assert rec["group"] == "women"
    assert swing_record(s, {"id": "g"})["group"] == "unknown"


def test_tools_take_the_group_and_report_fallback(tmp_path):
    all_path = _write_groups(tmp_path, n_men=MIN_GROUP_SWINGS, n_women=2)
    tools = ProShapeTools(all_path)
    men = tools.run("get_pro_shape", {"phase": "top", "group": "men"})
    assert men["group"] == "men" and men["note"] == ""
    assert men["features"]["elbow_deg"]["median"] == pytest.approx(102.5)
    women = tools.run("list_pro_sources", {"group": "women"})
    assert women["group"] == "all" and women["note"].startswith("Only 2")
    assert tools.run("get_pro_shape", {"phase": "top"})["group"] == "all"
    assert "error" in tools.run("get_pro_shape", {"phase": "top", "group": "female"})


def test_a_hand_checked_template_says_so_wherever_it_is_shown(tmp_path, sens):
    from proshape.compare import table
    from proshape.template import status

    recs = [_record(v, rid=f"c{i}") for i, v in enumerate([100, 102, 104])] + [_record(9, safe=False, rid="slow")]
    plain = build(recs[:2] + recs[3:])  # 2 safe swings: every feature not measured
    assert status(plain) is None
    assert "forehand drives (picked as straight drives" in plain["what"] and "straight forehand" not in plain["what"]
    tpl = dict(build(recs), hand_checked={"by": "a hand check", "rule": "confirmed drives"})
    words = "hand-checked, 4 pro swings, not independently validated"
    assert status(tpl) == words
    path = tmp_path / "pro_template.json"
    path.write_text(json.dumps(tpl))
    tools = ProShapeTools(path)
    assert tools.run("list_pro_sources", {})["status"] == words
    top = tools.run("get_pro_shape", {"phase": "top"})
    assert top["status"] == words and "shown_as" not in top["features"]["elbow_deg"]
    path.write_text(json.dumps(dict(plain, hand_checked={"by": "a hand check"})))
    top = ProShapeTools(path).run("get_pro_shape", {"phase": "top"})
    assert top["features"]["elbow_deg"]["shown_as"] == "not measured" and top["status"].startswith("hand-checked, 3 ")
    fps = 120
    you = from_swing_json(swing_json(swing_gl(np.arange(int(1.2 * fps)) / fps), fps), hand="R")
    out = compare(you, tpl, sens)
    assert out["template"]["status"] == words and out["template"]["what"] == tpl["what"]
    assert table(out).splitlines()[1] == f"  {words}"
    assert compare(you, plain, sens)["template"]["status"] is None
    assert {r["verdict"] for r in compare(you, plain, sens)["rows"]} == {"PROS NOT MEASURED"}


def test_a_hand_checked_template_on_file_is_spotted_so_run_keeps_it(tmp_path):
    from proshape.template import hand_checked_on_file

    path = tmp_path / "pro_template.json"
    assert not hand_checked_on_file(path)  # none on file
    tpl = build([_record(v, rid=f"c{i}") for i, v in enumerate([1, 2, 3])])
    path.write_text(json.dumps(tpl))
    assert not hand_checked_on_file(path)
    path.write_text(json.dumps(dict(tpl, hand_checked={"by": "a hand check"})))
    assert hand_checked_on_file(path)
    path.write_text("not json")
    assert not hand_checked_on_file(path)
