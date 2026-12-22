"""The box count's pieces: the plan's box, box.yaml, the box map and refusals, the call, the wall sounds. Owner: aryan.

Everything here is MOCK or made up for the test; nothing reads a recording."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from bounce import boxcall, boxmap, boxwall, court
from bounce import boxsynth as bx
from bounce.boxfile import BoxError, BoxFile, box_text, parse_box, plan_box, read_box
from bounce.camera import Camera, aim, focal_from_fov

REPO = Path(__file__).resolve().parents[3]


def test_plan_box_copies_the_app():
    shots = (REPO / "app" / "ghost" / "target" / "shots.ts").read_text(encoding="utf-8")
    plan = (REPO / "app" / "coach" / "plan.ts").read_text(encoding="utf-8")
    target = (REPO / "app" / "ghost" / "target" / "target.ts").read_text(encoding="utf-8")
    line = next(ln for ln in shots.splitlines() if '"straight-drive"' in ln and "floor:" in ln)
    assert "wall: [0.8, 1.78," in line
    assert '"straight-drive": { deep: true, far: false, wide: 1, long: 1.5 }' in plan  # PR #195's BOXES
    assert "SIZES = { small: 0.7, standard: 1, big: 1.4 }" in plan
    assert "const [w, l] = [(wide * SIZES[size]) / 2, (long * SIZES[size]) / 2];" in plan
    assert "x_m: far ? FLOOR.width_m - w : w, z_m: (deep ? FLOOR.box_end_m : 0) + l" in plan
    assert re.search(r"box_end_m: 7\.14\b", target)
    s = plan_box("straight-drive", "standard", "right")
    assert (s.lo_m, s.hi_m, s.near_m, s.far_m) == (0.0, 1.0, 7.14, 8.64) and s.on_wall
    sm, bg = plan_box(size="small"), plan_box(size="big")
    assert (sm.lo_m, sm.hi_m, sm.near_m, sm.far_m) == (0.0, 0.7, 7.14, 8.18)  # JavaScript rounds 7.665 to 7.66
    assert (bg.lo_m, bg.hi_m, bg.near_m, bg.far_m) == (0.0, 1.4, 7.14, 9.24)
    assert abs(s.near_m - (court.BOX_BACK_Z + court.LINE_M / 2)) < 1e-9  # the painted line's far edge
    assert s.x_court(0.0) == 6.4 and plan_box(hand="left").x_court(0.0) == 0.0
    with pytest.raises(BoxError, match="only the straight drive"):
        plan_box("boast")


def _camera(fh=4.0, front=9.45, h=1.7, hfov=70.0):
    s = bx.Setup(fh, front, h, 0.0, 0.0, hfov)
    C = np.array([6.4 - fh, h, front])
    d = np.array([6.4 - 0.5, 0.0, 7.89]) - C
    d /= np.linalg.norm(d)
    R = aim(math.degrees(math.atan2(d[0], -d[2])), math.degrees(math.asin(d[1])))
    return Camera(focal_from_fov(1920, 1080, hfov), 959.5, 539.5, R, C, 1920, 1080), s


def _box(cam, noise=0.0, edge_off_m=0.0, phone=True, seed=0, line_off_m=0.0, line_fh=(0.5, 1.2, 1.5), **prov):
    rng = np.random.default_rng(seed)
    plan = plan_box()
    corners = {k: cam.project(v[None, :])[0] + rng.normal(0, noise, 2) if noise else cam.project(v[None, :])[0]
               for k, v in plan.corners_court().items()}
    x = plan.x_court(edge_off_m)
    edge = [cam.project(np.array([[x, 0.0, z]]))[0] for z in (5.0, 6.5, 8.5)]
    line = [cam.project(np.array([[plan.x_court(a), 0.0, 7.14 + line_off_m]]))[0] for a in line_fh]
    ph = ({"from_forehand_wall_m": 6.4 - cam.C[0], "from_front_wall_m": cam.C[2], "height_m": cam.C[1]}
          if phone else None)
    return BoxFile(plan, corners, (1920, 1080), edge, lens="1x", feed="drop", phone=ph, provenance=dict(prov),
                   near_line_px=line)


def test_box_map_is_exact_through_the_corners():
    cam, _ = _camera()
    bm = boxmap.build(_box(cam))
    for X in bm.plan.corners_court().values():
        xz = bm.floor_of(cam.project(X[None, :]), 0.0)[0]
        assert np.allclose(xz, [X[0], X[2]], atol=1e-6)
    ball = np.array([6.4 - 0.37, boxmap.BALL_R_M, 7.6])  # a ball's centre at touch-down: its height is taken off
    xz = bm.floor_of(cam.project(ball[None, :]))[0]
    assert abs(xz[0] - ball[0]) < 0.003 and abs(xz[1] - ball[2]) < 0.003
    assert bm.edge_check["passed"] and bm.rms_px < 0.1
    assert abs(bm.cam.f / cam.f - 1) < 0.01 and np.allclose(bm.cam.C, cam.C, atol=0.02)


def test_box_map_refusals():
    cam, _ = _camera()
    b = _box(cam)
    b.corners_px["open_far"] = np.array([2000.0, 500.0])
    with pytest.raises(boxmap.BoxMapError, match="out of the 1920 x 1080 frame"):
        boxmap.build(b)
    b = _box(cam)
    b.corners_px["open_far"], b.corners_px["open_near"] = b.corners_px["open_near"], b.corners_px["open_far"]
    with pytest.raises(boxmap.BoxMapError, match="cross or fold|folded"):
        boxmap.build(b)
    for off in (0.12, 0.25):  # the box is not where the wall is: the edge clicks and the corners disagree
        with pytest.raises(boxmap.BoxMapError, match="side wall check failed|fit no pinhole"):
            boxmap.build(_box(cam, edge_off_m=off))
    assert boxmap.build(_box(cam, edge_off_m=0.01)).edge_check["passed"]
    ok = boxmap.build(_box(cam, line_off_m=0.01))  # PR #195: the near edge is the service box's back line
    assert ok.line_check["passed"] and ok.line_check["clicked"] == 3
    with pytest.raises(boxmap.BoxMapError, match="service line check failed: FAILED: line click 1 is -8.0 cm"):
        boxmap.build(_box(cam, line_off_m=-0.08))  # the near tape is 8 cm behind the line, or a corner mis-clicked
    with pytest.raises(boxmap.BoxMapError, match="off the service box's back line"):
        boxmap.build(_box(cam, line_fh=(0.5, 2.4)))  # past the service box's inner line: no painted line there
    assert "not clicked" in boxmap.build(_box(cam, line_fh=())).line_check["result"]


def test_box_yaml_round_trip_and_labels(tmp_path):
    cam, _ = _camera()
    b = _box(cam, clicked_by="aryan", source="hand-clicked on the bounce box page")
    p = tmp_path / "box.yaml"
    p.write_text(box_text(b), encoding="utf-8")
    r = read_box(p)
    assert all(np.allclose(r.corners_px[k], b.corners_px[k], atol=0.01) for k in b.corners_px)
    assert r.label() == "MEASURED" and r.label(forced_mock=True) == "MOCK"
    assert _box(cam, clicked_by="aryan", source="autocal suggestion").label() == "PREDICTED"
    assert _box(cam, clicked_by="", source="hand-clicked").label() == "PREDICTED"
    assert _box(cam, clicked_by="MOCK", source="MOCK synthetic").label() == "MOCK"
    data = {"shot": "straight-drive", "size": "standard", "hand": "right", "image_size": [1920, 1080],
            "corners_px": {"wall_near": [1, 2], "wall_far": [3, 4], "open_far": [5, 6]}}
    with pytest.raises(BoxError, match="open_near not clicked"):
        parse_box(data)


def test_decide_rules():
    lo, hi, near, far = 0.0, 1.0, 6.2, 8.2
    assert boxcall.decide(0.5, 7.2, 0.01, 0.02, lo, hi, near, far)[0] == "IN"
    assert boxcall.decide(0.02, 7.2, 0.05, 0.02, lo, hi, near, far)[0] == "IN"  # the wall side is never an edge
    assert boxcall.decide(0.99, 7.2, 0.01, 0.02, lo, hi, near, far)[0] == "UNSURE"
    assert boxcall.decide(1.1, 7.2, 0.01, 0.02, lo, hi, near, far)[0] == "OUT"
    assert boxcall.decide(0.5, 6.15, 0.01, 0.04, lo, hi, near, far)[0] == "UNSURE"
    call, edge, d, s, sig = boxcall.decide(0.5, 6.0, 0.01, 0.05, lo, hi, near, far)
    assert call == "OUT" and edge == "short of the near end" and d == pytest.approx(-0.2) and sig == pytest.approx(-4)
    assert boxcall.decide(1.0, 7.0, 0.01, 0.02, lo, hi, near, far)[0] == "UNSURE"  # on the tape's outer edge


def test_set_line_words_and_range():
    calls = [boxcall.BallCall(i, f"b{i}", 1.0, c, "") for i, c in
             enumerate(["IN", "IN", "OUT", "UNSURE", "NOT SEEN", "IN"], start=1)]
    line = boxcall.set_line(calls)
    assert line["words"] == "IN 3 of 6 (1 too close to call, 1 not seen)" and line["range"] == [3, 5]


def _onset(t, level, score=30.0):
    from acoustic.onsets import Onset

    return Onset(t=t, unc_s=0.0001, score_db=score, level_db=level, rise_ms=0.3)


def test_wall_moments_one_pair_per_ball_and_lonely_sounds():
    found = []
    for k in range(3):
        t = 2.0 + 4.0 * k
        found += [_onset(t - 0.45, 28.0), _onset(t, 40.0), _onset(t + 0.3, 38.0), _onset(t + 0.9, 30.0),
                  _onset(t + 1.15, 33.0)]  # feed bounce, racket, wall, floor, back wall
    found.append(_onset(15.0, 41.0))  # a racket-loud sound with nothing after it
    wm = boxwall.from_onsets(found, (0.12, 0.5))
    walls = [b.t_wall_s for b in wm.balls]
    assert walls == [2.3, 6.3, 10.3, None]
    assert [b.t_floor_s for b in wm.balls[:3]] == [2.9, 6.9, 10.9]
    assert wm.balls[3].why.startswith("a racket-loud sound with no wall sound")
    assert boxwall.from_onsets([], (0.12, 0.5)).balls == []


def test_wall_moments_on_mock_sound():
    setup = bx.Setup(3.2, 2.0, 1.7, 153.0, -16.0)
    bs = bx.make_set(97, bx.MESSY, setup, n_balls=12)
    geom = boxwall.geometry_for((3.2, 2.0, 1.7), "right", bs.box.hitting_spot, (0.8, 1.78), "drop")
    wm = boxwall.wall_moments(bx.set_audio(bs), geom)
    times, _, what = bx.sound_events(bs)
    truth = [t for t, w in zip(times, what) if w["kind"] == "wall"]
    got = [b.t_wall_s for b in wm.balls]
    assert len(got) == 12 and all(g is not None and abs(g - t) < 0.002 for g, t in zip(got, truth))


def test_no_sound_is_refused(tmp_path):
    with pytest.raises(boxwall.WallSoundError, match="no usable sound"):
        boxwall.load_sound(tmp_path / "missing.mov")


def test_report_rows_are_json(tmp_path):
    c = boxcall.BallCall(1, "ball-001", 2.5, "IN", "inside", [10.0, 20.0], 5, 2.9, 0.4, 7.0, 0.01, 0.02,
                         "inner side", 0.6, 0.01, 60.0, {"fit": [0.1, 0.2]}, [6.0, 7.0])
    assert json.loads(json.dumps(c.row()))["call"] == "IN"
