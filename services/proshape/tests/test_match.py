"""Smooth curve, many-swings template, court map, shot labels, two-player slots, review checks."""

from __future__ import annotations

import numpy as np
import pytest

from proshape import PHASES
from proshape.court import Court, fit, floor_position, foot_pixels, on_court
from proshape.dense import densify, drop_repeats, maybe_densify, spline_at
from proshape.label import sample, score
from proshape.manifest import parse_row
from proshape.match import analyse_match, set_intent, wanted
from proshape.phases import phase_marks
from proshape.pose2 import Slots, ViewGate, crop_square, iou, slot_raw, tiles
from proshape.rally import DRIVE, drop_replays, label_rally, mark_hits, outcome, player_floors
from proshape.review import CHECKLIST, hit_text
from proshape.shape import FEATURES, empirical_error, load_sensitivity, timing_stats
from proshape.skeleton import Track, from_swing_json
from proshape.template import MIN_MEDIAN_SWINGS, build
from proshape.tests.test_proshape import _record, raw_from_gl, swing_gl, swing_json


@pytest.fixture(scope="module")
def sens():
    return load_sensitivity()


# ---------- smooth curve through low-rate frames

def test_spline_follows_a_smooth_path_and_never_bridges_gaps():
    t = np.arange(0, 1, 1 / 25)
    y = np.sin(2 * np.pi * t)[:, None]
    y[10:14] = np.nan                                     # 160 ms missing: longer than MAX_GAP_S
    t_new = np.arange(0, 0.96, 1 / 240)
    out = spline_at(t, y, t_new)[:, 0]
    truth = np.sin(2 * np.pi * t_new)
    early = t_new < 0.36
    assert np.nanmax(np.abs(out[early] - truth[early])) < 0.01
    gap = (t_new > 0.37) & (t_new < 0.55)
    assert np.isnan(out[gap]).all()


def test_densify_keeps_the_captured_rate_and_drops_repeats():
    t = np.arange(12) / 25
    world = np.random.default_rng(0).normal(size=(12, 33, 3))
    img = np.random.default_rng(1).normal(size=(12, 33, 3)) * 50
    img[5] = img[4]                                       # a repeated video frame
    tr = Track("x", t, world, 25.0, "R", img=img)
    assert len(drop_repeats(tr)) == 11
    d = densify(tr)
    assert d.fps_real == 240 and d.meta["fps_captured"] == 25 and d.meta["dense"]
    assert maybe_densify(d) is d
    fast = Track("y", t, world, 120.0, "R")
    assert maybe_densify(fast) is fast


def test_curve_puts_contact_closer_than_the_nearest_frame():
    errs_plain, errs_curve = [], []
    for k in range(6):
        t = np.arange(0, 1.2, 1 / 25) + k / 150
        tr = from_swing_json(swing_json(swing_gl(t), 25), hand="R")
        tr.t = t
        m = phase_marks(tr)
        errs_plain.append(abs(tr.t[m["contact"]] - 0.6))
        d = densify(tr)
        errs_curve.append(abs(d.t[phase_marks(d)["contact"]] - 0.6))
    assert np.mean(errs_curve) < np.mean(errs_plain)


def test_low_rate_errors_never_beat_faster_rates():
    sens = {"checked": {"25": {"top": {"elbow_deg": 3.0}}, "30": {"top": {"elbow_deg": 22.0}},
                        "60": {"top": {"elbow_deg": 4.0}}},
            "stats": {"25": {"top": {"elbow_deg": {"bias": 0.5, "sd": 1.0}}},
                      "30": {"top": {"elbow_deg": {"bias": -4.0, "sd": 6.0}}},
                      "60": {"top": {"elbow_deg": {"bias": 0.2, "sd": 1.0}}}}}
    assert empirical_error("elbow_deg", "top", 25, sens) == 22.0     # the lucky 25 fps result is not trusted
    assert empirical_error("elbow_deg", "top", 60, sens) == 4.0
    assert timing_stats("elbow_deg", "top", 27, sens) == (-4.0, 6.0)
    assert timing_stats("elbow_deg", "top", 120, sens) == (0.0, 0.0)
    assert timing_stats("elbow_deg", "top", 20, sens) is None


# ---------- many-swings template rule

def _tv_records(n: int, values: np.ndarray) -> list[dict]:
    recs = []
    for i in range(n):
        r = _record(float(values[i]), safe=False, rid=f"tv{i}")
        r["fps_real"] = 25.0
        recs.append(r)
    return recs


def test_many_tv_swings_make_a_feature_measurable_and_remove_timing_spread():
    rng = np.random.default_rng(3)
    vals = 100 + rng.normal(0, 4.0, 200)
    sens = {"stats": {"25": {p: {f: {"bias": 0.3, "sd": 3.0} for f in FEATURES} for p in PHASES}}}
    tpl = build(_tv_records(200, vals), sens=sens)
    f = tpl["phases"]["contact"]["features"]["elbow_deg"]
    assert f["measurable"] and f["basis"] == "many swings" and f["n"] == 200
    assert abs(f["median"] - 100) < 1.5
    assert (f["p90"] - f["p10"]) < (f["raw_p90"] - f["raw_p10"])
    assert not tpl["phases"]["contact"]["features"]["wrist_hand_deg"]["measurable"]   # hand landmarks never
    few = build(_tv_records(MIN_MEDIAN_SWINGS - 1, vals), sens=sens)
    assert not few["phases"]["contact"]["features"]["elbow_deg"]["measurable"]
    biased = {"stats": {"25": {p: {f: {"bias": 4.0, "sd": 3.0} for f in FEATURES} for p in PHASES}}}
    assert not build(_tv_records(200, vals), sens=biased)["phases"]["contact"]["features"]["elbow_deg"]["measurable"]


# ---------- court map

def _court_from(H_true: np.ndarray) -> Court:
    """Click points generated from a known image <- floor mapping."""
    from proshape.court import POINTS
    inv = np.linalg.inv(H_true)
    pts = {}
    for name in list(POINTS)[:5]:
        u, v = POINTS[name]
        p = inv @ np.array([u, v, 1.0])
        pts[name] = [p[0] / p[2], p[1] / p[2]]
    return Court(H=fit(pts), points=pts, frame_s=0.0)


def test_homography_maps_clicked_points_back_to_the_floor():
    H_true = np.array([[0.008, 0.002, -1.0], [0.0, 0.02, -2.0], [0.0, 0.0004, 1.0]])
    court = _court_from(H_true)
    probe = np.linalg.inv(H_true) @ np.array([4.8, 8.0, 1.0])
    xy = court.floor(probe[:2] / probe[2])
    assert xy == pytest.approx([4.8, 8.0], abs=1e-6)
    assert on_court(np.array([3.0, 9.0])) and not on_court(np.array([8.0, 3.0]))


def test_feet_fall_back_to_ankles():
    img = np.full((33, 3), np.nan)
    img[27, :2], img[28, :2] = (100, 500), (140, 500)
    assert foot_pixels(img) == pytest.approx([120, 500])
    court = Court(H=np.diag([0.01, 0.01, 1.0]), points={}, frame_s=0)
    assert floor_position(court, img) == pytest.approx((1.2, 5.0))
    img[27:29] = (2000, 500, 0)
    assert floor_position(court, img) is None                       # off the court


# ---------- shot labels from the next ball

def _hit(t, slot, x, y, ok=True, shot="forehand"):
    return {"id": f"h{t}", "t_clip": t, "slot": slot, "floor": (x, y), "ok": ok, "shot": shot}


@pytest.mark.parametrize("nxt,label", [
    ((5.0, 8.4), "straight-drive"),
    ((1.2, 8.4), "crosscourt-drive"),
    ((5.0, 3.0), "straight-drop"),
    ((1.0, 2.5), "boast-or-cross-drop"),
    ((5.0, 5.5), "unknown"),            # taken in mid-court
    ((3.3, 8.4), "unknown"),            # next player on the middle line
])
def test_next_ball_decides_the_shot(nxt, label):
    out = outcome(_hit(0.0, 0, 5.2, 7.8), _hit(1.1, 1, *nxt))
    assert out["label"] == label
    assert out["zone"] == "back"


def test_lobs_breaks_and_cuts_are_handled():
    assert outcome(_hit(0, 0, 5.2, 7.8), _hit(2.4, 1, 5.0, 8.6))["label"] == "straight-lob"
    assert outcome(_hit(0, 0, 5.2, 7.8), _hit(1.0, 0, 5.0, 8.6))["label"] == "unknown"   # same player: a hit was missed
    assert outcome(_hit(0, 0, 5.2, 7.8), _hit(4.0, 1, 5.0, 8.6))["label"] == "unknown"   # too long
    assert outcome(_hit(0, 0, 5.2, 7.8), None)["label"] == "unknown"
    t = np.arange(0, 3, 0.04)
    cut = np.zeros(len(t), bool)
    cut[10] = True
    assert outcome(_hit(0, 0, 5.2, 7.8), _hit(1.0, 1, 5.0, 8.6), t, None, cut)["label"] == "unknown"
    rally = label_rally([_hit(1.0, 1, 5.0, 8.6), _hit(0.0, 0, 5.2, 7.8), _hit(2.1, 0, 5.1, 8.0)])
    assert [s["outcome"]["label"] for s in rally] == ["straight-drive", "straight-drive", "unknown"]


def test_the_player_waiting_at_the_t_is_not_a_hit():
    hitter = _hit(0.0, 0, 5.2, 7.8)          # 2.0 m from the middle line
    waiting = _hit(0.1, 1, 3.4, 6.5)         # 0.2 m from it: the player at the T
    echo = _hit(0.2, 0, 5.0, 7.9)            # the same swing found twice
    reply = _hit(1.0, 1, 1.0, 8.6)           # the opponent's reply, 2.2 m from the middle line
    t_player = _hit(1.1, 0, 3.9, 6.0)        # 0.7 m from it, at the same moment as the reply
    swings = [hitter, waiting, echo, reply, t_player]
    mark_hits(swings)
    assert [s["hit"] for s in swings] == [True, False, False, True, False]
    assert "middle line" in waiting["not_hit_why"] and "farther" in t_player["not_hit_why"]
    label_rally(swings)
    assert hitter["outcome"]["label"] == "crosscourt-drive"          # chained to the reply, not the waiting player
    assert waiting["outcome"]["label"] == "unknown" and waiting["outcome"]["why"].startswith("not a hit")
    lost = _hit(5.0, 0, 3.3, 7.0)
    lost["floor"] = None                                             # feet not on the court map: kept
    mark_hits([lost])
    assert lost["hit"]


def _floors(t, positions):
    """Per-frame floor positions (frames, 2 players, 2): positions[slot] is (x, y), or None for not tracked."""
    out = np.full((len(t), 2, 2), np.nan)
    for slot, p in enumerate(positions):
        if p is not None:
            out[:, slot] = p
    return out


def _swing_at(t_s, slot, x, y, fps=50):
    return dict(_hit(t_s, slot, x, y), peak_frame=int(round(t_s * fps)))


def test_the_other_players_position_decides_who_hit():
    t = np.arange(0, 3, 1 / 50)
    # 0.7 m from the middle line, at the T, while the other player is deep in the back corner: the waiting player
    waiting = _swing_at(1.0, 1, 3.9, 6.6)
    floors = _floors(t, [(5.6, 9.0), (3.9, 6.6)])
    mark_hits([waiting])
    assert waiting["hit"]                                            # alone, the middle-line rule keeps it
    mark_hits([waiting], floors, t)
    assert not waiting["hit"] and "nearer the T than the other player" in waiting["not_hit_why"]
    assert waiting["hit_score"] < 0
    # a volley taken in front of the T, 0.45 m from the middle line, while the other player waits behind it: a hit
    volley = _swing_at(1.0, 0, 3.65, 4.5)
    mark_hits([volley])
    assert not volley["hit"]
    mark_hits([volley], _floors(t, [(3.65, 4.5), (3.0, 6.6)]), t)
    assert volley["hit"] and volley["hit_score"] > 0
    # two players swing at once: the one out of position is the hit, the one nearer the T is not
    a, b = _swing_at(1.0, 0, 5.4, 8.6), _swing_at(1.1, 1, 2.3, 6.4)
    mark_hits([a, b], _floors(t, [(5.4, 8.6), (2.3, 6.4)]), t)
    assert a["hit"] and not b["hit"]


def test_a_player_lost_at_contact_takes_their_nearest_position():
    t = np.arange(0, 3, 1 / 50)
    floors = _floors(t, [(5.6, 9.0), (3.9, 6.6)])
    floors[40:60, 0] = np.nan                                        # the other player is not tracked 0.8 to 1.2 s
    waiting = _swing_at(1.0, 1, 3.9, 6.6)
    mark_hits([waiting], floors, t)
    assert not waiting["hit"]                                        # their position 0.2 s away still counts
    floors[:, 0] = np.nan
    floors[0, 0] = (5.6, 9.0)                                        # only 1 s away: too far to count
    mark_hits([waiting], floors, t)
    assert waiting["hit"]


def test_player_floors_marks_feet_off_the_court():
    court = Court(H=np.diag([0.01, 0.01, 1.0]), points={}, frame_s=0)    # 1 px = 1 cm
    img = np.full((2, 2, 33, 3), np.nan)
    img[0, 0, 27:33] = (510, 790, 0)                                 # on the court at (5.1, 7.9)
    img[0, 1, 27:33] = (2000, 500, 0)                                # 20 m from the left wall: off the court
    xy = player_floors(court, img)
    assert xy.shape == (2, 2, 2)
    assert np.allclose(xy[0, 0], (5.1, 7.9))
    assert np.isnan(xy[0, 1]).all() and np.isnan(xy[1]).all()       # off the court, and not tracked


def test_intent_and_template_filter():
    s = _hit(0, 0, 5.2, 7.8)
    s["outcome"] = {"label": DRIVE, "zone": "back"}
    set_intent(s, "mixed")
    assert s["intent"] == DRIVE and wanted(s) == (True, "")
    s["outcome"]["zone"] = "front"
    assert not wanted(s)[0]
    assert wanted(s, "any") == (True, "")
    solo = {"ok": True, "shot": "forehand"}
    set_intent(solo, "unknown")
    assert wanted(solo) == (False, "shot played: unknown")
    set_intent(solo, "straight-drive")
    assert wanted(solo)[0] and solo["intent_from"] == "clip list"
    bh = {"ok": True, "shot": "backhand", "intent": DRIVE}
    assert wanted(bh) == (False, "backhand, not a forehand")


def test_manifest_shots_column():
    row = {"id": "m1", "url": "https://www.youtube.com/watch?v=x", "people": "2", "shots": "mixed"}
    assert parse_row(row).shots == "mixed"
    assert parse_row({**row, "shots": ""}).shots == "unknown"
    with pytest.raises(ValueError):
        parse_row({**row, "shots": "drives"})
    with pytest.raises(ValueError):
        parse_row({**row, "people": "1"})                         # mixed means match play


# ---------- match footage end to end (synthetic)

def _player(t, contacts, foot_m):
    """A synthetic right-handed player whose feet stand at foot_m on a 1 px = 1 cm court map."""
    raw = raw_from_gl(swing_gl(t, contacts=contacts), 50)
    raw["img"][:, 27:33, 0] = foot_m[0] * 100
    raw["img"][:, 27:33, 1] = foot_m[1] * 100
    return raw


def test_analyse_match_labels_alternating_hits(sens):
    fps = 50
    t = np.arange(int(3.4 * fps)) / fps
    a = _player(t, (0.7, 2.5), (5.1, 7.9))      # back right
    b = _player(t, (1.6,), (5.3, 8.5))          # back right, hits in between
    raw2 = {"fps": fps, "size": (1280, 720), "t": t,
            "img": np.stack([a["img"], b["img"]], axis=1), "world": np.stack([a["world"], b["world"]], axis=1),
            "vis": np.stack([a["vis"], b["vis"]], axis=1), "main": np.ones(len(t), bool),
            "cut": np.zeros(len(t), bool)}
    assert slot_raw(raw2, 1)["world"].shape == (len(t), 33, 3)
    court = Court(H=np.diag([0.01, 0.01, 1.0]), points={}, frame_s=0)
    res = analyse_match(raw2, sens, court, "syn")
    fh = [s for s in res["swings"] if s.get("shot") == "forehand"]
    assert [s["slot"] for s in fh] == [0, 1, 0]
    assert [s["outcome"]["label"] for s in fh] == ["straight-drive", "straight-drive", "unknown"]
    assert all(s.get("dense") for s in fh)                          # 50 fps goes through the curve


def test_replays_are_dropped():
    tr = from_swing_json(swing_json(swing_gl(np.arange(0, 1.2, 1 / 120)), 120), hand="R")
    m = phase_marks(tr)
    a = {"id": "a", "t_clip": 10.0, "ok": True, "floor": (5.0, 8.0), "_track": tr, "marks": m}
    b = dict(a, id="b", t_clip=30.0)
    c = dict(a, id="c", t_clip=31.0, floor=(1.0, 8.0))
    assert drop_replays([a, b, c]) == 1
    assert not b["ok"] and "replay" in b["reasons"][0] and c["ok"]


# ---------- two-player slots and the main camera

def test_slots_hand_out_people_by_colour_then_left_to_right():
    s = Slots()
    people = [{"box": (900, 100, 1000, 400), "colour": np.array([50, 150, 150.])},
              {"box": (100, 100, 200, 400), "colour": np.array([200, 120, 120.])}]
    got = dict(s.give(people))
    assert got[0]["box"][0] == 100 and got[1]["box"][0] == 900      # first sight: left to right
    for k, d in got.items():
        s.seen(k, d["box"], d["colour"])
    s.reset_boxes()                                                  # a cut
    swapped = [{"box": (100, 100, 200, 400), "colour": np.array([52, 150, 150.])},
               {"box": (900, 100, 1000, 400), "colour": np.array([198, 120, 120.])}]
    got = dict(s.give(swapped))
    assert got[1]["box"][0] == 100 and got[0]["box"][0] == 900      # shirt colour keeps identity


def test_view_gate_decides_per_shot():
    ref = np.random.default_rng(0).uniform(0, 255, (108, 192)).astype(np.float32)
    other = np.random.default_rng(1).uniform(0, 255, (108, 192)).astype(np.float32)
    g = ViewGate(ref)
    assert g.step(ref)[:2] == (True, False)
    main, cut, _ = g.step(other)
    assert cut and not main
    assert g.step(other + 1)[0] is False                             # same shot: stays not main
    main, cut, _ = g.step(ref)
    assert cut and main


def test_crop_and_tile_geometry():
    x0, y0, x1, y1 = crop_square((900, 300, 960, 450), 1920, 1080)
    assert x1 - x0 == y1 - y0 >= 192 and 0 <= x0 and x1 <= 1920
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0 and iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    tl = tiles(1920, 1080)
    assert tl[0] == (0, 0, 1920, 1080) and len(tl) == 4 and tl[-1][2] == 1920


# ---------- the person's checks

def test_label_score_and_sample():
    rows = ([{"swing": f"a{i}", "clip": "c", "you": DRIVE, "rule": DRIVE} for i in range(18)]
            + [{"swing": f"b{i}", "clip": "c", "you": "crosscourt-drive", "rule": DRIVE} for i in range(4)]
            + [{"swing": "c", "clip": "c", "you": "lob", "rule": "straight-lob"},
               {"swing": "d", "clip": "c", "you": "skip", "rule": DRIVE}])
    sc = score(rows)
    assert sc["labelled"] == 23 and sc["rule_called_drive"] == 22
    assert sc["drive_precision"] == pytest.approx(18 / 22) and sc["trusted"]
    assert sc["drive_recall"] == 1.0
    cands = [{"id": f"s{i}", "outcome": {"label": DRIVE if i % 3 else "straight-drop"}} for i in range(30)]
    pick = sample(cands, 10, done={"s1"})
    assert len(pick) == 10 and "s1" not in {p["id"] for p in pick}
    assert sum(p["outcome"]["label"] == DRIVE for p in pick) == 6


def test_review_labels_say_what_was_decided():
    s = {"slot": 1, "shot": "forehand", "outcome": {"label": DRIVE}, "accepted": True}
    assert hit_text(s) == "P2 HIT  FOREHAND  straight-drive  KEPT"
    r = {"slot": 0, "shot": "backhand", "outcome": {"label": "unknown", "why": "no next hit"},
         "accepted": False, "reasons": ["backhand, not a forehand"]}
    assert "not kept: backhand" in hit_text(r) and "no next hit" in hit_text(r)
    assert len(CHECKLIST) >= 5


def test_your_labels_decide_the_shot_in_the_run(tmp_path, sens):
    from proshape.run import process
    from proshape.skeleton import save_raw
    fps = 120
    t = np.arange(int(1.6 * fps)) / fps
    save_raw(raw_from_gl(swing_gl(t, contacts=(0.8,)), fps), tmp_path / "syn.npz", clip="syn")
    clip = parse_row({"id": "syn", "file": "x.mp4", "people": "1", "shots": "unknown"})
    _, recs = process([clip], sens, raw_dir=tmp_path)
    assert recs == []                                              # shot unknown: kept out
    summaries, recs = process([clip], sens, raw_dir=tmp_path, labels={"syn-s1": DRIVE})
    assert len(recs) == 1 and recs[0]["intent_from"] == "your label"
    _, recs = process([clip], sens, raw_dir=tmp_path, intent="any")
    assert len(recs) == 1                                          # the old behaviour, for comparison
    drive_clip = parse_row({"id": "syn", "file": "x.mp4", "people": "1", "shots": "straight-drive"})
    _, recs = process([drive_clip], sens, raw_dir=tmp_path, labels={"syn-s1": "straight-drop"})
    assert recs == []                                              # your label beats the clip list


def test_only_people_standing_on_the_court_become_players():
    from proshape.pose2 import on_court_person

    court = _court_from(np.diag([0.01, 0.01, 1.0]))  # 100 px per metre, the image laid on the floor

    def person(fx: float, fy: float) -> dict:
        img = np.full((33, 3), np.nan)
        img[:, :2] = [fx, fy - 150]
        img[[29, 30, 31, 32], :2] = [[fx - 10, fy], [fx + 10, fy], [fx - 12, fy + 5], [fx + 12, fy + 5]]
        return {"img": img}

    assert on_court_person(court, person(320, 700))  # mid-court
    assert not on_court_person(court, person(320, 1200))  # behind the back wall: crowd, camera operators
    assert not on_court_person(court, person(-150, 500))  # beside the court
    lost = person(320, 700)
    lost["img"][[27, 28, 29, 30, 31, 32]] = np.nan
    assert not on_court_person(court, lost)  # feet never found: never taken for a player
