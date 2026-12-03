"""Forehand or backhand (strokes.py), one hand per player (swings.vote_hand, match R+L, players.py) and the label page.

All synthetic: no clip, no network, no trained model from this computer.
"""

from __future__ import annotations

import json
import pickle
import threading
import urllib.request

import numpy as np
import pytest

from proshape import labelpage, strokes
from proshape.court import Court
from proshape.joints import R_WR, mirror
from proshape.manifest import parse_row
from proshape.match import analyse_match
from proshape.players import hand_at, two_players
from proshape.review import CHECKLIST, hit_text
from proshape.shape import load_sensitivity
from proshape.swings import vote_hand
from proshape.tests.test_proshape import raw_from_gl, swing_gl

FPS = 120


@pytest.fixture(scope="module")
def sens():
    return load_sensitivity()


def _clip(P: np.ndarray, fps: int = FPS) -> dict:
    return raw_from_gl(P, fps)


def _feat(raw: dict, i: int, hand: str = "R", view: str = "behind") -> dict | None:
    return strokes.features(raw["img"], raw["world"], raw["t"], i, hand, view, raw["vis"])


def _forehand() -> np.ndarray:
    return swing_gl(np.arange(int(1.2 * FPS)) / FPS)          # contact at 0.6 s


def _backhand(shift: float = 0.3) -> np.ndarray:
    P = _forehand()
    P[:, R_WR, 0] = -abs(P[:, R_WR, 0]) - shift               # racket hand across the body all swing
    return P


def _same(a: dict, b: dict) -> bool:
    keys = sorted(set(a) | set(b))
    x = np.array([a.get(k, np.nan) for k in keys])
    y = np.array([b.get(k, np.nan) for k in keys])
    return bool(np.allclose(x, y, atol=1e-6, equal_nan=True))


# ---------- the stroke call

def test_rule_calls_forehand_and_backhand_from_behind():
    i = int(0.6 * FPS)
    fh = strokes.call(_feat(_clip(_forehand()), i))
    bh = strokes.call(_feat(_clip(_backhand()), i))
    assert (fh["shot"], fh["shot_from"]) == ("forehand", "rule") and fh["p_forehand"] > 0.85
    assert (bh["shot"], bh["shot_from"]) == ("backhand", "rule") and bh["p_forehand"] < 0.15


def test_a_left_hander_reads_exactly_like_the_mirrored_right_hander():
    i = int(0.6 * FPS)
    right = _feat(_clip(_forehand()), i, "R")
    left = _feat(_clip(mirror(_forehand())), i, "L")
    assert _same(right, left)
    assert strokes.call(left)["shot"] == "forehand"


def test_a_camera_in_front_swaps_image_sides():
    i = int(0.6 * FPS)
    behind = _clip(_forehand())
    front = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in behind.items()}
    front["img"][..., 0] = 1280 - front["img"][..., 0]       # the player's right is now image left
    front["world"][..., 0] *= -1
    front["world"][..., 2] *= -1
    assert _same(_feat(behind, i), _feat(front, i, view="front"))
    assert strokes.call(_feat(front, i, view="behind"))["shot"] == "backhand"   # wrong view, wrong answer


def test_unsure_and_badly_tracked_swings_stay_unknown():
    i = int(0.6 * FPS)
    P = _forehand()
    P[:, R_WR, 0] = 0.0                                       # wrist on the hip line all swing
    unsure = strokes.call(_feat(_clip(P), i))
    assert unsure["shot"] == "unknown" and unsure["p_forehand"] == pytest.approx(0.5)
    raw = _clip(_forehand())
    raw["vis"][::3] = 1.0
    raw["vis"][1::3] = 0.0
    raw["vis"][2::3] = 0.0                                    # two frames in three lost
    lost = strokes.call(_feat(raw, i))
    assert lost["shot"] == "unknown" and lost["shot_from"] == "none" and "arms found" in lost["shot_why"]
    assert strokes.call(None)["shot"] == "unknown"


class _Fixed:
    def __init__(self, p: float):
        self.p = p

    def predict_proba(self, X):
        return np.tile([1 - self.p, self.p], (len(X), 1))


def test_a_trained_model_decides_when_given():
    f = _feat(_clip(_backhand()), int(0.6 * FPS))
    sure = strokes.call(f, {"model": _Fixed(0.9), "names": ["t+0_rw_u", "missing"]})
    assert (sure["shot"], sure["shot_from"], sure["p_forehand"]) == ("forehand", "model", pytest.approx(0.9))
    assert strokes.call(f, {"model": _Fixed(0.6), "names": ["t+0_rw_u"]})["shot"] == "unknown"


def test_court_corners_give_weak_labels():
    assert strokes.weak_label((6.0, 8.5), "R") == "forehand"      # deep, right wall, seen from behind
    assert strokes.weak_label((0.4, 8.5), "R") == "backhand"
    assert strokes.weak_label((0.4, 8.5), "L") == "forehand"
    assert strokes.weak_label((6.0, 2.0), "L") == "backhand"      # front corner
    assert strokes.weak_label((3.2, 8.5), "R") is None            # middle of the court
    assert strokes.weak_label((6.0, 5.5), "R") is None            # mid-court, near the short line
    assert strokes.weak_label(None, "R") is None and strokes.weak_label((6.0, 8.5), "auto") is None


def test_classifier_learns_and_reports_leave_one_group_out():
    rng = np.random.default_rng(0)
    rows = []
    for g in ("m1", "m2", "m3"):
        for k in range(20):
            for y, P in (("forehand", _forehand()), ("backhand", _backhand(rng.uniform(0.1, 0.5)))):
                P = P + rng.normal(0, 0.01, P.shape)
                rows.append({"f": _feat(_clip(P), int(0.6 * FPS)), "y": y, "group": g, "kind": "court corner", "w": 1.0})
    model, report = strokes.fit(rows)
    assert set(report["by_group"]) == {"m1", "m2", "m3"}
    assert all(s["agree_all"] > 0.9 for s in report["by_group"].values())
    assert "| m1 |" in strokes.report_md(report)
    again = pickle.loads(pickle.dumps(model))
    assert strokes.call(_feat(_clip(_backhand()), int(0.6 * FPS)), again)["shot"] == "backhand"
    with pytest.raises(ValueError):
        strokes.fit([r for r in rows if r["group"] == "m1"])         # one group: nothing held out


def test_own_swings_are_capped():
    rows = [{"kind": "court corner", "w": 1.0}] * 8 + [{"kind": "own", "w": 1.0}] * 8
    capped = strokes.cap_own(rows, share=0.25)
    assert sum(r["w"] for r in capped if r["kind"] == "own") == pytest.approx(2.0)
    assert sum(r["w"] for r in capped if r["kind"] != "own") == pytest.approx(8.0)


def test_swing_keys_ignore_ids():
    a = strokes.swing_key("m", {"id": "m-p1-s3", "slot": 0, "t_clip": 12.3456})
    assert a == strokes.swing_key("m", {"id": "m-p1-s9", "slot": 0, "t_clip": 12.3461}) == "m|0|12.35"
    assert strokes.swing_key("solo", {"t_clip": 1.0}) == "solo||1.00"
    index = {("m", 0): [{"clip": "m", "slot": 0, "t_clip": 12.30, "stroke": "backhand"}]}
    assert strokes.label_for(index, "m", {"slot": 0, "t_clip": 12.36})["stroke"] == "backhand"   # a frame later
    assert strokes.label_for(index, "m", {"slot": 1, "t_clip": 12.30}) is None                    # the other player
    assert strokes.label_for(index, "m", {"slot": 0, "t_clip": 12.60}) is None


def test_swings_without_a_known_hand_never_train():
    assert strokes.hand_known({"hand": "R", "hand_from": "clip list", "reasons": []})
    assert not strokes.hand_known({"hand": "R", "hand_from": "unknown"})
    assert not strokes.hand_known({"hand": "L", "hand_from": "vote", "reasons": ["racket hand unclear (vote): set it"]})


# ---------- one racket hand per player

def test_hand_is_voted_per_clip():
    assert vote_hand([{"hand": "R"}] * 7 + [{"hand": "L"}] * 3) == ("R", "vote: faster wrist R in 7 of 10 swings", True)
    hand, _, clear = vote_hand([{"hand": "R"}] * 5 + [{"hand": "L"}] * 5)
    assert not clear
    assert vote_hand([])[2] is False


def test_mixed_hand_matches_need_two_people():
    row = {"id": "a1", "url": "https://www.youtube.com/watch?v=x", "people": "2", "hand": "R+L"}
    assert parse_row(row).hand == "R+L"
    with pytest.raises(ValueError):
        parse_row({**row, "people": "1"})
    with pytest.raises(ValueError):
        parse_row({**row, "hand": "B"})


def _player(P: np.ndarray, foot_m) -> dict:
    raw = raw_from_gl(P, 50)
    raw["img"][:, 27:33, 0] = foot_m[0] * 100
    raw["img"][:, 27:33, 1] = foot_m[1] * 100
    return raw


def _mixed_raw2() -> dict:
    t = np.arange(int(2.2 * 50)) / 50
    a = _player(swing_gl(t, contacts=(0.6,)), (5.1, 7.9))            # right-hander
    b = _player(mirror(swing_gl(t, contacts=(1.5,))), (1.2, 8.1))   # left-hander
    return {"fps": 50, "size": (1280, 720), "t": t, "img": np.stack([a["img"], b["img"]], axis=1),
            "world": np.stack([a["world"], b["world"]], axis=1), "vis": np.stack([a["vis"], b["vis"]], axis=1),
            "main": np.ones(len(t), bool), "cut": np.zeros(len(t), bool)}


def test_a_right_hander_against_a_left_hander(sens):
    court = Court(H=np.diag([0.01, 0.01, 1.0]), points={}, frame_s=0)
    res = analyse_match(_mixed_raw2(), sens, court, "mix", hand="R+L", hand_at=lambda slot, frame: "RL"[slot])
    hits = [(s["slot"], s["hand"], s["shot"], s["hand_from"]) for s in res["swings"]]
    assert hits == [(0, "R", "forehand", "shirt colour"), (1, "L", "forehand", "shirt colour")]
    unknown = analyse_match(_mixed_raw2(), sens, court, "mix", hand="R+L", hand_at=lambda slot, frame: None)
    assert unknown["swings"] and all(s["shot"] == "unknown" and not s["ok"] for s in unknown["swings"])
    assert all("which shirt is the left-hander" in s["reasons"][-1] for s in unknown["swings"])
    auto = analyse_match(_mixed_raw2(), sens, court, "mix", hand="auto")
    assert "right-handed" in auto["note"]


def test_shirt_colours_say_who_is_hitting():
    rng = np.random.default_rng(1)
    red, blue = np.array([50.0, 60.0, 30.0]), np.array([40.0, -5.0, -45.0])
    t = np.arange(0, 10, 0.5)
    lab = np.array([(red if ti < 5 else blue) for ti in t]) + rng.normal(0, 2, (len(t), 3))   # slot 0 swaps at the cut
    samples = {"t": t, "slot": np.zeros(len(t), int), "frame": (t * 10).astype(int), "lab": lab}
    centres, cluster, margin = two_players(lab)
    assert min(np.linalg.norm(centres - red, axis=1)) < 5 and min(np.linalg.norm(centres - blue, axis=1)) < 5
    assert margin.min() > 0.5
    frames_t = np.arange(0, 12, 0.1)
    cut = np.zeros(len(frames_t), bool)
    cut[50] = True                                            # camera cut at 5.0 s
    who = hand_at(samples, {"left_colour": red.tolist(), "right_colour": blue.tolist()}, {"t": frames_t, "cut": cut})
    assert who(0, 20) == "L" and who(0, 70) == "R"
    assert who(0, 51) == "R"                                  # nearest sample is before the cut: not used
    assert who(1, 20) is None                                 # no samples on that slot
    assert who(0, 115) is None                                # nothing within a second


# ---------- the label page

def _cands(n_clips: int = 3, per: int = 10) -> list[dict]:
    out = []
    for c in range(n_clips):
        for k in range(per):
            out.append({"clip": f"c{c}", "slot": 0, "t_clip": float(k), "id": f"c{c}-s{k}",
                        "p_forehand": (k + 0.5) / per, "key": f"c{c}|0|{k:.2f}"})
    return out


def test_queue_alternates_random_and_uncertain_without_repeats():
    cands = _cands()
    q = labelpage.queue(cands, done={"c0|0|4.00"}, n=12, seed=3)
    assert len(q) == 12 and len({x["key"] for x in q}) == 12 and "c0|0|4.00" not in {x["key"] for x in q}
    assert [x["pick"] for x in q[:4]] == ["random", "uncertain", "random", "uncertain"]
    unsure = [abs(x["p_forehand"] - 0.5) for x in q if x["pick"] == "uncertain"]
    assert unsure == sorted(unsure) and unsure[0] == pytest.approx(0.05)
    first3 = [x["clip"] for x in q if x["pick"] == "random"][:3]
    assert sorted(first3) == ["c0", "c1", "c2"]               # random picks go round the clips
    assert len(labelpage.queue(cands, set(), n=100)) == len(cands)


def test_template_check_queues_only_template_swings_and_scores_them():
    summaries = [{"clip": f"c{c}", "swings": [
        {"id": f"c{c}-s{k}", "slot": 0, "t_clip": float(k), "ok": True, "hand": "R", "hand_from": "clip list",
         "p_forehand": 0.9, "shot": "forehand", "floor": [5.0, 8.0], "accepted": k % 3 == 0} for k in range(9)]}
        for c in range(2)]
    q = labelpage.queue(labelpage.candidates(summaries, accepted_only=True), set(), n=50, tag="template")
    assert len(q) == 6 and {x["pick"] for x in q} == {"template"}
    assert all(x["t_clip"] % 3 == 0 for x in q) and len({x["key"] for x in q}) == 6
    assert len(labelpage.candidates(summaries)) == 18
    recs = [{"key": "a", "clip": "c0", "slot": 0, "t_clip": 0.0, "stroke": "forehand", "shot_type": "straight drive",
             "pick": "template"},
            {"key": "b", "clip": "c0", "slot": 0, "t_clip": 3.0, "stroke": "backhand", "pick": "template"},
            {"key": "c", "clip": "c1", "slot": 0, "t_clip": 6.02, "stroke": "skip", "pick": "random"},
            {"key": "d", "clip": "c1", "slot": 0, "t_clip": 1.0, "stroke": "forehand", "pick": "random"}]
    r = labelpage.score(summaries, recs)
    assert r["template"] == {"labelled": 3, "forehand_straight_drive": 1, "forehand_other_shot": 0,
                             "forehand_no_shot_type": 0, "backhand": 1, "skipped": 1}
    assert r["random"]["labelled"] == 1                     # template picks never count towards the headline


def test_labels_append_undo_and_read_back(tmp_path):
    path = labelpage.labels_path(tmp_path)
    labelpage.append(path, {"key": "a", "stroke": "forehand", "clip": "c0", "t_clip": 1.0})
    labelpage.append(path, {"key": "b", "stroke": "backhand", "clip": "c0", "t_clip": 2.0})
    labelpage.append(path, {"key": "b", "undo": True})
    labelpage.append(path, {"key": "c", "stroke": "skip", "clip": "c0", "t_clip": 3.0})
    with open(path, "a") as fh:
        fh.write("not json\n")
    assert set(labelpage.read_labels(path)) == {"a"}
    assert set(labelpage.latest(labelpage.read_records(path))) == {"a", "c"}
    assert labelpage.read_labels(tmp_path / "none.jsonl") == {}


def test_score_counts_random_picks_for_the_headline():
    summaries = [{"clip": "m", "swings": [{"id": "m-s1", "slot": 0, "t_clip": 1.0, "shot": "forehand"},
                                         {"id": "m-s2", "slot": 0, "t_clip": 2.0, "shot": "backhand"},
                                         {"id": "m-s3", "slot": 1, "t_clip": 3.0, "shot": "unknown"}]}]
    recs = [{"key": "k1", "clip": "m", "slot": 0, "t_clip": 1.04, "stroke": "forehand", "pick": "random"},
            {"key": "k2", "clip": "m", "slot": 0, "t_clip": 2.0, "stroke": "forehand", "pick": "random"},
            {"key": "k3", "clip": "m", "slot": 1, "t_clip": 3.0, "stroke": "backhand", "pick": "uncertain"},
            {"key": "k4", "clip": "m", "slot": 0, "t_clip": 9.0, "stroke": "skip", "pick": "random"}]
    r = labelpage.score(summaries, recs)
    assert r["random"]["labelled"] == 2 and r["random"]["agree_when_called"] == pytest.approx(0.5)
    assert r["random"]["you_vs_call"] == {"forehand": {"forehand": 1, "backhand": 1}}
    assert r["all"]["labelled"] == 3 and r["all"]["unknown_share"] == pytest.approx(1 / 3)
    assert labelpage.find_swing(labelpage.index_swings(summaries), "m", 0, 1.3) is None


def test_label_page_serves_this_computer_only(tmp_path):
    from http.server import ThreadingHTTPServer

    assert "://" not in labelpage.PAGE                       # nothing loaded from anywhere else
    summaries = [{"clip": "m", "player": "A v B", "people": 2,
                  "swings": [{"id": f"m-p1-s{k}", "slot": 0, "t_clip": float(k), "ok": True, "hand": "R", "hand_from": "clip list",
                              "p_forehand": 0.3, "shot": "unknown", "floor": [1.0, 8.0]} for k in range(3)]
                  + [{"id": "m-p2-s9", "slot": 1, "t_clip": 9.0, "ok": True, "hand": "R", "hand_from": "clip list",
                     "p_forehand": 0.4, "floor": None}]}]
    lab = labelpage.Labeller(tmp_path, summaries, {}, tmp_path, lambda c: None, n=10)
    assert len(lab.q) == 3                                    # the crowd swing (no floor) is not asked
    server = ThreadingHTTPServer(("127.0.0.1", 0), labelpage.make_handler(lab))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    try:
        with urllib.request.urlopen(base + "/", timeout=5) as r:
            assert b"Forehand or backhand?" in r.read()
        with urllib.request.urlopen(base + "/api/state", timeout=5) as r:
            st = json.loads(r.read())
        assert st["done"] == 0 and st["target"] == 3 and st["mixed"] == []
        post("/api/label", {"key": st["swing"]["key"], "stroke": "backhand", "shot_type": "drop", "comment": "ok"})
        with pytest.raises(urllib.error.HTTPError):
            post("/api/label", {"key": st["swing"]["key"], "stroke": "backhand"})   # already moved on
        with pytest.raises(urllib.error.HTTPError):
            post("/api/label", {"key": st["next"], "stroke": "backhand", "shot_type": "smash"})
        assert set(labelpage.read_labels(lab.path)) == {st["swing"]["key"]}
        assert labelpage.read_records(lab.path)[0]["shot_type"] == "drop"
        post("/api/undo", {})
        assert labelpage.read_labels(lab.path) == {}
        assert st["mode"] == "all"
        check = labelpage.Labeller(tmp_path, summaries, {}, tmp_path, lambda c: None, n=10, template=True)
        assert check.q == [] and check.state()["mode"] == "template" and check.state()["done"] == 0
    finally:
        server.shutdown()
        server.server_close()


# ---------- the review reel

def test_review_shows_how_sure_the_stroke_call_is():
    s = {"slot": 0, "shot": "backhand", "p_forehand": 0.06, "hand": "L", "outcome": {"label": "unknown", "why": "x"}}
    assert hit_text(s).startswith("P1 L HIT  BACKHAND 94%")
    u = {"slot": 1, "shot": "unknown", "p_forehand": 0.55, "outcome": {"label": "unknown", "why": "x"}}
    assert "STROKE ? (55% forehand)" in hit_text(u)
    assert any("STROKE ?" in line for line in CHECKLIST)
