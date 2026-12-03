"""A stroke found twice (dupes.py): the rule, the marks, where they are used, the off switch and the eval.

All synthetic: no clip, no labels from this computer, no network.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from proshape import dupes, labelpage
from proshape.court import Court
from proshape.joints import R_EL, R_IDX, R_SH, R_WR
from proshape.manifest import parse_row
from proshape.match import analyse_match, wanted
from proshape.shape import load_sensitivity
from proshape.swings import analyse
from proshape.tests.test_proshape import _s, raw_from_gl, swing_gl


@pytest.fixture(scope="module")
def sens():
    return load_sensitivity()


def _gl(t: np.ndarray, contacts=(1.0,), back_at: float = 0.7) -> np.ndarray:
    """swing_gl's forehand, but the hand comes back to ready fast, back_at s after contact: the swing finder (speed
    fallback) then finds that recovery as a second candidate, 0.6 to 0.7 s after the stroke."""
    P = swing_gl(t, contacts=())
    phi = np.zeros(len(t))
    for tc in contacts:
        phi += (np.radians(100) * _s((t - (tc - .3)) / .05) - np.radians(230) * _s((t - tc) / .035)
                + np.radians(130) * _s((t - (tc + back_at)) / .04))
    hand = P[:, R_SH] + np.stack([.55 * np.cos(phi), -.25 + 0 * phi, .55 * np.sin(phi)], axis=1)
    P[:, R_WR] = hand
    P[:, R_EL] = (P[:, R_SH] + hand) / 2 + np.array([0, -0.08, 0])
    d = hand - P[:, R_EL]
    P[:, R_IDX] = hand + .08 * d / np.linalg.norm(d, axis=1, keepdims=True)
    return P


def _sw(i, t, slot=None, peak=20.0, ttc=0.2, swing_s=0.45, ordered=True, hand="R", clip="c", **kw) -> dict:
    """A swing as swings.json keeps it. Default: contact at t, top 0.2 s before, finish 0.25 s after."""
    s = {"id": i, "clip": clip, "t_clip": t, "hand": hand, "slowdown": 1.0, "ok": True, "shot": "forehand",
         "marks": {"peak_speed": peak, "top_to_contact_s": ttc, "swing_s": swing_s, "ordered": ordered},
         "quality": {"reasons": []}}
    if slot is not None:
        s["slot"] = slot
    s.update(kw)
    return s


def _follow(i, a: dict, gap=0.65, share=0.65, **kw) -> dict:
    """The follow-through of a found again: gap s later, slower, its "top" at a's finish."""
    finish = a["t_clip"] + a["marks"]["swing_s"] - a["marks"]["top_to_contact_s"]
    t = a["t_clip"] + gap
    return _sw(i, t, slot=a.get("slot"), peak=share * a["marks"]["peak_speed"], ttc=t - finish, swing_s=t - finish + 0.2,
               clip=a["clip"], **kw)


def test_a_stroke_and_its_follow_through_give_one_flag(sens):
    t = np.arange(int(2.4 * 120)) / 120
    res = analyse(raw_from_gl(_gl(t), 120), sens, hand="R", slowdown=1.0, clip_id="syn")
    stroke, follow = res["swings"]                              # the finder counts the recovery as a swing
    assert follow["t_clip"] - stroke["t_clip"] == pytest.approx(0.65, abs=0.03)
    assert dupes.mark(res["swings"]) == 1
    assert "dup_of" not in stroke and follow["dup_of"] == stroke["id"]
    assert follow["dup_why"].startswith(f"the follow-through of {stroke['id']} found again: 0.65 s after it")
    assert dupes.mark(res["swings"]) == 1 and follow["dup_of"] == stroke["id"]   # marking again changes nothing

    s = {"ok": True, "shot": "forehand", "intent": "straight-drive", "intent_from": "clip list", "hand": "R",
         "hand_from": "clip list", "p_forehand": 0.9, "t_clip": 1.0}
    dup = dict(s, id="c-s2", t_clip=1.65, dup_of="c-s1", dup_why="the follow-through of c-s1 found again")
    assert wanted(dict(s, id="c-s1")) == (True, "")
    assert wanted(dup) == (False, "stroke found twice: the follow-through of c-s1 found again")
    assert wanted(dup, "any")[0] is False
    assert [c["id"] for c in labelpage.candidates([{"clip": "c", "swings": [dict(s, id="c-s1"), dup]}])] == ["c-s1"]


def test_real_hits_a_take_back_and_close_volleys_are_untouched(sens):
    a = _sw("a", 1.0, slot=0)
    other = _sw("b", 2.2, slot=1)                                # the opponent, 1.2 s later
    swings = [a, other]
    before = [dict(x) for x in swings]
    assert dupes.mark(swings, chain=True) == 0 and swings == before

    cases = {
        "again 1.2 s later": [_sw("a", 1.0), _sw("b", 2.2, ttc=0.2)],
        "take-back, then the faster stroke": [_sw("p", 1.0, peak=8.0), _follow("c", _sw("p", 1.0), share=2.5)],
        "volleys 0.8 s apart, each with a backswing": [_sw("a", 1.0), _sw("b", 1.8, peak=17.0, ttc=0.2)],
        "earlier one has no backswing": [_sw("a", 1.0, ttc=0.02), _follow("b", _sw("a", 1.0))],
        "earlier one out of order": [_sw("a", 1.0, ordered=False), _follow("b", _sw("a", 1.0))],
        "earlier one jumped people": [_sw("a", 1.0, quality={"reasons": ["tracking jumped between people"]}),
                                      _follow("b", _sw("a", 1.0))],
        "other hand (R+L match)": [_sw("a", 1.0, slot=0), _follow("b", _sw("a", 1.0, slot=0), hand="L")],
        "other player slot": [_sw("a", 1.0, slot=0), dict(_follow("b", _sw("a", 1.0, slot=0)), slot=1)],
        "no marks": [_sw("a", 1.0), dict(_follow("b", _sw("a", 1.0)), marks=None)],
    }
    for name, sw in cases.items():
        assert dupes.find(sw) == {}, name
    # Real seconds: 2.6 s of a 4x slow-motion clip is 0.65 s.
    slow = [_sw("a", 4.0, slowdown=4.0, ttc=0.2), _sw("b", 6.6, slowdown=4.0, peak=12.0, ttc=0.4)]
    assert dupes.find(slow)["b"]["of"] == "a"

    t = np.arange(int(3.4 * 120)) / 120                         # the same player's two real strokes, 1.2 s apart
    res = analyse(raw_from_gl(swing_gl(t, contacts=(1.0, 2.2)), 120), sens, hand="R", slowdown=1.0, clip_id="two")
    assert len(res["swings"]) == 2 and dupes.mark(res["swings"]) == 0


def test_a_follow_through_of_a_follow_through_points_at_the_stroke():
    a = _sw("a", 1.0)
    b = _follow("b", a)
    c = _follow("c", b, share=0.8)
    found = dupes.find([c, a, b])
    assert found["b"]["of"] == "a" and found["c"]["of"] == "a" and found["c"]["a"] == "b"


def _player(t, contacts, foot_m, fps):
    raw = raw_from_gl(_gl(t, contacts), fps)
    raw["img"][:, 27:33, 0] = foot_m[0] * 100
    raw["img"][:, 27:33, 1] = foot_m[1] * 100
    return raw


def test_in_a_match_the_follow_through_leaves_who_hit_it_and_the_rally(sens, monkeypatch):
    fps = 50
    t = np.arange(int(3.6 * fps)) / fps
    a = _player(t, (0.7, 2.6), (5.1, 7.9), fps)                 # back right
    b = _player(t, (1.75,), (5.3, 8.5), fps)                    # back right, hits in between
    raw2 = {"fps": fps, "size": (1280, 720), "t": t, "img": np.stack([a["img"], b["img"]], axis=1),
            "world": np.stack([a["world"], b["world"]], axis=1), "vis": np.stack([a["vis"], b["vis"]], axis=1),
            "main": np.ones(len(t), bool), "cut": np.zeros(len(t), bool)}
    court = Court(H=np.diag([0.01, 0.01, 1.0]), points={}, frame_s=0)

    def strokes(res):
        return [(s["slot"], round(s["t_clip"], 1)) for s in res["swings"] if s.get("hit")]

    monkeypatch.setattr(dupes, "mark", lambda *a, **k: pytest.fail("dupes.mark called with dedupe off"))
    off = analyse_match(raw2, sens, court, "syn")
    monkeypatch.undo()
    assert not any("dup_of" in s for s in off["swings"])
    # Off: each follow-through counts as a hit, so the real strokes before them get no shot type, the follow-throughs
    # are called straight drives, and player 1's second stroke loses "who hit it" to player 2's follow-through.
    assert (0, 2.6) not in strokes(off)
    assert [s["outcome"]["label"] for s in off["swings"] if (s["slot"], round(s["t_clip"], 1)) == (0, 0.7)] == ["unknown"]

    on = analyse_match(raw2, sens, court, "syn", dedupe=True)
    dups = [s for s in on["swings"] if s.get("dup_of")]
    assert len(dups) == 3 and all(s["hit"] is False and s["not_hit_why"].startswith(dupes.HIT_WHY) for s in dups)
    assert strokes(on) == [(0, 0.7), (1, 1.8), (0, 2.6)]
    assert [s["outcome"]["label"] for s in on["swings"] if s.get("hit")] == ["straight-drive", "straight-drive", "unknown"]


def test_off_changes_nothing(tmp_path, sens, monkeypatch):
    from proshape.run import process, report
    from proshape.skeleton import save_raw

    t = np.arange(int(2.4 * 120)) / 120
    save_raw(raw_from_gl(_gl(t), 120), tmp_path / "syn.npz", clip="syn")
    clip = parse_row({"id": "syn", "file": "x.mp4", "people": "1", "shots": "straight-drive"})
    monkeypatch.setattr(dupes, "mark", lambda *a, **k: pytest.fail("dupes.mark called with dedupe off"))
    summaries, recs = process([clip], sens, raw_dir=tmp_path)
    monkeypatch.undo()
    sw = summaries[0]["swings"]
    assert len(recs) == 2 and all(s["accepted"] for s in sw)        # off: the follow-through is in the template
    assert not any(k in s for s in sw for k in ("dup_of", "dup_why"))
    assert summaries[0]["dedupe"] is False and "Strokes found twice (dupes.py): not checked" in report(summaries, None)

    summaries, recs = process([clip], sens, raw_dir=tmp_path, dedupe=True)
    stroke, follow = summaries[0]["swings"]
    assert len(recs) == 1 and stroke["accepted"] and not follow["accepted"] and follow["dup_of"] == stroke["id"]
    assert any(r.startswith("stroke found twice: the follow-through of") for r in follow["reasons"])
    assert "1 of 2 swings are the follow-through" in report(summaries, None)


@pytest.mark.parametrize("stroke, comment, cls, timing", [
    ("forehand", "", dupes.CLEAN, None),
    ("backhand", "volley, nice", dupes.CLEAN, None),
    ("skip", "", dupes.NOT_SHOT, None),
    ("skip", "no shot", dupes.NOT_SHOT, None),
    ("forehand", "Not a swing, coach demonstrating", dupes.NOT_SHOT, None),
    ("skip", "start of a swing only", dupes.NOT_SHOT, "later"),
    ("forehand", "wrong player tracked", dupes.WRONG, None),
    ("forehand", "boxed the other player, shot happens later", dupes.WRONG, "later"),
    ("forehand", "shot happens way earlier", dupes.TIMING, "earlier"),
    ("skip", "contact too early", dupes.TIMING, "earlier"),
    ("forehand", "timing off", dupes.TIMING, "unclear"),
    ("skip", "can't tell", dupes.NOT_SHOT, None),
])
def test_label_classes_follow_pr_38(stroke, comment, cls, timing):
    assert dupes.label_class({"stroke": stroke, "comment": comment}) == (cls, timing)


def _label(key, clip, slot, t, stroke="forehand", comment="", pick="random"):
    return {"key": key, "clip": clip, "slot": slot, "t_clip": t, "stroke": stroke, "comment": comment, "pick": pick}


def test_the_eval_runs_on_tiny_files(tmp_path, capsys):
    a = _sw("c-s1", 1.0, accepted=True)
    solo = {"clip": "c", "shots": "straight-drive",
            "swings": [a, _follow("c-s2", a, accepted=True), _sw("c-s3", 3.0, accepted=True)]}
    m1 = _sw("m-p1-s1", 1.0, slot=0, clip="m-p1", floor=[5.0, 8.0], hit=True, hit_score=1.0)
    match = {"clip": "m", "shots": "mixed", "swings": [
        m1,
        _follow("m-p1-s2", m1, floor=[5.2, 8.2], hit=True, hit_score=1.2),
        # The opponent's real hit, 0.15 s after the follow-through: mark_hits gave it to the follow-through.
        _sw("m-p2-s1", 1.8, slot=1, clip="m-p2", floor=[1.0, 8.5], hit=False, hit_score=0.8,
            not_hit_why="another swing 0.15 s away is the likelier hit"),
        _sw("m-p1-s3", 3.0, slot=0, clip="m-p1", floor=[5.0, 8.0], hit=True, hit_score=1.0)]}
    swings_file = tmp_path / "swings.json"
    swings_file.write_text(json.dumps([solo, match, {"clip": "x", "status": "no pose yet", "swings": []}]))
    labels = [_label("k1", "c", None, 1.65, comment="shot happens way earlier"),
              _label("k2", "c", None, 1.0),
              _label("k3", "c", None, 3.0),
              {"key": "k3", "undo": True},
              _label("k3", "c", None, 3.0, stroke="skip"),
              _label("k4", "m", 1, 1.8, pick="uncertain"),
              _label("k5", "m", 0, 1.0, comment="wrong player tracked"),
              _label("k6", "m", 0, 5.0)]                         # no swing there any more
    labels_file = tmp_path / "stroke_labels.jsonl"
    labels_file.write_text("\n".join(json.dumps(r) for r in labels) + "\nnot json\n")

    res = dupes.evaluate(json.loads(swings_file.read_text()), labelpage.read_records(labels_file))
    rows = {r.get("id", "unmatched"): r for r in res["rows"]}
    assert len(res["rows"]) == 6 and rows["unmatched"]["cls"] == dupes.CLEAN and not rows["unmatched"]["near"]
    assert rows["c-s2"]["kept_before"] and not rows["c-s2"]["kept_after"] and rows["c-s2"]["dup_of"] == "c-s1"
    assert not rows["m-p2-s1"]["kept_before"] and rows["m-p2-s1"]["kept_after"]   # back as a hit
    assert rows["c-s2"]["prev"]["fails"] == [] and rows["c-s3"]["prev"]["fails"] == ["gap", "speed", "overlap"]
    assert res["flagged"] == {False: 1, True: 1} and res["swings"] == {False: 3, True: 4}
    assert res["accepted"] == 3 and res["accepted_flagged"] == 1 and res["template"] == (3, 2)
    assert res["named"][1] > res["named"][0] and res["already"] == 0 and res["stale"] == 0

    text = dupes.eval_text(res)
    assert "| random, all: before | 5 | 1 | 4 | 1 | 1 | 1 (1) | 1/1 | 0.25 |" in text
    assert "| random, all: + dedupe | 5 | 1 | 3 | 1 | 1 | 0 (0) | 1/1 | 0.33 |" in text
    assert "| all labels: + dedupe | 6 | 1 | 4 | 1 | 1 | 0 (0) | 2/2 | 0.50 |" in text
    assert "Clean labels the rule would wrongly mark: 0 of 2" in text
    assert "Unmatched labels: 1 of 6 (not a shot 0, wrong player 0, timing far 0, clean 1)" in text
    assert "| gap only (the later of two) |" in text and "shot happens way earlier" in text

    dupes.main(["--eval", "--swings", str(swings_file), "--labels", str(labels_file)])
    out = capsys.readouterr().out
    assert out.startswith("# Strokes found twice") and "- m slot 0 at 5.00 s (random, clean)" in out

    # A swings.json from a --dedupe run: its marks are stripped first, with a warning.
    marked = json.loads(swings_file.read_text())
    dupes.mark(marked[0]["swings"])
    res2 = dupes.evaluate(marked, labelpage.read_records(labels_file))
    assert res2["already"] == 1 and "WARNING: this swings.json already has 1 marks" in dupes.eval_text(res2)
    assert [r.get("kept_after") for r in res2["rows"]] == [r.get("kept_after") for r in res["rows"]]


def test_the_eval_counts_template_swings_in_match_clips():
    """A match swing in swings.json names its player's part ("m-p1") while its clip summary names the match ("m").
    The template count keys both by the summary's clip: keyed by the swing's part, it raised KeyError on the Mac's
    real swings.json."""
    m1 = _sw("m-p1-s1", 1.0, slot=0, clip="m-p1", floor=[5.0, 8.0], hit=True, hit_score=1.0, accepted=True)
    match = {"clip": "m", "shots": "mixed",
             "swings": [m1, _follow("m-p1-s2", m1, floor=[5.2, 8.2], hit=True, hit_score=1.2, accepted=True)]}
    res = dupes.evaluate([match], [_label("k1", "m", 0, 1.0)])
    assert res["accepted"] == 2 and res["accepted_flagged"] == 1
    assert res["rows"][0]["id"] == "m-p1-s1" and res["rows"][0]["kept_after"]
