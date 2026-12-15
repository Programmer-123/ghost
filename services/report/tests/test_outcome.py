"""The outcome-first page: the zone count, the cause and fix, the drill, the player's own frames. Owner: aryan.

MOCK throughout: the coach's MOCK hit table with its MOCK shotq labels, made-up bounces, a made-up full-rule
labels file and small made-up clips written here with OpenCV. No API calls, no network.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest

from coach.hits import MOCK_FIXTURE
from physics.ghost import FIXES
from report import build as build_mod
from report import check, coach_page, inputs, outcome, page
from report.__main__ import _json_ready, main, make_report
from report.build import build


@pytest.fixture(scope="module")
def mock_report() -> tuple[str, dict]:
    return make_report("mock", "P01")


def _visible(html_text: str) -> str:
    """The visible text with spaces joined as a reader sees them (no space before punctuation)."""
    text = re.sub(r"\s+", " ", check.visible_text(html_text))
    return re.sub(r"\( ", "(", re.sub(r" ([.,:;)])", r"\1", text))


P2 = '<div class="sheet p2"'


def _page1(html_text: str) -> str:
    return _visible(html_text[:html_text.index(P2)])


def test_page_one_leads_with_the_zone_count_as_a_labelled_count(mock_report):
    text, data = mock_report
    n = data["numbers"]
    assert n["outcome.zone_n"]["value"] == 4 and n["outcome.zone_of"]["value"] == 24
    for k in ("outcome.zone_n", "outcome.zone_of", "outcome.unsure_n", "outcome.miss_n", "outcome.top_fault_n"):
        assert n[k]["label"] == "COUNT" and n[k]["of_label"] == "MOCK", k
    p1 = _page1(text)
    assert "4 of your 24 drives hit your target zone on the front wall [ MOCK ]" in p1
    assert "Most misses went wide of your target, out towards the middle of the court: 18 of 18." in p1
    assert "2 more were too close to call." in p1
    assert p1.index("The key improvement") < p1.index("The cause and how to fix it") < p1.index("See it in yourself")
    assert p1.index("See it in yourself") < p1.index("Next session:")
    assert "Length isn’t measured yet: no bounce tracking was run for this session." in p1
    assert "Not measured this time:" in p1 and "spin" in p1
    assert check.unsourced(text, n) == []


def test_the_cause_the_cue_and_a_drill_with_reps(mock_report):
    text, data = mock_report
    p1 = _page1(text)
    fix = data["fix"]
    assert fix["drill"] == build_mod.DRILLS[fix["fix"]] and fix["drill_source"] == build_mod.DRILL_SOURCE
    assert "Ghost’s fix finder says the one change most likely to help is your shoulder turn." in p1
    assert "Turn your shoulders further by 8.0° and the 11 shots furthest from your target should land about " \
           "65 cm [ PREDICTED (MOCK) ] closer to it (likely 34 cm to 93 cm)." in p1
    assert fix["cue"] in p1
    assert "play 10 straight drives" in p1 and "[ Ghost's coaching text, not measured ]" in p1
    assert data["numbers"]["next.cue_n"]["value"] == data["numbers"]["next.after"]["value"]


def test_every_ghost_fix_has_a_cue_and_a_drill_with_no_numbers():
    assert set(build_mod.DRILLS) == set(FIXES) and set(build_mod.FIX_TEXT) == set(FIXES)
    for fid, drill in build_mod.DRILLS.items():
        assert drill.count("{n}") == 1, fid
        assert not check.numerals(drill.replace("{n}", "")), fid
        assert not check.numerals(build_mod.FIX_TEXT[fid][1]), fid


def test_page_two_keeps_the_detail_after_a_forced_page_break(mock_report):
    text, _ = mock_report
    assert ".p2{break-before:page" in text
    p2 = _visible(text[text.index(P2):])
    for part in ("The detail (for coaches and the curious)", "Your one fix, in numbers", "What we measured",
                 "Best shots against worst shots", "What we could not measure this time, and why",
                 "Next session: try this", "How these numbers were made"):
        assert part in p2, part
    assert "Spin: Ghost does not measure spin" in p2


def _bounces(ys: list[float | None], label: str = "MOCK") -> dict:
    rows = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))["rows"]
    out = []
    for r, y in zip(rows, ys):
        out.append({"hit_id": r["hit_id"], "found": y is not None, "bounce_x_m": 0.4, "bounce_y_m": y,
                    "unc_x_m": 0.1, "unc_y_m": 0.1, "label": label, "why": "" if y is not None else "ball lost"})
    return {"label": label, "bounces": out}


def test_length_from_bounces_judged_with_shotqs_margins():
    sess = inputs.load("mock")
    ys = [5.0] * 6 + [8.0] * 10 + [10.5] * 2 + [6.04] * 2 + [None] * 4  # short, good, long, on the edge, lost
    sess.bounces = _bounces(ys)
    rep = build(sess, "P01")
    n = rep["numbers"]
    assert n["outcome.length_n"]["value"] == 20 and n["outcome.length_good"]["value"] == 10
    assert n["outcome.length_short"]["value"] == 6 and n["outcome.length_long"]["value"] == 2
    assert n["outcome.length_n"]["of_label"] == "MOCK"
    text = page.render(rep)
    p1 = _page1(text)
    assert "Length: 10 of 20 landed a good length, 6 landed short" in p1 and "2 hit the back wall first" in p1
    assert check.unsourced(text, n) == []
    assert not any(x["what"].startswith("Where the ball bounced") for x in rep["not_measured"])


def test_length_prefers_shotqs_own_length_component():
    labels = copy.deepcopy(inputs._json(inputs.MOCK_LABELS))
    for i, s in enumerate(labels["shots"]):
        v, fault = ("fail", "short") if i < 5 else ("pass", "")
        s["components"].append({"name": "length", "margin_m": 0.1, "unc_m": 0.05, "verdict": v, "fault": fault})
        s["outcome"]["bounce_label"] = "PREDICTED"
    ln = outcome.length(labels, None)
    assert ln["ok"] and ln["basis"] == "shotq" and ln["short"] == 5 and ln["good"] == 19 and ln["label"] == "PREDICTED"
    assert outcome.length(labels, None, mock=True)["label"] == "MOCK"


def test_no_labels_says_so_and_falls_back_to_the_distance(tmp_path):
    data = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    folder = tmp_path / "nolabels"
    folder.mkdir()
    (folder / "hits.json").write_text(json.dumps(data), encoding="utf-8")
    text, rep = make_report(str(folder), "P02")
    assert "outcome.zone_n" not in rep["numbers"]
    p1 = _page1(text)
    assert "Ghost couldn’t count drives in your target zone this time: shotq's labels were not made" in p1
    assert "Your drives landed a median" in p1
    assert check.unsourced(text, rep["numbers"]) == []


def test_the_zone_label_is_the_worst_wall_label_on_real_data():
    labels = copy.deepcopy(inputs._json(inputs.MOCK_LABELS))
    for s in labels["shots"]:
        s["outcome"]["wall_label"] = "MEASURED"
    labels["shots"][3]["outcome"]["wall_label"] = "PREDICTED"
    assert outcome.zone(labels)["label"] == "PREDICTED"
    labels["shots"][3]["outcome"]["wall_label"] = "MEASURED"
    assert outcome.zone(labels)["label"] == "MEASURED"


# ---- the player's own frames ----------------------------------------------------------------------------------

def _clip(path: Path, frames: int = 80) -> Path:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (96, 64))
    for i in range(frames):
        img = np.full((64, 96, 3), (i * 3) % 255, np.uint8)
        w.write(img)
    w.release()
    return path


def _frames_session(tmp: Path) -> Path:
    data = json.loads(MOCK_FIXTURE.read_text(encoding="utf-8"))
    for i, r in enumerate(data["rows"]):
        r["clip"], r["contact_frame"] = "clip.mp4", 2 + 3 * i
    folder = tmp / "frames"
    folder.mkdir()
    (folder / "hits.json").write_text(json.dumps(data), encoding="utf-8")
    labels = copy.deepcopy(inputs._json(inputs.MOCK_LABELS))
    (folder / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    return folder


def test_contact_frames_from_the_players_clip_side_by_side(tmp_path):
    folder = _frames_session(tmp_path)
    clip = _clip(tmp_path / "clip.mp4")
    text, data = make_report(str(folder), "P04", video=str(clip))
    imgs = re.findall(r'<img src="(data:image/jpeg;base64,[^"]+)" alt="([^"]+)"', text)
    assert [a for _, a in imgs] == ["your typical drive, at contact, from your own clip",
                                    "your best drive, at contact, from your own clip"]
    p1 = _page1(text)
    assert "your typical drive your best drive" in p1 and "At contact, from your own clip [ MOCK ]" in p1
    assert check.external_urls(text) == [] and check.unsourced(text, data["numbers"]) == []
    st = data["stills"]
    assert st["typical"]["shown"] and st["best"]["shown"] and "src" not in json.dumps(st)
    # a folder of clips works the same way
    text2, _ = make_report(str(folder), "P04", video=str(tmp_path))
    assert len(re.findall(r"<img ", text2)) == 2


def test_frames_from_another_clip_or_past_its_end_say_why(tmp_path):
    folder = _frames_session(tmp_path)
    other = _clip(tmp_path / "other.mp4")
    text, data = make_report(str(folder), "P04", video=str(other))
    assert "<img " not in text
    assert "No frames from your clip:" in _page1(text) and "is in clip clip.mp4, not other.mp4" in _visible(text)
    (tmp_path / "x").mkdir()
    short = _clip(tmp_path / "x" / "clip.mp4", frames=3)
    text, data = make_report(str(folder), "P04", video=str(short))
    assert "ends before this drive's contact frame" in _visible(text) and "<img " not in text
    assert check.unsourced(text, data["numbers"]) == []


def test_without_a_video_the_page_has_only_the_skeletons(mock_report):
    text, data = mock_report
    assert "<img " not in text and data["stills"] is None
    assert "Send Ghost your video" in _page1(text)


def test_the_build_command_takes_a_video(tmp_path):
    folder = _frames_session(tmp_path)
    clip = _clip(tmp_path / "clip.mp4")
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        code = main(["build", str(folder), "--player", "P04", "--out", str(tmp_path / "o"), "--video", str(clip)])
    assert code == 0
    assert "data:image/jpeg" in (tmp_path / "o" / "report.html").read_text(encoding="utf-8")
    assert "data:image" not in (tmp_path / "o" / "report.json").read_text(encoding="utf-8")


def test_json_ready_drops_the_jpegs():
    rep = {"skeleton": {}, "stills": {"video": "a.mp4", "typical": {"hit_id": "h", "src": "data:x"}}}
    assert _json_ready(rep)["stills"]["typical"] == {"hit_id": "h", "shown": True}


# ---- the coach page -------------------------------------------------------------------------------------------

def test_coach_rows_lead_with_the_zone_count(tmp_path):
    summ = coach_page.summarise(["mock"], ["P02"])
    n = summ["numbers"]
    assert n["P02.outcome.zone_n"]["value"] == 4 and n["P02.outcome.zone_n"]["of_label"] == "MOCK"
    html_text = coach_page.render(summ)
    row = _visible(html_text)
    assert "In the target zone" in row and "P02 4 of 24 [ MOCK ]" in row
    assert check.unsourced(html_text, n) == []


# ---- the follow-up report -------------------------------------------------------------------------------------

def test_follow_up_opens_with_the_zone_count_before_and_after(tmp_path):
    from report.tests.test_retest import JIT, NAME, make_session, previous

    prev = previous(tmp_path)
    proc, raw = make_session(tmp_path / "s", [0.30 + j for j in JIT])
    out = tmp_path / "out"
    argv = ["session", str(proc), "--player", "P07", "--raw", str(raw), "--out", str(out), "--no-skeleton",
            "--owner", "P07", "--previous", str(prev), "--cue-from", f"{NAME}-010"]
    o = io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(io.StringIO()):
        assert main(argv) == 0, o.getvalue()
    text = (out / "report.html").read_text(encoding="utf-8")
    data = json.loads((out / "report.json").read_text(encoding="utf-8"))
    n = data["numbers"]
    for k in ("retest.zone_prev_n", "retest.zone_prev_of", "retest.zone_usual_n", "retest.zone_usual_of",
              "retest.zone_cue_n", "retest.zone_cue_of"):
        assert n[k]["label"] == "COUNT" and n[k]["of_label"] == "MOCK", k
    assert n["retest.zone_prev_n"]["value"] == 4 and n["retest.zone_prev_of"]["value"] == 24
    assert n["retest.zone_usual_of"]["value"] + n["retest.zone_cue_of"]["value"] <= 24
    p1 = _page1(text)
    # The made-up retest moves distance but not wall points: closer on average, zone share no higher than as usual.
    assert p1.index("Last time’s fix, tested: Closer, but not more in the zone yet") < p1.index("The key improvement")
    assert "no higher than as usual today" in p1
    assert "Last time 4 of 24 [ MOCK ] hit your target zone; today, with the cue, " in p1
    assert "The fix worked: with the cue the ball landed closer to your target, by more than chance." in p1
    assert "Bigger than chance? Yes" in _visible(text[text.index(P2):])
    assert check.unsourced(text, n) == []


def test_zone_disagreement_needs_a_cue_rate_no_higher_than_its_baseline():
    from report.page import zone_disagrees

    def ledger(cue, usual=None, prev=None):
        N = {"retest.zone_cue_n": {"value": cue[0]}, "retest.zone_cue_of": {"value": cue[1]}}
        for k, v in (("usual", usual), ("prev", prev)):
            if v:
                N[f"retest.zone_{k}_n"], N[f"retest.zone_{k}_of"] = {"value": v[0]}, {"value": v[1]}
        return N

    assert zone_disagrees({"cue": 1, "usual": 1}, ledger((2, 15), usual=(2, 9))) == "as usual today"
    assert zone_disagrees({"cue": 1, "usual": 1}, ledger((6, 15), usual=(2, 9))) is None
    assert zone_disagrees({"cue": 1, "prev": 1}, ledger((3, 15), prev=(4, 24))) is None
    assert zone_disagrees({"cue": 1, "prev": 1}, ledger((2, 15), prev=(4, 24))) == "last time"
    assert zone_disagrees({}, ledger((0, 15))) is None


def test_follow_up_on_a_report_that_counted_no_zone_says_so():
    L = outcome.Ledger(True)
    labels = inputs._json(inputs.MOCK_LABELS)
    ids = [s["hit_id"] for s in labels["shots"]]
    fo = outcome.add_followup(L, {}, labels, {"usual_ids": ids[:9], "cue_ids": ids[9:]}, True)
    assert fo["prev_why"].startswith("last time's report did not count")
    assert fo["usual"] and fo["cue"]
    total = L.get("retest.zone_usual_n")["value"] + L.get("retest.zone_cue_n")["value"]
    assert total == 4
