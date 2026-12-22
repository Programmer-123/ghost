"""strokebank.opentalk: coaching talk in open caption collections. All data here is made up."""

import gzip
import json

import pytest

from strokebank import drillread as dr, opentalk as ot

LESSON = ("in this squash lesson keep your wrist firm on the forehand and turn your shoulders the swing starts from "
          "the hips so bend your knees move your front foot and hold the grip lightly near the side wall and front wall ")


@pytest.fixture
def work(tmp_path, monkeypatch):
    for m in (ot, dr):
        monkeypatch.setattr(m, "WORK", tmp_path)
    for d in ("open", "subs"):
        (tmp_path / d).mkdir()
    return tmp_path


def row(i, **kw) -> dict:
    return {"id": i, "sport": "squash", "title": "Squash lesson: the drive", "channel": "Coach A", "channel_id": "c1",
            "duration": 60, "lines": ot.cut(LESSON * 3), "licence": ot.CC, **kw}


def pack(work, name, rows) -> None:
    with gzip.open(work / "open" / f"{name}.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def test_a_talk_goes_to_the_sport_it_is_about():
    assert ot.sport_of("Squash forehand lesson", LESSON) == "squash"
    assert ot.sport_of("Improve your golf swing", "golf swing hips wrist grip " * 4) == "golf"
    shared = "racket forehand backhand swing wrist hips grip knees "  # words of every racket sport
    assert ot.sport_of("Fix your backhand", shared * 3 + "badminton shuttle " * 2) == "badminton"
    assert ot.sport_of("Fix your backhand", shared * 3) == "tennis"
    assert ot.sport_of("Padel vs tennis: the backhand", shared * 3 + "padel bandeja") == "padel"
    assert ot.sport_of("My holiday", "we went to a tennis club once and it was nice") == ""
    assert ot.sport_of("Tennis elbow stretches", "stretch your elbow and wrist " * 9) == ""  # nobody plays anything
    assert ot.sport_of("Boxing match report", "the boxer won the boxing match boxing " * 5) == ""  # no body words
    assert ot.sport_of("Hockey shooting drill", LESSON) == ot.sport_of("Table tennis forehand", LESSON) == ""


def test_captions_become_timed_lines():
    lines = ot.cut(" ".join(map(str, range(60))))
    assert [t for t, _ in lines] == [0, 10, 20] and lines[1][1].split()[0] == "25"
    words = [{"word": w, "time": t} for w, t in (("keep", 0.4), ("low", 3), ("then", 10.6), ("swing", 11))]
    assert ot.in_lines(words) == [[0, "keep low"], [10, "then swing"]]


def test_the_timed_collection_is_read_line_by_line(tmp_path):
    def video(i, title, said):
        words = [{"word": w, "time": n / 2} for n, w in enumerate(said.split())]
        return json.dumps({"subtitles": words, "info": {"id": i, "title": title, "channel": "A", "channel_id": "c"}})
    with gzip.open(tmp_path / "x.jsonl.gz", "wt") as f:
        f.write("\n".join([video("a", "Squash forehand lesson", LESSON), video("b", "Soup", "stir the soup " * 40)]))
    got = list(ot.timed(tmp_path / "x.jsonl.gz"))
    assert [(r["id"], r["sport"], r["licence"]) for r in got] == [("a", "squash", "not stated")]
    assert " ".join(x for _, x in got[0]["lines"]) == LESSON.strip()


def test_gather_keeps_each_teaching_video_once_with_its_source(work):
    (work / "subs" / "ours.vtt").write_text("WEBVTT")
    (work / "candidates.jsonl").write_text(json.dumps({"id": "ours", "channel": "Coach B"}) + "\n")
    pack(work, "timed_0", [row("a", lines=[[3, LESSON * 3]], licence="not stated", **{"from": "timed"}),
                           row("ours", **{"from": "timed"}),
                           row("match", title="Squash final highlights", **{"from": "timed"}),
                           row("kids", title="Squash lesson (ages 4-11)", **{"from": "timed"})])
    pack(work, "commons_0", [row("a", **{"from": "commons"}),
                             row("b", channel="COACHB", channel_id="c2", **{"from": "commons"})])
    pack(work, "pile_0", [row("c", channel="", **{"from": "pile"}),
                          row("d", channel="", channel_id="nobody", **{"from": "pile"})])
    assert ot.gather() == 0
    rows = {r["id"]: r for r in map(json.loads, (work / ot.OUT).open())}
    assert set(rows) == {"a", "b", "c"}  # d: nobody knows its channel, so its cues could not be counted
    assert rows["a"]["lines"][0][0] == 3 and rows["c"]["channel"] == "Coach A"
    assert rows["b"]["channel"] == "Coach B"  # our spelling, or one coach would count as two
    for r in rows.values():  # the same limits as every other YouTube row
        assert r["commercial_ok"] is False and r["product_use"] == "coaching_model_only_no_media" and r["url"]


def test_open_captions_are_read_unless_we_have_our_own(work):
    (work / "subs" / "a.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:03.000\nkeep your wrist firm\n")
    (work / "candidates.jsonl").write_text(json.dumps({"id": "a", "sport": "squash", "title": "Drive lesson"}) + "\n")
    (work / ot.OUT).write_text("".join(json.dumps(row(i)) + "\n" for i in "ab"))
    vs = dr.videos()
    assert vs["a"]["source"] == "subs" and vs["b"]["source"] == "open"
    lines = dr.lines_in(vs["b"])
    assert " ".join(x for _, x in lines) == (LESSON * 3).strip() and lines[1][0] == 10
    assert {v["id"] for v in dr.to_read(["squash"])} >= {"b"}
