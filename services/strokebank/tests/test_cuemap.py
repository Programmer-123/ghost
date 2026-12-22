"""The cue map with a made-up Claude (no network): what code refuses, counts and leaves out."""

from __future__ import annotations

import json
import re

import pytest

from strokebank import cuelibrary, cuemap, planclaude
from strokebank.tests.test_strokebank import _bank, _judged

RACKET = "Close the racket face"


def _library(tmp_path, monkeypatch, cards):
    """A library on disk. cards: id -> (channel numbers behind it, anything that differs from a forehand drive card).
    _bank gives video v<n> channel ch<n mod 3>, so 1 and 4 are two videos from one channel."""
    judged, members, out = [], {}, []
    for n, (cid, (videos, kw)) in enumerate(cards.items()):
        members[cid] = [f"v{v}_0.npz#{n}.0" for v in videos]
        judged += [_judged(k, sport=kw.get("sport", "squash")) for k in members[cid]]
        out.append({"id": cid, "sport": "squash", "stroke": "forehand drive", "fault": "", "fix": f"Advice {cid}",
                    "scope": "stroke_general", "applies_to": "forehand drive", "conditions": "", "levels": ["any"],
                    "phase": "contact", "body_part": "racket", "disagreement": "", "status": "candidate",
                    "support": {"channels": 99, "videos": 99, "clips": 99, "clips_showing_the_fix": 0}, **kw})
    _bank(tmp_path, monkeypatch, judged)
    monkeypatch.setattr(cuemap, "WORK", tmp_path)
    (tmp_path / "cuelibrary_members.json").write_text(json.dumps(members))
    (tmp_path / "cuelibrary.json").write_text(json.dumps({"schema": cuelibrary.SCHEMA, "cards": out}))


def _claude(answers, strokes=("forehand drive", "forehand")):
    """A made-up Claude. answers(card's fix, reading) -> (fault, side, {measure: direction}); a stroke name goes with
    the first stroke on the list when it is in strokes."""
    asked = []

    def ask(system, text, out):
        asked.append(text)
        lines, reading = text.splitlines(), int(re.search(r"Reading (\d)", text).group(1))
        if out is cuemap.StrokeFits:
            names = [x.split(" | ") for x in lines[next(i for i, x in enumerate(lines) if x.startswith("Names")) + 1:]]
            return out(names=[{"name": int(i), "strokes": [0] if n in strokes else []} for i, n, *_ in names])
        cards = [x.split(" | ") for x in lines[next(i for i, x in enumerate(lines) if x.startswith("Cards")) + 1:]]
        got = []
        for i, fix, *_ in cards:
            a = answers(fix, reading)
            if a is not None:
                got.append({"card": int(i), "fault": a[0], "side": a[1], "movement": "eyes" not in fix,
                            "measures": [{"measure": m, "direction": d} for m, d in a[2].items()]})
        return out(cards=got)

    ask.asked = asked
    return ask


def _build(tmp_path, answers, sports=("squash",), **kw):
    ask = _claude(answers, **kw)
    assert cuemap.build(list(sports), ask) == 0
    return json.loads((tmp_path / "cuemap.json").read_text()), ask


NOTHING = ("", "", {})
OPEN_FACE = ("open_face", "fixes", {"face_angle_contact": "down"})


def test_a_match_needs_both_readings_and_a_made_up_id_is_refused(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch, {
        "both": ([1, 2], {}), "one": ([1], {}), "madeup": ([1], {}), "way": ([1], {}), "nothing": ([1], {}),
        "silent": ([1], {}), "vague": ([1], {})})

    def answers(fix, reading):
        return {"Advice both": OPEN_FACE, "Advice one": OPEN_FACE if reading == 1 else NOTHING,
                "Advice madeup": ("lazy_feet", "fixes", {}), "Advice nothing": NOTHING, "Advice silent": None,
                "Advice way": ("", "", {"front_knee_flex": "up" if reading == 1 else "down"}),
                "Advice vague": ("", "", {"front_knee_flex": "up" if reading == 1 else "unclear"})}[fix]

    doc, ask = _build(tmp_path, answers)
    d = doc["sports"]["squash"]
    got = {c["id"]: c for c in d["cards"]}
    assert {i: c["verdict"] for i, c in got.items()} == {
        "both": "fault", "one": "unsure", "madeup": "unsure", "way": "unsure", "nothing": "none", "silent": "unsure",
        "vague": "measure"}
    assert got["both"]["ghost"][0]["measures"] == [
        {"id": "face_angle_contact", "direction": "down", "kit": "phone+tape"}]
    assert got["one"]["ghost"][0]["one_reading_only"] == ["open_face (fixes)", "face_angle_contact (down)"]
    assert got["vague"]["ghost"][0]["measures"] == [{"id": "front_knee_flex", "direction": "unclear", "kit": "phone"}]
    assert got["vague"]["ghost"][0]["one_reading_only"] == ["front_knee_flex (up)"]
    assert d["stats"] | {"asked": 7, "same_answer": 2, "matches_named": 4, "matches_kept": 2} == d["stats"]
    assert d["stats"]["refused"] == 4  # each reading asks once more about a card with no good answer
    # only what both readings called unmeasurable is on the to-do list
    assert [(g["needs"], g["what"]) for g in d["gaps"]] == [("measure", "Advice nothing"), ("fault", "Advice vague")]
    first, second = (next(t for t in ask.asked if t.startswith(f"Reading {r}.\n")).splitlines()[1:] for r in (1, 2))
    assert first != second and len(first) == len(second)  # the same question with everything in another order


def test_an_id_from_another_stroke_is_refused():
    pack = {s["id"]: s for s in cuemap.strokes_of(cuemap.packs()["tennis"])}
    assert set(pack) == {"serve", "bh_one_hand", "fh_drive"} and pack["fh_drive"]["pack"] == "tennis_forehand"
    toss = cuemap.Match(card=0, fault="toss_behind", side="fixes", measures=[], movement=True)
    assert cuemap.checked(toss, pack["serve"]) and cuemap.checked(toss, pack["fh_drive"]) is None
    late = cuemap.Match(card=0, fault="late_fh", side="fixes", measures=[], movement=True)
    assert cuemap.checked(late, pack["serve"]) is None and cuemap.checked(late, pack["fh_drive"])
    twice = [cuemap.Move(measure="toss_drift", direction=d) for d in ("up", "down")]
    assert cuemap.checked(cuemap.Match(card=0, fault="", side="", measures=twice, movement=True), pack["serve"]) is None
    jab, cross = cuemap.strokes_of(cuemap.packs()["boxing"])
    assert "dropped_rear_hand" in jab["faults"] and "dropped_rear_hand" not in cross["faults"]
    assert "jabs" not in jab["measures"]  # a count of punches is not technique


def test_every_pack_item_named_in_code_exists_and_every_fault_has_a_stroke():
    by_name = {p["pack"]: p for ps in cuemap.packs().values() for p in ps}
    assert len(by_name) == 8
    for name, items in cuemap.ONLY.items():
        p = by_name[name]
        assert set(items) <= {x["id"] for x in p["measures"] + p["faults"]}
        assert {s for ss in items.values() for s in ss} <= {s["id"] for s in p["skills"]}
    for ps in cuemap.packs().values():
        have = {(s["pack"], f) for s in cuemap.strokes_of(ps) for f in s["faults"]}
        assert {(p["pack"], f["id"]) for p in ps for f in p["faults"]} - have <= {("tennis_serve", "late_fh")}


def test_a_channel_behind_two_cards_counts_once_and_the_opposite_advice_is_not_backing(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch, {
        "a": ([1, 2], {}), "b": ([4, 1], {}),  # videos 1 and 4 are the same channel
        "c": ([3], {"scope": "shot_specific", "applies_to": "lob"})})

    def answers(fix, reading):
        return ("open_face", "opposes", {"face_angle_contact": "up"}) if fix == "Advice c" else OPEN_FACE

    doc, _ = _build(tmp_path, answers)
    f = next(f for f in doc["sports"]["squash"]["faults"] if f["fault"] == "open_face")
    assert f["channels"] == 2 and [(b["card"], b["channels"]) for b in f["best"]] == [("a", 2), ("b", 1)]
    assert f["channels_against"] == 1 and [b["card"] for b in f["against"]] == ["c"] and f["coaches_disagree"]
    text = (tmp_path / "CUEMAP.md").read_text()
    assert "The opposite, from 1 channel: \"Advice c\" (c, 1 channel, only for: lob)" in text
    others = [x for x in doc["sports"]["squash"]["faults"] if x["fault"] != "open_face"]
    assert len(others) == 5 and not any(x["channels"] or x["coaches_disagree"] for x in others)


def test_the_to_do_list_is_ranked_by_channels(tmp_path, monkeypatch):
    drop = {"stroke": "forehand drop", "applies_to": "drop"}
    _library(tmp_path, monkeypatch, {
        "eyes": ([1, 2], {}), "small": ([1], {}), "knee": ([1, 2, 3], {}), "d1": ([1, 4], drop), "d2": ([2], drop),
        "wide": ([1], {**drop, "scope": "sport_general"})})

    def answers(fix, reading):
        return ("", "", {"front_knee_flex": "up"}) if fix == "Advice knee" else NOTHING

    doc, ask = _build(tmp_path, answers)
    d = doc["sports"]["squash"]
    assert [(g["needs"], g["what"], g["channels"]) for g in d["gaps"]] == [
        ("fault", "Advice knee", 3), ("measure", "Advice eyes", 2), ("stroke", "forehand drop", 2),
        ("measure", "Advice small", 1), ("measure", "Advice wide", 1)]
    text = (tmp_path / "CUEMAP.md").read_text()  # "watch the ball" is popular but no job for a camera: listed apart
    assert text.index("Advice small") < text.index("Nothing to measure") < text.index("Advice eyes")
    asked = "\n".join(t for t in ask.asked if "Cards (id" in t)
    assert "Advice d1" not in asked and "Advice wide" in asked  # a drop card is never asked about the drive
    assert "backswing_size" in d["left_to_the_player"]


def test_a_stroke_name_the_readings_disagree_on_is_left_to_a_person(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch, {i: ([v], {"stroke": "straight drive"}) for i, v in (("a", 1), ("b", 2))})
    fake = _claude(lambda fix, r: pytest.fail("no card may be asked about"))

    def ask(system, text, out):
        got = fake(system, text, out)
        got.names[0].strokes = [0] if "Reading 1" in text else []
        return got

    assert cuemap.build(["squash"], ask) == 0
    d = json.loads((tmp_path / "cuemap.json").read_text())["sports"]["squash"]
    assert [c["verdict"] for c in d["cards"]] == ["unsure", "unsure"] and d["gaps"] == []
    assert "Is \"straight drive\" a stroke Ghost films? 2 cards" in (tmp_path / "CUEMAP.md").read_text()


def test_a_fault_the_pack_cannot_measure_yet_is_on_the_to_do_list(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch, {"slide": ([1, 2], {"sport": "golf", "stroke": "forehand"}),
                                     "pitch": ([1], {"sport": "baseball"})})
    doc, _ = _build(tmp_path, lambda fix, r: ("sway_slide", "fixes", {}), sports=("golf", "baseball"))
    gap = doc["sports"]["golf"]["gaps"][0]
    assert gap["needs"] == "measure" and gap["what"].startswith("sway_slide") and gap["channels"] == 2
    assert doc["no_pack"] == {"baseball": {"cards": 1, "channels": 1}}


def test_a_stopped_build_keeps_finished_sports_and_goes_on_from_the_cache(tmp_path, monkeypatch, capsys):
    _library(tmp_path, monkeypatch, {"a": ([1], {}), "g": ([2], {"sport": "golf", "stroke": "forehand"})})
    fake, calls, limit = _claude(lambda fix, r: NOTHING), [], [6]

    def plan(text, out, system, model, effort):
        if len(calls) >= limit[0]:
            raise planclaude.PlanLimit("weekly limit")
        calls.append(text)
        return fake(system, text, out), {"in": 1, "out": 1, "list_price_usd": 0.0}

    monkeypatch.setattr(planclaude, "ask", plan)
    assert cuemap.main(["build", "--sports", "squash", "golf"]) == 3
    assert "STOPPED" in capsys.readouterr().out
    assert set(json.loads((tmp_path / "cuemap.json").read_text())["sports"]) == {"squash"}
    limit[0] = 99
    assert cuemap.main(["build", "--sports", "squash", "golf"]) == 0
    assert len(calls) == len(set(calls)) == 8  # 4 questions a sport, none asked twice, no two readings alike
    assert set(json.loads((tmp_path / "cuemap.json").read_text())["sports"]) == {"squash", "golf"}


def test_the_map_carries_its_labels_and_nothing_private(tmp_path, monkeypatch, capsys):
    _library(tmp_path, monkeypatch, {"a": ([1, 2], {"fix": RACKET}), "b": ([3], {}), "z": ([1], {"stroke": "boast"})})
    doc, _ = _build(tmp_path, lambda fix, r: OPEN_FACE if fix == RACKET else NOTHING)
    assert doc["data_label"] == cuelibrary.LABEL and doc["derived_from"] == "youtube_poc"
    assert doc["product_use"] == "coaching_model_only_no_media" and "no person has approved" in doc["label"]
    text = (tmp_path / "cuemap.json").read_text() + (tmp_path / "CUEMAP.md").read_text()
    assert not re.search(r"youtube\.com|\.npz|\.jpg|\bv\d|\bch\d|#\d", text.replace(cuemap.SCHEMA, ""))
    assert cuemap.main(["show", "--sport", "squash"]) == 0
    shown = capsys.readouterr().out
    assert "no person has approved" in shown and RACKET in shown and "boast" in shown
    assert cuelibrary.load_cards(for_player=True) == []  # the map approves nothing


def test_cards_that_cannot_be_traced_stop_the_build_before_claude_is_asked(tmp_path, monkeypatch):
    _library(tmp_path, monkeypatch, {"a": ([1], {})})
    (tmp_path / "cuelibrary_members.json").write_text("{}")
    assert cuemap.build(["squash"], lambda *a: pytest.fail("asked")) == 1
