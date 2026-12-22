"""Drill library: reading captions, checking what Claude wrote, counting coaches, and who may see a drill. Claude is
faked everywhere."""

from __future__ import annotations

import json

import pytest

from strokebank import cuelibrary as cl, drillcheck, drillread as dr, drills, drillwords, planclaude

USE = {"in": 1, "out": 1, "list_price_usd": 0.0}


def drill(t=0, **kw) -> dr.DrillRead:
    return dr.DrillRead(**{**dict(
        t=t, name="Shadow swing to a stop", steps="Swing without a ball and freeze at the finish.",
        short="Swing with no ball and freeze.", alone_or_feed=True, fault="falling over", feel="",
        stroke="Forehand drive", level_hint="any", equipment="", needs=["none"], home_ok=True, dose="", safety="",
        clear=True, easier="", harder="", target=""), **kw})


def cue(t=0, **kw) -> dr.CueRead:
    return dr.CueRead(**{**dict(
        t=t, cue="Get the racket up sooner", stroke="forehand drive", scope="stroke_general", applies_to="drive",
        conditions="", body_part="racket", phase="preparation", fault="", level_hint="any"), **kw})


@pytest.fixture
def bank(tmp_path, monkeypatch):
    """Four squash videos from three channels, each with one long advice moment. No full captions yet."""
    for m in (dr, drills, drillcheck, cl):
        monkeypatch.setattr(m, "WORK", tmp_path)
    monkeypatch.setattr(drills, "APPROVALS", tmp_path / "drill_approvals.json")
    monkeypatch.setattr(dr, "best_judgements", lambda: {})
    cands = [{"id": f"v{i}", "sport": "squash", "title": "Forehand", "channel": f"Coach Club {i % 3}"}
             for i in range(4)]
    cands.append({"id": "kid", "sport": "squash", "title": "Kids squash lesson", "channel": "x"})
    save(tmp_path / "candidates.jsonl", cands)
    save(tmp_path / "moments.jsonl", [{"video": c["id"], "t0": 20.0, "t1": 30.0, "text": talk(c["id"])} for c in cands])
    return tmp_path


def talk(name: str, n: int = 100) -> str:
    return " ".join(f"{name}w{i}" for i in range(n))


def save(path, rows) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def answers(monkeypatch, reply) -> list[str]:
    """Fake Claude: reply(text, out) gives the answer. Returns the questions asked."""
    asked = []
    monkeypatch.setattr(dr, "ask_plan", lambda text, out, *a: (asked.append(text), (reply(text, out), USE))[1])
    return asked


def reads(text: str, **kw) -> dr.VideoReads:
    return dr.VideoReads(videos=[dr.VideoRead(video=i, sport="squash", **{"drills": [], "cues": [], **kw})
                                 for i in range(text.count("=== video "))])


# ---------------------------------------------------------------- captions
def test_rolling_captions_and_junk_are_cleaned():
    a, j = "keep your wrist firm and", "align:start position:0%"
    assert dr.lines_of([(5.4, f"{a} {j} {a} swing through {j} swing through the ball [Music]"),
                        (9, "the ball now stop"), (40, "again &gt;&gt; please")]) == [
        (5, "keep your wrist firm and swing through the ball now stop"), (40, "again please")]


def test_full_captions_beat_moments_and_a_video_is_read_again_when_they_arrive(bank, monkeypatch):
    asked = answers(monkeypatch, lambda text, out: reads(text))
    assert dr.read(None, "m", "medium", 2, ["squash"]) == 0
    assert set(dr.best_reads()) == {"v0", "v1", "v2", "v3"}  # never the video about children
    assert len(asked) == 2 and "only some moments" in asked[0]  # short videos share a question
    assert dr.to_read(["squash"]) == []

    (bank / "subs").mkdir()
    (bank / "subs" / "v1.vtt").write_text(
        f"WEBVTT\n\n00:00:07.000 --> 00:00:09.000 align:start position:0%\n{talk('full')}")
    assert [(v["id"], v["source"], v["lines"][0][0]) for v in dr.to_read(["squash"])] == [("v1", "subs", 7)]
    dr.read(None, "m", "medium", 1, ["squash"])
    assert "only some moments" not in asked[-1] and dr.best_reads()["v1"]["source"] == "subs"
    old = json.loads((bank / dr.READ).read_text().splitlines()[0])
    with (bank / dr.READ).open("a") as f:
        f.write(json.dumps({**old, "video": "v1", "source": "moments"}) + "\n")
    assert dr.best_reads()["v1"]["source"] == "subs"  # the better row stays
    row = dr.best_reads()["v0"]
    assert row["label"] == dr.LABEL and not row["commercial_ok"]
    assert row["product_use"] == "coaching_model_only_no_media"


def test_long_videos_go_alone_and_in_parts(bank, monkeypatch):
    vs = [{"sport": "squash", "n": n} for n in (2000, 2000, 9000, 100)]
    assert [[v["n"] for v in q] for q in dr.questions(vs)] == [[2000, 2000], [9000], [100]]
    monkeypatch.setattr(dr, "WORDS", 60)
    save(bank / "moments.jsonl", [{"video": "v0", "t0": t, "text": talk(f"p{t}", 50)} for t in (0, 100, 200)])
    asked = answers(monkeypatch, lambda text, out: reads(text, drills=[drill(100 if "[100]" in text else 200)]))
    dr.read(None, "m", "medium", 1, ["squash"])
    assert len(asked) == 3 and [d["t"] for d in dr.best_reads()["v0"]["drills"]].count(100) == 1


def test_the_plans_limit_stops_the_run_and_it_resumes(bank, monkeypatch):
    def limited(text, out):
        raise planclaude.PlanLimit("resets later")

    answers(monkeypatch, limited)
    assert dr.read(None, "m", "medium", 2, ["squash"]) == 3 and dr.best_reads() == {}
    answers(monkeypatch, lambda text, out: reads(text))
    assert dr.read(None, "m", "medium", 2, ["squash"]) == 0 and len(dr.best_reads()) == 4


# ---------------------------------------------------------------- what code checks
def test_copied_words_are_written_again_once_and_then_dropped():
    said = "so what you do is swing slowly and stop your racket at the front wall ten times for me"
    v = {"id": "v", "channel": "Coach Club", "lines": [(30, said)]}
    copied = "Swing slowly and stop your racket at the front wall."
    rows = [d.model_dump() for d in (
        drill(30, steps=copied, dose="10 times"), drill(30, steps=copied, dose="3 sets of 12"), drill(400),
        drill(30, name="Coach Club stop drill", short="Swing slowly. " * 20))]
    notes = []

    def reword(lines):
        notes.extend(lines)
        return {0: "Make a slow swing and hold it, racket pointing forward.", 1: copied, 2: "Slow swing with a stop"}
        # nothing comes back for the text that is too long for the coach page

    kept, why = dr.checked(v, rows, reword)
    assert notes[0].startswith("steps | copied words, 'swing slowly and stop your racket at the'")
    assert "names the channel" in notes[2] and "180 characters" in notes[3] and len(notes) == 4
    assert [d["steps"][:4] for d in kept] == ["Make", "Swin"] and kept[1]["name"] == "Slow swing with a stop"
    assert [d["dose"] for d in kept] == ["10 times", ""]  # the second lost its steps; the third never had a dose
    assert [d["short"] for d in kept] == ["Swing with no ball and freeze.", ""]  # the drill stands without it
    assert why == {"steps: copied words": 1, "time outside the video": 1}


def test_only_doses_and_numbers_the_coach_said_are_kept():
    v = {"id": "v", "channel": "", "lines": [(0, "do five of these each side then a set of 20")]}
    kept, _ = dr.checked(v, [drill(dose=d).model_dump() for d in ("5 each side", "twenty", "3 sets of 20", "")], dict)
    assert [d["dose"] for d in kept] == ["5 each side", "twenty", "", ""]
    said = dr.said_in(v)
    assert dr.wrong_with("steps", "Stand 4 metres back", said) and not dr.wrong_with("steps", "Hit 5 balls", said)
    assert dr.wrong_with("cue", "Hit 5 balls", said) == "no numbers"
    assert dr.wrong_with("cue", "word " * 19, said).startswith("too long")


# ---------------------------------------------------------------- the drill book
def read_bank(bank, **per_video) -> None:
    """Four videos read: the same drill in v0..v2 (channels 0, 1, 2) and v3 (channel 0 again)."""
    save(bank / dr.READ, [{"video": f"v{i}", "channel": f"Coach Club {i % 3}", "sport": "squash", "source": "subs",
                           "model": "m", "prompt": dr.PROMPT_VERSION, "dropped": {}, "cues": [cue(20 * i).model_dump()],
                           "drills": [drill(20 * i, **per_video.get(f"v{i}", {})).model_dump()]} for i in range(4)])


def library(monkeypatch, bank, join=True):
    def ask(system, text, out):
        if out is cl.Families:
            return cl.Families(families=[cl.Family(stroke="forehand drive", names=[0])])
        if out is drills.Movings:
            return drills.Movings(items=[])
        n = len(text.splitlines()) - 2
        card = drills.DrillDraft(
            name="Freeze the finish", steps="Swing with no ball and hold the finish.", short="x" * 201,
            fixes=["losing balance"], feel="", equipment="", safety="invented warning", members=[*range(n), 99],
            easier=[], harder=[1, 0, 99], target=[2])
        return drills.DrillDrafts(cards=[card] if join else [])

    return ask


def test_the_book_counts_channels_doses_and_needs_in_code(bank, monkeypatch):
    read_bank(bank, v0={"dose": "10 each side"}, v3={"dose": "10 each side"},
              v1={"dose": "5 minutes", "needs": ["court"]},
              v2={"home_ok": False, "level_hint": "beginner", "alone_or_feed": False})
    assert drills.build(["squash", "tennis"], library(monkeypatch, bank)) == 0
    [card] = json.loads((bank / "drillbook.json").read_text())["cards"]
    assert card["support"] == {"channels": 3, "videos": 4} and card["status"] == "candidate"
    assert card["dose_said"] == [{"dose": "10 each side", "channels": 1}, {"dose": "5 minutes", "channels": 1}]
    assert card["needs"] == ["none"] and card["home_ok"] and card["levels"] == ["any"]
    assert card["safety"] == ""  # no coach gave a warning, so there is none
    assert card["short"] == "Swing with no ball and freeze." and card["page_ok"]  # Claude's was over 200 characters
    text = "".join((bank / f).read_text() for f in ("drillbook.json", "drillbook_all.json", "DRILLBOOK.md"))
    assert not any(x in text for x in ("v0", "Coach Club", "youtube.com"))
    assert card["id"] not in (bank / "DRILLBOOK.md").read_text()
    behind = json.loads((bank / "drillbook_members.json").read_text())[card["id"]]
    assert behind == ["v0@0#0", "v1@20#0", "v2@40#0", "v3@60#0"]


def test_easier_harder_and_target_are_a_coachs_own_note_with_its_channels(bank, monkeypatch):
    read_bank(bank, v0={"harder": "Use a smaller target", "easier": "Stand closer"}, v1={"harder": "Shrink the target"},
              v3={"easier": "Slow the ball down", "harder": "Go faster"})
    drills.build(["squash"], library(monkeypatch, bank))
    [card] = drills.load_drills(for_player=False)
    assert (card["harder"], card["harder_channels"]) == ("Shrink the target", 2)  # channels 1 and 0 say the same
    assert (card["easier"], card["easier_channels"]) == ("", 0)  # Claude named nobody: no note fits this card
    assert (card["target"], card["target_channels"]) == ("", 0)  # the drill Claude named has none
    assert card["alone_or_feed"] and card["equipment"] == "" and not any(k.endswith("_by") for k in card)
    assert "Harder: Shrink the target." in drills.markdown([card])
    assert drills.drill_id("squash", card["stroke"], {**card, "harder": "Go faster"}) != card["id"]


def test_a_bad_easier_harder_or_target_is_left_empty_and_the_drill_stays():
    said = "to make it harder move the target closer to the side wall and go again"
    v = {"id": "v", "channel": "", "lines": [(0, said)]}
    row = drill(target="Land 7 in the box", harder="Move the target closer to the side wall and go again",
                easier="word " * 29).model_dump()
    [kept], why = dr.checked(v, [row], lambda notes: {0: "Shorter: use a big target"} if len(notes) == 2 else {})
    assert [kept[k] for k in dr.EXTRAS] == ["Shorter: use a big target", "", ""] and not why


def test_drills_read_with_older_questions_are_read_again(bank, monkeypatch):
    read_bank(bank)
    rows = [json.loads(x) for x in (bank / dr.READ).read_text().splitlines()]
    (bank / "subs").mkdir()
    for r in rows:
        (bank / "subs" / f"{r['video']}.vtt").write_text(f"00:00:00.000 --> 00:00:09.000\n{talk('full')}")
    rows[0] = {**rows[0], "prompt": 1}
    rows[1] = {**rows[1], "prompt": 1, "drills": []}
    save(bank / dr.READ, rows)
    assert [v["id"] for v in dr.to_read(["squash"])] == ["v0"]  # v1 has no drills: nothing to ask again
    answers(monkeypatch, lambda text, out: reads(text, drills=[drill(target="Three in a row")]))
    dr.read(None, "m", "medium", 1, ["squash"])
    assert dr.best_reads()["v0"]["prompt"] == dr.PROMPT_VERSION and dr.to_read(["squash"]) == []


def test_a_drill_one_channel_teaches_and_an_unclear_one(bank, monkeypatch):
    read_bank(bank, v0={"steps": "A", "safety": "Mind the wall"}, v1={"steps": "B", "clear": False}, v2={"steps": "C"},
              v3={"steps": "D"})
    drills.build(["squash"], library(monkeypatch, bank, join=False))
    every = drills.load_drills(for_player=False)
    assert {c["steps"] for c in every} == {"A", "C", "D"}  # their own words; the unclear drill is not in the book
    assert json.loads((bank / "drillbook.json").read_text())["cards"] == []
    assert [c["safety"] for c in every if c["steps"] == "A"] == ["Mind the wall"]


def test_players_see_only_drills_a_person_approved(bank, monkeypatch):
    read_bank(bank)
    drills.build(["squash"], library(monkeypatch, bank))
    [card] = drills.load_drills(for_player=False)
    assert drills.load_drills(for_player=True) == [] and drills.approve(["nope"], "a coach") == 1
    assert drills.approve([card["id"]], "a coach") == 0
    assert [c["id"] for c in drills.load_drills(for_player=True)] == [card["id"]]
    path = bank / "drillbook_all.json"
    path.write_text(path.read_text().replace("hold the finish", "throw the racket"))
    assert drills.load_drills(for_player=True) == []  # same id, other words


# ---------------------------------------------------------------- links, audit, cues
def test_squash_is_read_first_unless_it_is_a_small_sample(bank):
    cands = [{"id": f"{s}{i}", "sport": s, "title": "t", "channel": "c"} for s in ("golf", "tennis", "squash")
             for i in (0, 1)]
    save(bank / "candidates.jsonl", cands)
    save(bank / "moments.jsonl", [{"video": c["id"], "t0": 0, "t1": 9, "text": talk("x")} for c in cands])
    sports = ["squash", "tennis", "golf"]
    assert [v["sport"] for v in dr.to_read(sports)] == ["squash", "squash", "tennis", "tennis", "golf", "golf"]
    assert [v["sport"] for v in dr.to_read(sports, spread=True)] == sports * 2


def test_links_name_only_drills_that_exist_and_the_audit_is_blind(bank, monkeypatch):
    read_bank(bank, v0={"steps": "A"}, v1={"steps": "B"}, v2={"steps": "C"}, v3={"steps": "D"})
    drills.build(["squash"], library(monkeypatch, bank, join=False))
    cards = [{"id": i, "sport": "squash", "stroke": s, "fix": "Hold your finish", "fault": "", "applies_to": "drive",
              "conditions": ""} for i, s in (("c1", "drive"), ("c2", "boast"))]
    monkeypatch.setattr(cl, "load_cards", lambda for_player: cards)
    asked = []

    def ask(system, text, out):
        asked.append(text)
        if out is cl.Families:  # the book says forehand drive, the cue library says drive and boast
            return cl.Families(families=[])
        if out is drills.CueLinks:
            return drills.CueLinks(cues=[drills.CueLink(cue=0, drills=[2, 2, 77, 0])])
        n = text.count("--- item ")
        if out is drillcheck.Sames:
            return out(items=[{"item": i, "answer": "related"} for i in range(n)])
        answer = "taught" if out is drillcheck.TaughtAnswers else "A"
        return out(items=[{"item": i, "answer": answer} for i in range(n)])

    assert drills.choices(ask) == []  # a forehand-drive drill is not offered for a boast, nor for a plain drive
    cards[0]["stroke"] = "straight forehand drive"
    [(_, stroke, _, fit)] = drills.choices(ask)
    drills.link(ask)
    assert stroke == "straight forehand drive"
    assert json.loads((bank / "cue_drills.json").read_text()) == {"c1": [fit[2]["id"], fit[0]["id"]]}
    cards.append({**cards[0], "id": "t1", "sport": "tennis"})
    (bank / "cue_drills.json").write_text(json.dumps({"c1": ["old"], "gone": ["old"], "t1": ["kept"]}))
    drills.link(ask, ["squash"])  # one sport's links are replaced, another's stay, a card that is gone goes
    assert json.loads((bank / "cue_drills.json").read_text()) == {"t1": ["kept"], "c1": [fit[2]["id"], fit[0]["id"]]}
    drillcheck.audit(4, ask, ["squash"])
    res = json.loads((bank / "drills_audit.json").read_text())
    assert res["drill"] == {"from this video": {"taught": 2}, "from another video": {"taught": 2}}
    assert res["link"]["linked wins"] + res["link"]["random wins"] == 1
    assert not any(w in t for t in asked for w in ("another video", "linked", "random", "one card"))
    assert not res["called wrong"] and "on one card" not in res["joined"]  # nothing was joined


def test_the_audit_lists_what_it_finds_wrong_and_does_not_check_links_older_than_the_book(bank, monkeypatch):
    read_bank(bank)
    (bank / "cue_drills.json").write_text('{"c1": ["gone"]}')
    drills.build(["squash"], library(monkeypatch, bank, join=False))
    monkeypatch.setattr(cl, "load_cards", lambda for_player: pytest.fail("the links are old"))

    def ask(system, text, out):
        n = text.count("--- item ")
        return out(items=[{"item": i, "answer": "same" if out is drillcheck.Sames else
                           "taught_but_wrong" if i else "taught"} for i in range(n)])

    assert drillcheck.audit(4, ask, ["tennis"]) == 0
    assert json.loads((bank / "drills_audit.json").read_text())["drill"] == {}  # only the sports asked for
    drillcheck.audit(4, ask, ["squash"])
    res = json.loads((bank / "drills_audit.json").read_text())
    assert "run link first" in res["link"]
    assert len(res["called wrong"]) == res["drill"]["from this video"].get("taught_but_wrong", 0) > 0
    assert all(w["drill"] and w["video"].startswith("Title: ") for w in res["called wrong"])


def test_the_audit_compares_drills_of_one_card_with_drills_of_two(bank, monkeypatch):
    read_bank(bank, v0={"steps": "Hop and hit"}, v1={"steps": "Hop and swing"}, v2={"steps": "Stand still"})
    fake = library(monkeypatch, bank)

    def ask(system, text, out):
        got = fake(system, text, out)
        return out(cards=[c.model_copy(update={"members": [0, 1]}) for c in got.cards]
                   ) if out is drills.DrillDrafts else got

    drills.build(["squash"], ask)
    assert len(drills.load_drills(for_player=False)) == 3

    def judge(system, text, out):
        return out(items=[{"item": i, "answer": "taught" if out is drillcheck.TaughtAnswers else "related"}
                          for i in range(text.count("--- item "))])

    drillcheck.audit(9, judge, ["squash"])
    res = json.loads((bank / "drills_audit.json").read_text())
    assert res["joined"] == {"on one card": {"related": 1}, "on two cards": {"related": 3},
                             "on two cards, most alike": {"related": 3}}
    [wrong] = res["joined but not the same"]
    assert wrong["pair"].count("Shadow swing to a stop") == 2


def test_a_joined_card_is_split_into_what_is_really_the_same(monkeypatch):
    rows = [{**drill(name=f"Drill {i}").model_dump(), "key": f"v{i}@0#0", "video": f"v{i}", "channel": f"c{i}"}
            for i in range(6)]
    first, second, alone = ({**drills.own_card(m[0]), "members": m} for m in (rows[:3], rows[3:5], rows[5:]))
    asked = []

    def ask(system, text, out):
        asked.append(text)
        say = dict(steps="s", short="s", fixes=[], feel="", equipment="", safety="", easier=[], harder=[], target=[])
        return out(cards=[drills.DrillDraft(name="A", members=[0, 1, 3], **say),  # 3 comes from the other card
                          drills.DrillDraft(name="B", members=[2, 4], **say)])  # no two drills of one card

    got = drills.split("squash", "drive", [alone, first, second], ask)
    assert sorted((c["name"], [m["key"][:2] for m in c["members"]]) for c in got) == [
        ("A", ["v0", "v1"]), ("Drill 2", ["v2"]), ("Drill 3", ["v3"]), ("Drill 4", ["v4"]), ("Drill 5", ["v5"])]
    assert len(asked) == 1 and "3 | 1 | Drill 3" in asked[0] and "Drill 5" not in asked[0]
    monkeypatch.setattr(drills, "SPLIT_CHUNK", 3)
    drills.split("squash", "drive", [first, second], lambda s, t, out: (asked.append(t), out(cards=[]))[1])
    assert len(asked) == 3  # a card is never cut in two


def card(**kw) -> dict:
    return {**dict(sport="golf", stroke="iron swing", name="Hit the tee", steps="Hit it.", short="Hit it.", feel="",
                   equipment="", safety="", easier="", harder="", target="", easier_channels=0, harder_channels=0,
                   target_channels=0, fixes=[], dose_said=[], page_ok=True), **kw}


def test_no_text_on_a_card_sounds_as_if_it_came_from_a_video():
    fine = card(steps="Film yourself with your phone. Hit into the protective screen.")
    fixed = card(steps="Clip the tee 3 times.", fixes=["Late hit", "Balls miss the channel"],
                 dose_said=[{"dose": "as in the video", "channels": 1}, {"dose": "10", "channels": 1}])
    extra = card(target="Seen on video", target_channels=2, easier="Watch the clip", easier_channels=1)
    stays = card(short="Pause videos of good players.")
    say = {"Clip the tee 3 times.": "Brush the tee 3 times.", "Balls miss the channel": "Balls miss the lane",
           "Seen on video": "Seen on your phone 5 times", "Watch the clip": "Watch the clip again"}
    asked = []

    def ask(system, text, out):
        lines = text.splitlines()
        asked.extend(lines)
        return out(items=[{"item": i, "text": say.get(x.split(" | ")[3], "")} for i, x in enumerate(lines)])

    assert drillwords.plain([fine, fixed, extra, stays], ask) == 2
    assert len(asked) == 5 and fine == card(steps=fine["steps"])
    assert fixed["steps"] == "Brush the tee 3 times." and fixed["fixes"] == ["Late hit", "Balls miss the lane"]
    assert fixed["dose_said"] == [{"dose": "10", "channels": 1}] and fixed["page_ok"]
    assert (extra["target"], extra["target_channels"]) == ("", 0)  # a number the coach did not give
    assert (extra["easier"], extra["easier_channels"], extra["page_ok"]) == ("", 0, True)  # it still said it
    assert stays["short"] == "Pause videos of good players." and not stays["page_ok"]


def test_the_book_names_a_card_by_its_plain_words(bank, monkeypatch):
    read_bank(bank, v0={"steps": "Swing and clip the tee."})
    fake = library(monkeypatch, bank, join=False)

    def ask(system, text, out):
        return out(items=[{"item": 0, "text": "Swing and brush the tee."}]) if out is drillwords.Plains else fake(
            system, text, out)

    drills.build(["squash"], ask)
    cards = drills.load_drills(for_player=False)
    [plain] = [c for c in cards if "brush the tee" in c["steps"]]
    assert plain["id"] == drills.drill_id("squash", plain["stroke"], plain)
    assert json.loads((bank / "drillbook_members.json").read_text())[plain["id"]] == ["v0@0#0"]
    assert not any(drillwords.SOURCE.search(json.dumps([c[k] for k in drillwords.MUST])) for c in cards)


def test_movement_drills_are_marked_and_reach_advice_on_moving(bank, monkeypatch):
    read_bank(bank, v0={"steps": "A"}, v1={"steps": "Lunge and get back"}, v2={"steps": "C"}, v3={"steps": "D"})
    fake = library(monkeypatch, bank, join=False)

    def ask(system, text, out):
        if out is not drills.Movings:
            return fake(system, text, out)
        n = next(i for i, x in enumerate(text.splitlines()[1:]) if "Lunge" in x)
        other = (n + 1) % 4
        return out(items=[{"item": n, "trains": ["recovery", "lunge"], "main": True}, {"item": 77, "trains": [],
                          "main": True}, {"item": other, "trains": [], "main": True}])

    drills.build(["squash"], ask)
    cards = drills.load_drills(for_player=False)
    [moving] = [c for c in cards if c["footwork"]]
    assert "Lunge" in moving["steps"] and moving["footwork"] == ["lunge", "recovery"] and moving["footwork_main"]
    assert [c["footwork_main"] for c in cards].count(False) == 3  # no movement named: not a movement drill
    assert moving["stroke"] == "movement" and "(under movement): lunge, recovery" in drills.markdown(cards)

    advice = {"id": "c1", "sport": "squash", "stroke": "movement", "fix": "Split sooner", "fault": "", "applies_to": "",
              "conditions": ""}
    monkeypatch.setattr(cl, "load_cards", lambda for_player: [advice])
    monkeypatch.setattr(cl, "families", lambda sport, rows, ask: {r["stroke"]: r["stroke"] for r in rows})
    [(_, _, _, fit)] = drills.choices(ask)
    assert [d["id"] for d in fit] == [moving["id"]]


def test_the_same_footwork_set_for_two_strokes_becomes_one_card(bank, monkeypatch):
    read_bank(bank, v0={"steps": "Lunge and get back"}, v1={"steps": "Lunge and get back", "stroke": "Boast"},
              v2={"steps": "C"}, v3={"steps": "D"})
    fake = library(monkeypatch, bank)

    def ask(system, text, out):
        lines = text.splitlines()
        if out is cl.Families:
            return out(families=[])  # forehand drive and boast stay two strokes
        if out is drills.Movings:
            return out(items=[{"item": i, "trains": ["lunge"], "main": True} for i, x in enumerate(lines[1:])
                              if "Lunge" in x or "Freeze" in x])
        return fake(system, text, out) if lines[0].endswith("Stroke: movement.") else out(cards=[])

    drills.build(["squash"], ask)
    cards = {c["stroke"]: c for c in drills.load_drills(for_player=False) if c["footwork_main"]}
    assert list(cards) == ["movement"] and cards["movement"]["support"] == {"channels": 2, "videos": 2}


def test_a_stroke_with_many_drills_leaves_room_for_the_ones_for_any_stroke(monkeypatch):
    many = [{"id": f"d{i}", "sport": "squash", "stroke": "drive", "support": {"channels": 2}} for i in range(12)]
    monkeypatch.setattr(drills, "MAX_CHOICE", 9)
    monkeypatch.setattr(drills, "_load", lambda: many + [{**d, "id": d["id"] + "g", "stroke": "general",
                                                         "support": {"channels": 1}} for d in many])
    monkeypatch.setattr(cl, "load_cards", lambda for_player: [{"id": "c", "sport": "squash", "stroke": "drive"}])
    monkeypatch.setattr(cl, "families", lambda sport, rows, ask: {r["stroke"]: r["stroke"] for r in rows})
    [(_, _, _, fit)] = drills.choices(None)
    assert [d["stroke"] for d in fit] == ["drive"] * 6 + ["general"] * 3


def test_cues_out_leaves_out_moments_already_judged(bank, monkeypatch):
    read_bank(bank)
    monkeypatch.setattr(dr, "best_judgements", lambda: {"v1_4.npz#28.5": {}, "v2_0.npz#70.0": {}})
    assert dr.cues_out() == 0
    rows = [json.loads(x) for x in (bank / "cues_text.jsonl").read_text().splitlines()]
    assert [r["key"] for r in rows] == ["v0@0", "v2@40", "v3@60"]
    assert all(r["usable"] and r["frames_show"] == "unclear" and r["source"] == "captions_only" and r["channel"]
               and r["derived_from"] == "youtube_poc" for r in rows)
    assert set(dr.CueJudgement.model_fields) <= set(rows[0])


def test_cues_out_can_run_while_videos_are_being_read_and_writes_its_file_whole(bank, monkeypatch):
    read_bank(bank)
    monkeypatch.setattr(dr, "best_judgements", dict)
    with (bank / "drills_read.jsonl").open("a") as f:
        f.write('{"video": "v9", "drills": [{"na')  # another program is half way through writing this line
    assert dr.cues_out() == 0
    before = (bank / "cues_text.jsonl").read_text()
    assert before.count("\n") == 4
    monkeypatch.setattr(dr.os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("stopped here")))
    with pytest.raises(OSError):
        dr.put(bank / "cues_text.jsonl", "half")
    assert (bank / "cues_text.jsonl").read_text() == before


def test_a_long_list_is_cut_so_that_the_same_drill_from_many_coaches_meets(bank, monkeypatch):
    kinds = ("Volley to yourself above the service line", "Drop a ball and drive it down the wall",
             "Ghost to the back corner without a ball")
    monkeypatch.setattr(cl, "GROUP_CHUNK", 4)
    seen = []

    def ask(system, text, out):
        seen.append([k for line in text.splitlines() for k in kinds if k in line][::2])
        return out(cards=[])

    rows = [{**drill(steps=f"{kinds[i % 3]}. Way {i}", name=kinds[i % 3], fault=f"fault {i}").model_dump(),
             "key": f"v{i}@0#0", "video": f"v{i}", "channel": f"c{i}"} for i in range(12)]
    cl.group("squash", "drive", rows, ask, how=drills.DRILLS)
    assert len(seen) == 3 and all(len(set(part)) == 1 for part in seen)


def test_the_drill_cache_is_its_own_file(bank, monkeypatch):
    monkeypatch.setattr(planclaude, "ask", lambda text, out, *a: (out(items=[]), USE))
    cl.Asker(cache="drills_cache.jsonl")("sys", "q", drillcheck.Choices)
    assert (bank / "drills_cache.jsonl").exists() and not (bank / "cuelibrary_cache.jsonl").exists()
