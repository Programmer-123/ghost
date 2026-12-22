"""Which miss a cue is for: only what the coaches' own words say."""

from __future__ import annotations

import json

import pytest

from strokebank import cuelibrary as cl
from strokebank import drillread
from strokebank import misses as ms
from strokebank.planclaude import PlanLimit

SAID = {"v1": "that is why your serve goes long every time", "v2": "Your toss is behind you, so it FLIES long.",
        "v3": "keep the arm loose and enjoy it", "v4": "and then the ball goes in the net", "v5": "take a wide stance here"}


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(cl, "WORK", tmp_path)
    cues = [{"key": f"{v}_0.npz#30.5" if v == "v1" else f"{v}@30+", "video": v, "channel": c}
            for v, c in (("v1", "A"), ("v2", "B"), ("v3", "C"), ("v4", "D"), ("v5", "E"))]
    monkeypatch.setattr(cl, "cue_rows", lambda: cues)
    monkeypatch.setattr(drillread, "videos", lambda: {v: {"id": v} for v in SAID})
    monkeypatch.setattr(drillread, "lines_in", lambda v: [
        (0, "out of reach, long before the cue"), (31, SAID[v["id"]]), (200, "wide, much later")])
    (tmp_path / ms.BACKING).write_text(json.dumps({"te-toss-1": [c["key"] for c in cues], "te-grip-1": ["gone@1"]}))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "tennis.json").write_text(json.dumps({"sport": "tennis", "cards": [
        {"id": i, "shots": ["serve"], "fault": "Toss too far behind", "cue": "Toss in front."}
        for i in ("te-toss-1", "te-grip-1")]}))
    return tmp_path


def test_a_miss_counts_only_when_the_words_are_there_and_name_it(page, monkeypatch):
    texts = []

    def ask(system, text, out):
        texts.append(text)
        rows = [line.strip() for line in text.splitlines() if line.strip().startswith("passage")]
        assert not any("v3" in r or "enjoy" in r or "much later" in r or "out of reach" in r for r in rows)
        n = {r.split(": ", 1)[1]: int(r.split(":")[0].split()[1]) for r in rows}
        long, flies, net, wide = (n[SAID[v]] for v in ("v1", "v2", "v4", "v5"))
        return out(said=[
            ms.Said(passage=long, miss="long", words="serve goes long"),
            ms.Said(passage=flies, miss="long", words="so it flies long"),
            ms.Said(passage=net, miss="net", words="goes in the net"),
            ms.Said(passage=net, miss="double", words="goes in the net"),  # the words do not say so
            ms.Said(passage=wide, miss="wide", words="it goes wide"),  # not in the passage
            ms.Said(passage=wide, miss="slice", words="a wide stance"),  # golf
            ms.Said(passage=99, miss="long", words="serve goes long")])

    monkeypatch.setattr(ms.cl, "Asker", lambda *a: ask)
    assert ms.main(["fill", "--out", str(page / "out"), "--sports", "tennis"]) == 0
    toss, grip = json.loads((page / "out" / "tennis.json").read_text())["cards"]
    assert toss["miss"] == ["long"] and toss["miss_coaches"] == {"long": 2, "net": 1}
    assert grip["miss"] == [] and grip["miss_coaches"] == {}
    assert len(texts) == 1 and "te-toss-1" not in texts[0]
    page_text = (page / "out" / "tennis.json").read_text()
    assert "goes long" not in page_text and "v1" not in page_text  # a coach's words stay out of the page's file

    seen = []

    def judge(system, text, out):
        claims = text.split("\n\n")
        seen.extend(claims)
        return out(claims=[ms.Verdict(claim=int(c.split()[1]), says_so="past the baseline" in c.split("\n")[0])
                           for c in claims])

    monkeypatch.setattr(ms.cl, "Asker", lambda *a: judge)
    assert ms.main(["audit", "--out", str(page / "out"), "--sports", "tennis"]) == 0
    assert len(seen) == 6 and sum("past the baseline" in s for s in seen) in (2, 3)


def test_the_plans_limit_leaves_the_page_as_it_was(page, monkeypatch):
    def ask(*_):
        raise PlanLimit("weekly limit")

    monkeypatch.setattr(ms.cl, "Asker", lambda *a: ask)
    before = (page / "out" / "tennis.json").read_text()
    assert ms.main(["fill", "--out", str(page / "out"), "--sports", "tennis"]) == 3
    assert (page / "out" / "tennis.json").read_text() == before
