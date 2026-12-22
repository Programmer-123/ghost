"""Blind checks of the drill library (strokebank.drills audit). Claude is the judge here too, so they show where the
library is weak; they do not replace a person reading it.

* taught: is a drill in the captions it came from? Half the time it is shown captions from another video.
* joined: are two drills on one card the same exercise? Mixed with pairs from two cards.
* link: does the drill linked to a cue train that fix better than a random drill for the same stroke?
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from typing import Callable, Literal

from pydantic import BaseModel

from strokebank import cuelibrary as cl
from strokebank.cuelibrary import likeness
from strokebank.drillread import EXTRAS, lines_in, put, videos
from strokebank.drills import choices, drill_rows, load_drills, own_card, say_cue, say_drill
from strokebank.youtube import WORK


class Taught(BaseModel):
    item: int
    answer: Literal["taught", "taught_but_wrong", "not_there"]


class TaughtAnswers(BaseModel):
    items: list[Taught]


class Choice(BaseModel):
    item: int
    answer: Literal["A", "B", "both", "neither"]


class Choices(BaseModel):
    items: list[Choice]


class Same(BaseModel):
    item: int
    answer: Literal["same", "related", "different"]


class Sames(BaseModel):
    items: list[Same]


TAUGHT_SYSTEM = """Each item is a stretch of captions from a coaching video and a description of a drill. Say if the
coach teaches that drill in that stretch.
taught: they teach this exercise there, and everything in the description is in their words
taught_but_wrong: they teach this exercise there, but the description has something they did not say, or wrong
not_there: they do not teach this exercise there. The same stroke or a similar aim is not enough.
The captions are made by a machine and mishear words. Judge only from them and the title."""
CHOICE_SYSTEM = """A player has one fault to fix. For each item say which drill trains that change better: A, B, both
equally, or neither. Go by what the player has to do in the drill, not by how well it is described."""
SAME_SYSTEM = """Each item is a pair of practice drills for the same sport. For each pair say:
same: the same exercise for the same purpose. The player sets up the same way and does the same thing. Another distance,
count, target, feed or piece of kit that does the same job makes no difference
related: another exercise for the same purpose, or the same exercise used to teach something else
different: neither
Judge only from the words."""


def audit(n: int, ask: Callable, sports: list[str], seed: int = 0) -> int:
    """Three blind checks. Claude is not told which items are real, or that some are not. The drills it finds wrong are
    listed in drills_audit.json."""
    rng, vs = random.Random(seed), videos()
    rows = [d for d in drill_rows() if d["video"] in vs and d["sport"] in sports]
    items = []
    for i, d in enumerate(rng.sample(rows, min(n, len(rows)))):
        src = d
        if i % 2:  # the same words of a coach, with a drill from someone else's video, for the same stroke if possible
            other = [r for r in rows if r["sport"] == d["sport"] and r["video"] != d["video"]]
            other = [r for r in other if cl.norm(r["stroke"]) == cl.norm(d["stroke"])] or other
            if not other:
                continue
            d = rng.choice(other)
        v = vs[src["video"]]  # the title and a wide stretch: a coach often says "backhand" once, minutes before
        near = " ".join(x for t, x in lines_in(v) if src["t"] - 400 <= t <= src["t"] + 400)
        more = " ".join(f"{k.capitalize()}: {d[k]}" for k in EXTRAS if d[k])
        items.append(("from this video" if d is src else "from another video",
                      f"Title: {v['title']}\nCaptions: {near}\nDrill: {say_drill(own_card(d))} {more}"))
    said = asked(items, 4, TAUGHT_SYSTEM, TaughtAnswers, ask)
    res = {"sports": sports, "drill": tally(said),
           "called wrong": [{"answer": a, "video": x.split("\n")[0], "drill": x.split("\nDrill: ")[-1]}
                            for kind, x, a in said if kind == "from this video" and a != "taught"]}
    joined = asked(pairs_of(rows, n, rng), 20, SAME_SYSTEM, Sames, ask)
    res |= {"joined": tally(joined), "joined but not the same": [
        {"answer": a, "pair": x} for kind, x, a in joined if kind == "on one card" and a != "same"]}
    path, pairs, there = WORK / "cue_drills.json", [], {d["id"] for d in load_drills(for_player=False)}
    links = json.loads(path.read_text()) if path.exists() else {}
    links = {c: ds for c, ds in links.items() if there.issuperset(ds)}  # else the drills were built again since
    for _, _, cues, ds in choices(ask, sports) if links else []:
        by = {d["id"]: d for d in ds}
        pairs += [(c, by[ok[0]], [d for d in ds if d["id"] not in ok]) for c in cues
                  if (ok := links.get(c["id"])) and ok[0] in by]
    items = []
    for c, best, others in rng.sample(pairs, min(n, len(pairs))):
        if others:
            ab = [best, rng.choice(others)]
            first = rng.random() < 0.5
            items.append(("linked is A" if first else "linked is B",
                          f"Sport: {c['sport']}. Fix: {say_cue(c)}\nA: {say_drill(ab[not first])}\n"
                          f"B: {say_drill(ab[first])}"))
    got = tally(asked(items, 10, CHOICE_SYSTEM, Choices, ask))
    a, b = got.get("linked is A", {}), got.get("linked is B", {})
    res["link"] = {"linked wins": a.get("A", 0) + b.get("B", 0), "random wins": a.get("B", 0) + b.get("A", 0),
                   **{k: a.get(k, 0) + b.get(k, 0) for k in ("both", "neither")}}
    if not pairs:
        res["link"] = "not checked: the drills were built after the links, so run link first"
    put(WORK / "drills_audit.json", json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


def pairs_of(rows: list[dict], n: int, rng: random.Random) -> list[tuple[str, str]]:
    """Up to n pairs of each kind: two drills on one card (one pair a card, from two channels if it has them), drills of
    two cards for the same stroke, and of the two cards worded most alike, which is where a missed match would be."""
    path = WORK / "drillbook_members.json"
    by, members = {d["key"]: d for d in rows}, json.loads(path.read_text()) if path.exists() else {}
    cards = [(c, m) for c in load_drills(for_player=False) if (m := [by[k] for k in members[c["id"]] if k in by])]
    rng.shuffle(cards)
    kinds: dict[str, list[tuple]] = {"on one card": [], "on two cards": [], "on two cards, most alike": []}
    for c, m in cards:
        two = [(a, b) for i, a in enumerate(m) for b in m[i + 1:]]
        two = [(a, b) for a, b in two if a["channel"] != b["channel"]] or two
        kinds["on one card"] += [(c, *rng.choice(two))] if two else []
    where = defaultdict(list)
    for c, m in cards:
        where[(c["sport"], c["stroke"])].append((c, m))
    for cs in where.values():
        if len(cs) < 2:
            continue
        v = likeness([f"{c['name']} {c['steps']}" for c, _ in cs])
        near = (v @ v.T).toarray()
        for i, (c, m) in enumerate(cs):
            near[i, i] = -1
            other = rng.choice([k for k in range(len(cs)) if k != i])
            for kind, k in (("on two cards", other), ("on two cards, most alike", int(near[i].argmax()))):
                kinds[kind].append((c, rng.choice(m), rng.choice(cs[k][1])))
    return [(kind, f"Sport: {c['sport']}. Stroke: {c['stroke']}.\nA: {say_drill(own_card(a))}\n"
                   f"B: {say_drill(own_card(b))}")
            for kind, ps in kinds.items() for c, a, b in rng.sample(ps, min(n, len(ps)))]


def asked(items: list[tuple[str, str]], size: int, system: str, out: type[BaseModel], ask: Callable) -> list[tuple]:
    """(what the item really is, its text, the answer), asked in shuffled groups."""
    random.Random(1).shuffle(items)

    def one(part: list) -> list:
        text = "\n\n".join(f"--- item {i} ---\n{x}" for i, (_, x) in enumerate(part))
        first = {a.item: a.answer for a in reversed(ask(system, text, out).items)}
        return [(kind, x, first[i]) for i, (kind, x) in enumerate(part) if i in first]

    return [a for part in cl.together(ask, one, cl.chunks(items, size)) for a in part] if items else []


def tally(said: list[tuple]) -> dict[str, dict]:
    """{what the item really is: {answer: how often}}"""
    got: dict[str, Counter] = defaultdict(Counter)
    for kind, _, answer in said:
        got[kind][answer] += 1
    return {k: dict(v) for k, v in got.items()}
