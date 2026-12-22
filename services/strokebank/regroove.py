"""Cue cards in the short form the Regroove coach page offers a coach: what is wrong, one instruction, when it applies.
Built from strokebank.cuelibrary; YouTube-derived, so no video id, link, channel name or still goes in.

    python -m strokebank.regroove make --out DIR [--sports squash tennis ...] [--per-stroke 30]   # -> DIR/<sport>.json
    python -m strokebank.regroove drills --out DIR   # fill each entry's drill from strokebank.drills (link it first)
                                                     # and write every drill to DIR/drills-<sport>.json
    python -m strokebank.regroove checked ANSWERS.json --by NAME [--out DIR]   # keep a person's answers

Only cards taught by two or more channels go in, best supported first. Claude shortens the words and names the shots;
code counts the coaches, checks every length and list, and asks again for the entries that do not fit. One more question
looks for two entries that would tell a coach opposite things, and entries that show the same fault get words that tell
them apart. Then two readings that see only the entry, as a coach
will, say whether they would tell a player that; what one calls wrong or both object to is left out. The coach who picks
an entry, and may edit it, is the person who approves its words for a player.

`coaches` is counted again against the entry's own words, because a card also holds near misses: only channels that ask
for exactly this change count, the most alike cues from outside the card are looked at too, and an entry with fewer than
two is left out. `body` names the numbers of the page's swing check that should move if the player does the cue, and
which way, so the page can say whether the body really changed; only what two readings agree on.

A person can also check the entries (docs/strokebank/regroove_checked.json, kept in git). What they called wrong never
comes back; what they approved or reworded goes out in exactly those words from then on, marked `checked`, also when a
rebuild has no card for it any more.

An id never changes and is never used twice: regroove_ids.json in the strokebank folder remembers which cues stood
behind each id, and a rebuilt card that rests mostly on the same cues keeps the id it had.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field

from strokebank import cuelibrary as cl
from strokebank.cuejudge import SPORT_ORDER
from strokebank.drillwords import SOURCE
from strokebank.planclaude import OPUS, PlanLimit
from strokebank.rows import REPO

IDS = "regroove_ids.json"
BACKING = "regroove_backing.json"
FROM = "regroove_from.json"  # entry id -> the library card it was made from
CHECKED = REPO / "docs" / "strokebank" / "regroove_checked.json"
SAID = ("fault", "shots", "side", "cue", "when")  # what a person reads and stands behind
SQUASH_SHOTS = ("straight-drive", "cross-court-drive", "drop", "boast", "lob", "volley-drive", "volley-drop", "any")
MAX = {"fault": 48, "cue": 90, "when": 90}
SHORT = {"squash": "sq", "tennis": "te", "badminton": "ba", "golf": "go", "cricket": "cr", "boxing": "bo",
         "baseball": "bb", "softball": "so", "padel": "pa"}
CHUNK = 30
NEAR = 25  # cues outside an entry's card that are looked at when its coaches are counted
TRIES = 3
DRILL_FIELDS = ("id", "name", "sport", "stroke", "footwork", "footwork_main", "short", "steps", "fixes",
                "feel", "easier", "harder", "target", "equipment", "needs", "alone_or_feed", "home_ok", "safety", "levels", "page_ok")


class Entry(BaseModel):
    card: int = Field(description="The card's number")
    keep: bool = Field(description="False if a coach could not use it: vague, about kit, tactics or fitness, or the "
                                   "shot is not on the list")
    fault: str = Field(description="What the coach sees go wrong, as a coach would say it, at most 48 characters")
    shots: list[str] = Field(description="The shots it is for")
    words: list[str] = Field(description="Other names a coach might type for those shots, lower case, at most 6")
    side: Literal["forehand", "backhand", "either"]
    cue: str = Field(description="One instruction said to the player, at most 90 characters")
    when: str = Field(description="When it applies, or when not to use it, at most 90 characters, or ''")
    tag: str = Field(description="Two or three plain words for this change, lower case, e.g. 'toss height'")


class Entries(BaseModel):
    entries: list[Entry]


class Clash(BaseModel):
    a: int
    b: int
    a_when: str = Field(description="When entry a is the right one, at most 90 characters; '' if nothing tells them "
                                    "apart")
    b_when: str = Field(description="The same for entry b")


class Clashes(BaseModel):
    clashes: list[Clash]


class Told(BaseModel):
    entry: int
    fault: str = Field(description="The fault in new words, at most 48 characters; as it is for a fixed entry")
    same_as: int = Field(description="Another entry of its group that asks for exactly the same change, else -1")


class Apart(BaseModel):
    entries: list[Told]


class Look(BaseModel):
    entry: int
    verdict: Literal["good", "wrong", "unclear"]
    why: str = Field(description="Not good: what is the matter, in one short sentence. Good: ''")


class Looks(BaseModel):
    entries: list[Look]


class Backing(BaseModel):
    entry: int
    same: list[int] = Field(description="Numbers of the coaches' lines that ask for the same change; often not all")


class Backings(BaseModel):
    entries: list[Backing]


class Moves(BaseModel):
    number: Literal["knee", "lean", "ahead", "armAway", "ready"]
    way: Literal["more", "less"]


class Body(BaseModel):
    entry: int
    moves: list[Moves] = Field(description="At most 2; empty for most entries")


class Bodies(BaseModel):
    entries: list[Body]


SYSTEM = """You write the short list a sports coach picks from on a phone after watching a player's swing. You get
cards made from what many coaches teach. For each card write one entry, using only what the card says.
fault: what the coach sees, as a coach would say it courtside: "Toss too far behind". At most 48 characters.
cue: one instruction said to the player, warm and plain, at most 90 characters. No jargon a club player would not know;
name the feeling or the position. It must be true for left-handers and right-handers, so say front foot, hitting arm,
other hand, never left or right.
when: the shot or situation the advice depends on, or when not to use it, at most 90 characters. A cue for one shot is
not general advice: if the card is only for a kick serve, the shots or this line must say so. If other coaches disagree,
say in a few words when the other way is used. '' only if it always holds for the shots listed.
shots: {shots}
side: forehand or backhand if the card is only for that side, else either.
Do not say who teaches it or how many. No numbers unless the card has them. No exclamation marks.
Answer for every card once."""
SHOTS = {"squash": "only from " + ", ".join(SQUASH_SHOTS) + ". any means every shot. A card about a serve, a return or "
                   "anything else not on this list: keep false."}
OTHER_SHOTS = 'short lower-case names a coach would type, e.g. "first serve", "7-iron", "clear"; "any" for every shot.'
CLASH_SYSTEM = """A coach picks one entry from this list after seeing a player's fault. Find pairs that would tell a
player opposite things about the same moment of the same shot. Different advice is fine; only opposite instructions
count. For each pair write for both when that one is right, from what the entries say or what the difference between the
two plainly is (another shot, grip, spin, level or situation), at most 90 characters each. If nothing tells them apart,
leave both ''. Return an empty list if there are none."""

APART_SYSTEM = """A {sport} coach picks from a list on a phone and first sees only the fault. The entries of each group
below have the same words there, so the coach cannot tell them apart. Give each entry marked free a fault of its own, in
plain words a coach would say courtside, that names what is different: what the coach sees that this entry's cue puts
right. At most 48 characters. Add nothing the entry does not say. Leave fixed entries as they are. If two entries of a
group ask for exactly the same change for the same shots, say so in same_as."""
LOOK_SYSTEM = """You are an experienced {sport} coach who works with club players. Another coach will be offered these
entries on a phone after watching a player: the shots, what is wrong, one cue for the player, and when it applies. Judge
each one as it stands.
good: you, or another good coach with a different style, could tell a player this for that fault.
wrong: it is false, it would make that fault or the shot worse, it could hurt the player, or it is for another shot.
unclear: a club player would not know what to do, or the cue has nothing to do with the fault.
Coaches differ, so a style you would not choose is still good. Answer for every entry once."""

BACKING_SYSTEM = """Each entry is a cue a coach may give a player, followed by numbered lines: what single coaches said,
in our words, with the shot and the fault. For each entry list the lines that really teach it: a player who did what
that coach says would make the same change, for a shot the entry is for. Leave out a line about the same body part that
asks for something else, one that is only near it in subject, and one for another shot. Be strict: the count is shown to
people as "taught by this many coaches". Answer for every entry once."""
BODY_SYSTEM = """Each entry is a coach's cue for {sport}. A phone filming the player from the side can read five numbers
at the moment of the hit. Say which of them must change if the player does exactly what the cue says, and which way.
knee: how much the front knee is bent. more = more bent.
lean: how far the upper body leans towards the ball. more = leaning in more, less = more upright.
ahead: how far the hitting hand is in front of the front foot at the hit. more = further in front.
armAway: how far the hitting elbow is from the body. more = further away.
ready: how long before the hit the racket hand gets up. more = up earlier.
Only when the cue itself asks for that change, at the hit (for ready: before it). Not a side effect, not a guess, and not
for a cue about another moment, the grip, the racket face, the feet's direction, the hips' turn or the follow-through.
Most entries move none of them: give an empty list. Answer for every entry once."""


def wording(text: str) -> list[str]:
    out = []
    if re.search(r"\b(left|right)[ -](hand|arm|foot|leg|knee|hip|shoulder|elbow|side|wrist)", text, re.I):
        out.append("says left or right, which is wrong for half the players")
    if re.search(r"https?:|www\.", text, re.I) or SOURCE.search(text):
        out.append("names a source")
    return out


def problems(e: Entry, sport: str) -> list[str]:
    """What code can check. An empty list means it fits."""
    out = [f"{f} is {len(getattr(e, f))} characters, at most {n}" for f, n in MAX.items() if len(getattr(e, f)) > n]
    out += [f"{f} is empty" for f in ("fault", "cue", "shots") if not getattr(e, f)]
    if sport == "squash" and (bad := [s for s in e.shots if s not in SQUASH_SHOTS]):
        out.append(f"shots not on the list: {', '.join(bad)}")
    if any(s != s.lower().strip() or len(s) > 30 for s in e.shots + e.words):
        out.append("shots and words are short and lower case")
    return out + wording(f"{e.fault} {e.cue} {e.when}")


def card_text(i: int, c: dict) -> str:
    return (f"card {i} | stroke: {c['stroke']} | do: {c['fix']} | fault: {c['fault'] or '-'} | for: {c['applies_to']} | "
            f"when: {c['conditions'] or '-'} | scope: {c['scope']} | phase: {c['phase']} | "
            f"others say: {c['disagreement'] or '-'}")


def write_entries(sport: str, cards: list[dict], ask: Callable) -> dict[int, Entry]:
    """Card number -> an entry that fits. Entries with a problem are asked for again; after TRIES they are left out."""
    system = SYSTEM.format(shots=SHOTS.get(sport, OTHER_SHOTS))

    def some(part: list[int]) -> dict[int, Entry]:
        good, todo, said = {}, list(part), ""
        for _ in range(TRIES):
            text = f"Sport: {sport}.\n" + "\n".join(card_text(i, cards[i]) for i in todo) + said
            wrong = {}
            for e in ask(system, text, Entries).entries:
                if e.card in todo and e.card not in good and e.card not in wrong:
                    if e.keep and (bad := problems(e, sport)):
                        wrong[e.card] = f"card {e.card}: {'; '.join(bad)}. You wrote: {e.fault} / {e.cue} / {e.when}"
                    else:
                        good[e.card] = e
            todo = [i for i in todo if i not in good]
            if not todo:
                break
            said = "\n\nYour last answer for these did not fit:\n" + "\n".join(wrong.get(i, f"card {i}: no answer")
                                                                              for i in todo)
        return good

    parts = cl.chunks(list(range(len(cards))), CHUNK)
    return {i: e for got in cl.together(ask, some, parts) for i, e in got.items() if e.keep}


def settle_clashes(entries: list[dict], sport: str, ask: Callable) -> list[dict]:
    """Two entries that say opposite things must be told apart by `when`, or the one fewer coaches teach goes."""
    if len(entries) < 2:
        return entries
    text = f"Sport: {sport}.\n" + "\n".join(
        f"{i} | {', '.join(e['shots'])} | {e['side']} | {e['fault']} | {e['cue']} | {e['when'] or '-'}"
        for i, e in enumerate(entries))
    out = set()
    for x in ask(CLASH_SYSTEM, text, Clashes).clashes:
        if x.a == x.b or not all(0 <= i < len(entries) for i in (x.a, x.b)) or out & {x.a, x.b}:
            continue
        if x.a_when and x.b_when and max(len(x.a_when), len(x.b_when)) <= MAX["when"]:
            entries[x.a] = {**entries[x.a], "when": x.a_when}
            entries[x.b] = {**entries[x.b], "when": x.b_when}
        else:
            out.add(max(x.a, x.b, key=lambda i: (-entries[i]["coaches"], i)))
    return [e for i, e in enumerate(entries) if i not in out]


def second_look(entries: list[dict], sport: str, ask: Callable) -> list[dict]:
    """The entries that at least one of two readings is happy with; `doubts` holds what was said against them. A
    reading that skips an entry counts as unhappy with it."""
    if not entries:
        return []
    said: list[dict[int, str]] = []
    for turn in (1, -1):  # the second reading sees them in the other order and other company
        order = list(range(len(entries)))[::turn]

        def look(part: list[int]) -> dict[int, str]:
            text = f"Sport: {sport}.\n" + "\n".join(
                f"{i} | {', '.join(entries[i]['shots'])} | {entries[i]['side']} | {entries[i]['fault']} | "
                f"{entries[i]['cue']} | {entries[i]['when'] or '-'}" for i in part)
            got = {x.entry: "" if x.verdict == "good" else f"{x.verdict}: {x.why}"
                   for x in ask(LOOK_SYSTEM.format(sport=sport), text, Looks).entries}
            return {i: got.get(i, "no answer") for i in part}

        said.append({i: v for got in cl.together(ask, look, cl.chunks(order, CHUNK)) for i, v in got.items()})
    return [{**e, "doubts": [d[i] for d in said if d[i]]} for i, e in enumerate(entries)]


def tell_apart(rows: list[dict], sport: str, fixed: set[str], ask: Callable) -> list[dict]:
    """No two entries show a coach the same fault: one gets other words, or goes if it is the same advice twice. Words a
    person approved are never touched."""
    rows = [dict(r) for r in rows]
    for _ in range(TRIES):
        by: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            by[cl.norm(r["fault"])].append(i)
        groups = [g for g in by.values() if len(g) > 1 and any(rows[i]["id"] not in fixed for i in g)]
        if not groups:
            break
        text = "\n\n".join(f"group {n}\n" + "\n".join(
            f"{i} | {'fixed' if rows[i]['id'] in fixed else 'free'} | {', '.join(rows[i]['shots'])} | {rows[i]['fault']} | "
            f"{rows[i]['cue']} | {rows[i]['when'] or '-'}" for i in g) for n, g in enumerate(groups))
        out, near = set(), {i: g for g in groups for i in g}
        for x in ask(APART_SYSTEM.format(sport=sport), text, Apart).entries:
            if x.entry not in near or rows[x.entry]["id"] in fixed or x.entry in out:
                continue
            if x.same_as in near[x.entry] and x.same_as != x.entry and x.same_as not in out:
                other = rows[x.same_as]
                out.add(x.entry if other["id"] in fixed or other["coaches"] >= rows[x.entry]["coaches"] else x.same_as)
            elif 0 < len(x.fault) <= MAX["fault"] and not wording(x.fault):
                rows[x.entry]["fault"] = x.fault
        rows = [r for i, r in enumerate(rows) if i not in out]
    return rows


def one_name(rows: list[dict]) -> list[dict]:
    """"chip" and "chip shot" are one shot: every entry uses the name most entries use, and keeps the other as a word a
    coach might type. Words a person approved stay as they are."""
    def stem(s: str) -> str:
        return re.sub(r" (shot|swing|stroke)$", "", s)

    n = Counter(s for r in rows for s in r["shots"])
    best = {stem(s): s for s, _ in sorted(n.items(), key=lambda x: (x[1], -len(x[0])))}
    out = []
    for r in rows:
        shots = r["shots"] if r["checked"] else list(dict.fromkeys(best[stem(s)] for s in r["shots"]))
        out.append({**r, "shots": shots, "words": list(dict.fromkeys(
            r["words"] + [s for s in r["shots"] if s not in shots]))})
    return out


def count_coaches(entries: list[dict], sport: str, ask: Callable) -> list[dict]:
    """Sets `coaches` to the channels that teach exactly this entry, most first."""
    if not entries:
        return []
    members = json.loads((cl.WORK / "cuelibrary_members.json").read_text())
    stroke = {c["id"]: c["stroke"] for c in cl._load("cuelibrary_all.json")["cards"]}
    of = {k: stroke[i] for i, keys in members.items() if i in stroke for k in keys}
    cues = [c for c in cl.cue_rows() if c["sport"] == sport]
    like = cl.likeness([f"{e['cue']} {e['fault']}" for e in entries] + [f"{c['cue']} {c['fault']}" for c in cues])
    near = like[:len(entries)] @ like[len(entries):].T

    def lines_for(n: int, e: dict) -> list[dict]:
        mine = set(members.get(e["from"], []))
        row = near[n].tocoo()
        order = [cues[i] for _, i in sorted(zip(-row.data, row.col))]
        same = {stroke.get(e["from"]), "general"}  # an approved cue without a card is looked for in every stroke
        more = [c for c in order if c["key"] not in mine and (not e["from"] or of.get(c["key"]) in same)]
        return [c for c in cues if c["key"] in mine] + more[:NEAR]

    looked = [lines_for(n, e) for n, e in enumerate(entries)]

    def count(part: list[int]) -> list[dict]:
        text = f"Sport: {sport}.\n\n" + "\n\n".join(
            f"entry {i} | {', '.join(e['shots'])} | {e['side']} | {e['fault']} | {e['cue']} | {e['when'] or '-'}\n"
            + "\n".join(f"  {n}: [{c['applies_to']}] {c['cue']} (fault: {c['fault'] or '-'})"
                        for n, c in enumerate(looked[i])) for i, e in ((i, entries[i]) for i in part))
        got = {b.entry: set(b.same) for b in ask(BACKING_SYSTEM, text, Backings).entries}
        same = {i: [c for n, c in enumerate(looked[i]) if n in got.get(i, ())] for i in part}
        return [{**entries[i], "coaches": len({c["channel"] or c["video"] for c in same[i]}),
                 "backing": [c["key"] for c in same[i]]} for i in part]

    parts = cl.chunks(list(range(len(entries))), 8)
    return sorted((e for part in cl.together(ask, count, parts) for e in part), key=lambda e: -e["coaches"])


def body_numbers(entries: list[dict], sport: str, ask: Callable) -> list[dict]:
    """Adds `body`: the swing check's numbers the cue should move, kept only when two readings say the same."""
    if not entries:
        return []
    said: list[dict[int, set]] = []
    for turn in (1, -1):
        def look(part: list[int]) -> dict[int, set]:
            text = f"Sport: {sport}.\n" + "\n".join(
                f"{i} | {', '.join(entries[i]['shots'])} | {entries[i]['fault']} | {entries[i]['cue']} | "
                f"{entries[i]['when'] or '-'}" for i in part)
            return {x.entry: {(m.number, m.way) for m in x.moves}
                    for x in ask(BODY_SYSTEM.format(sport=sport), text, Bodies).entries if x.entry in part}

        order = list(range(len(entries)))[::turn]
        said.append({i: v for got in cl.together(ask, look, cl.chunks(order, CHUNK)) for i, v in got.items()})
    return [{**e, "body": [{"number": n, "way": w} for n, w in sorted(said[0].get(i, set()) & said[1].get(i, set()))]}
            for i, e in enumerate(entries)]


def give_ids(sport: str, rows: list[tuple[str, str, list[str]]], known: dict[str, dict]) -> dict[str, str]:
    """rows: (library card id, tag, the cues behind it), best first -> library card id -> short id. A card keeps an old
    id when more than half of the smaller side's cues are shared. known is added to in place."""
    out: dict[str, str] = {}
    old = {i: set(k["cues"]) for i, k in known.items() if k["sport"] == sport}
    for card, _, cues in rows:
        near = [(len(set(cues) & o) / min(len(cues), len(o)), i) for i, o in old.items()
                if o and cues and i not in out.values()]
        if near and max(near)[0] > 0.5:
            out[card] = max(near)[1]
    for card, tag, cues in rows:
        if card not in out:
            base = "-".join([SHORT.get(sport, sport[:2]), *re.findall(r"[a-z0-9]+", tag.lower())[:3]])
            n = 1
            while f"{base}-{n}" in known:
                n += 1
            out[card] = f"{base}-{n}"
        known[out[card]] = {"sport": sport, "cues": sorted(set(cues) | set(known.get(out[card], {}).get("cues", [])))}
    return out


def with_answers(rows: list[dict], sport: str, members: dict, known: dict[str, dict]) -> list[dict]:
    """Gives every row its id, and what a person already checked their exact words. An answer follows its cues: when a
    rebuild gave its id to no card, the card that shares the most of its cues (at least a third) takes the id, so an
    approved cue is not shown twice and a wrong one does not come back under a new id. An approved cue that no card
    carries any more is added at the end."""
    ids = give_ids(sport, [(r["from"], r["tag"], members.get(r["from"], [])) for r in rows], known)
    person = {i: a for i, a in checked().items() if a["sport"] == sport}
    for i in person:
        cues = set(known[i]["cues"])
        near = [(len(cues & (m := set(members.get(card, [])))) / min(len(cues), len(m)), card)
                for card, now in ids.items() if now not in person and cues and members.get(card)]
        if i not in ids.values() and near and max(near)[0] >= 1 / 3:
            ids[max(near)[1]] = i
    out = [{**r, "id": ids[r["from"]], **said_by(person.get(ids[r["from"]]))} for r in rows]
    return out + [{"from": "", "tag": "", "words": [], "doubts": [], "id": i, **said_by(a)} for i, a in person.items()
                  if a["verdict"] != "wrong" and i not in ids.values()]


def said_by(answer: dict | None) -> dict:
    return {} if not answer or answer["verdict"] == "wrong" else answer["entry"]


def best_cards(sport: str, per_stroke: int) -> list[dict]:
    by: dict[str, list[dict]] = defaultdict(list)
    for c in cl.load_cards(for_player=False):
        if c["sport"] == sport and c["support"]["channels"] >= 2:
            by[c["stroke"]].append(c)
    best = [c for cs in by.values() for c in sorted(cs, key=rank)[:per_stroke]]
    return sorted(best, key=rank)


def rank(c: dict) -> tuple:
    return -c["support"]["channels"], -c["support"]["videos"], c["id"]


def make(sports: list[str], per_stroke: int, out: Path, ask: Callable) -> int:
    members = json.loads((cl.WORK / "cuelibrary_members.json").read_text())
    ids_file = cl.WORK / IDS
    known = json.loads(ids_file.read_text()) if ids_file.exists() else {}
    out.mkdir(parents=True, exist_ok=True)

    def one(sport: str) -> tuple[str, list[dict], list[dict]] | None:
        cards = best_cards(sport, per_stroke)
        try:
            got = write_entries(sport, cards, ask)
            rows = [{"from": cards[i]["id"], "tag": e.tag, "coaches": cards[i]["support"]["channels"],
                     **{f: getattr(e, f) for f in ("fault", "shots", "words", "side", "cue", "when")}}
                    for i, e in sorted(got.items())]
            seen = second_look(settle_clashes(rows, sport, ask), sport, ask)
            seen = with_answers(seen, sport, members, known)
            fixed = {i for i, a in checked().items() if a["verdict"] != "wrong"}
            seen = tell_apart(seen, sport, fixed, ask)
            return sport, cards, body_numbers(count_coaches(seen, sport, ask), sport, ask)
        except PlanLimit as exc:
            print(f"STOPPED on the plan's limit or login: {exc}. Run it again to go on.", flush=True)
            return None

    path = cl.WORK / "regroove_doubts.json"
    doubted = json.loads(path.read_text()) if path.exists() else {}
    from_file = cl.WORK / FROM
    came = json.loads(from_file.read_text()) if from_file.exists() else {}
    done = cl.together(ask, one, sports)
    for got in done:
        if not got or not got[2]:
            continue
        sport, cards, seen = got
        person, rows = checked(), []
        for r in seen:
            if (was := person.get(r["id"])) and was["verdict"] != "wrong":
                rows.append({**r, "checked": True})
            elif not was and r["coaches"] >= 2 and len(r["doubts"]) < 2 and not any(
                    d.startswith("wrong") for d in r["doubts"]):
                rows.append({**r, "checked": False})
        rows = one_name(rows)
        out_too = {r["id"] for r in seen} - {r["id"] for r in rows}
        doubted[sport] = [{"cue": r["cue"], "fault": r["fault"], "coaches": r["coaches"], "doubts": r["doubts"],
                           "left_out": r["id"] in out_too} for r in seen if r["doubts"]]
        doc = {"sport": sport, "made": date.today().isoformat(), "cards": [
            {"id": r["id"], "fault": r["fault"], "shots": r["shots"], "words": r["words"], "side": r["side"],
             "cue": r["cue"], "when": r["when"], "drill": "", "drill_id": "", "body": r["body"],
             "coaches": r["coaches"], "checked": r["checked"]} for r in rows]}
        came = {i: c for i, c in came.items() if known.get(i, {}).get("sport") != sport} | {
            r["id"]: r["from"] for r in rows if r["from"]}
        from_file.write_text(json.dumps(came, indent=0))
        file = cl.WORK / BACKING  # whose cues each entry's coaches were counted from
        before = json.loads(file.read_text()) if file.exists() else {}
        file.write_text(json.dumps({i: k for i, k in before.items() if known.get(i, {}).get("sport") != sport} | {
            r["id"]: r["backing"] for r in rows}, indent=0))
        ids_file.write_text(json.dumps(known, indent=0))
        (out / f"{sport}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        few = sum(r["coaches"] < 2 for r in seen if r["id"] in out_too)
        print(f"{sport}: {len(rows)} entries from {len(cards)} cards; {few} left out because fewer than two coaches "
              f"teach exactly that, {len(out_too) - few} after the second look or by a person, "
              f"{sum(bool(r['doubts']) for r in rows)} kept with a doubt", flush=True)
    path.write_text(json.dumps(doubted, indent=1, ensure_ascii=False))
    return 0 if all(done) else 3


def checked() -> dict[str, dict]:
    return json.loads(CHECKED.read_text()) if CHECKED.exists() else {}


def take_answers(answers: list[dict], by: str, out: Path | None = None) -> int:
    """answers: [{"id", "verdict": approved | changed | wrong, "words": the cue as approved, "entry": what was on the
    page}, ...]. A later answer for the same id replaces the earlier one. out: the files the page was made from, for
    the tags the page does not show."""
    files = [p for p in out.glob("*.json") if p.stem in SPORT_ORDER] if out else []
    tags = {c["id"]: {"words": c["words"]} for p in files for c in json.loads(p.read_text())["cards"]}
    kept, sports = checked(), {i: k["sport"] for i, k in json.loads((cl.WORK / IDS).read_text()).items()}
    for a in answers:
        if a["id"] not in sports or a["verdict"] not in ("approved", "changed", "wrong"):
            print(f"not taken, nothing saved: {a['id']} {a['verdict']}")
            return 1
        entry = {**tags.get(a["id"], {}), **{f: a["entry"][f] for f in SAID}}
        if a["verdict"] == "changed":
            entry["cue"] = str(a["words"]).strip()
        kept[a["id"]] = {"verdict": a["verdict"], "by": by, "on": date.today().isoformat(), "sport": sports[a["id"]],
                         "entry": entry}
    CHECKED.write_text(json.dumps(kept, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    n = Counter(k["verdict"] for k in kept.values())
    print(f"{len(answers)} answers from {by}; in all {n['approved'] + n['changed']} good and {n['wrong']} wrong")
    return 0


def names_a_source(drill: dict) -> bool:
    """The page's own checks stop on a drill that says video or clip."""
    said = [drill.get(f) for f in DRILL_FIELDS]
    return any(isinstance(t, str) and SOURCE.search(t) for v in said for t in (v if isinstance(v, list) else [v]))


def fill_drills(out: Path) -> int:
    """Puts the best linked drill that fits the page into each entry: one a player can do alone or with a simple feed,
    in at most 200 characters. `drill_id` points at the drill card; both stay empty when no coach's drill trains it.
    Every drill of the sport goes in drills-<sport>.json, with the entries it trains (`cues`)."""
    came = json.loads((cl.WORK / FROM).read_text())
    links = json.loads((cl.WORK / "cue_drills.json").read_text())
    drills = {d["id"]: d for f in ("drillbook_all.json", "drillbook.json") if (cl.WORK / f).exists()
              for d in json.loads((cl.WORK / f).read_text())["cards"]}
    for path in sorted(out.glob("*.json")):
        doc, sport = json.loads(path.read_text()), path.stem
        if sport not in SPORT_ORDER or not doc.get("cards"):
            continue
        trains: dict[str, list[str]] = defaultdict(list)
        for c in doc["cards"]:
            linked = [d for i in links.get(came.get(c["id"], ""), []) if (d := drills.get(i))]
            for d in linked:
                trains[d["id"]].append(c["id"])
            fit = [d for d in linked if d.get("page_ok")]
            c["drill"], c["drill_id"] = (fit[0]["short"], fit[0]["id"]) if fit else ("", "")
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        mine = sorted((d for d in drills.values() if d["sport"] == sport and not names_a_source(d)),
                      key=lambda d: (-d["support"]["channels"], -len(trains[d["id"]]), d["id"]))
        book = [{**{f: d.get(f, "") for f in DRILL_FIELDS}, "doses": [x["dose"] for x in d.get("dose_said", [])],
                 "coaches": d["support"]["channels"], "cues": trains[d["id"]], "checked": False} for d in mine]
        (out / f"drills-{sport}.json").write_text(json.dumps(
            {"sport": sport, "made": date.today().isoformat(), "drills": book}, indent=1, ensure_ascii=False) + "\n")
        print(f"{sport}: {sum(bool(c['drill']) for c in doc['cards'])} of {len(doc['cards'])} entries have a drill; "
              f"{len(book)} drills written, {sum(d['coaches'] >= 2 for d in book)} from two or more coaches")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.regroove")
    ap.add_argument("step", choices=("make", "drills", "checked"))
    ap.add_argument("answers", nargs="?", type=Path, help="checked: the answers file")
    ap.add_argument("--by", help="checked: the person who gave the answers")
    ap.add_argument("--out", type=Path, help="the folder of the files; checked: the files the page was made from")
    ap.add_argument("--sports", nargs="*", default=list(SPORT_ORDER))
    ap.add_argument("--per-stroke", type=int, default=30)
    ap.add_argument("--model", default=OPUS)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.step == "checked":
        if not (a.answers and a.by):
            ap.error("checked needs the answers file and --by NAME")
        return take_answers(json.loads(a.answers.read_text()), a.by, a.out)
    if not a.out:
        ap.error(f"{a.step} needs --out DIR")
    if a.step == "drills":
        return fill_drills(a.out)
    return make(a.sports, a.per_stroke, a.out, cl.Asker(a.model, a.effort, a.workers))


if __name__ == "__main__":
    raise SystemExit(main())
