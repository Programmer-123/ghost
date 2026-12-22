"""Cue map: puts what coaches say (the cue library) next to what Ghost can measure (its sport packs).

For every sport that has a pack:

* every card: the pack fault it is about, else the measures that would show it and which way they move, else nothing;
* every pack fault: how many separate channels back it, the best-backed wordings, and whether coaches disagree. That is
  what a person needs to replace a LORE cue with one that has real backing;
* the to-do list: what most coaches talk about that Ghost has no stroke, no measure or no fault for.

Claude (Opus, on the signed-in plan) only says which ids belong together, from the words. The rest is code:

* a stroke's question holds only that stroke's faults and measures, and only cards for that stroke or for the whole
  sport. An answer with an id that was not in the question is thrown away;
* every question is asked twice, with the cards in another order and in other company. A match counts only when both
  readings gave it, because a wrong match is worse than none. What only one reading said is kept for a person to settle;
* channels are counted from the clips behind the cards, so a channel behind several cards counts once.

    python -m strokebank.cuemap build [--sports squash tennis ...]     answers are cached: run it again to go on
    python -m strokebank.cuemap show [--sport squash]

cuemap.json and CUEMAP.md are git-ignored and hold no video ids, links, channel names or stills. They are for planning
Ghost. Nothing here may reach a player: cuelibrary.load_cards(for_player=True) stays the only way to a player's screen.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from typing import Callable, Literal

from pydantic import BaseModel, Field

from strokebank.cuejudge import SPORT_ORDER, key_of
from strokebank.cuelibrary import Asker, chunks, load_cards
from strokebank.planclaude import OPUS, PlanLimit
from strokebank.rows import REPO
from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl

SCHEMA = "cue-map-v1"  # raise it when a field changes: sports from an older map are then left out, not mixed in
MAP_LABEL = ("MATCHED BY CLAUDE, NOT CHECKED BY A PERSON. The cards are candidates from YouTube coaches that no person "
             "has approved: for planning Ghost, never to show or quote to a player")
CHUNK = 40
TOP = 30  # rows per list in CUEMAP.md; cuemap.json has them all
# Which stroke a pack item is for, where the pack says so only in words. is_for has the rule for all the others.
ONLY = {
    "tennis_serve": {"late_fh": ("fh_drive",), "bh_flexed_wrist": ("bh_one_hand",), "wrist_angle_bh": ("bh_one_hand",),
                     "serve_landing": ("serve",)},
    "boxing": {"rear_hand_height": ("jab",), "lead_hand_height": ("cross",),
               "trunk_rot_before_peak": ("jab", "cross")},
    "cricket_batting": {"pull_outside_line": ("shot_selection",), "hard_hands_defence": ("shot_selection",),
                        "premeditation": ("front_foot_drive", "shot_selection")},
}


# ---------------------------------------------------------------- what Claude answers
class StrokeFit(BaseModel):
    name: int
    strokes: list[int] = Field(description="Ids of the Ghost strokes it goes with, [] if none")


class StrokeFits(BaseModel):
    names: list[StrokeFit]


class Move(BaseModel):
    measure: str = Field(description="Id of a measure on the list")
    direction: Literal["up", "down", "own_best", "unclear"] = Field(
        description="How its number moves when the player follows the card: up, down, own_best if the card asks for "
                    "the same thing every time, unclear if the card or the measure does not say which way")


class Match(BaseModel):
    card: int
    fault: str = Field(description="Id of the Ghost fault the card is about, or ''")
    side: Literal["fixes", "opposes", ""] = Field(
        description="fixes: following the card corrects that fault. opposes: the card asks for what the fault calls "
                    "wrong. '' if there is no fault")
    measures: list[Move] = Field(description="The measures that would show the card was followed, [] if none")
    movement: bool = Field(
        description="True if the card asks for a movement or a position that a camera or a wrist sensor could see. "
                    "False if it is only about where to look, a feeling, an image, breathing, tactics or shot choice")


class Matches(BaseModel):
    cards: list[Match]


STROKE_SYSTEM = """Ghost is an app that films a few strokes of each sport. You get the strokes it films and the stroke
names used in a library of coaching cards. For each name say which Ghost strokes it goes with.
It goes with a stroke when it is that stroke, another word for it, one kind of it (a cover drive is a
front-foot drive) or a variant the list gives for it.
A different stroke goes with none, however alike the coaching is: a forehand is not a serve, a drop is not a drive, a
chip or a driver swing is not an iron swing, a two-handed backhand is not a one-handed one.
A name that is not one stroke (general, grip, footwork, guard) goes with each Ghost stroke it is plainly part of.
In doubt, none. Answer every name once."""

MATCH_SYSTEM = """Ghost is an app that films one stroke and measures it. You get what it can measure in that stroke, the
faults it knows, and cards with coaches' advice. For each card say which fault it is about and which measures would
show that the player followed it. A wrong match does harm and a missing one does not, so in doubt leave it out.

A card is about a fault only when it is about the same mistake: fixing one is fixing the other. The same body part, the
same moment or the same bad result is not enough. If the card asks for the very thing the fault calls wrong, name the
fault with side opposes.

A measure shows a card only when it reads the very thing the card asks to change, at the moment the card means. Leave
out what would only change as a result: nearly all good advice helps balance, timing, ball speed and landing, so name
those only when the card itself asks for them. When you name a fault, still judge the measures from the card's words.

Most cards match nothing, and that is a useful answer. Give no fault and no measures when the card is about:
- where to look, a feeling, an image to copy, a drill, tactics or shot choice, unless it names a change Ghost reads
- the grip or the set-up, unless a fault or a measure is about exactly that
- another stroke, or a shot or situation where this stroke's measures would mean something else.
Use only ids from the lists. Answer every card once."""


# ---------------------------------------------------------------- the packs
def packs() -> dict[str, list[dict]]:
    """Ghost's version 2 packs by sport, read as plain files: strike's test_engine_isolation lists this module as a
    reader, and fails if it imports anything from there."""
    out: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((REPO / "services" / "strike" / "packs_v2").glob("*.json")):
        d = json.loads(p.read_text())
        out[d["sport"]].append(d)
    return dict(out)


def is_for(pack: dict, stroke: dict, item: dict) -> bool:
    """Is this measure or fault about this stroke? A measure is when the stroke has the moments it is read at. A fault
    is when all its measures are and the pack was built for this stroke first (an open face is no fault on a serve)."""
    if only := ONLY.get(pack["pack"], {}).get(item["id"]):
        return stroke["id"] in only
    if "event" not in item:
        return stroke["build_first"] and all(is_for(pack, stroke, m) for m in pack["measures"]
                                             if m["id"] in item["measures"])
    known = {e for s in pack["skills"] for e in s["events"]}
    return all(e in stroke["events"] for e in item["event"].split("->") if e in known)


def strokes_of(sport_packs: list[dict]) -> list[dict]:
    """The strokes Ghost has in one sport, each with its own faults and measures. A stroke in two packs belongs to the
    one that builds it first. Counts for the load ledger are not measures of technique."""
    best: dict[str, tuple[dict, dict]] = {}
    for p in sport_packs:
        for s in p["skills"]:
            if s["id"] not in best or (s["build_first"] and not best[s["id"]][1]["build_first"]):
                best[s["id"]] = (p, s)
    shots = {p["pack"]: [c for i in p["style_inputs"] if i["id"] == "shot" for c in i["choices"]] for p in sport_packs}
    return [{"pack": p["pack"], "sport": p["sport"], "id": s["id"], "name": s["name"], "events": s["events"],
             "variants": [c for c in shots[p["pack"]] if s["id"] not in shots[p["pack"]] and c not in best],
             "measures": {m["id"]: m for m in p["measures"] if m["label"] != "COUNT" and is_for(p, s, m)},
             "faults": {f["id"]: f for f in p["faults"] if is_for(p, s, f)}} for p, s in best.values()]


# ---------------------------------------------------------------- asking, twice
def fit_strokes(sport: str, cards: list[dict], strokes: list[dict], ask: Callable) -> dict[str, list[int] | None]:
    """Each stroke name in the library -> the Ghost strokes both readings put it with; None when they disagree."""
    said: dict[str, list[str]] = defaultdict(list)
    for c in cards:
        if c["applies_to"] not in said[c["stroke"]] and len(said[c["stroke"]]) < 3:
            said[c["stroke"]].append(c["applies_to"])
    readings = []
    for reading in (1, 2):
        names = sorted(said, reverse=reading == 2)
        lines = [f"Sport: {sport}. Reading {reading}.", "Strokes Ghost films (id | stroke | moments | variants):"]
        lines += [f"{i} | {s['name']} | {', '.join(s['events'])} | {', '.join(s['variants'])}"
                  for i, s in enumerate(strokes)]
        lines += ["Names (id | name | used for, among others):"]
        lines += [f"{i} | {n} | {'; '.join(said[n])}" for i, n in enumerate(names)]
        got: dict[str, set[int]] = {}
        for f in ask(STROKE_SYSTEM, "\n".join(lines), StrokeFits).names:
            if 0 <= f.name < len(names):
                got.setdefault(names[f.name], {i for i in f.strokes if 0 <= i < len(strokes)})
        readings.append(got)
    out: dict[str, list[int] | None] = {}
    for n in said:
        a, b = (r.get(n) for r in readings)
        out[n] = None if a is None or b is None or (a != b and not a & b) else sorted(a & b)
    return out


def checked(m: Match, stroke: dict) -> dict | None:
    """The answer as plain ids, or None if it names something this stroke does not have. One made-up id spoils the
    whole answer: what is left of it would read as 'Ghost cannot measure this'."""
    moves = {x.measure: x.direction for x in m.measures}
    if (m.fault and (m.fault not in stroke["faults"] or not m.side)) or len(moves) < len(m.measures) \
            or any(k not in stroke["measures"] for k in moves):
        return None
    return {"fault": m.fault, "side": m.side if m.fault else "", "moves": moves, "movement": m.movement}


def read(stroke: dict, cards: list[dict], reading: int, ask: Callable) -> tuple[dict[str, dict], int]:
    """One reading of all cards against one stroke: card id -> answer, and how many answers were thrown away. A card
    with no good answer is asked once more, and is then left out."""
    order = sorted(cards, key=lambda c: hashlib.sha256(f"{reading} {c['id']}".encode()).hexdigest())
    turn = -1 if reading == 2 else 1  # the lists are turned round too, so no id wins by being first
    about = [f"Sport: {stroke['sport']}. Stroke: {stroke['name']}. Moments in order: {', '.join(stroke['events'])}.",
             "Measures (id | unit | moment | how it is read):"]
    about += [f"{m['id']} | {m['unit']} | {m['event']} | {m.get('how', '')}"
              for m in stroke["measures"].values()][::turn]
    about += ["Faults (id | what is wrong | what comes of it | Ghost's own cue | measures):"]
    about += [f"{f['id']} | {f['direction']} | {f['symptom']} | {f['cue']} | {', '.join(f['measures']) or 'none yet'}"
              for f in stroke["faults"].values()][::turn]
    out: dict[str, dict] = {}
    refused = 0
    for part in chunks(order, CHUNK) if order else []:
        for again in ("", " Asked again: these had no answer, or one with an id that is not on the lists."):
            todo = [c for c in part if c["id"] not in out]
            if not todo:
                break
            lines = [f"Reading {reading}.{again}", *about,
                     "Cards (id | what to do | mistake | scope | stroke | applies to | when | phase | body part):"]
            lines += [f"{i} | {c['fix']} | {c['fault']} | {c['scope']} | {c['stroke']} | {c['applies_to']} | "
                      f"{c['conditions']} | {c['phase']} | {c['body_part']}" for i, c in enumerate(todo)]
            seen: set[int] = set()
            for m in ask(MATCH_SYSTEM, "\n".join(lines), Matches).cards:
                if 0 <= m.card < len(todo) and m.card not in seen:  # a card is answered once: the first answer counts
                    seen.add(m.card)
                    good = checked(m, stroke)
                    refused += good is None
                    if good:
                        out[todo[m.card]["id"]] = good
    return out, refused


def agree(a: dict | None, b: dict | None) -> dict:
    """What both readings say. 'none' (Ghost cannot measure it) also needs both; anything else is 'unsure'."""
    if a is None or b is None:
        return {"verdict": "unsure", "fault": "", "side": "", "moves": {}, "one_reading_only": [], "same": False,
                "fault_settled": False, "movement": True}
    both = (a["fault"], a["side"]) == (b["fault"], b["side"])
    x, y = a["moves"], b["moves"]
    # the same measure, but one reading cannot tell which way it moves: keep the measure and leave the way open
    moves = {m: x[m] if x[m] == y[m] else "unclear" for m in sorted(x.keys() & y.keys())
             if x[m] == y[m] or "unclear" in (x[m], y[m])}
    odd = [f"{r['fault']} ({r['side']})" for r in (a, b) if r["fault"] and not both]
    odd += [f"{m} ({d})" for m, d in sorted((x.items() | y.items()) - (x.items() & y.items()) - moves.items())]
    fault = a["fault"] if both else ""
    return {"verdict": "fault" if fault else "measure" if moves else "unsure" if odd else "none", "fault": fault,
            "side": a["side"] if fault else "", "moves": moves, "one_reading_only": odd, "same": not odd,
            "fault_settled": both, "movement": a["movement"] or b["movement"]}


# ---------------------------------------------------------------- what code counts
def channel_sets(cards: list[dict]) -> dict[str, set[str]]:
    """Card id -> the channels behind it. They stay in memory: only how many there are is written down."""
    path = WORK / "cuelibrary_members.json"
    members = json.loads(path.read_text()) if path.exists() else {}
    who = {key_of(r): r.get("channel") or r["video"] for r in _read_jsonl(WORK / "labels.jsonl")}
    who |= {r["key"]: r.get("channel") or r["video"] for r in _read_jsonl(WORK / "cues_text.jsonl")}  # no clip behind
    return {c["id"]: {who[k] for k in members.get(c["id"], []) if k in who} for c in cards}


def count(cards: list[dict], channels: dict[str, set[str]]) -> int:
    return len(set().union(*(channels[c["id"]] for c in cards)))


def fault_rows(rows: list[dict], sport_packs: list[dict], strokes: list[dict],
               channels: dict[str, set[str]]) -> list[dict]:
    """Who backs each pack fault. A card asking for what the fault calls wrong is counted against it, never for it."""

    def most_said(cs: list[dict]) -> list[dict]:  # rows come sorted, so the best-backed wording is first
        return [{"card": c["id"], "fix": c["fix"], "channels": c["channels"],
                 "only_for": c["applies_to"] if c["scope"] == "shot_specific" else ""} for c in cs]

    out = []
    for p in sport_packs:
        for f in p["faults"]:
            hits = [(r, m) for r in rows for m in r["ghost"] if (m["pack"], m["fault"]) == (p["pack"], f["id"])]
            back, against = (list({r["id"]: r for r, m in hits if m["side"] == side}.values())
                             for side in ("fixes", "opposes"))
            ways = {(x["id"], x["direction"]) for _, m in hits if m["side"] == "fixes" for x in m["measures"]}
            out.append({
                "pack": p["pack"], "fault": f["id"], "direction": f["direction"], "measures": f["measures"],
                "pack_cue": f["cue"], "pack_cue_status": f["cue_status"], "signed_off_by": f["signed_off_by"],
                "asked": any(s["pack"] == p["pack"] and f["id"] in s["faults"] for s in strokes),
                "channels": count(back, channels), "best": most_said(back),
                "channels_against": count(against, channels), "against": most_said(against),
                "disagreement": [r["disagreement"] for r in back if r["disagreement"]],
                "coaches_disagree": bool(against) or any(r["disagreement"] for r in back)
                or any((m, "down") in ways for m, d in ways if d == "up")})
    return sorted(out, key=lambda f: (-f["channels"], f["pack"], f["fault"]))


def gap_rows(rows: list[dict], faults: list[dict], channels: dict[str, set[str]]) -> list[dict]:
    """What coaches talk about that Ghost has no stroke, no measure or no fault for, most channels first."""
    out = [{"needs": "measure", "what": f"{f['fault']}: {f['direction']}", "in_pack_as_fault": True,
            "channels": f["channels"], "cards": [b["card"] for b in f["best"]]}
           for f in faults if f["best"] and not f["measures"]]
    for name in sorted({r["stroke"] for r in rows if r["verdict"] == "no_stroke"}):
        cs = [r for r in rows if r["stroke"] == name and r["verdict"] == "no_stroke"]
        out.append({"needs": "stroke", "what": name, "channels": count(cs, channels), "cards": [r["id"] for r in cs]})
    for r in rows:
        if r["verdict"] == "none" or (r["verdict"] == "measure" and all(m["fault_settled"] for m in r["ghost"])):
            out.append({"needs": "measure" if r["verdict"] == "none" else "fault", "what": r["fix"],
                        "stroke": r["stroke"], "channels": r["channels"], "cards": [r["id"]],
                        "measures": sorted({x["id"] for m in r["ghost"] for x in m["measures"]}),
                        "movement": any(m["movement"] for m in r["ghost"])})
    return sorted(out, key=lambda g: (-g["channels"], g["what"]))


def map_sport(sport: str, cards: list[dict], sport_packs: list[dict], channels: dict[str, set[str]],
              ask: Callable) -> dict:
    strokes = strokes_of(sport_packs)
    fit = fit_strokes(sport, cards, strokes, ask)
    found: dict[str, list[dict]] = {c["id"]: [] for c in cards}
    tally: Counter = Counter()
    for i, s in enumerate(strokes):
        mine = [c for c in cards if c["scope"] == "sport_general" or i in (fit[c["stroke"]] or [])]
        (a, ra), (b, rb) = (read(s, mine, r, ask) for r in (1, 2))
        for c in mine:
            x, y = a.get(c["id"]), b.get(c["id"])
            got = agree(x, y)
            tally.update(asked=1, same_answer=int(got.pop("same")),
                         matches_named=int(any(r and (r["fault"] or r["moves"]) for r in (x, y))),
                         matches_kept=int(got["verdict"] in ("fault", "measure")))
            moves = [{"id": m, "direction": d, "kit": s["measures"][m]["kit"]} for m, d in got.pop("moves").items()]
            found[c["id"]].append({"pack": s["pack"], "stroke": s["id"], **got, "measures": moves})
        tally.update(refused=ra + rb)
        print(f"{sport}/{s['name']}: {len(mine)} cards read twice", flush=True)

    rows = []
    for c in cards:
        said = {m["verdict"] for m in found[c["id"]]}
        verdict = next((v for v in ("fault", "measure", "unsure", "none") if v in said),
                       "unsure" if fit[c["stroke"]] is None else "no_stroke")
        rows.append({**{k: c[k] for k in ("id", "stroke", "fix", "scope", "applies_to", "disagreement", "status")},
                     "channels": count([c], channels), "verdict": verdict, "ghost": found[c["id"]]})
    rows.sort(key=lambda r: (-r["channels"], r["id"]))
    faults, verdicts = fault_rows(rows, sport_packs, strokes, channels), Counter(r["verdict"] for r in rows)
    return {"packs": [p["pack"] for p in sport_packs],
            "stats": {"cards": len(rows),
                      **{v: verdicts[v] for v in ("fault", "measure", "none", "no_stroke", "unsure")},
                      **{k: tally[k] for k in ("asked", "same_answer", "matches_named", "matches_kept", "refused")}},
            "stroke_names": {n: None if fit[n] is None else [strokes[i]["id"] for i in fit[n]] for n in sorted(fit)},
            "left_to_the_player": sorted({r["id"] for p in sport_packs for r in p["rules"]
                                          if r["kind"] == "style" and not r.get("when")}),
            "faults": faults, "gaps": gap_rows(rows, faults, channels), "cards": rows}


# ---------------------------------------------------------------- steps
def _load() -> dict:
    p = WORK / "cuemap.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    return d if d.get("schema") == SCHEMA else {}


def build(sports: list[str], ask: Callable) -> int:
    cards, have, stopped = load_cards(for_player=False), packs(), ""
    channels = channel_sets(cards)
    lost = [i for i, who in channels.items() if not who]
    if not cards or lost:
        print(f"{len(lost)} of {len(cards)} cards cannot be traced to a channel. Build the cue library first.")
        return 1
    old = _load()
    doc = {"schema": SCHEMA, "label": MAP_LABEL, "data_label": LABEL, **PROVENANCE,
           "sports": old.get("sports", {}), "no_pack": old.get("no_pack", {})}
    try:
        for sport in sports:
            mine = [c for c in cards if c["sport"] == sport]
            if mine and sport not in have:
                doc["no_pack"][sport] = {"cards": len(mine), "channels": count(mine, channels)}
            elif mine:  # a sport goes in whole or not at all
                doc["sports"][sport] = map_sport(sport, mine, have[sport], channels, ask)
            (WORK / "cuemap.json").write_text(json.dumps(doc, indent=1))
            (WORK / "CUEMAP.md").write_text(markdown(doc))
    except PlanLimit as exc:
        stopped = f"STOPPED on the plan's limit or login: {exc}. Finished sports are saved; run it again to go on."
    if isinstance(ask, Asker):
        print(f"{ask.asked} questions to {ask.model}, {ask.tokens['in']:,} tokens in, {ask.tokens['out']:,} out")
    print(stopped or summary(doc), flush=True)
    return 3 if stopped else 0


def _n(n: int, what: str) -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def summary(doc: dict) -> str:
    out = []
    for sport, d in doc["sports"].items():
        s = d["stats"]
        out.append(f"{sport}, {_n(s['cards'], 'card')}: {s['fault']} about a pack fault, {s['measure']} shown by "
                   f"a measure only, {s['none']} Ghost cannot measure, {s['no_stroke']} for a stroke Ghost does not "
                   f"have, {s['unsure']} where the two readings disagreed. The readings gave the same answer "
                   f"{s['same_answer']} times out of {s['asked']}"
                   + (f" ({s['same_answer'] / s['asked']:.0%})" if s["asked"] else "")
                   + f"; {s['matches_kept']} of the {s['matches_named']} matches either one named were kept. "
                   f"{_n(s['refused'], 'answer')} thrown away.")
    out += [f"{sport}, {_n(n['cards'], 'card')} from {_n(n['channels'], 'channel')}: Ghost has no pack for this sport."
            for sport, n in doc["no_pack"].items()]
    return "\n".join(out)


def markdown(doc: dict) -> str:
    out = ["# Ghost cue map", "", f"> {doc['label']}", ""]

    def words(best: list[dict], top: int = 3) -> str:
        return "; ".join(f"\"{b['fix']}\" ({b['card']}, {_n(b['channels'], 'channel')}"
                         + (f", only for: {b['only_for']})" if b["only_for"] else ")") for b in best[:top])

    def listing(title: str, rows: list[str]) -> None:
        if rows:
            more = [f"- and {len(rows) - TOP} more in cuemap.json"] if len(rows) > TOP else []
            out.extend([f"### {title}", "", *rows[:TOP], *more, ""])

    for sport, d in doc["sports"].items():
        out += [f"## {sport}", "", summary({"sports": {sport: d}, "no_pack": {}}), ""]
        rows = []
        for f in d["faults"]:
            row = (f"- **{f['fault']}** ({f['pack']}: {f['direction']}). Pack cue \"{f['pack_cue']}\", "
                   f"{f['pack_cue_status']}, {'signed off' if f['signed_off_by'] else 'not signed off'}. ")
            row += (f"Backed by {_n(f['channels'], 'channel')}: {words(f['best'])}." if f["best"] else
                    "No card backs it." if f["asked"] else "Not asked: another pack covers this stroke.")
            if f["against"]:
                row += f" The opposite, from {_n(f['channels_against'], 'channel')}: {words(f['against'])}."
            rows.append(" ".join([row, "Coaches disagree.", *f["disagreement"]]) if f["coaches_disagree"] else row)
        listing("Who backs the pack's faults", rows)
        todo = defaultdict(list)
        for g in d["gaps"]:
            tail = " (the pack has the fault, but no measure for it)" if g.get("in_pack_as_fault") else ""
            tail += f" Shown by {', '.join(g['measures'])}." if g.get("measures") else ""
            tail += f" {_n(len(g['cards']), 'card')}" if g["needs"] == "stroke" else f" ({', '.join(g['cards'][:3])})"
            which = g["needs"] if g.get("movement", True) else "nothing"
            todo[which].append(f"- {_n(g['channels'], 'channel')}: **{g['what']}**{tail}")
        listing("To do: strokes Ghost does not have", todo["stroke"])
        listing("To do: things Ghost cannot measure", todo["measure"])
        if todo["measure"] and d["left_to_the_player"]:
            out += [f"The packs leave these to the player on purpose: {', '.join(d['left_to_the_player'])}.", ""]
        listing("To do: Ghost has the measure but no fault", todo["fault"])
        listing("Nothing to measure: where to look, feelings, images, tactics", todo["nothing"])
        open_names = [n for n, s in d["stroke_names"].items() if s is None]
        listing("For a person to settle: the readings disagreed", [
            f"- Is \"{n}\" a stroke Ghost films? {_n(sum(r['stroke'] == n for r in d['cards']), 'card')}"
            for n in open_names] + [
            f"- {r['fix']} ({r['id']}, {_n(r['channels'], 'channel')}): "
            + ("; ".join(x for m in r["ghost"] for x in m["one_reading_only"]) or "no clear answer")
            for r in d["cards"] if any(m["one_reading_only"] or m["verdict"] == "unsure" for m in r["ghost"])])
    if doc["no_pack"]:
        out += ["## Sports without a pack", "", *summary({"sports": {}, "no_pack": doc["no_pack"]}).splitlines(), ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.cuemap")
    ap.add_argument("step", choices=("build", "show"))
    ap.add_argument("--sports", nargs="*", default=list(SPORT_ORDER))
    ap.add_argument("--sport", help="show only: one sport")
    ap.add_argument("--model", default=OPUS)
    ap.add_argument("--effort", default="xhigh")
    a = ap.parse_args(argv)
    if a.step == "build":
        print(MAP_LABEL)
        return build(a.sports, Asker(a.model, a.effort))
    doc = _load()
    if not doc:
        print("no cue map yet: python -m strokebank.cuemap build")
        return 1
    print(markdown({**doc, **{k: {s: d for s, d in doc[k].items() if a.sport in (None, s)}
                              for k in ("sports", "no_pack")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
