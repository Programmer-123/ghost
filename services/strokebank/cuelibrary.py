"""Cue library: thousands of judged coaching cues turned into a short set of cards per sport and stroke.

A card is one fault and its fix as coaches say it, when it applies (scope, shot, conditions), and how many separate
channels, videos and clips say it. Claude (Opus, on the signed-in plan) sorts and words the cards from the cue text
alone: no stills, no measurements. Everything countable is done here in code:

* support (channels, videos, clips) is counted from the cues behind a card, never taken from Claude;
* a cue is counted once, in the first card that claims it, so two cards cannot both be backed by the same cue;
* a card is only as general as the cues behind it: unless two thirds of them are at least that general, it is marked
  shot_specific (aryan, 16 Dec: "it shouldn't be taken as general advice, its all about context").

Steps (each resumes; the answers are cached in cuelibrary_cache.jsonl):

    python -m strokebank.cuelibrary build [--sports squash tennis ...] [--min-channels 2] [--workers 8]
        1. families  free-text stroke names -> a short list of strokes per sport; on a court, cues about getting to the
                     ball and back become one group, "movement", or they lie scattered over every stroke
        2. group     cues of one stroke -> cards, 120 cues at a time
        3. merge     cards of one stroke that say the same thing -> one card, until nothing more merges
    python -m strokebank.cuelibrary audit [--n 60]
        blind check: are two cues from one card really the same advice, and did cards that belong together stay apart?
    python -m strokebank.cuelibrary show --sport squash [--stroke forehand] [--top 10]
    python -m strokebank.cuelibrary approve <card id> ... --by <name>
    python -m strokebank.cuelibrary verdicts <answers.json> --by <name>
        answers from the approval page: [{"id": card id, "verdict": approved | changed | wrong, "words": ...}, ...]

cuelibrary.json and CUELIBRARY.md hold no video ids, links, channel names or stills. Which cues are behind which card
is in cuelibrary_members.json, which stays on the Mac so YouTube-derived advice can be traced and taken out.

HOW CARDS MAY BE USED. The two models that checked the clips agreed on "usable" for 79% of them, and nobody has read
the cards. So a card may help decide what to look for, which drill to offer or what to ask a coach, and may train the
coaching model. Its words are not shown to a player until a person has approved that exact wording:
`load_cards(for_player=True)` returns approved cards only, and docs/strokebank/cue_approvals.json lists them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
from typing import Callable, Literal, NamedTuple, TypeVar

from pydantic import BaseModel, Field

from strokebank.cuejudge import SPORT_ORDER, best_judgements, key_of
from strokebank.planclaude import OPUS, PlanLimit
from strokebank.rows import REPO
from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl

SCHEMA = "cue-card-v2"
PROMPT_VERSION = 2  # raise it when a prompt changes, so cached answers to the old one are not reused
GROUP_CHUNK = 120
MERGE_CHUNK = 140
MERGE_ROUNDS = 4
CARD_LABEL = ("FROM YOUTUBE COACHES, GROUPED BY CLAUDE, NOT CHECKED BY A PERSON: a candidate, "
              "not advice to quote to a player")
APPROVALS = REPO / "docs" / "strokebank" / "cue_approvals.json"
Scope = Literal["shot_specific", "stroke_general", "sport_general"]
WIDTH = {"shot_specific": 0, "stroke_general": 1, "sport_general": 2}
T = TypeVar("T", bound=BaseModel)


# ---------------------------------------------------------------- what Claude answers
class Family(BaseModel):
    stroke: str = Field(description="The stroke's usual short name, lower case, e.g. 'forehand drive', 'boast'")
    names: list[int] = Field(description="Ids of the names that mean this stroke")


class Families(BaseModel):
    families: list[Family]


class Moving(BaseModel):
    moving: list[int] = Field(description="The numbers of the cues about moving around the court")


class CardDraft(BaseModel):
    fault: str = Field(description="What the player does wrong, at most 10 words; '' only if no member names or "
                                   "clearly implies one")
    fix: str = Field(description="What to do instead, as one plain instruction most members agree on, at most 14 "
                                 "words, no numbers")
    scope: Scope
    applies_to: str = Field(description="The shot or situation it is for; the stroke's name if stroke_general")
    conditions: str = Field(description="When it holds, at most 12 words, or ''")
    levels: list[Literal["beginner", "intermediate", "advanced", "any"]]
    phase: Literal["stance", "preparation", "backswing", "forward_swing", "contact", "follow_through", "footwork",
                   "recovery", "whole_stroke"]
    body_part: str
    disagreement: str = Field(description="If other coaches in this list say something that conflicts with this, say "
                                          "what in at most 15 words, else ''")
    members: list[int] = Field(description="Ids of everything on the list that belongs in this card")


class CardDrafts(BaseModel):
    cards: list[CardDraft]


class PairVerdict(BaseModel):
    pair: int
    verdict: Literal["same", "related", "different", "opposite"]


class PairVerdicts(BaseModel):
    pairs: list[PairVerdict]


FAMILY_SYSTEM = """You tidy up stroke names in a sports-technique dataset. You get every name used for strokes in
one sport, with how often each was used. Put names that mean the same stroke together, under the name a coach would
use. Keep strokes apart when coaches teach them differently (a drop is not a drive, a backhand is not a forehand, a
kick serve is taught within serve). Names that only add a direction, a drill or a situation belong with their stroke.
Every id goes in exactly one family. Aim for the ten to twenty strokes a coach would list, plus 'general' for names
that are not a stroke."""

MOVEMENT, COURT = "movement", ("tennis", "squash", "badminton", "padel")
MOVING_SYSTEM = """You sort coaching cues for {sport} into two piles. moving: where the player goes or how they get there,
for any shot. Being ready, the split step, the first step, running or turning to run, the small steps that set the
distance to the ball, getting there in time, coming to the net, and getting back or staying in place after the shot.
Not moving: everything else, also the stance, the step into the ball, the weight shift and the pivot while hitting, and
the feet during a serve. Give the numbers of the moving ones."""

RULES = """Two belong together when a player would make the same change to their technique for the same reason, even
if the coaches word it differently or name a different body part for the same movement. Popular advice is said by many
coaches in many ways, so look hard for matches across the whole list.
They do not belong together when:
- they are for different shots or situations and the advice depends on that. A cue for a cut shot is not general
  batting advice. Keep the exact shot in applies_to and the situation in conditions.
- they give opposite or conflicting instructions. Make separate cards, and say so in disagreement on each.
- they only share a body part or a phase.
Word each card from what the members say. Add no technique, reason or number that nobody said. Every id goes in
exactly one card; one that matches nothing gets a card of its own."""

GROUP_SYSTEM = "You build a coaching cue library from cues said by many coaches about one stroke in one sport.\n" + RULES
MERGE_SYSTEM = ("You finish a coaching cue library. You get draft cards for one stroke in one sport, made from "
                "separate parts of the same cue list, so the same advice often appears on several cards. Put the "
                "drafts that belong together on one card.\n" + RULES)
AUDIT_SYSTEM = """You compare pairs of coaching cues for the same sport. For each pair say:
same: a player would make the same change for the same reason, in the same situation
related: same part of the stroke, but a different change
different: about different things, or for different shots
opposite: they conflict
Judge only from the words."""


# ---------------------------------------------------------------- asking, with a cache
class Asker:
    """Asks Opus on the plan and remembers every answer, so a stopped build carries on where it was. With workers > 1
    that many questions are out at once; once the plan's limit is hit, no new one is sent."""

    def __init__(self, model: str = OPUS, effort: str = "xhigh", workers: int = 1,
                 cache: str = "cuelibrary_cache.jsonl"):
        self.model, self.effort, self.path = model, effort, WORK / cache
        self.workers, self.slots, self.lock = workers, threading.Semaphore(workers), threading.Lock()
        self.limit: PlanLimit | None = None
        self.cache = {r["key"]: r["answer"] for r in _read_jsonl(self.path)}
        self.asked, self.tokens = 0, {"in": 0, "out": 0, "list_price_usd": 0.0}

    def __call__(self, system: str, text: str, out: type[T]) -> T:
        key = hashlib.sha256(json.dumps([PROMPT_VERSION, self.model, self.effort, system, text]).encode()).hexdigest()
        if key in self.cache:
            return out.model_validate(self.cache[key])
        from strokebank.planclaude import ask

        with self.slots:
            if self.limit:
                raise self.limit
            try:
                got, use = ask(text, out, system, self.model, self.effort)
            except PlanLimit as exc:
                self.limit = exc
                raise
        with self.lock:
            self.asked += 1
            self.tokens = {k: self.tokens[k] + use[k] for k in self.tokens}
            self.cache[key] = got.model_dump()
            with self.path.open("a") as f:
                f.write(json.dumps({"key": key, "answer": self.cache[key]}) + "\n")
        return got


def together(ask: Callable, do: Callable, items: list) -> list:
    """do(item) for each, in order; side by side when the asker allows several questions at once."""
    if getattr(ask, "workers", 1) < 2 or len(items) < 2:
        return [do(i) for i in items]
    with ThreadPoolExecutor(len(items)) as pool:  # threads only wait here; the asker limits what is really sent
        return list(pool.map(do, items))


def each_once(claims: list[list[int]], n: int) -> tuple[list[list[int]], list[int]]:
    """Members as Claude listed them -> every id 0..n-1 in at most one list (the first that claims it), and the ids
    nobody claimed. Ids that do not exist are dropped."""
    seen: set[int] = set()
    out = []
    for ids in claims:
        mine = []
        for i in ids:
            if 0 <= i < n and i not in seen:
                seen.add(i)
                mine.append(i)
        out.append(mine)
    return out, [i for i in range(n) if i not in seen]


# ---------------------------------------------------------------- 1 families
def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower().strip())


def families(sport: str, rows: list[dict], ask: Callable) -> dict[str, str]:
    counts = Counter(norm(r["stroke"]) or "general" for r in rows)
    names = sorted(counts, key=lambda s: (-counts[s], s))
    text = f"Sport: {sport}. Names (id | name | times used):\n" + "\n".join(
        f"{i} | {s} | {counts[s]}" for i, s in enumerate(names))
    got = ask(FAMILY_SYSTEM, text, Families).families
    ids, left = each_once([f.names for f in got], len(names))
    out = {names[i]: norm(f.stroke) for f, mine in zip(got, ids) for i in mine}
    out.update({names[i]: names[i] for i in left})  # a name Claude forgot keeps its own
    return out


def movement(sport: str, rows: list[dict], ask: Callable) -> set[str]:
    """The keys of the cues about moving around the court, whatever stroke they were said for."""
    feet = [r for r in rows if r["phase"] in ("footwork", "recovery")] if sport in COURT else []

    def some(part: list[dict]) -> set[str]:
        text = "\n".join(f"{i} | {r['stroke']} | {r['cue']} | fault: {r['fault'] or '-'}" for i, r in enumerate(part))
        return {part[i]["key"] for i in ask(MOVING_SYSTEM.format(sport=sport), text, Moving).moving if 0 <= i < len(part)}

    return set().union(*together(ask, some, chunks(feet, GROUP_CHUNK))) if feet else set()


# ---------------------------------------------------------------- 2 group, 3 merge
def likeness(texts: list[str]):
    """One sparse unit vector per text, so that a dot product says how alike two texts are (0 to 1)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    def words(t: str) -> list[str]:
        return [re.sub(r"(ing|ed|es|s)$", "", w) if len(w) > 4 else w for w in re.findall(r"[a-z]+", t.lower())]

    return TfidfVectorizer(tokenizer=words, token_pattern=None, lowercase=False, ngram_range=(1, 2),
                           sublinear_tf=True, min_df=1).fit_transform(texts)


def alike_order(texts: list[str]) -> list[int]:
    """An order in which texts that say similar things sit next to each other, so a long list can be cut into pieces
    without parting them."""
    if len(texts) < 3:
        return list(range(len(texts)))
    import numpy as np
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    v = likeness([t if re.search("[a-z]", t.lower()) else "nothing" for t in texts])
    far = np.clip(1 - (v @ v.T).toarray(), 0, None)
    np.fill_diagonal(far, 0)
    return leaves_list(linkage(squareform(far, checks=False), "average")).tolist()


def chunks(items: list, size: int) -> list[list]:
    """Even pieces no longer than size, so the last one is not a scrap with nothing to match."""
    k = max(1, -(-len(items) // size))
    return [items[len(items) * i // k:len(items) * (i + 1) // k] for i in range(k)]


def card_from(draft: CardDraft, members: list[dict]) -> dict:
    return {**draft.model_dump(exclude={"members"}), "members": members}


def own_card(cue: dict) -> dict:
    """A cue no card claimed keeps its own words."""
    lv = cue["level_hint"]
    return {"fault": cue["fault"], "fix": cue["cue"], "scope": cue["scope"], "applies_to": cue["applies_to"],
            "conditions": cue["conditions"], "levels": [lv] if lv != "unclear" else ["any"], "phase": cue["phase"],
            "body_part": cue["body_part"], "disagreement": "", "members": [cue]}


class Recipe(NamedTuple):
    """What group and merge ask about: coaching cues here, drills in strokebank.drills."""
    drafts: type[BaseModel]  # what Claude answers: .cards, each with .members
    group_system: str
    merge_system: str
    item_head: str
    item: Callable[[dict], str]
    item_order: Callable
    alone: Callable[[dict], dict]  # the card of an item Claude put nowhere
    card_head: str
    card: Callable[[dict], str]
    card_orders: tuple[Callable, ...]
    # (draft, everything on the list, ids of what it joins, the items behind it) -> card
    join: Callable = lambda draft, part, mine, members: card_from(draft, members)
    # item or card -> the words to go by; if given, long lists are also cut so that like stays with like
    words: Callable[[dict], str] | None = None


CUES = Recipe(
    CardDrafts, GROUP_SYSTEM, MERGE_SYSTEM,
    "Cues (id | what to do | fault | scope | applies to | when | level | phase | body part):",
    lambda c: f"{c['cue']} | {c['fault']} | {c['scope']} | {c['applies_to']} | {c['conditions']} | "
              f"{c['level_hint']} | {c['phase']} | {c['body_part']}",
    lambda c: (c["phase"], norm(c["body_part"]), norm(c["applies_to"]), c["key"]), own_card,
    "Draft cards (id | what to do | fault | scope | applies to | when | levels | phase | body part | "
    "cues behind it):",
    lambda c: f"{c['fix']} | {c['fault']} | {c['scope']} | {c['applies_to']} | {c['conditions']} | "
              f"{', '.join(c['levels'])} | {c['phase']} | {c['body_part']} | {len(c['members'])}",
    (lambda c: (norm(c["body_part"]), c["phase"], c["fix"]), lambda c: (c["phase"], norm(c["fix"])),
     lambda c: (norm(c["applies_to"]), norm(c["body_part"]), c["fix"]), lambda c: (norm(c["fault"]), c["fix"])),
    words=lambda c: f"{c.get('cue') or c['fix']} {c['fault']} {c['body_part']} {c['applies_to']}")


def listed(sport: str, stroke: str, head: str, lines: list[str]) -> str:
    return "\n".join([f"Sport: {sport}. Stroke: {stroke}.", head] + [f"{i} | {x}" for i, x in enumerate(lines)])


def group(sport: str, stroke: str, cues: list[dict], ask: Callable, how: Recipe = CUES) -> list[dict]:
    def cards_of(part: list[dict]) -> list[dict]:
        drafts = ask(how.group_system, listed(sport, stroke, how.item_head, [how.item(c) for c in part]),
                     how.drafts).cards
        ids, left = each_once([d.members for d in drafts], len(part))
        return ([how.join(d, part, mine, [part[i] for i in mine]) for d, mine in zip(drafts, ids) if mine]
                + [how.alone(part[i]) for i in left])

    ordered = sorted(cues, key=how.item_order)
    if how.words and len(ordered) > GROUP_CHUNK:
        ordered = [ordered[i] for i in alike_order([how.words(c) for c in ordered])]
    return [c for cards in together(ask, cards_of, chunks(ordered, GROUP_CHUNK)) for c in cards]


def merge(sport: str, stroke: str, cards: list[dict], ask: Callable, how: Recipe = CUES) -> list[dict]:
    """Join cards that say the same thing. Each round sorts them another way, so cards that sat in different pieces
    meet; it stops when a round joins almost nothing."""
    def joined(part: list[dict]) -> list[dict]:
        drafts = ask(how.merge_system, listed(sport, stroke, how.card_head, [how.card(c) for c in part]),
                     how.drafts).cards
        ids, left = each_once([d.members for d in drafts], len(part))
        out = []
        for d, mine in zip(drafts, ids):
            if len(mine) == 1:  # nothing joined: keep the wording it already had
                out.append(part[mine[0]])
            elif mine:
                out.append(how.join(d, part, mine, [m for i in mine for m in part[i]["members"]]))
        return out + [part[i] for i in left]

    # by likeness first, then the plain orders, with likeness again (cut in other places) in between
    turns = [how.card_orders[r % len(how.card_orders)] for r in range(MERGE_ROUNDS)]
    if how.words:
        turns = [None, turns[0], None, *turns[1:]]
    for r, by in enumerate(turns):
        if len(cards) < 2:
            break
        before, one_piece = len(cards), len(cards) <= MERGE_CHUNK
        cards = sorted(cards, key=by or how.card_orders[0])
        if by is None and not one_piece:
            cards = [cards[i] for i in alike_order([how.words(c) for c in cards])]
            half = MERGE_CHUNK // 2 * (r > 0)
            cards = cards[half:] + cards[:half]
        parts = chunks(cards, MERGE_CHUNK)
        cards = [c for out in together(ask, joined, parts) for c in out]
        if one_piece or (len(cards) > 0.95 * before and r >= (3 if how.words else 0)):
            break
    return cards


# ---------------------------------------------------------------- what code decides
def support(members: list[dict]) -> dict:
    return {"channels": len({m.get("channel") or m["video"] for m in members}),
            "videos": len({m["video"] for m in members}),
            "clips": len({m["skeleton"] for m in members if m["skeleton"]}),
            "clips_showing_the_fix": len({m["skeleton"] for m in members
                                          if m["skeleton"] and m["frames_show"] in ("fix", "both_side_by_side")})}


def scope_of(claimed: str, members: list[dict]) -> str:
    """No wider than two thirds of the cues behind it."""
    for s in sorted(WIDTH, key=WIDTH.get, reverse=True):
        if WIDTH[s] <= WIDTH[claimed] and 3 * sum(WIDTH[m["scope"]] >= WIDTH[s] for m in members) >= 2 * len(members):
            return s
    return "shot_specific"


def card_id(sport: str, stroke: str, c: dict) -> str:
    """Names the exact wording: change a word and an earlier approval no longer covers it."""
    words = [sport, stroke, c["fault"], c["fix"], c["applies_to"], c["conditions"]]
    return hashlib.sha256(json.dumps(words).encode()).hexdigest()[:12]


def join_identical(sport: str, stroke: str, cards: list[dict], name: Callable = card_id) -> list[dict]:
    """Two cards with the very same words are one card."""
    out: dict[str, dict] = {}
    for c in cards:
        k = name(sport, stroke, c)
        out[k] = {**out[k], "members": out[k]["members"] + c["members"]} if k in out else c
    return list(out.values())


def finish(sport: str, stroke: str, c: dict) -> dict:
    out = {k: v for k, v in c.items() if k != "members"}
    out["scope"] = scope_of(c["scope"], c["members"])
    # most clips give only the instruction; then the fault is Claude turning it round, and the card says so
    out["fault_from"] = "" if not c["fault"] else "coaches" if any(m["fault"] for m in c["members"]) else "inferred"
    return {"id": card_id(sport, stroke, c), "sport": sport, "stroke": stroke, **out,
            "support": support(c["members"]), "status": "candidate"}


def cue_rows(captions: bool = True) -> list[dict]:
    """Every usable cue: the ones Claude checked against a clip and, if captions, the ones strokebank.drills read in the
    full captions of a video (cues_text.jsonl), which have no clip behind them."""
    labels = {key_of(r): r for r in _read_jsonl(WORK / "labels.jsonl")}
    rows = [{**j, "video": labels[k]["video"], "channel": labels[k].get("channel", ""),
             "skeleton": labels[k]["skeleton"]}
            for k, j in sorted(best_judgements().items()) if j["usable"] and k in labels and j["cue"].strip()]
    if captions:
        rows += sorted(({**r, "skeleton": ""} for r in _read_jsonl(WORK / "cues_text.jsonl") if r["cue"].strip()),
                       key=lambda r: r["key"])
    return rows


# ---------------------------------------------------------------- steps
def build(sports: list[str], min_channels: int, ask: Callable) -> int:
    rows, cards, members, stopped = cue_rows(), [], {}, []
    saving = threading.Lock()

    def one_sport(sport: str) -> None:
        mine = [r for r in rows if r["sport"] == sport]
        if not mine or stopped:
            return
        try:
            moves = movement(sport, mine, ask)
            fam = families(sport, mine, ask)
            by: dict[str, list[dict]] = defaultdict(list)
            for r in mine:
                by[MOVEMENT if r["key"] in moves else fam[norm(r["stroke"]) or "general"]].append(r)
            strokes = sorted(by.items(), key=lambda x: (-len(x[1]), x[0]))
            made = together(ask, lambda s: join_identical(sport, s[0], merge(
                sport, s[0], group(sport, s[0], s[1], ask), ask)), strokes)
        except PlanLimit as exc:
            stopped.append(f"STOPPED on the plan's limit or login: {exc}. Finished sports are saved; run it again to "
                           "go on.")
            return
        with saving:  # a sport goes in whole or not at all
            for (stroke, cues), mine_made in zip(strokes, made):
                for c in mine_made:
                    f = finish(sport, stroke, c)
                    cards.append(f)
                    members[f["id"]] = [m["key"] for m in c["members"]]
                print(f"{sport}/{stroke}: {len(cues)} cues -> {len(mine_made)} cards, "
                      f"{sum(support(c['members'])['channels'] >= min_channels for c in mine_made)} said by "
                      f"{min_channels}+ channels", flush=True)
            # read again each time: another build may have saved its sports meanwhile
            _save(cards, _load("cuelibrary_all.json"), members, min_channels, rows)

    together(ask, one_sport, sports)
    if isinstance(ask, Asker):
        print(f"{ask.asked} questions to {ask.model}, {ask.tokens['in']:,} tokens in, {ask.tokens['out']:,} out")
    if stopped:
        print(stopped[0], flush=True)
    return 3 if stopped else 0


def _load(name: str = "cuelibrary.json") -> dict:
    p = WORK / name
    d = json.loads(p.read_text()) if p.exists() else {}
    return d if d.get("schema") == SCHEMA else {}


def _save(cards: list[dict], old: dict, members: dict, min_channels: int, rows: list[dict]) -> None:
    """cuelibrary_all.json has every card; cuelibrary.json only those enough channels say. Sports not built this time
    stay as they were."""
    new = {c["sport"] for c in cards}
    every = cards + [c for c in old.get("cards", []) if c["sport"] not in new]
    every.sort(key=lambda c: (c["sport"], c["stroke"], -c["support"]["channels"], -c["support"]["videos"], c["id"]))
    kept = [c for c in every if c["support"]["channels"] >= min_channels]
    stats = {**old.get("stats", {}), **{s: {
        "cues": sum(r["sport"] == s for r in rows), "cards": sum(c["sport"] == s for c in every),
        "cards_kept": sum(c["sport"] == s for c in kept)} for s in new}}
    doc = {"schema": SCHEMA, "label": CARD_LABEL, "data_label": LABEL, **PROVENANCE, "min_channels": min_channels,
           "stats": stats}
    (WORK / "cuelibrary_all.json").write_text(json.dumps({**doc, "cards": every}, indent=1))
    (WORK / "cuelibrary.json").write_text(json.dumps({**doc, "cards": kept}, indent=1))
    (WORK / "CUELIBRARY.md").write_text(markdown({**doc, "cards": kept}))
    path = WORK / "cuelibrary_members.json"
    before = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**before, **members}, indent=0))


def line(c: dict) -> str:
    def end(t: str) -> str:
        return t.strip().rstrip(".") + "."

    def count(n: int, what: str) -> str:
        return f"{n} {what}{'' if n == 1 else 's'}"

    s, when = c["support"], c["applies_to"] + (f" ({c['conditions'].rstrip('.')})" if c["conditions"] else "")
    fault = f" {'Fault' if c['fault_from'] == 'coaches' else 'Likely fault'}: {end(c['fault'])}" if c["fault"] else ""
    return (f"- **{end(c['fix'])}**{fault} For: {when}; {c['scope'].replace('_', ' ')}. "
            f"Said by {count(s['channels'], 'channel')} in {count(s['videos'], 'video')}."
            + (f" Coaches disagree: {end(c['disagreement'])}" if c["disagreement"] else ""))


def markdown(doc: dict) -> str:
    out = ["# Ghost cue library", "", f"> {doc['label']}", ""]
    last: tuple[str, str] = ("", "")
    for c in doc["cards"]:
        if c["sport"] != last[0]:
            st = doc["stats"].get(c["sport"], {})
            out += ["", f"## {c['sport']}", "", f"{st.get('cards_kept')} cards from {st.get('cues')} checked cues."]
        if (c["sport"], c["stroke"]) != last:
            out += ["", f"### {c['stroke']}", ""]
        last = (c["sport"], c["stroke"])
        out.append(line(c))
    return "\n".join(out) + "\n"


def approvals(which: str = "approved") -> dict[str, dict]:
    """which: approved or refused."""
    return json.loads(APPROVALS.read_text()).get(which, {}) if APPROVALS.exists() else {}


def load_cards(for_player: bool, path=None) -> list[dict]:
    """The way other code reads the library. for_player=True: only wording a person has approved may be shown. Where
    that person changed the instruction, theirs is the one that comes back. A card a person called wrong never does."""
    doc = json.loads(path.read_text()) if path else _load()
    ok, refused = approvals(), approvals("refused")
    cards = [{**c, "fix": ok.get(c["id"], c)["fix"], "status": "approved" if c["id"] in ok else "candidate"}
             for c in doc.get("cards", []) if c["id"] not in refused]
    return [c for c in cards if c["status"] == "approved"] if for_player else cards


def approve(ids: list[str], by: str) -> int:
    """A person has read these cards and stands behind the wording. Kept in git, so it survives a rebuild."""
    return take_verdicts([{"id": i, "verdict": "approved"} for i in ids], by)


def take_verdicts(answers: list[dict], by: str) -> int:
    cards = {c["id"]: c for c in _load("cuelibrary_all.json").get("cards", [])}
    ok, refused = approvals(), approvals("refused")
    for a in answers:
        if a["id"] not in cards or a["verdict"] not in ("approved", "changed", "wrong"):
            print(f"no card {a['id']}" if a["id"] not in cards else f"unknown verdict {a['verdict']}")
            return 1
        c, words = cards[a["id"]], str(a.get("words") or "").strip()
        row = {"by": by, "on": date.today().isoformat(), "sport": c["sport"], "stroke": c["stroke"], "fix": c["fix"],
               "applies_to": c["applies_to"]}
        if a["verdict"] == "changed" and words and words != c["fix"]:
            row |= {"fix": words, "was": c["fix"]}
        into, out_of = (refused, ok) if a["verdict"] == "wrong" else (ok, refused)
        into[a["id"]] = row
        out_of.pop(a["id"], None)
    APPROVALS.write_text(json.dumps({"approved": ok, "refused": refused}, indent=1) + "\n")
    print(f"{len(answers)} answers from {by}: {len(ok)} approved and {len(refused)} refused in all")
    return 0


def audit(n: int, ask: Callable) -> int:
    """n pairs from inside cards and n from neighbouring cards (same stroke and phase), shuffled together, so the
    judge cannot tell which is which."""
    cues = {r["key"]: r for r in cue_rows()}
    members = json.loads((WORK / "cuelibrary_members.json").read_text())
    cards = _load("cuelibrary_all.json").get("cards", [])  # all of them: a missed match hides among the small ones
    rng = random.Random(0)
    inside, near = [], []
    for c in cards:
        m = [cues[k] for k in members.get(c["id"], []) if k in cues]
        for a in m:
            inside += [(a, b) for b in m if a["key"] < b["key"] and a["channel"] != b["channel"]]
    where: dict[tuple, list[dict]] = defaultdict(list)
    for c in cards:
        where[(c["sport"], c["stroke"], c["phase"])].append(c)
    for cs in where.values():
        for i, a in enumerate(cs):
            for b in cs[i + 1:]:
                ka, kb = ([k for k in members.get(x["id"], []) if k in cues] for x in (a, b))
                if ka and kb:
                    near.append((cues[rng.choice(ka)], cues[rng.choice(kb)]))
    pairs = [("inside", p) for p in rng.sample(inside, min(n, len(inside)))]
    pairs += [("near", p) for p in rng.sample(near, min(n, len(near)))]
    rng.shuffle(pairs)
    got: dict[str, Counter] = {"inside": Counter(), "near": Counter()}
    for part in chunks(pairs, 40) if pairs else []:
        def say(c: dict) -> str:
            return f"[{c['stroke']}; {c['applies_to']}; {c['conditions'] or 'any time'}] {c['cue']} (fault: {c['fault']})"

        text = "\n".join(f"pair {i}: {p[0]['sport']}\n  A {say(p[0])}\n  B {say(p[1])}" for i, (_, p) in enumerate(part))
        seen = set()
        for v in ask(AUDIT_SYSTEM, text, PairVerdicts).pairs:
            if 0 <= v.pair < len(part) and v.pair not in seen:
                seen.add(v.pair)
                got[part[v.pair][0]][v.verdict] += 1
    res = {}
    for name, c in got.items():
        total = sum(c.values())
        res[name] = {"pairs": total, **{k: c[k] for k in ("same", "related", "different", "opposite")}}
        if total:
            print(f"{name} cards: {total} pairs, " + ", ".join(f"{k} {c[k] / total:.0%}" for k in
                                                               ("same", "related", "different", "opposite")))
    (WORK / "cuelibrary_audit.json").write_text(json.dumps(res, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.cuelibrary")
    ap.add_argument("step", choices=("build", "audit", "show", "approve", "verdicts"))
    ap.add_argument("ids", nargs="*", help="approve: card ids; verdicts: the answers file")
    ap.add_argument("--by", help="approve and verdicts: the person who read the cards")
    ap.add_argument("--sports", nargs="*", default=list(SPORT_ORDER))
    ap.add_argument("--model", default=OPUS)
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--workers", type=int, default=1, help="questions out at once")
    ap.add_argument("--min-channels", type=int, default=2)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--sport")
    ap.add_argument("--stroke", default="")
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args(argv)
    print(CARD_LABEL)
    if a.step == "build":
        return build(a.sports, a.min_channels, Asker(a.model, a.effort, a.workers))
    if a.step == "audit":
        return audit(a.n, Asker(a.model, a.effort, a.workers))
    if a.step == "approve":
        return approve(a.ids, a.by) if a.ids and a.by else ap.error("approve needs card ids and --by NAME")
    if a.step == "verdicts":
        if len(a.ids) != 1 or not a.by:
            ap.error("verdicts needs one answers file and --by NAME")
        return take_verdicts(json.loads(Path(a.ids[0]).read_text()), a.by)
    cards = [c for c in load_cards(for_player=False) if a.sport in (None, c["sport"]) and a.stroke in c["stroke"]]
    for c in sorted(cards, key=lambda c: (-c["support"]["channels"], -c["support"]["videos"]))[:a.top]:
        print(f"{c['id']} {c['sport']}/{c['stroke']} {line(c)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
