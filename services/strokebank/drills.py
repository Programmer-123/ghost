"""Drill library: the drills real coaches teach, read out of the captions of about 3,500 coaching videos.

A player who is told one fix needs a drill that trains it. Until now Claude wrote those drills itself, with no source.
Here Claude (Opus, on the signed-in plan) reads each video's words and writes down, in our own words, the drills the
coach teaches and the technique cues they give. The same drill from several coaches becomes one card. In code:

* support (channels, videos), the doses coaches gave and what a drill needs are counted from the drills behind a card;
* each drill is checked against the captions it came from: own words, no number the coach never said (drillread);
* no text on a card may sound as if it came from a video (drillwords).

Steps, from services/ (each resumes; exit 3 means the plan's limit, run it again later):

    python -m strokebank.drills read  [--limit N] [--workers W] [--effort medium] [--sports ...]
        captions -> drills_read.jsonl, one row per video with its drills and cues
    python -m strokebank.drills build [--workers W]   # -> drillbook_all.json, drillbook.json (2+ channels), .md
    python -m strokebank.drills link  [--workers W]   # -> cue_drills.json: cue card -> the drills that train that fix
    python -m strokebank.drills audit [--n 100] [--workers W]
        blind (drillcheck): is each drill really in the captions it came from, are the drills on one card really the
        same, and does a linked drill beat a random one?
    python -m strokebank.drills cues-out              # -> cues_text.jsonl, more cues for the cue library to count
    python -m strokebank.drills approve <drill id> ... --by <name>

A card has: name, steps, short (200 characters or less), fixes, feel, equipment, needs, alone_or_feed, home_ok, levels,
safety, dose_said, and easier, harder and target with how many channels say each (easier_channels ...). Those three are
one coach's note in our words, '' when no coach gave one. page_ok: short enough for the coach page, and to be done alone
or with a simple feed. footwork: which of MOVES it trains; footwork_main: that is what the drill is mostly for.
cue_drills.json: {cue card id: [drill ids, best first]}.

drillbook*.json and DRILLBOOK.md hold no video ids, links or channel names; drillbook_members.json says which videos
are behind a card, and stays local. No drill wording is shown to a player until a person has approved that exact text:
`load_drills(for_player=True)` returns approved drills only, listed in docs/strokebank/drill_approvals.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from collections import Counter, defaultdict
from datetime import date
from typing import Callable, Literal

from pydantic import BaseModel, Field

from strokebank import cuelibrary as cl
from strokebank.cuejudge import SPORT_ORDER
from strokebank.drillread import EXTRAS, SHORT, best_reads, cues_out, put, read
from strokebank.drillwords import plain
from strokebank.planclaude import OPUS, PlanLimit
from strokebank.rows import REPO
from strokebank.youtube import LABEL, PROVENANCE, WORK

SCHEMA = "drill-card-v1"
CARD_LABEL = ("DRILLS FROM YOUTUBE COACHES, READ AND GROUPED BY CLAUDE, NOT CHECKED BY A PERSON: a candidate, not to "
              "be shown to a player")
SPLIT_CHUNK = 40  # drills in one question when joined cards are checked
MAX_CHOICE = 300  # drills shown per stroke when linking
MOVES = ("split step", "getting to the ball", "lunge", "recovery", "ghosting")
APPROVALS = REPO / "docs" / "strokebank" / "drill_approvals.json"


# ---------------------------------------------------------------- what Claude answers
class DrillDraft(BaseModel):
    name: str = Field(description="A short plain name that says what the player does, at most 7 words")
    steps: str = Field(description="How to do it, at most 45 words: how to set up, what to do, what to watch for")
    short: str = Field(description="The same drill for a small card: one or two plain sentences, at most 180 "
                                   "characters, still enough to go and do it, with the target if the "
                                   "card has one and it fits")
    fixes: list[str] = Field(description="The faults members use it for, most common first, at most 4, each at most 9 "
                                         "words; empty if no member names one")
    feel: str = Field(description="What members say it should feel like or lead to, at most 16 words, or ''")
    equipment: str
    safety: str = Field(description="Every safety warning a member gives, at most 25 words, or ''")
    easier: list[int] = Field(description="Ids of the members whose easier version is the same, for the one most of "
                                          "them give, the best worded first. Empty only if no member has one that fits "
                                          "the drill as this card words it: a note about another shot does not")
    harder: list[int] = Field(description="The same for the harder version")
    target: list[int] = Field(description="The same for the target")
    members: list[int] = Field(description="Ids of everything on the list that belongs on this card")


class DrillDrafts(BaseModel):
    cards: list[DrillDraft]


class CueLink(BaseModel):
    cue: int
    drills: list[int] = Field(description="Ids of the drills that train this fix, best first, at most 5; empty if none")


class CueLinks(BaseModel):
    cues: list[CueLink]


class Moving(BaseModel):
    item: int
    trains: list[Literal[MOVES]] = Field(description="Empty if the player does not practise moving")
    main: bool = Field(description="True if the drill is mostly about that movement, so that a player who wants better "
                                   "footwork should find it; false if it is a stroke drill in which they also move")


class Movings(BaseModel):
    items: list[Moving]


WORDING = """\
Word each card from what its members say, in the version most of them give. Add no step, reason, kit or number nobody
said. Leave out no safety warning. Plain words, no names of people or channels.
For easier, harder and target name the members whose note is the same and fits the drill as the card words it. A note
about another shot or another part of a member's routine does not fit: leave it out. The short version says the target
when it fits in the space."""
RULES = f"""Drills belong together when they are the same exercise for the same purpose: a player would set up the
same way and do the same thing. Coaches give one drill many names, so go by what the player does, and look hard for
matches across the whole list. Another distance, count or piece of kit that does the same job is still the same drill.
They do not belong together when they are different exercises, even for the same fault, when the same exercise is used
to teach different things, or when they are for different shots.
{WORDING}
Answer only with cards that join two or more. Leave out whatever matches nothing: it keeps its own card."""
GROUP_SYSTEM = "You build a library of practice drills that many coaches teach for one stroke in one sport.\n" + RULES
MERGE_SYSTEM = ("You finish a library of practice drills. You get draft cards for one stroke in one sport, made from "
                "separate parts of one list, so the same drill often appears on several cards.\n" + RULES)
SPLIT_SYSTEM = f"""You check a library of practice drills. Each card says how many coaches teach its drill, so
everything on a card must be the same exercise. You get the drills behind cards that were put together quickly: many of
these cards also hold drills that only serve the same purpose. Sort the drills of each card again.
Same: the player sets up the same way and does the same thing for the same purpose. Another distance, count, target,
feed or piece of kit that does the same job makes no difference.
Not the same: another exercise for the same purpose, or the same exercise used to teach something else.
Answer with one card for each set of two or more drills that are the same. An old card can give one set, several or
none. Never join drills from different old cards. Leave out a drill that is like no other: it gets its own card.
{WORDING}"""
LINK_SYSTEM = """You match coaching fixes with practice drills for the same stroke. For each fix choose the drills that
make a player practise exactly that change: doing the drill well should need the fix, or make the fault hard to do.
Being about the same stroke or body part is not enough, and a drill that trains the opposite is wrong. Most fixes have
no such drill on the list; then answer with an empty list. Best first, at most 5."""
MOVES_SYSTEM = """Each item is a practice drill. Say which of these the player practises in it with their feet:
split step: a split step, hop or trigger move timed on the other player's hit
getting to the ball: the steps that take them to the ball and into place for the shot (in boxing: into range, or round
the opponent)
lunge: a lunge or last long step to the ball, and the push back out of it
recovery: getting back to the middle, the base or a ready position after the shot (in boxing: out of range again)
ghosting: moving to imagined shots with no ball
Only real movement across the floor counts. A weight shift, a stride or a pivot inside one swing on the spot is not
moving, nor is standing in a lunge, a warm-up run or the feeder's movement. For most drills the answer is an
empty list."""


# ---------------------------------------------------------------- 2 build
def drill_rows() -> list[dict]:
    """Every drill a player could do from the captions alone. Rows read with version 1 of the questions lack EXTRAS."""
    return [{**dict.fromkeys(EXTRAS, ""), **d, "sport": r["sport"], "video": r["video"], "channel": r["channel"],
             "key": f"{r['video']}@{d['t']}#{i}"}
            for _, r in sorted(best_reads().items()) for i, d in enumerate(r["drills"]) if d["clear"]]


def own_card(d: dict) -> dict:
    who = d["channel"] or d["video"]
    return {**{k: d[k] for k in ("name", "steps", "short", "feel", "equipment", "safety", *EXTRAS)},
            **{f"{k}_by": [who] if d[k] else [] for k in EXTRAS}, "fixes": [d["fault"]] if d["fault"] else [],
            "members": [d]}


def join(draft: DrillDraft, part: list[dict], mine: list[int], members: list[dict]) -> dict:
    """A card for drills or cards that are the same. Its easier, harder and target are always one coach's note, never
    a blend, with the channels Claude says give the same one. None if Claude names none: no note fits this card."""
    out = cl.card_from(draft, members)
    for k in EXTRAS:
        has = {i: c for i in mine if (c := part[i] if "members" in part[i] else own_card(part[i]))[k]}
        same = [has[i] for i in dict.fromkeys(getattr(draft, k)) if i in has]
        out[k] = same[0][k] if same else ""
        out[f"{k}_by"] = sorted({w for c in same for w in c[f"{k}_by"]})
    return out


DRILLS = cl.Recipe(
    DrillDrafts, GROUP_SYSTEM, MERGE_SYSTEM,
    "Drills (id | name | how to do it | for this fault | feel | kit | safety | easier | harder | target):",
    lambda d: " | ".join(d[k] for k in ("name", "steps", "fault", "feel", "equipment", "safety", *EXTRAS)),
    lambda d: (cl.norm(d["fault"]), cl.norm(d["name"]), d["key"]), own_card,
    "Draft cards (id | name | how to do it | for these faults | feel | kit | safety | easier | harder | target | "
    "drills behind it):",
    lambda c: f"{c['name']} | {c['steps']} | {'; '.join(c['fixes'])} | {c['feel']} | {c['equipment']} | "
              f"{c['safety']} | {c['easier']} | {c['harder']} | {c['target']} | {len(c['members'])}",
    (lambda c: (cl.norm(c["name"]), c["steps"]), lambda c: (cl.norm(c["equipment"]), cl.norm(c["name"])),
     lambda c: (cl.norm("; ".join(c["fixes"])), c["steps"]), lambda c: cl.norm(c["steps"])), join,
    lambda c: f"{c['name']} {c['steps']} {c['fault'] if 'fault' in c else ' '.join(c['fixes'])}")


def split(sport: str, stroke: str, cards: list[dict], ask: Callable) -> list[dict]:
    """Looks at every joined card once more and takes off what is not the same exercise. Joining works on long lists and
    is too generous: in a blind check on 22 Dec 66% of the pairs on one card were the same exercise, 85% after this."""
    parts: list[list[dict]] = [[]]
    for c in sorted((c for c in cards if len(c["members"]) > 1), key=lambda c: (cl.norm(c["name"]), c["steps"])):
        if parts[-1] and sum(len(x["members"]) for x in [*parts[-1], c]) > SPLIT_CHUNK:
            parts.append([])
        parts[-1].append(c)

    def one(part: list[dict]) -> list[dict]:
        old, ds = zip(*((n, d) for n, c in enumerate(part) for d in c["members"]))
        text = cl.listed(sport, stroke, DRILLS.item_head.replace("id |", "id | old card |"),
                         [f"{n} | {DRILLS.item(d)}" for n, d in zip(old, ds)])
        drafts, out, used = ask(SPLIT_SYSTEM, text, DrillDrafts).cards, [], set()
        for draft, ids in zip(drafts, cl.each_once([d.members for d in drafts], len(ds))[0]):
            home = Counter(old[i] for i in ids).most_common(1)
            mine = [i for i in ids if old[i] == home[0][0]]
            if len(mine) > 1:
                out.append(join(draft, ds, mine, [ds[i] for i in mine]))
                used.update(mine)
        return out + [own_card(d) for i, d in enumerate(ds) if i not in used]

    return [c for c in cards if len(c["members"]) < 2] + [
        c for cs in cl.together(ask, one, [p for p in parts if p]) for c in cs]


def drill_id(sport: str, stroke: str, c: dict) -> str:
    """Names the exact wording a player would see: change any of it and an earlier approval no longer covers it."""
    shown = [c.get(k) for k in ("name", "steps", "short", "fixes", "feel", "equipment", "safety", "needs", "home_ok",
                                   *EXTRAS)]
    doses = sorted(d["dose"] for d in c.get("dose_said", []))
    return hashlib.sha256(json.dumps([sport, stroke, shown, doses]).encode()).hexdigest()[:12]


def finish(sport: str, stroke: str, c: dict) -> dict:
    """What code decides about a card, from the drills behind it."""
    m = c["members"]
    needs = [n for n in ("partner", "feeder", "wall", "court") if 2 * sum(n in d["needs"] for d in m) >= len(m)]
    levels = {d["level_hint"] for d in m} - {"unclear"}
    doses = Counter(dose for _, dose in {(d["channel"] or d["video"], cl.norm(d["dose"])) for d in m if d["dose"]})
    warned = list(dict.fromkeys(d["safety"] for d in m if d["safety"]))  # never lost, never Claude's own
    half = {k: 2 * sum(d[k] for d in m) > len(m) for k in ("home_ok", "alone_or_feed")}
    short = min((s for s in [c["short"]] + [d["short"] for d in m] if 0 < len(s) <= SHORT), default="",
                key=lambda s: s != c["short"])  # the card's own if it fits, else that of a drill behind it
    out = {"name": c["name"], "sport": sport, "stroke": stroke, "steps": c["steps"], "short": short,
           "fixes": c["fixes"], "feel": c["feel"], "equipment": c["equipment"], "needs": needs or ["none"],
           "alone_or_feed": half["alone_or_feed"], "home_ok": half["home_ok"] and "court" not in needs,
           **{k: c[k] for k in EXTRAS}, **{f"{k}_channels": len(c[f"{k}_by"]) for k in EXTRAS},
           "dose_said": [{"dose": d, "channels": n} for d, n in sorted(doses.items(), key=lambda x: (-x[1], x[0]))],
           "safety": (c["safety"] or " ".join(warned)) if warned else "",
           "levels": ["any"] if not levels or "any" in levels else sorted(levels)}
    return {"id": drill_id(sport, stroke, out), **out, "status": "candidate",
            # fits the coach page: short enough, and to be done alone or with a simple feed
            "page_ok": bool(short) and half["alone_or_feed"],
            "support": {"channels": len({d["channel"] or d["video"] for d in m}),
                        "videos": len({d["video"] for d in m})}}


def _load() -> list[dict]:
    p = WORK / "drillbook_all.json"
    return json.loads(p.read_text())["cards"] if p.exists() else []


def _save(cards: list[dict], members: dict[str, list[str]]) -> None:
    """Sports not built this time stay as they were."""
    new = {c["sport"] for c in cards}
    every = cards + [c for c in _load() if c["sport"] not in new]
    every.sort(key=lambda c: (c["sport"], c["stroke"], -c["support"]["channels"], -c["support"]["videos"], c["id"]))
    kept = [c for c in every if c["support"]["channels"] >= 2]
    doc = {"schema": SCHEMA, "label": CARD_LABEL, "data_label": LABEL, **PROVENANCE}
    put(WORK / "drillbook_all.json", json.dumps({**doc, "cards": every}, indent=1))
    put(WORK / "drillbook.json", json.dumps({**doc, "cards": kept}, indent=1))
    put(WORK / "DRILLBOOK.md", markdown(kept))
    path = WORK / "drillbook_members.json"
    before = json.loads(path.read_text()) if path.exists() else {}
    put(path, json.dumps({c["id"]: {**before, **members}[c["id"]] for c in every}, indent=0))


def markdown(cards: list[dict]) -> str:
    out, last = ["# Ghost drill book", "", f"> {CARD_LABEL}"], ("", "")
    for c in cards:
        if c["sport"] != last[0]:
            out += ["", f"## {c['sport']}"]
            if moving := [m for m in cards if m["sport"] == c["sport"] and m.get("footwork_main")]:
                out += ["", "### Footwork: drills for moving to and from the ball, whatever their stroke", ""]
                out += [f"- {m['name']} (under {m['stroke']}): {', '.join(m['footwork'])}" for m in moving]
        out += ["", f"### {c['stroke']}", ""] if (c["sport"], c["stroke"]) != last else []
        last = (c["sport"], c["stroke"])
        more = {"Fixes": "; ".join(c["fixes"]), "Feel": c["feel"], "Needs": ", ".join(c["needs"]),
                "Kit": c["equipment"],
                "Dose coaches gave": "; ".join(d["dose"] for d in c["dose_said"]), "Safety": c["safety"],
                "Target": c["target"], "Easier": c["easier"], "Harder": c["harder"], "For": ", ".join(c["levels"]),
                "At home": "yes" if c["home_ok"] else ""}
        out.append(f"- **{c['name']}.** {c['steps'].rstrip('.')}. "
                   + " ".join(f"{k}: {v.rstrip('.')}." for k, v in more.items() if v)
                   + f" Taught by {c['support']['channels']} channels in {c['support']['videos']} videos.")
    return "\n".join(out) + "\n"


def footwork(cards: list[dict], ask: Callable) -> None:
    """Marks what each drill trains of moving to and from the ball. Coaches name such a drill after a stroke, or after
    none, so its stroke alone does not lead a player to it."""
    def one(part: list[dict]) -> list[tuple[dict, Moving]]:
        text = f"Sport: {part[0]['sport']}.\n" + "\n".join(f"{i} | {c['stroke']} | {say_drill(c)}"
                                                           for i, c in enumerate(part))
        return [(part[m.item], m) for m in reversed(ask(MOVES_SYSTEM, text, Movings).items) if 0 <= m.item < len(part)]

    for c in cards:
        c.update(footwork=[], footwork_main=False)
    by = defaultdict(list)
    for c in sorted(cards, key=lambda c: (c["stroke"], c["id"])):
        by[c["sport"]].append(c)
    for part in cl.together(ask, one, [p for cs in by.values() for p in cl.chunks(cs, 40)]):
        for c, m in part:
            c.update(footwork=[k for k in MOVES if k in m.trains], footwork_main=m.main and bool(m.trains))


def build(sports: list[str], ask: Callable) -> int:
    rows, cards, members, saving = drill_rows(), [], {}, threading.Lock()

    def one_sport(sport: str) -> None:
        mine = [r for r in rows if r["sport"] == sport]
        if not mine:
            return
        fam, by = cl.families(sport, mine, ask), defaultdict(list)
        for r in mine:
            by[fam[cl.norm(r["stroke"]) or "general"]].append(r)
        strokes = sorted(by.items(), key=lambda x: (-len(x[1]), x[0]))
        made = cl.together(ask, lambda s: cl.join_identical(sport, s[0], split(sport, s[0], cl.merge(
            sport, s[0], cl.group(sport, s[0], s[1], ask, DRILLS), ask, DRILLS), ask), drill_id), strokes)
        pairs = [(c, finish(sport, stroke, c)) for (stroke, _), cs in zip(strokes, made) for c in cs]
        footwork([f for _, f in pairs], ask)
        if sport in cl.COURT:  # coaches set the same footwork for many strokes: let those drills meet, as the cues do
            feet = cl.merge(sport, cl.MOVEMENT, [c for c, f in pairs if f["footwork_main"]], ask, DRILLS)
            feet = cl.join_identical(sport, cl.MOVEMENT, split(sport, cl.MOVEMENT, feet, ask), drill_id)
            moving = [(c, finish(sport, cl.MOVEMENT, c)) for c in feet]
            footwork([f for _, f in moving], ask)
            for _, f in moving:
                f["footwork_main"] = True
            pairs = [p for p in pairs if not p[1]["footwork_main"]] + moving
        flat = [f for _, f in pairs]
        plain(flat, ask)
        for f in flat:
            f["id"] = drill_id(sport, f["stroke"], f)
        with saving:  # a sport goes in whole or not at all, so the plan's limit loses no finished sport
            cards.extend(flat)
            members.update({f["id"]: [m["key"] for m in c["members"]] for c, f in pairs})
            _save(cards, members)
            mine_made = [c for c in cards if c["sport"] == sport]
            print(f"{sport}: {len(mine)} drills -> {len(mine_made)} cards, "
                  f"{sum(c['support']['channels'] >= 2 for c in mine_made)} taught by 2+ channels, "
                  f"{sum(c['page_ok'] for c in mine_made)} fit the coach page; with "
                  + ", ".join(f"{k} {sum(bool(c[k]) for c in mine_made)}" for k in (*EXTRAS, "footwork")), flush=True)

    cl.together(ask, one_sport, sports)
    return 0


# ---------------------------------------------------------------- 3 link
def say_drill(c: dict) -> str:
    return (f"{c['name']}: {c['steps']}" + (f" For: {'; '.join(c['fixes'])}." if c["fixes"] else "")
            + (f" Feel: {c['feel']}" if c["feel"] else ""))


def say_cue(c: dict) -> str:
    return f"{c['fix']} (fault: {c['fault'] or 'not said'}; for: {c['applies_to']}; {c['conditions'] or 'any time'})"


def choices(ask: Callable, sports: tuple | list = SPORT_ORDER) -> list[tuple[str, str, list[dict], list[dict]]]:
    """(sport, stroke, cue cards, drill cards that could train them). Both libraries' stroke names are sorted together,
    because each was built with its own; a drill for 'drive' or for every stroke can also serve a forehand drive."""
    cues, drills, out = cl.load_cards(for_player=False), _load(), []
    for sport in sports:
        mine, theirs = ([c for c in cs if c["sport"] == sport] for cs in (cues, drills))
        if not mine or not theirs:
            continue
        fam = cl.families(sport, mine + theirs, ask) | {cl.MOVEMENT: cl.MOVEMENT}
        for stroke in sorted({fam[c["stroke"]] for c in mine}):
            # advice on moving belongs to no stroke, so it may take the movement drills of all of them
            fit = [d for d in theirs if set((f := fam[d["stroke"]]).split()) <= {"general", *stroke.split()}
                   or stroke in ("general", "footwork", cl.MOVEMENT) and d.get("footwork_main")]
            fit.sort(key=lambda d: (-d["support"]["channels"], d["id"]))
            own = [d for d in fit if fam[d["stroke"]] != "general"]
            rest = [d for d in fit if fam[d["stroke"]] == "general"][:MAX_CHOICE // 3]  # a long stroke leaves them room
            if fit:
                out.append((sport, stroke, [c for c in mine if fam[c["stroke"]] == stroke],
                            own[:MAX_CHOICE - len(rest)] + rest))
    return out


def link(ask: Callable, sports: tuple | list = SPORT_ORDER) -> int:
    """Which drills train each cue card. Links of sports not asked for stay as they are."""
    def one(q: tuple) -> dict[str, list[str]]:
        sport, stroke, cues, drills = q
        text = "\n".join([f"Sport: {sport}. Stroke: {stroke}.", "Drills:"]
                         + [f"{i} | {say_drill(d)}" for i, d in enumerate(drills)]
                         + ["Fixes:"] + [f"{i} | {say_cue(c)}" for i, c in enumerate(cues)])
        got = {x.cue: x.drills for x in reversed(ask(LINK_SYSTEM, text, CueLinks).cues)}
        return {c["id"]: [drills[k]["id"] for k in dict.fromkeys(got.get(i, [])) if 0 <= k < len(drills)][:5]
                for i, c in enumerate(cues)}

    qs = [(s, st, part, ds) for s, st, cues, ds in choices(ask, sports) for part in cl.chunks(cues, 40)]
    links = {k: v for part in cl.together(ask, one, qs) for k, v in part.items()}
    path = WORK / "cue_drills.json"
    other = {c["id"] for c in cl.load_cards(for_player=False) if c["sport"] not in sports}
    kept = {k: v for k, v in json.loads(path.read_text()).items() if k in other} if path.exists() else {}
    put(path, json.dumps(kept | links, indent=1))
    print(f"{len(links)} cue cards, {sum(bool(v) for v in links.values())} with a drill that trains that fix")
    return 0


# ---------------------------------------------------------------- what other code may use
def approvals() -> dict[str, dict]:
    return json.loads(APPROVALS.read_text())["approved"] if APPROVALS.exists() else {}


def load_drills(for_player: bool) -> list[dict]:
    """The way other code reads the drill book. for_player=True: only wording a person has approved may be shown, and
    only if the card still has exactly those words."""
    ok = approvals()
    cards = [{**c, "status": "approved" if c["id"] in ok and c["id"] == drill_id(c["sport"], c["stroke"], c)
              else "candidate"} for c in _load()]
    return [c for c in cards if c["status"] == "approved"] if for_player else cards


def approve(ids: list[str], by: str) -> int:
    """A person has read these drills and stands behind the wording. Kept in git, so it survives a rebuild."""
    cards, ok = {c["id"]: c for c in load_drills(for_player=False)}, approvals()
    if missing := [i for i in ids if i not in cards]:
        print(f"no drill {', '.join(missing)}")
        return 1
    for i in ids:
        ok[i] = {"by": by, "on": date.today().isoformat(),
                 **{k: cards[i][k] for k in ("sport", "stroke", "name", "steps", "short", "fixes", "safety", *EXTRAS)}}
    APPROVALS.write_text(json.dumps({"approved": ok}, indent=1) + "\n")
    print(f"{len(ids)} approved by {by}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.drills")
    ap.add_argument("step", choices=("read", "build", "footwork", "link", "audit", "cues-out", "approve"))
    ap.add_argument("ids", nargs="*", help="approve only: drill ids")
    ap.add_argument("--by", help="approve only: the person who read the drills")
    ap.add_argument("--sports", nargs="*", default=list(SPORT_ORDER))
    ap.add_argument("--limit", type=int, help="read only: at most this many videos")
    ap.add_argument("--n", type=int, default=100, help="audit only")
    ap.add_argument("--seed", type=int, default=0, help="audit only: another number checks other drills and pairs")
    ap.add_argument("--workers", type=int, default=1, help="questions out at once")
    ap.add_argument("--model", default=OPUS)
    ap.add_argument("--effort", help="default: medium for read, xhigh for the rest")
    a = ap.parse_args(argv)
    print(CARD_LABEL)
    if a.step == "read":
        return read(a.limit, a.model, a.effort or "medium", a.workers, a.sports)
    if a.step == "cues-out":
        return cues_out()
    if a.step == "approve":
        return approve(a.ids, a.by) if a.ids and a.by else ap.error("approve needs drill ids and --by NAME")
    ask = cl.Asker(a.model, a.effort or "xhigh", a.workers, "drills_cache.jsonl")
    try:
        if a.step == "footwork":  # marks a book built before this step existed; build does it by itself
            cards = _load()
            footwork(cards, ask)
            _save(cards, {})
            return 0
        if a.step == "audit":
            from strokebank.drillcheck import audit
            return audit(a.n, ask, a.sports, a.seed)
        return build(a.sports, ask) if a.step == "build" else link(ask, a.sports)
    except PlanLimit as exc:
        print(f"STOPPED on the plan's limit or login: {exc}. Every answer so far is kept; run it again to go on.")
        return 3
    finally:
        print(f"{ask.asked} questions, {ask.tokens['in']:,} tokens in, {ask.tokens['out']:,} out", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
