"""Which miss a coach page cue is for: the ball in the net, long, wide... Only where the coaches themselves say so.

    python -m strokebank.misses fill  --out DIR [--sports tennis golf]   # adds miss and miss_coaches to DIR/<sport>.json
    python -m strokebank.misses audit --out DIR [--n 60]   # blind check, half of the claims swapped for another miss

Run it after `regroove make`, which saves whose cues stand behind each entry (regroove_backing.json). For each of those
cues Claude reads what the coach said around it in the captions and marks a miss only when the coach says this fault
causes it or this cue cures it, with the words that say so. Code checks that the words are really there and name that
miss, and counts the coaches. `miss` lists the misses two or more coaches name, most first; `miss_coaches` counts every
one that was named, also by one coach. Nothing is filled in from what usually goes with a fault: an entry whose coaches
name no miss has an empty list. YouTube-derived: the coaches' words stay in misses.json in the strokebank folder.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, Field

from strokebank import cuelibrary as cl
from strokebank import drillread
from strokebank.planclaude import OPUS, PlanLimit
from strokebank.regroove import BACKING

FOUND = "misses.json"
BEFORE_S, AFTER_S = 20, 40
IN_A_CALL = 25  # passages
MISSES = {  # sport -> miss -> what it means, and the words one of which a coach uses to say it
    "tennis": {
        "net": ("the ball goes into the net", r"\bnets?\b|\btape\b"),
        "long": ("the ball goes out past the baseline or, on a serve, past the service line",
                 r"\blong\b|\bout\b|\bfl(y|ies|ying|ew)\b|\bsail\w*|\bdeep\b|\bbaseline\b|\bfence\b"),
        "wide": ("the ball goes out over the side line", r"\bwide\b|\bout\b|\bside ?lines?\b|\balleys?\b|\btram ?lines?\b"),
        "short": ("the ball lands short, so the other player can attack it",
                  r"\bshort(er)?\b|\bs[ia]ts? up\b|\bdepth\b|\bfloat\w*|\bservice (line|box)\b"),
        "late": ("the player gets to the ball or meets it too late", r"\blate\b|\bjam\w*|\brush\w*|\bin time\b|\bbehind\b"),
        "double": ("the player serves double faults", r"\bdouble[- ]?fault\w*")},
    "golf": {
        "slice": ("the ball curves right for a right-hander, left for a left-hander", r"\bslic\w+|\bcut\w*"),
        "hook": ("the ball curves left for a right-hander, right for a left-hander", r"\bhook\w*|\bduck\w*|\bsnap\w*"),
        "push": ("the ball starts right of the target for a right-hander and stays there", r"\bpush\w*|\bblock\w*"),
        "pull": ("the ball starts left of the target for a right-hander and stays there", r"\bpull\w*"),
        "fat": ("the club hits the ground before the ball",
                r"\bfat\b|\bchunk\w*|\bheavy\b|\bduff\w*|\bbehind (the|it)\b|\bground (first|before)\b"),
        "thin": ("the club catches the ball low on the face, so it flies too low or too far",
                 r"\bthin\w*|\bskull\w*|\bblad\w+"),
        "top": ("the club hits the top half of the ball", r"\btop(s|ped|ping)?\b"),
        "shank": ("the ball comes off the hosel", r"\bshank\w*|\bhosel\b|\bsocket\w*"),
        "short": ("the ball finishes short of the target", r"\bshort\b|\bdistance\b"),
        "long": ("the ball runs or flies past the target", r"\blong\b|\bpast\b|\bover the (green|back)\b")}}


class Said(BaseModel):
    passage: int
    miss: str = Field(description="One of the listed misses")
    words: str = Field(description="The 3 to 15 words of the passage that say it, copied exactly")


class AllSaid(BaseModel):
    said: list[Said]


class Verdict(BaseModel):
    claim: int
    says_so: bool


class Verdicts(BaseModel):
    claims: list[Verdict]


SYSTEM = """Each entry is a fault in {sport} and a cue that fixes it, followed by numbered passages: what coaches said while
teaching it, word for word from automatic captions, so some words are misheard. For each passage say which of these misses
that coach says THIS fault causes, or THIS cue cures:
{misses}
Only when the passage itself says so, about this fault or this cue. Not from what you know about {sport}. Not a miss that
belongs to another fault, another shot or the other player, not a place to aim at, and not a word used in another sense
("wide stance", "a long swing", "come to the net"). Copy the words that say it exactly. A passage may name two misses:
give both. Most passages name none: leave those out."""
AUDIT_SYSTEM = """Each claim gives a fault in {sport}, the cue that fixes it, one miss, and what a coach said while teaching
it, from automatic captions. says_so is true only if the coach's own words say that this fault causes that miss, or that
this cue cures it. What you know about {sport} does not count. Answer for every claim once."""


def plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9']+", text.lower()))


def second_of(key: str) -> float:
    """When a cue was said: clip cues are `<clip>.npz#<second>`, caption cues `<video>@<second>`."""
    return float((key.rsplit("#", 1)[1] if ".npz#" in key else key.rsplit("@", 1)[1]).rstrip("+"))


def passages(keys: list[str], cues: dict[str, dict], lines: Callable[[str], list[tuple[int, str]]]) -> list[dict]:
    out = []
    for k in keys:
        if k in cues:
            t, c = second_of(k), cues[k]
            text = " ".join(x for s, x in lines(c["video"]) if t - BEFORE_S <= s <= t + AFTER_S)
            if text:
                out.append({"key": k, "coach": c["channel"] or c["video"], "text": text})
    return out


def real(s: Said, text: str, sport: str) -> bool:
    """The words are in the passage and one of them is a word for that miss."""
    kinds, words = MISSES[sport], plain(s.words)
    return (s.miss in kinds and len(words.split()) >= 2 and words in plain(text)
            and bool(re.search(kinds[s.miss][1], s.words, re.I)))


def find(entries: list[dict], sport: str, backing: dict[str, list[str]], cues: dict[str, dict], lines: Callable,
         ask: Callable) -> dict[str, list[dict]]:
    """Entry id -> [{miss, coach, words, text, key}]."""
    any_word = re.compile("|".join(r for _, r in MISSES[sport].values()), re.I)
    jobs, size, room = [], 0, None
    for e in entries:
        for p in passages(backing.get(e["id"], []), cues, lines):
            if any_word.search(p["text"]):
                if room is None or size >= IN_A_CALL:
                    room, size = [], 0
                    jobs.append(room)
                room.append((e, p))
                size += 1
    system = SYSTEM.format(sport=sport, misses="\n".join(f"{m}: {what}" for m, (what, _) in MISSES[sport].items()))

    def one(job: list[tuple[dict, dict]]) -> list[tuple[str, dict]]:
        text, last = "", None
        for i, (e, p) in enumerate(job):
            if e["id"] != last:
                text += f"\nentry | {', '.join(e['shots'])} | fault: {e['fault']} | cue: {e['cue']}\n"
                last = e["id"]
            text += f"  passage {i}: {p['text']}\n"
        return [(job[s.passage][0]["id"], {"miss": s.miss, "words": s.words, **job[s.passage][1]})
                for s in ask(system, text.strip(), AllSaid).said
                if 0 <= s.passage < len(job) and real(s, job[s.passage][1]["text"], sport)]

    out: dict[str, list[dict]] = defaultdict(list)
    for got in cl.together(ask, one, jobs):
        for i, s in got:
            out[i].append(s)
    return out


def with_misses(entry: dict, said: list[dict]) -> dict:
    coaches: dict[str, set] = defaultdict(set)
    for s in said:
        coaches[s["miss"]].add(s["coach"])
    n = dict(sorted(((m, len(c)) for m, c in coaches.items()), key=lambda x: (-x[1], x[0])))
    return {**entry, "miss": [m for m, k in n.items() if k >= 2], "miss_coaches": n}


def fill(sports: list[str], out: Path, ask: Callable) -> int:
    backing = json.loads((cl.WORK / BACKING).read_text())
    cues, videos, known = {c["key"]: c for c in cl.cue_rows()}, drillread.videos(), {}

    def lines(vid: str) -> list[tuple[int, str]]:
        if vid not in known:
            known[vid] = drillread.lines_in(videos[vid]) if vid in videos else []
        return known[vid]

    path = cl.WORK / FOUND
    found = json.loads(path.read_text()) if path.exists() else {}
    for sport in sports:
        page = out / f"{sport}.json"
        doc = json.loads(page.read_text())
        try:
            said = find(doc["cards"], sport, backing, cues, lines, ask)
        except PlanLimit as exc:
            print(f"STOPPED on the plan's limit or login: {exc}. Run it again to go on.", flush=True)
            return 3
        doc["cards"] = [with_misses(c, said.get(c["id"], [])) for c in doc["cards"]]
        page.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
        found[sport] = said
        path.write_text(json.dumps(found, indent=0))
        n = Counter(m for c in doc["cards"] for m in c["miss"])
        print(f"{sport}: {sum(bool(c['miss']) for c in doc['cards'])} of {len(doc['cards'])} entries name a miss two or "
              f"more coaches talk about, {sum(bool(c['miss_coaches']) for c in doc['cards'])} one that any coach does; "
              + ", ".join(f"{m} {k}" for m, k in n.most_common()), flush=True)
    return 0


def audit(sports: list[str], n: int, out: Path, ask: Callable) -> int:
    """n claims as they are and n with a miss nobody claimed for that passage, shuffled: does the coach say so?"""
    found, rng = json.loads((cl.WORK / FOUND).read_text()), random.Random(0)
    for sport in sports:
        by = {c["id"]: c for c in json.loads((out / f"{sport}.json").read_text())["cards"]}
        claims = [(i, s) for i, ss in found.get(sport, {}).items() if i in by for s in ss]
        said = {(i, s["key"], s["miss"]) for i, s in claims}
        picked = rng.sample(claims, min(n, len(claims)))
        rows = [("claimed", i, s, s["miss"]) for i, s in picked]
        rows += [("swapped", i, s, rng.choice([m for m in MISSES[sport] if (i, s["key"], m) not in said]))
                 for i, s in picked]
        rng.shuffle(rows)
        yes: Counter = Counter()

        def one(part: list[int]) -> list[tuple[str, bool]]:
            text = "\n\n".join(f"claim {j} | {', '.join(by[i]['shots'])} | fault: {by[i]['fault']} | cue: {by[i]['cue']} | "
                               f"miss: {MISSES[sport][m][0]}\n  coach: {s['text']}"
                               for j in part for _, i, s, m in [rows[j]])
            got = {v.claim: v.says_so for v in ask(AUDIT_SYSTEM.format(sport=sport), text, Verdicts).claims}
            return [(rows[j][0], got[j]) for j in part if j in got]

        for part in cl.together(ask, one, cl.chunks(list(range(len(rows))), 20)):
            for kind, ok in part:
                yes[kind, ok] += 1
        print(f"{sport}: the coach says so in {yes['claimed', True]} of {yes['claimed', True] + yes['claimed', False]} "
              f"claims, and in {yes['swapped', True]} of {yes['swapped', True] + yes['swapped', False]} with another miss "
              "put in", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.misses")
    ap.add_argument("step", choices=("fill", "audit"))
    ap.add_argument("--out", type=Path, required=True, help="the folder of the coach page files")
    ap.add_argument("--sports", nargs="*", default=list(MISSES), choices=list(MISSES))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    ask = cl.Asker(OPUS, "xhigh", a.workers)
    return fill(a.sports, a.out, ask) if a.step == "fill" else audit(a.sports, a.n, a.out, ask)


if __name__ == "__main__":
    raise SystemExit(main())
