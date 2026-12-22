"""Is "fault or fix" in the picture, or only in the coach's words? YouTube-derived: coaching model use only, no media
shown.

cuejudge reads the caption while it decides whether the player on screen is showing the fault or the fix, so "don't
let your elbow drop" may push it towards fault whatever the stills show. This asks again without the words:

1. Claude, seeing only the fault and the fix as text, writes both as plain descriptions of a body, with nothing
   that says which one is wanted. Pairs a still could not show (timing, feel, the ball's flight) are set aside.
2. Claude, seeing only the stills and the two descriptions as A and B in a coin-flip order, says which one the
   player matches: A, B, neither, or cannot tell. No caption, title, stroke, or hint that one is a fault.
3. The control asks 2 again with another clip's stills of the same sport. Claude knows good technique and could
   guess; if the answers agree with the old label just as often on the wrong stills, they are guesses.

    python -m strokebank.blind run    [--n 300] [--effort xhigh]
        n comparison clips (half labelled fault, half fix) and every clip with a learner on screen -> judged_blind.jsonl
    python -m strokebank.blind run --all                   # every clip labelled fault or fix, learners first
    python -m strokebank.blind control [--effort xhigh]    # -> judged_blind_control.jsonl
    python -m strokebank.blind stats

Uses the signed-in Claude plan. Exit 3: the plan's limit; run it again later, it resumes. It changes no other file.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
import sys
from typing import Literal

from pydantic import BaseModel, Field

from strokebank import cuejudge
from strokebank.planclaude import OPUS, ask, text_block
from strokebank.youtube import LABEL, PROVENANCE, _read_jsonl

PAIRS = "blind_pairs.jsonl"
OUT = "judged_blind.jsonl"
CONTROL = "judged_blind_control.jsonl"
TEXT_BATCH = 30
MIN_STILLS = 3
# words that would tell the second question which description is the wanted one
TELLS = re.compile(r"\b(too|wrong(ly)?|(in)?correct(ly)?|proper(ly)?|should|must|avoid|mistakes?|faults?|faulty|good|"
                   r"bad(ly)?|better|best|ideal|instead|enough|poor(ly)?|don'?t|never|keep|make sure|fix(ed)?)\b", re.I)


class Pair(BaseModel):
    item: int
    visible: bool = Field(description="A few stills of the stroke could show the difference between the two")
    fault_looks: str = Field(description="What a camera sees when the player has the fault, 6 to 16 words")
    fix_looks: str = Field(description="What a camera sees when the player does what the coach asks, 6 to 16 words")


class Pairs(BaseModel):
    pairs: list[Pair]


PAIR_SYSTEM = """You turn a coach's fault and instruction into two neutral descriptions of a body, for a blind test.
For each item write what a camera would see in a player with the fault, and in a player doing what the coach asks.
Both descriptions name the same body part at the same moment of the stroke, have the same form and about the same
length, and differ only in the position or movement itself. State positions plainly ("At contact the elbow is
pressed against the ribs" / "At contact the elbow is a forearm's length away from the ribs"). Never hint which one is
wanted: no words such as too, wrong, correct, proper, should, enough, better, keep, avoid, no praise and no blame.
Set visible to false when still pictures could not show the difference: timing, feel, effort, thoughts, ball flight."""


class Look(BaseModel):
    clip: int = Field(description="The clip number this answer is for")
    seen: str = Field(description="What that body part is doing in the stills, at most 15 words")
    answer: Literal["A", "B", "neither", "cant_tell"]
    sure: Literal["low", "medium", "high"] = Field(description="How clearly the stills settle it; low for cant_tell")
    marked: bool = Field(description="Words, ticks, crosses or arrows drawn on the stills comment on the technique")


class Looks(BaseModel):
    clips: list[Look] = Field(description="One answer per clip, in order")


LOOK_SYSTEM = """You look at stills of people playing sport and say which of two descriptions the body matches.
Each clip has up to four stills in time order, spread over about ten seconds, and two descriptions, A and B.
Look at the body part first and write down what it is doing, then answer A, B, neither (it is clearly doing something
else) or cant_tell (the moment, angle or detail is not visible). Go only by the body in the stills. Do not choose the
description that sounds like better technique, and do not go by words or marks drawn on the picture. A guess is worse
than cant_tell."""


def swapped(key: str) -> bool:
    """The coin flip, fixed per clip: True means the fix is A."""
    return hashlib.sha1(f"blind:{key}".encode()).digest()[0] % 2 == 1


def as_label(key: str, answer: str) -> str:
    if answer not in ("A", "B"):
        return answer
    return "fix" if (answer == "A") == swapped(key) else "fault"


def pool() -> dict[str, dict]:
    """Label rows with a usable fault or fix label, both texts, and enough stills to look at on this machine."""
    best = cuejudge.best_judgements()
    out = {}
    for r in _read_jsonl(cuejudge.WORK / "labels.jsonl"):
        k = cuejudge.key_of(r)
        j = best.get(k)
        if (j and j["usable"] and j["frames_show"] in ("fault", "fix") and j["fault"].strip() and j["cue"].strip()
                and len(r.get("frames", [])) >= MIN_STILLS and cuejudge.stills_here(r)):
            out[k] = {**r, "fault": j["fault"], "cue": j["cue"], "body_part": j["body_part"], "phase": j["phase"],
                      "stroke": j["stroke"], "frames_show": j["frames_show"],
                      "group": "learner" if j["on_screen"] == "student" else "comparison"}
    return out


def sample(rows: dict[str, dict], n: int, pairs: dict[str, dict]) -> list[str]:
    """Clips that still need descriptions. Comparison clips are topped up to n that can be asked about, half labelled
    fault and half fix (so always answering "fix" scores 50%), at most one per video; plus every learner clip."""
    out = sorted(k for k in rows if rows[k]["group"] == "learner" and k not in pairs)
    mine = [k for k in rows if rows[k]["group"] == "comparison"]
    videos = {rows[k]["video"] for k in mine if k in pairs}
    for want in ("fault", "fix"):
        short = n // 2 - sum(k in pairs and pairs[k]["ok"] and rows[k]["frames_show"] == want for k in mine)
        keys = sorted(k for k in mine if rows[k]["frames_show"] == want and k not in pairs)
        random.Random(7).shuffle(keys)
        for k in keys:
            if short <= 0:
                break
            if rows[k]["video"] not in videos:
                videos.add(rows[k]["video"])
                out.append(k)
                short -= 1
    return out


def write_pairs(rows: list[dict], model: str, effort: str, key=cuejudge.key_of) -> tuple[dict[str, dict], dict]:
    lines = [f"{i}. {r['sport']}, {r['stroke']}, {r['phase'].replace('_', ' ')}, {r['body_part']}. "
             f"Fault: {r['fault']}. Coach asks: {r['cue']}" for i, r in enumerate(rows)]
    got, use = ask("\n".join(lines), Pairs, PAIR_SYSTEM, model, effort)
    return as_pairs(got, [key(r) for r in rows]), use


def as_pairs(got: Pairs, keys: list[str]) -> dict[str, dict]:
    """Key -> its two descriptions, and whether they may be used: a still can show them and the words do not tell."""
    out: dict[str, dict] = {}
    for p in got.pairs:
        if 0 <= p.item < len(keys) and (k := keys[p.item]) not in out:
            tell = bool(TELLS.search(p.fault_looks) or TELLS.search(p.fix_looks))
            out[k] = {"fault_looks": p.fault_looks, "fix_looks": p.fix_looks, "ok": p.visible and not tell,
                      "why_not": "" if p.visible and not tell else "gives it away" if p.visible else "not visible"}
    return out


def look_content(rows: list[dict]) -> list[dict]:
    """What the second question sees: stills and two descriptions. Nothing else about the clip may be added here."""
    out = [text_block(f"Answer for each of these {len(rows)} clips on its own.")]
    for i, r in enumerate(rows):
        a, b = (r["fix_looks"], r["fault_looks"]) if swapped(r["key"]) else (r["fault_looks"], r["fix_looks"])
        out.append(text_block(f"--- clip {i} ---\nA: {a}\nB: {b}\nStills: {len(r['frames'])}"))
        out += [cuejudge._image_block(cuejudge.WORK / "frames" / f) for f in r["frames"]]
    return out


def look(rows: list[dict], model: str, effort: str) -> tuple[dict[str, dict], dict]:
    got, use = ask(look_content(rows), Looks, LOOK_SYSTEM, model, effort)
    out: dict[str, dict] = {}
    for x in got.clips:
        if 0 <= x.clip < len(rows) and (k := rows[x.clip]["key"]) not in out:
            out[k] = {"answer": as_label(k, x.answer), "sure": x.sure, "seen": x.seen, "marked": x.marked,
                      "fix_was": "A" if swapped(k) else "B"}
    return out, use


def with_other_stills(rows: list[dict]) -> list[dict]:
    """Each clip's descriptions with another video's stills: the same sport, and the same stroke where there is one."""
    out = []
    for i, r in enumerate(rows):
        others = [o for o in rows if o["sport"] == r["sport"] and o["video"] != r["video"]]
        near = [o for o in others if o["stroke"].lower() == r["stroke"].lower()] or others
        if near:
            out.append({**r, "frames": random.Random(f"{i}:{r['key']}").choice(near)["frames"]})
    return out


def run(n: int, model: str, effort: str, workers: int, control: bool, every: bool = False) -> int:
    rows = pool()
    path = cuejudge.WORK / PAIRS
    pairs = {p["key"]: p for p in _read_jsonl(path)}
    for _ in range(0 if control else 5):  # pairs that stills cannot show are set aside, so top up a few times
        need = [rows[k] for k in (sorted(rows.keys() - pairs.keys(), key=lambda k: (rows[k]["group"] != "learner", k))
                                  if every else sample(rows, n, pairs))]
        if not need:
            break
        print(f"{len(need)} pairs of descriptions to write", flush=True)
        _, stop = cuejudge.in_batches(
            need, lambda b: write_pairs(b, model, effort),
            lambda k, p: cuejudge._append(path, {"key": k, "model": f"plan:{model}", **PROVENANCE, **p}),
            workers, TEXT_BATCH)
        if stop:
            return 3
        pairs = {p["key"]: p for p in _read_jsonl(path)}
    out = cuejudge.WORK / (CONTROL if control else OUT)
    done = {r["key"] for r in _read_jsonl(out)}
    ready = [{**rows[k], **pairs[k], "key": k} for k in pairs if k in rows and pairs[k]["ok"]]
    if control:  # the comparison clips only, and the same ones the real question saw
        seen = {r["key"] for r in _read_jsonl(cuejudge.WORK / OUT)}
        ready = with_other_stills([r for r in ready if r["group"] == "comparison" and r["key"] in seen])
        ready = sorted(ready, key=lambda r: hashlib.sha1(r["key"].encode()).hexdigest())[:n]
    todo = [r for r in ready if r["key"] not in done]
    print(f"{len(todo)} clips to look at{' with the wrong stills' if control else ''}", flush=True)
    _, stop = cuejudge.in_batches(
        todo, lambda b: look(b, model, effort),
        lambda k, a: cuejudge._append(out, {"key": k, "model": f"plan:{model}", "effort": effort, "label": LABEL,
                                            "commercial_ok": False, **PROVENANCE, **a}), workers) if todo else (0, "")
    stats()
    return 3 if stop else 0


def kappa(pairs: list[tuple[str, str]]) -> float:
    """Agreement beyond what the two sets of answers would reach by chance: 0 is chance, 1 is perfect."""
    n = len(pairs)
    if not n:
        return float("nan")
    same = sum(a == b for a, b in pairs) / n
    chance = sum((sum(a == v for a, _ in pairs) / n) * (sum(b == v for _, b in pairs) / n) for v in ("fault", "fix"))
    return (same - chance) / (1 - chance) if chance < 1 else 0.0


def summary(answers: list[dict], label: dict[str, str]) -> str:
    rows = [(label[r["key"]], r["answer"]) for r in answers if r["key"] in label]
    clear = [(a, b) for a, b in rows if b in ("fault", "fix")]
    if not clear:
        return f"{len(rows)} clips, none with a clear answer"
    says = {v: [b for a, b in clear if a == v] for v in ("fault", "fix")}
    return (f"{len(rows)} clips: {len(clear)} clear, {sum(b == 'neither' for _, b in rows)} neither, "
            f"{sum(b == 'cant_tell' for _, b in rows)} can't tell. Of the clear ones "
            f"{sum(a == b for a, b in clear) / len(clear):.0%} match the old label (kappa {kappa(clear):.2f}); "
            + "; ".join(f"labelled {v}: {sum(b == v for b in bs)}/{len(bs)} say {v}" for v, bs in says.items()))


def stats() -> int:
    rows = pool()
    label = {k: r["frames_show"] for k, r in rows.items()}
    pairs = _read_jsonl(cuejudge.WORK / PAIRS)
    print(f"pairs written {len(pairs)}: usable {sum(p['ok'] for p in pairs)}, "
          f"not visible in stills {sum(p['why_not'] == 'not visible' for p in pairs)}, "
          f"wording gave it away {sum(p['why_not'] == 'gives it away' for p in pairs)}")
    real = _read_jsonl(cuejudge.WORK / OUT)
    for group in ("comparison", "learner"):
        got = [r for r in real if rows.get(r["key"], {}).get("group") == group]
        if got:
            print(f"{group} clips: {summary(got, label)}")
            print(f"  without marks drawn on the picture: {summary([r for r in got if not r['marked']], label)}")
    if wrong := _read_jsonl(cuejudge.WORK / CONTROL):
        print(f"control, wrong stills: {summary(wrong, label)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.blind")
    ap.add_argument("step", choices=("run", "control", "stats"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--all", action="store_true", help="run only: every clip labelled fault or fix")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    print(LABEL)
    if a.step == "stats":
        return stats()
    return run(a.n, OPUS, a.effort, a.workers, a.step == "control", a.all)


if __name__ == "__main__":
    sys.exit(main())
