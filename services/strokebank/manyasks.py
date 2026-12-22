"""Many questions about one clip: which of other coaches' faults and fixes does this body show? YouTube-derived:
coaching model use only, no media shown.

A clip's own label says one thing about one body part, and strokebank.blind could settle it from the stills in under
half of the clips. But every clip shows a whole body, and the bank holds two thousand neutral descriptions of a fault
and its fix. So each clip is asked its own pair, if it has one, and up to six pairs from other channels' clips of the
same sport and stroke, on different body parts, still by still. Claude sees the stills and the descriptions, A and B in
a coin-flip order; no caption, title, stroke, or hint that one of them is a fault.

    python -m strokebank.manyasks pairs            # descriptions for clips whose coach named no fault -> cue_pairs.jsonl
    python -m strokebank.manyasks run   [--n 200]  # clips in a random but fixed order -> judged_many.jsonl
    python -m strokebank.manyasks wrong [--n 50]   # the first n again, with another clip's stills
    python -m strokebank.manyasks again [--n 50]   # the first n again, as they were but A and B the other way round
    python -m strokebank.manyasks list ASKS.jsonl [--share 1/2]  # the questions in a file -> judged_more.jsonl
    python -m strokebank.manyasks stats

`list` takes rows {"key": clip, "asked_key": whose pair of descriptions} in the order they matter, so another model can
pick the questions most likely to have an answer. --share 1/2 and 2/2 split a file between two machines, by clip.

What to trust: `again` should agree with `run` and `wrong` should agree with neither the label nor `run` beyond what a
question's usual answer gives (nearly every server's arm goes up). An answer about another coach's pair has no label
to check it against, so the repeat is the only test it gets.

Uses the signed-in Claude plan. Exit 3: the plan's limit; run it again later, it resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from strokebank import blind, cuejudge
from strokebank import cuelibrary as cl
from strokebank.insidepairs import still_times
from strokebank.planclaude import OPUS, ask, text_block
from strokebank.tweakpairs import TEXTS, clips, words
from strokebank.youtube import LABEL, PROVENANCE, _read_jsonl

SCHEMA = "still-answer-v1"
CUE_PAIRS = "cue_pairs.jsonl"
OUT = {"run": "judged_many.jsonl", "wrong": "judged_many_wrong.jsonl", "again": "judged_many_again.jsonl"}
ONE_PERSON = ("coach_demo", "student", "pro_player")
OTHERS = 6
MORE, MOST_IN_A_CALL = "judged_more.jsonl", 8

CUE_PAIR_SYSTEM = blind.PAIR_SYSTEM.replace(
    "You turn a coach's fault and instruction into", "You turn a coach's instruction into").replace(
    "For each item write what a camera would see in a player with the fault, and in a player doing what the coach asks.",
    "The coach did not name the fault. For each item write what a camera would see in a player doing what the coach "
    "asks (fix_looks), and in a club player who does not do it, in the most usual way (fault_looks).")


class Answer(BaseModel):
    question: int
    seen: str = Field(description="What that body part does from still to still, at most 12 words")
    stills: list[Literal["A", "B", "neither", "cant_tell"]] = Field(description="One answer per still, in order")
    sure: Literal["low", "medium", "high"] = Field(description="How clearly the stills settle it; low if none does")


class ClipAnswers(BaseModel):
    people: Literal["one", "several_in_turn", "two_in_one_picture", "unclear"] = Field(
        description="one: the same person does the stroke in every still; two_in_one_picture: two bodies side by side")
    marked: bool = Field(description="Words, ticks, crosses or arrows drawn on the stills comment on the technique")
    answers: list[Answer] = Field(description="One per question, in order")


SYSTEM = """You look at stills of one clip of a person playing sport and say, still by still, which of two descriptions
the body matches. There are up to four stills in time order, spread over about ten seconds, and several questions, each
with two descriptions, A and B, of one body part. Take each question on its own. Look at the body part first and write
down what it does from still to still. Then answer for each still: A, B, neither (the body is at that moment of the
stroke and clearly does something else) or cant_tell (another moment of the stroke, or the detail is not visible).
The questions were written for other clips, so many do not fit this one: cant_tell in every still is a common and useful
answer. All four stills may match the same description. Go only by the body, not by words or marks drawn on the
picture. Do not choose the description that is better technique. A guess is worse than cant_tell."""


# ---------------------------------------------------------------- the questions
def write_missing_pairs(effort: str, workers: int) -> int:
    """A pair of descriptions for every clip labelled fault or fix whose coach named no fault."""
    path = cuejudge.WORK / CUE_PAIRS
    done = {p["key"] for p in _read_jsonl(path)}
    rows = [c for cs in clips().values() for c in cs
            if c["frames_show"] in ("fault", "fix") and not c["fault"].strip() and c["cue"].strip()]
    todo = [c for c in rows if c["key"] not in done]
    print(f"{len(rows)} clips with an instruction but no fault named, {len(todo)} to write", flush=True)

    def write(part: list[dict]) -> tuple[dict[str, dict], dict]:
        lines = [f"{i}. {r['sport']}, {r['stroke']}, {r['phase'].replace('_', ' ')}, {r['body_part']}. "
                 f"Coach asks: {r['cue']}" for i, r in enumerate(part)]
        got, use = ask("\n".join(lines), blind.Pairs, CUE_PAIR_SYSTEM, OPUS, effort)
        return blind.as_pairs(got, [r["key"] for r in part]), use

    _, stop = cuejudge.in_batches(todo, write, lambda k, p: cuejudge._append(
        path, {"key": k, "model": f"plan:{OPUS}", "from": "cue_alone", **PROVENANCE, **p}), workers, blind.TEXT_BATCH)
    return 3 if stop else 0


def bank(rows: dict[str, dict]) -> dict[str, dict]:
    """Every usable pair, under the key of the clip it was written for."""
    out: dict[str, dict] = {}
    for name in (blind.PAIRS, TEXTS, CUE_PAIRS):
        for p in _read_jsonl(cuejudge.WORK / name):
            key = p["key"].split("|")[-1]  # a pair of clips: the one that shows the fix
            if p["ok"] and key in rows and key not in out:
                r = rows[key]
                out[key] = {"asked_key": key, "fault_looks": p["fault_looks"], "fix_looks": p["fix_looks"],
                            **{f: r[f] for f in ("sport", "family", "body_part", "phase", "video")},
                            "channel": r.get("channel") or r["video"]}
    return out


def rows_with_family(asker) -> dict[str, dict]:
    """Every usable clip with stills, and the cue library's name for its stroke."""
    rows = {c["key"]: c for cs in clips().values() for c in cs}
    cues, out = cl.cue_rows(captions=False), {}
    for sport in sorted({r["sport"] for r in rows.values()}):
        fam = cl.families(sport, [c for c in cues if c["sport"] == sport], asker)
        for k, r in rows.items():
            if r["sport"] == sport:
                name = cl.norm(r["stroke"]) or "general"
                out[k] = {**r, "family": fam.get(name, name)}
    return out


def pick(clip: dict, pairs: list[dict], n: int = OTHERS) -> list[dict]:
    """n pairs from other channels for this clip, the same ones every time: new body parts first, then other moments."""
    pool = [p for p in pairs if p["channel"] != (clip.get("channel") or clip["video"]) and p["video"] != clip["video"]]
    pool.sort(key=lambda p: p["asked_key"])
    random.Random(f"many:{clip['key']}").shuffle(pool)
    own = [clip["own"]] if clip.get("own") else []
    out, parts = [], {w for p in own for w in words(p["body_part"])}
    for p in pool:
        if len(out) < n and words(p["body_part"]) and not words(p["body_part"]) & parts:
            out.append(p)
            parts |= words(p["body_part"])
    moments = {(frozenset(words(p["body_part"])), p["phase"]) for p in own + out}
    for p in pool:
        m = (frozenset(words(p["body_part"])), p["phase"])
        if len(out) < n and p not in out and m not in moments:
            out.append(p)
            moments.add(m)
    return out


def ready(asker) -> list[dict]:
    """One row per clip with one person on screen, with its questions, in a random but fixed order."""
    rows = rows_with_family(asker)
    pairs = bank(rows)
    by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in pairs.values():
        by[(p["sport"], p["family"])].append(p)
    out: dict[str, dict] = {}
    for k in sorted(rows, key=lambda k: (k not in pairs, k)):  # a clip with two cues is asked once, with its own pair
        r = rows[k]
        if r["on_screen"] in ONE_PERSON and r["skeleton"] not in out:
            r = {**r, "own": pairs.get(k)}
            r["asks"] = ([r["own"]] if r["own"] else []) + pick(r, by[(r["sport"], r["family"])])
            if r["asks"]:
                out[r["skeleton"]] = r
    return sorted(out.values(), key=lambda r: hashlib.sha1(f"many:{r['key']}".encode()).hexdigest())


# ---------------------------------------------------------------- asking
def fix_is_a(clip: str, asked: str, turned: bool) -> bool:
    return (hashlib.sha1(f"many:{clip}:{asked}".encode()).digest()[0] % 2 == 1) != turned


def content(r: dict, turned: bool) -> list[dict]:
    """The stills and the descriptions. Nothing else about the clip may be added here."""
    out = [text_block(f"Stills: {len(r['frames'])}")]
    out += [cuejudge._image_block(cuejudge.WORK / "frames" / f) for f in r["frames"]]
    lines = []
    for i, q in enumerate(r["asks"]):
        a, b = q["fault_looks"], q["fix_looks"]
        if fix_is_a(r["key"], q["asked_key"], turned):
            a, b = b, a
        lines.append(f"Question {i}\nA: {a}\nB: {b}")
    return out + [text_block("\n\n".join(lines))]


def look(r: dict, turned: bool, effort: str) -> tuple[dict[str, list[dict]], dict]:
    got, use = ask(content(r, turned), ClipAnswers, SYSTEM, OPUS, effort)
    out: dict[int, dict] = {}
    for x in got.answers:
        if 0 <= x.question < len(r["asks"]) and x.question not in out and len(x.stills) == len(r["frames"]):
            q = r["asks"][x.question]
            a, b = ("fix", "fault") if fix_is_a(r["key"], q["asked_key"], turned) else ("fault", "fix")
            out[x.question] = {
                "asked_key": q["asked_key"], "own": q["asked_key"] == r["key"],
                **{f: q[f] for f in ("body_part", "phase")}, "stills_say": [{"A": a, "B": b}.get(s, s) for s in x.stills],
                "sure": x.sure, "seen": x.seen, "people": got.people, "marked": got.marked}
    return ({r["key"]: list(out.values())} if out else {}), use


def other_stills(rows: list[dict]) -> list[dict]:
    """The same questions over the stills of another video's clip, same sport and stroke where there is one."""
    out = []
    for r in rows:
        far = [o for o in rows if o["sport"] == r["sport"] and o["video"] != r["video"]]
        near = [o for o in far if o["family"] == r["family"]] or far
        if near:
            o = near[int(hashlib.sha1(r["key"].encode()).hexdigest(), 16) % len(near)]
            out.append({**r, "frames": o["frames"], "window_s": o["window_s"]})
    return out


def listed(asks: list[dict], rows: dict[str, dict], pairs: dict[str, dict], done: set[tuple[str, str]],
           share: tuple[int, int] = (1, 1)) -> tuple[list[dict], int]:
    """The questions of a list that can be asked and have not been, up to eight about one clip in a call, in the list's
    order; and how many had no stills or no pair here."""
    out, room, missing, seen = [], {}, 0, set(done)
    for a in asks:
        k, q = a["key"], a["asked_key"]
        if hashlib.sha1(f"share:{k}".encode()).digest()[0] % share[1] != share[0] - 1 or (k, q) in seen:
            continue
        seen.add((k, q))
        if k not in rows or q not in pairs:
            missing += 1
            continue
        if k not in room or len(room[k]["asks"]) == MOST_IN_A_CALL:
            room[k] = {**rows[k], "asks": []}
            out.append(room[k])
        room[k]["asks"].append(pairs[q])
    return out, missing


def as_row(r: dict, a: dict, effort: str) -> dict:
    return {"schema": SCHEMA, "key": r["key"], "skeleton": r["skeleton"], "sport": r["sport"], "stroke": r["family"],
            "on_screen": r["on_screen"], "still_t": still_times(r), **a, "model": f"plan:{OPUS}", "effort": effort,
            "label": LABEL, "commercial_ok": False, **PROVENANCE}


def run_list(path: str, share: str, n: int | None, effort: str, workers: int) -> int:
    rows, out = rows_with_family(cl.Asker(OPUS, "xhigh", workers)), cuejudge.WORK / MORE
    done = {(r["key"], r["asked_key"]) for name in (MORE, OUT["run"]) for r in _read_jsonl(cuejudge.WORK / name)}
    part, of = map(int, share.split("/"))
    asks = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    calls, missing = listed(asks, rows, bank(rows), done, (part, of))
    print(f"{len(asks)} listed; share {share}: {sum(len(c['asks']) for c in calls)} questions to ask in {len(calls)} calls, "
          f"{missing} left out (no stills or no pair of descriptions here)", flush=True)

    def ask_one(b: list[tuple[int, dict]]) -> tuple[dict, dict]:
        got, use = look(b[0][1], False, effort)
        return {b[0][0]: got.get(b[0][1]["key"], [])}, use

    _, stop = cuejudge.in_batches(list(enumerate(calls))[:n], ask_one, lambda i, answers: [
        cuejudge._append(out, as_row(calls[i], a, effort)) for a in answers], workers, 1)
    said = [verdict(r) for r in _read_jsonl(out)]
    print(f"{MORE}: {len(said)} questions: " + ", ".join(
        f"{v} {said.count(v)}" for v in ("fault", "fix", "both", "unclear")))
    return 3 if stop else 0


def run(step: str, n: int | None, effort: str, workers: int) -> int:
    rows = ready(cl.Asker(OPUS, "xhigh", workers))
    print(f"{len(rows)} clips, {sum(len(r['asks']) for r in rows)} questions", flush=True)
    rows = other_stills(rows)[:n] if step == "wrong" else rows[:n]
    path = cuejudge.WORK / OUT[step]
    done = {r["key"] for r in _read_jsonl(path)}
    by = {r["key"]: r for r in rows}

    def save(k: str, answers: list[dict]) -> None:
        for a in answers:
            cuejudge._append(path, as_row(by[k], a, effort))

    todo = [r for r in rows if r["key"] not in done]
    _, stop = cuejudge.in_batches(todo, lambda b: look(b[0], step == "again", effort), save, workers, 1)
    stats()
    return 3 if stop else 0


# ---------------------------------------------------------------- how far to trust it
def verdict(r: dict) -> str:
    """One word for a clip: fault or fix where the clear stills agree, both where they do not, else unclear."""
    clear = {s for s in r["stills_say"] if s in ("fault", "fix")}
    return clear.pop() if len(clear) == 1 else "both" if clear else "unclear"


def compare(a: list[dict], b: list[dict]) -> str:
    """Agreement of two sets of answers to the same questions, where both are clear."""
    other = {(r["key"], r["asked_key"]): verdict(r) for r in b}
    both = [(verdict(r), other[k]) for r in a if (k := (r["key"], r["asked_key"])) in other]
    clear = [(x, y) for x, y in both if x in ("fault", "fix") and y in ("fault", "fix")]
    if not clear:
        return f"{len(both)} questions in both, none clear in both"
    return (f"{len(both)} questions in both, {len(clear)} clear in both: {sum(x == y for x, y in clear) / len(clear):.0%} "
            f"the same (kappa {blind.kappa(clear):.2f})")


def stats() -> int:
    label = {k: j["frames_show"] for k, j in cuejudge.best_judgements().items()}
    got = {step: _read_jsonl(cuejudge.WORK / name) for step, name in OUT.items()}
    for step, rows in got.items():
        if not rows:
            continue
        said = [verdict(r) for r in rows]
        own = [(label[r["key"]], verdict(r)) for r in rows if r["own"] and label.get(r["key"]) in ("fault", "fix")]
        clear = [(a, b) for a, b in own if b in ("fault", "fix")]
        print(f"{step}: {len({r['key'] for r in rows})} clips, {len(rows)} questions: " + ", ".join(
            f"{v} {said.count(v)}" for v in ("fault", "fix", "both", "unclear"))
              + f"; stills with a clear answer {sum(s in ('fault', 'fix') for r in rows for s in r['stills_say'])}")
        if clear:
            print(f"  own pair: {len(own)} asked, {len(clear)} clear, {sum(a == b for a, b in clear)} match the label "
                  f"(kappa {blind.kappa(clear):.2f})")
    for step in ("again", "wrong"):
        if got[step]:
            print(f"run and {step}: {compare(got['run'], got[step])}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.manyasks")
    ap.add_argument("step", choices=("pairs", *OUT, "list", "stats"))
    ap.add_argument("file", nargs="?", help="list: the questions to ask")
    ap.add_argument("--share", default="1/1", help="list: this machine's part of the file, for example 1/2")
    ap.add_argument("--n", type=int, help="only the first n clips (list: calls)")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    print(LABEL)
    if a.step == "stats":
        return stats()
    if a.step == "pairs":
        return write_missing_pairs(a.effort, a.workers)
    if a.step == "list":
        return run_list(a.file or ap.error("list needs a file of questions"), a.share, a.n, a.effort, a.workers)
    return run(a.step, a.n if a.step == "run" else a.n or 50, a.effort, a.workers)


if __name__ == "__main__":
    sys.exit(main())
