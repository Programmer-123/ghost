"""Before-and-after pairs from one video: the same person doing the fault and then the fix. YouTube-derived: coaching
model use only, no media shown.

Coaches often show "not like this, like this" with the same body, camera and stroke, and a lesson can show a player
before and after a change. Two such clips differ mostly by the tweak itself, which single clips never tell us.

1. Candidates come from the labels: a clip labelled fault and a clip labelled fix in the same video, same stroke, same
   body part. Those labels were made with the caption in view, so they are only a reason to look.
2. Claude writes the fault and the fix as two neutral descriptions of a body (strokebank.blind does the same).
3. Claude sees both clips' stills in a coin-flip order with the two descriptions, no caption, and says which set
   matches which. A pair is verified when it is one person, one stroke, and each set matches its own description.
4. The control asks 3 about two clips of a video that carry the same label. Those hold no tweak, so every one that
   comes back verified is a false alarm, and their share says how far to trust the verified ones.

    python -m strokebank.tweakpairs run     [--per-video 3] [--effort xhigh] [--workers 2]   # -> tweak_pairs.jsonl
    python -m strokebank.tweakpairs control [--n 100]                                       # -> tweak_control.jsonl
    python -m strokebank.tweakpairs stats

Uses the signed-in Claude plan. Exit 3: the plan's limit; run it again later, it resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from typing import Literal

from pydantic import BaseModel, Field

from strokebank import blind, cuejudge
from strokebank.planclaude import OPUS, ask, text_block
from strokebank.youtube import LABEL, PROVENANCE, _read_jsonl

SCHEMA = "tweak-pair-v1"
TEXTS = "tweak_texts.jsonl"
OUT = "tweak_pairs.jsonl"
CONTROL = "tweak_control.jsonl"
FROM_FIX = ("sport", "stroke", "body_part", "phase", "cue", "scope", "applies_to", "conditions")
BATCH = 5  # pairs to a question: up to eight stills each
SMALL_WORDS = {"the", "and", "of", "to", "front", "back", "left", "right", "lead", "rear", "upper", "lower", "body"}


class Compared(BaseModel):
    pair: int = Field(description="The pair number this answer is for")
    seen: str = Field(description="What that body part does in set 1 and in set 2, at most 25 words")
    same_person: Literal["yes", "no", "unclear"]
    same_stroke: Literal["yes", "no", "unclear"]
    answer: Literal["1=A 2=B", "1=B 2=A", "both A", "both B", "neither", "cant_tell"]
    marked: bool = Field(description="Words, ticks, crosses or arrows drawn on the stills comment on the technique")


class Comparisons(BaseModel):
    pairs: list[Compared] = Field(description="One answer per pair, in order")


SYSTEM = """You compare two sets of stills of people playing sport, set 1 and set 2, and say which of two descriptions
each set matches. The stills in a set are in time order, spread over about ten seconds. Look at the body part first and
write down what it does in each set. Say whether both sets show the same person (face, build, clothes, place) doing the
same kind of stroke. Then answer: 1=A 2=B, 1=B 2=A, both A, both B, neither (at least one set clearly matches neither
description), or cant_tell (the moment, angle or detail is not visible in at least one set). Many pairs show no
difference at all, so only say the sets differ when you can see it. Go only by the bodies. Do not choose the
description that is better technique: either set may show either one."""


def words(s: str) -> set[str]:
    """Body-part words without side or filler, singular: 'front knee' and 'knees' both give {'knee'}."""
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", s.lower())} - {w.rstrip("s") for w in SMALL_WORDS}


def clips() -> dict[str, list[dict]]:
    """video -> its usable clips that have enough stills here, in time order."""
    best, out = cuejudge.best_judgements(), {}
    for r in _read_jsonl(cuejudge.WORK / "labels.jsonl"):
        k = cuejudge.key_of(r)
        j = best.get(k)
        if j and j["usable"] and len(r.get("frames", [])) >= blind.MIN_STILLS and cuejudge.stills_here(r):
            keep = {f: j[f] for f in (*FROM_FIX, "fault", "frames_show", "on_screen")}
            out.setdefault(r["video"], []).append({**r, **keep, "key": k})
    return {v: sorted(rs, key=lambda r: r["advice_t"][0]) for v, rs in out.items()}


def alike(a: dict, b: dict) -> bool:
    """Two different windows of the same stroke that talk about the same body part."""
    return (a["skeleton"] != b["skeleton"] and a["sport"] == b["sport"]
            and a["stroke"].strip().lower() == b["stroke"].strip().lower()
            and bool(words(a["body_part"]) & words(b["body_part"])))


def pair_up(before: dict, after: dict) -> dict:
    """The fault as the coach named it, on either clip, and the instruction said over the clip labelled fix."""
    return {**{f: after[f] for f in FROM_FIX}, "video": after["video"],
            "key": f"{before['key']}|{after['key']}", "fault": before["fault"].strip() or after["fault"].strip(),
            "before": before, "after": after}


def candidates(per_video: int) -> list[dict]:
    """Closest in time first, each fault clip and each fix clip used once, at most per_video from a video."""
    out = []
    for rs in clips().values():
        found = [pair_up(a, b) for a in rs for b in rs
                 if a["frames_show"] == "fault" and b["frames_show"] == "fix" and alike(a, b)]
        used: set[str] = set()
        n = 0
        for p in sorted(found, key=lambda p: abs(p["before"]["advice_t"][0] - p["after"]["advice_t"][0])):
            clip_ids = {p["before"]["skeleton"], p["after"]["skeleton"]}
            if n < per_video and p["fault"] and p["cue"].strip() and not used & clip_ids:
                used |= clip_ids
                n += 1
                out.append(p)
    return sorted(out, key=lambda p: (cuejudge.SPORT_ORDER.index(p["sport"]) if p["sport"] in cuejudge.SPORT_ORDER
                                      else 99, p["key"]))


def same_label_pairs(n: int) -> list[dict]:
    """The control: two clips of one video, alike in every way asked for above, but both labelled fix. One a video."""
    out = []
    for rs in clips().values():
        found = [pair_up(a, b) for i, a in enumerate(rs) for b in rs[i + 1:]
                 if a["frames_show"] == b["frames_show"] == "fix" and alike(a, b)]
        found = [p for p in found if p["fault"] and p["cue"].strip()]
        if found:
            out.append(min(found, key=lambda p: hashlib.sha1(p["key"].encode()).hexdigest()))
    return sorted(out, key=lambda p: hashlib.sha1(p["key"].encode()).hexdigest())[:n]


def flips(key: str) -> tuple[bool, bool]:
    """Two coin flips, fixed per pair: is the after clip set 1, and is the fix description A."""
    h = hashlib.sha1(f"tweak:{key}".encode()).digest()
    return h[0] % 2 == 1, h[1] % 2 == 1


def content(rows: list[dict]) -> list[dict]:
    """Stills and two descriptions. Nothing else about the clips may be added here."""
    out = [text_block(f"Answer for each of these {len(rows)} pairs on its own.")]
    for i, r in enumerate(rows):
        after_first, fix_is_a = flips(r["key"])
        a, b = (r["fix_looks"], r["fault_looks"]) if fix_is_a else (r["fault_looks"], r["fix_looks"])
        out.append(text_block(f"--- pair {i} ---\nA: {a}\nB: {b}"))
        for n, clip in enumerate((r["after"], r["before"]) if after_first else (r["before"], r["after"]), 1):
            out.append(text_block(f"pair {i}, set {n}: {len(clip['frames'])} stills"))
            out += [cuejudge._image_block(cuejudge.WORK / "frames" / f) for f in clip["frames"]]
    return out


def read(key: str, answer: str) -> str:
    """What the answer means: as_labelled, reversed, both_fault, both_fix, neither or cant_tell."""
    after_first, fix_is_a = flips(key)
    if answer in ("both A", "both B"):
        return "both_fix" if (answer == "both A") == fix_is_a else "both_fault"
    if answer in ("1=A 2=B", "1=B 2=A"):
        set1_is_fix = (answer == "1=A 2=B") == fix_is_a
        return "as_labelled" if set1_is_fix == after_first else "reversed"
    return answer


def compare(rows: list[dict], model: str, effort: str) -> tuple[dict[str, dict], dict]:
    got, use = ask(content(rows), Comparisons, SYSTEM, model, effort)
    out: dict[str, dict] = {}
    for x in got.pairs:
        if 0 <= x.pair < len(rows) and (k := rows[x.pair]["key"]) not in out:
            shows = read(k, x.answer)
            # a reversed pair is still one person showing both, but it contradicts the coach's words: set aside
            out[k] = {"shows": shows, "same_person": x.same_person, "same_stroke": x.same_stroke, "seen": x.seen,
                      "marked": x.marked,
                      "verified": shows == "as_labelled" and x.same_person == "yes" and x.same_stroke == "yes"}
    return out, use


def describe(rows: list[dict], model: str, effort: str, workers: int) -> tuple[dict[str, dict], str]:
    """The two neutral descriptions for each pair, written once and kept."""
    path = cuejudge.WORK / TEXTS
    done = {t["key"]: t for t in _read_jsonl(path)}
    _, stop = cuejudge.in_batches(
        [r for r in rows if r["key"] not in done],
        lambda b: blind.write_pairs(b, model, effort, key=lambda r: r["key"]),
        lambda k, t: cuejudge._append(path, {"key": k, "model": f"plan:{model}", **PROVENANCE, **t}), workers,
        blind.TEXT_BATCH)
    return {t["key"]: t for t in _read_jsonl(path)}, stop


def run(rows: list[dict], name: str, model: str, effort: str, workers: int) -> int:
    print(f"{len(rows)} pairs of clips", flush=True)
    texts, stop = describe(rows, model, effort, workers)
    if stop:
        return 3
    out = cuejudge.WORK / name
    done = {r["key"] for r in _read_jsonl(out)}
    ready = {r["key"]: {**r, **texts[r["key"]]} for r in rows if texts.get(r["key"], {}).get("ok")}
    todo = [r for k, r in ready.items() if k not in done]
    print(f"{len(ready)} can be asked about from stills, {len(todo)} to go", flush=True)

    def save(k: str, a: dict) -> None:
        r = ready[k]
        cuejudge._append(out, {
            "schema": SCHEMA, "key": k, "video": r["video"], **{f: r[f] for f in FROM_FIX}, "fault": r["fault"],
            "fault_looks": r["fault_looks"], "fix_looks": r["fix_looks"], "on_screen": r["after"]["on_screen"],
            "before_skeleton": r["before"]["skeleton"], "before_t": r["before"]["advice_t"],
            "after_skeleton": r["after"]["skeleton"], "after_t": r["after"]["advice_t"],
            "model": f"plan:{model}", "effort": effort, "label": LABEL, "commercial_ok": False, **PROVENANCE, **a})

    _, stop = cuejudge.in_batches(todo, lambda b: compare(b, model, effort), save, workers, BATCH)
    stats()
    return 3 if stop else 0


def stats() -> int:
    for title, name in (("fault and fix pairs", OUT), ("control, same label twice", CONTROL)):
        rows = _read_jsonl(cuejudge.WORK / name)
        if not rows:
            continue
        shows = {s: sum(r["shows"] == s for r in rows)
                 for s in ("as_labelled", "reversed", "both_fault", "both_fix", "neither", "cant_tell")}
        good = [r for r in rows if r["verified"]]
        print(f"{title}: {len(rows)} looked at; " + ", ".join(f"{k} {v}" for k, v in shows.items()))
        print(f"  verified {len(good)} ({len(good) / len(rows):.0%}) from {len({r['video'] for r in good})} videos, "
              f"{sum(not r['marked'] for r in good)} with nothing drawn on the picture, "
              f"{sum(r['on_screen'] == 'student' for r in good)} of a learner")
        by = {s: sum(r["sport"] == s for r in good) for s in sorted({r["sport"] for r in good})}
        print("  " + ", ".join(f"{s} {n}" for s, n in by.items()))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.tweakpairs")
    ap.add_argument("step", choices=("run", "control", "stats"))
    ap.add_argument("--per-video", type=int, default=3)
    ap.add_argument("--n", type=int, default=100, help="control only: how many pairs")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--model", default=OPUS)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args(argv)
    if args.step == "stats":
        return stats()
    rows, name = (candidates(args.per_video), OUT) if args.step == "run" else (same_label_pairs(args.n), CONTROL)
    return run(rows, name, args.model, args.effort, args.workers)


if __name__ == "__main__":
    sys.exit(main())
