"""The fault and the fix inside one clip: "not like this, like this" said in ten seconds. YouTube-derived: coaching
model use only, no media shown.

strokebank.tweakpairs joins two clips of a video. Many coaches show both inside one clip, and the first pass labelled
those both_side_by_side with the caption in view. Here Claude sees the clip's stills one by one with two neutral
descriptions and no caption, and says which description each still matches. That gives a moment of the fault and a
moment of the fix, by the same person, seconds apart, in one skeleton file.

Verified: one person in every still used, not two bodies compared in one picture, at least one still that matches the
fault and one that matches the fix. The control pairs each clip's stills with another video's descriptions, so what
comes back verified there is a false alarm.

    python -m strokebank.insidepairs run     [--effort xhigh] [--workers 2]   # -> inside_pairs.jsonl
    python -m strokebank.insidepairs control [--n 150]                        # -> inside_control.jsonl
    python -m strokebank.insidepairs stats

Uses the signed-in Claude plan. Exit 3: the plan's limit; run it again later, it resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from typing import Literal

from pydantic import BaseModel, Field

from strokebank import blind, cuejudge
from strokebank.planclaude import OPUS, ask, text_block
from strokebank.tweakpairs import FROM_FIX, clips, describe
from strokebank.youtube import LABEL, N_KEYFRAMES, PROVENANCE, _read_jsonl

SCHEMA = "inside-pair-v1"
OUT = "inside_pairs.jsonl"
CONTROL = "inside_control.jsonl"
BATCH = 6


class Split(BaseModel):
    clip: int = Field(description="The clip number this answer is for")
    seen: str = Field(description="What that body part does from still to still, at most 25 words")
    people: Literal["one", "several_in_turn", "two_in_one_picture", "unclear"] = Field(
        description="one: the same person does the stroke in every still; two_in_one_picture: two bodies side by side")
    stills: list[Literal["A", "B", "neither", "cant_tell"]] = Field(description="One answer per still, in order")
    marked: bool = Field(description="Words, ticks, crosses or arrows drawn on the stills comment on the technique")


class Splits(BaseModel):
    clips: list[Split] = Field(description="One answer per clip, in order")


SYSTEM = """You look at stills of people playing sport and say, still by still, which of two descriptions the body
matches. Each clip has up to four stills in time order, spread over about ten seconds, and two descriptions, A and B.
Look at the body part first and write down what it does from still to still. Then answer for each still on its own: A,
B, neither (the body is at that moment of the stroke and clearly does something else) or cant_tell (another moment of
the stroke, or the detail is not visible). All four may match the same description, and often none can be told. Go
only by the bodies, not by words or marks drawn on the picture. Do not choose the description that is better
technique. A guess is worse than cant_tell."""


def candidates() -> list[dict]:
    return sorted((c for cs in clips().values() for c in cs
                   if c["frames_show"] == "both_side_by_side" and c["fault"].strip() and c["cue"].strip()),
                  key=lambda c: (cuejudge.SPORT_ORDER.index(c["sport"]) if c["sport"] in cuejudge.SPORT_ORDER else 99,
                                 c["key"]))


def fix_is_a(key: str) -> bool:
    return hashlib.sha1(f"inside:{key}".encode()).digest()[0] % 2 == 1


def content(rows: list[dict]) -> list[dict]:
    """Stills and two descriptions. Nothing else about the clip may be added here."""
    out = [text_block(f"Answer for each of these {len(rows)} clips on its own.")]
    for i, r in enumerate(rows):
        a, b = (r["fix_looks"], r["fault_looks"]) if fix_is_a(r["key"]) else (r["fault_looks"], r["fix_looks"])
        out.append(text_block(f"--- clip {i} ---\nA: {a}\nB: {b}\nStills: {len(r['frames'])}"))
        out += [cuejudge._image_block(cuejudge.WORK / "frames" / f) for f in r["frames"]]
    return out


def still_times(row: dict) -> list[float]:
    """When each still was taken, in the video's own seconds: the middle of each quarter of the window."""
    t0, t1 = row["window_s"]
    return [round(t0 + (int(f.rsplit("_", 1)[1].split(".")[0]) + 0.5) * (t1 - t0) / N_KEYFRAMES, 2)
            for f in row["frames"]]


def read(row: dict, x: Split) -> dict:
    a, b = ("fix", "fault") if fix_is_a(row["key"]) else ("fault", "fix")
    says = [{"A": a, "B": b}.get(s, s) for s in x.stills]
    fits = len(says) == len(row["frames"])
    return {"stills_say": says, "people": x.people, "seen": x.seen, "marked": x.marked,
            "verified": fits and x.people == "one" and "fault" in says and "fix" in says}


def split(rows: list[dict], model: str, effort: str) -> tuple[dict[str, dict], dict]:
    got, use = ask(content(rows), Splits, SYSTEM, model, effort)
    out: dict[str, dict] = {}
    for x in got.clips:
        if 0 <= x.clip < len(rows) and rows[x.clip]["key"] not in out:
            out[rows[x.clip]["key"]] = read(rows[x.clip], x)
    return out, use


def run(name: str, model: str, effort: str, workers: int, n: int | None = None) -> int:
    rows = candidates()
    print(f"{len(rows)} clips said to show both", flush=True)
    texts, stop = describe(rows, model, effort, workers)
    if stop:
        return 3
    rows = [{**r, **texts[r["key"]]} for r in rows if texts.get(r["key"], {}).get("ok")]
    if name == CONTROL:
        rows = sorted(rows, key=lambda r: hashlib.sha1(r["key"].encode()).hexdigest())
        rows = [{**r, "window_s": o["window_s"]} for r, o in others(rows)][:n]
    ready = {r["key"]: r for r in rows}
    out = cuejudge.WORK / name
    done = {r["key"] for r in _read_jsonl(out)}
    todo = [r for k, r in ready.items() if k not in done]
    print(f"{len(ready)} can be asked about from stills, {len(todo)} to go", flush=True)

    def save(k: str, a: dict) -> None:
        r = ready[k]
        cuejudge._append(out, {
            "schema": SCHEMA, "key": k, "video": r["video"], **{f: r[f] for f in (*FROM_FIX, "fault", "on_screen")},
            "fault_looks": r["fault_looks"], "fix_looks": r["fix_looks"], "skeleton": r["skeleton"],
            "still_t": still_times(r), "model": f"plan:{model}", "effort": effort, "label": LABEL,
            "commercial_ok": False, **PROVENANCE, **a})

    _, stop = cuejudge.in_batches(todo, lambda b: split(b, model, effort), save, workers, BATCH)
    stats()
    return 3 if stop else 0


def others(rows: list[dict]) -> list[tuple[dict, dict]]:
    """The control: each clip's descriptions with the stills of another video's clip, same stroke where there is one."""
    out = []
    for r in rows:
        far = [o for o in rows if o["sport"] == r["sport"] and o["video"] != r["video"]]
        near = [o for o in far if o["stroke"].lower() == r["stroke"].lower()] or far
        if near:
            o = near[int(hashlib.sha1(r["key"].encode()).hexdigest(), 16) % len(near)]
            out.append(({**r, "frames": o["frames"]}, o))
    return out


def stats() -> int:
    for title, name in (("fault and fix in one clip", OUT), ("control, another clip's descriptions", CONTROL)):
        rows = _read_jsonl(cuejudge.WORK / name)
        if not rows:
            continue
        good = [r for r in rows if r["verified"]]
        people = {p: sum(r["people"] == p for r in rows) for p in sorted({r["people"] for r in rows})}
        print(f"{title}: {len(rows)} looked at, " + ", ".join(f"{p.replace('_', ' ')} {n}" for p, n in people.items()))
        print(f"  verified {len(good)} ({len(good) / len(rows):.0%}) from {len({r['video'] for r in good})} videos, "
              f"{sum(not r['marked'] for r in good)} with nothing drawn on the picture, "
              f"{sum(r['stills_say'].index('fault') < r['stills_say'].index('fix') for r in good)} fault first")
        print("  " + ", ".join(f"{s} {sum(r['sport'] == s for r in good)}" for s in sorted({r["sport"] for r in good})))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.insidepairs")
    ap.add_argument("step", choices=("run", "control", "stats"))
    ap.add_argument("--n", type=int, default=150, help="control only: how many clips")
    ap.add_argument("--effort", default="xhigh")
    ap.add_argument("--model", default=OPUS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.step == "stats":
        return stats()
    return run(OUT if a.step == "run" else CONTROL, a.model, a.effort, a.workers, a.n)


if __name__ == "__main__":
    sys.exit(main())
