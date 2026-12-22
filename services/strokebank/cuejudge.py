"""Check YouTube coaching-cue labels with a vision model. YouTube-derived: coaching model use only, no media shown.

The raw label from strokebank.youtube is one auto-caption sentence, and it is noisy: the sentence may not be about
what is on screen, and the person on screen may be showing the fault, the fix, or neither. This stage shows Claude
the caption and the clip's keyframes and asks it to sort that out, then rewrites the cue into one plain, canonical
instruction with a body part, a stroke phase and a direction, so cues from different coaches line up.

Claude only reads and sorts here; it measures nothing. No number from the skeleton is sent or returned.

    python -m strokebank.cuejudge run   [--limit N] [--model claude-sonnet-5-5]
    python -m strokebank.cuejudge audit [--n 200]  # re-judge a random sample with Opus to measure agreement
    python -m strokebank.cuejudge stats
    python -m strokebank.cuejudge plan  [--limit N] [--effort medium] [--workers 2]
        Opus on every clip through the signed-in Claude plan, no API credit -> judged_opus.jsonl. Its answer wins
        over the first pass wherever both exist (best_judgements).
    python -m strokebank.cuejudge efforts [--n 48]   # does more thinking change the answers?

`run` and `audit` need ANTHROPIC_API_KEY in .env.local at the repo root and spend API credit. Output: judged.jsonl (resumes; one row per label).
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
import time
from typing import Literal

from pydantic import BaseModel, Field

from strokebank.planclaude import OPUS
from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl, _write_jsonl

MODEL = "claude-sonnet-5-5"  # cheap enough for tens of thousands of clips; audit with Opus
AUDIT_MODEL = "claude-opus-5-5"
OUT = WORK / "judged.jsonl"
AUDIT_OUT = WORK / "judged_audit.jsonl"
PLAN_OUT = WORK / "judged_opus.jsonl"

Phase = Literal["stance", "preparation", "backswing", "forward_swing", "contact", "follow_through",
                "footwork", "recovery", "whole_stroke", "not_a_stroke"]


class CueJudgement(BaseModel):
    """What Claude says about one caption + keyframes pair."""

    caption_is_coaching: bool = Field(description="The sentence tells a player to change or keep some technique")
    caption_matches_frames: Literal["yes", "no", "unclear"] = Field(
        description="The stroke or body part the sentence is about is visible in these frames")
    on_screen: Literal["coach_demo", "student", "pro_player", "several_people", "no_person", "unclear"]
    frames_show: Literal["fault", "fix", "both_side_by_side", "neutral", "unclear"] = Field(
        description="Whether the person on screen is doing the thing the cue warns against, the corrected version, both")
    sport: Literal["tennis", "golf", "cricket", "boxing", "squash", "badminton", "baseball", "softball", "padel", "other"]
    stroke: str = Field(description="Short stroke name, e.g. 'forehand', 'driver swing', 'cover drive', 'jab'")
    scope: Literal["shot_specific", "stroke_general", "sport_general"] = Field(
        description="How widely the cue applies: only to particular shots or situations (e.g. 'play it late, in line "
                    "with the back hip' is for certain cricket shots, not all batting), to every stroke of this type, "
                    "or to the whole sport")
    applies_to: str = Field(description="The exact shot, stroke variant or situation the cue is for, e.g. 'cut and "
                                        "late cut to a short wide ball', 'kick serve', 'drop shot from the back'; "
                                        "the stroke name again if scope is stroke_general")
    conditions: str = Field(description="When the cue holds, in at most 12 words (ball, position, grip, surface, "
                                        "player level as stated), or '' if the coach gives none")
    body_part: str = Field(description="Main body part the cue is about, e.g. 'elbow', 'hips', 'front foot'")
    phase: Phase
    cue: str = Field(description="Always filled: the coach's instruction rewritten as one plain "
                     "imperative sentence, at most 14 words, no numbers, keeping the coach's meaning, even when "
                     "usable is false")
    fault: str = Field(description="The fault the cue corrects, in at most 8 words, or '' if none")
    level_hint: Literal["beginner", "intermediate", "advanced", "any", "unclear"] = Field(
        description="Which players the cue is aimed at, from the words and the person on screen")
    usable: bool = Field(description="True only if the caption is coaching AND matches the frames AND a person is visible")
    confidence: Literal["low", "medium", "high"]


SYSTEM = """You sort coaching clips for a sports-technique research dataset.
You get one sentence from a coaching video's automatic captions, the video title, the sport it was found under,
and up to four stills spread across the ~10 seconds around that sentence.
Decide what the sentence is about, whether the stills show it, who is on screen, and whether they are showing the
fault or the fix. Then rewrite the coach's instruction as one plain imperative sentence in the cue field. Always fill cue,
even when the stills do not show it or usable is false.
Judge only from the sentence and the stills. Do not invent technique the coach did not say. Never add numbers.
Coaching cues are bound to context. Record exactly which shot or situation the coach means, and never mark a cue
as general unless the coach clearly means it for every stroke of that type.
If the stills do not show a person doing the stroke, set usable to false."""


def _image_block(path) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(path.read_bytes()).decode()}}


def _content(row: dict) -> list[dict]:
    frames = [WORK / "frames" / f for f in row.get("frames", [])]
    frames = [f for f in frames if f.exists()]
    text = (f"Sport searched: {row['sport']}\nVideo title: {row.get('title', '')}\n"
            f"Caption sentence: \"{row['advice']}\"\nStills (in time order): {len(frames)}")
    return [{"type": "text", "text": text}] + [_image_block(f) for f in frames]


def key_of(row: dict) -> str:
    return f"{row['skeleton']}#{row['advice_t'][0]}"


def stills_here(row: dict) -> bool:
    return all((WORK / "frames" / f).exists() for f in row.get("frames", []))


def judge_one(client, row: dict, model: str) -> CueJudgement:
    import anthropic

    for attempt in range(5):
        try:
            resp = client.beta.messages.parse(
                model=model, max_tokens=1500, system=SYSTEM,
                messages=[{"role": "user", "content": _content(row)}],
                output_format=CueJudgement, output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            return resp.parsed_output
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError):
            time.sleep(2 ** attempt * 5)
    raise RuntimeError("Claude kept rate limiting; stopping so the run can resume later")


# ---------------------------------------------------------------- the plan backend: Opus on every clip
CLI_BATCH = 8
SPORT_ORDER = ("squash", "tennis", "badminton", "cricket", "golf", "boxing", "baseball", "softball", "padel")


class PlanJudgement(CueJudgement):
    clip: int = Field(description="The clip number this judgement is for")


class PlanBatch(BaseModel):
    clips: list[PlanJudgement] = Field(description="One judgement per clip, in order")


def plan_content(rows: list[dict]) -> list[dict]:
    """Several clips in one question: each clip's words, then its stills, numbered from 0."""
    out: list[dict] = [{"type": "text", "text": f"Judge each of these {len(rows)} clips on its own."}]
    for i, r in enumerate(rows):
        head, *stills = _content(r)
        out.append({"type": "text", "text": f"--- clip {i} ---\n{head['text']}"})
        out += stills
    return out


def judge_batch_plan(rows: list[dict], model: str, effort: str) -> tuple[dict[str, dict], dict]:
    from strokebank.planclaude import ask

    got, use = ask(plan_content(rows), PlanBatch, SYSTEM, model, effort)
    out: dict[str, dict] = {}
    for j in got.clips:  # a clip number we did not send, or a repeat, is dropped, never guessed
        if 0 <= j.clip < len(rows) and key_of(rows[j.clip]) not in out:
            out[key_of(rows[j.clip])] = j.model_dump(exclude={"clip"})
    return out, use


def best_judgements() -> dict[str, dict]:
    """One judgement per clip: Opus on the plan when there is one, else the first pass. `agreed` says whether both
    models called the clip usable (None when only one has looked)."""
    first = {r["key"]: r for r in _read_jsonl(OUT) if "scope" in r}
    second = {r["key"]: r for r in _read_jsonl(PLAN_OUT)}
    out = {}
    for k in first.keys() | second.keys():
        a, b = first.get(k), second.get(k)
        out[k] = {**(b or a), "agreed": (a["usable"] and b["usable"]) if a and b else None}
    return out


def plan_todo(labels: list[dict]) -> list[dict]:
    """What Opus looks at next: videos from the learner search, then clips the first pass kept, then clips nobody has
    judged, then the ones it dropped; within each, the sports Ghost coaches first. Clips whose stills have not
    reached this machine yet wait: without them the answer would always be "not usable"."""
    first = {r["key"]: r for r in _read_jsonl(OUT)}
    done = {r["key"] for r in _read_jsonl(PLAN_OUT)}
    rank = {s: i for i, s in enumerate(SPORT_ORDER)}

    def order(r: dict) -> tuple[bool, int, int]:
        f = first.get(key_of(r))
        return (r.get("lane") != "learner", 1 if f is None else 0 if f["usable"] else 2,
                rank.get(r["sport"], len(rank)))

    return sorted((r for r in labels if key_of(r) not in done and stills_here(r)), key=order)


def in_batches(todo: list[dict], ask_batch, save, workers: int, size: int = CLI_BATCH) -> tuple[int, str]:
    """Ask Claude about rows, `size` to a question, saving each batch as it lands. ask_batch(rows) returns
    ({key: answer}, token use); save(key, answer) keeps one. Returns how many answers came back, and why it stopped
    early ('' if it did not)."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    from strokebank.planclaude import PlanLimit

    batches = iter([todo[i:i + size] for i in range(0, len(todo), size)])
    n, fails, total, stop = 0, 0, {"in": 0, "out": 0, "list_price_usd": 0.0}, ""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def fill(running: set) -> set:
            while not stop and len(running) < workers and (b := next(batches, None)) is not None:
                running.add(pool.submit(ask_batch, b))
            return running

        running = fill(set())
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                try:
                    got, use = f.result()
                except PlanLimit as exc:
                    stop = f"STOPPED on the plan's limit or login: {exc}"
                    continue
                except Exception as exc:  # one bad batch must not stop the run; it is simply not done yet
                    print(f"  batch failed: {str(exc)[:200]}", file=sys.stderr, flush=True)
                    fails += 1
                    if fails >= 5:
                        stop = "STOPPED after 5 failed batches in a row"
                    continue
                fails = 0
                for k, answer in got.items():
                    save(k, answer)
                n += len(got)
                for k in total:
                    total[k] += use[k]
                if (n // size) % 10 == 0:
                    print(f"  {n}/{len(todo)}  {total['in']:,} in, {total['out']:,} out", flush=True)
            running = fill(running)
    print(f"{n} judged; tokens {total['in']:,} in, {total['out']:,} out (${total['list_price_usd']:.2f} at list price, "
          f"on the plan so not billed)")
    if stop:
        print(stop, flush=True)
    return n, stop


def plan_rows(todo: list[dict], model: str, effort: str, workers: int) -> tuple[int, str]:
    """Judge these label rows on the plan -> judged_opus.jsonl."""
    print(f"{len(todo)} clips for {model} at {effort} effort, {workers} at a time", flush=True)
    return in_batches(todo, lambda rows: judge_batch_plan(rows, model, effort),
                      lambda k, j: _append(PLAN_OUT, {"key": k, "model": f"plan:{model}", "effort": effort,
                                                      "label": LABEL, "commercial_ok": False, **PROVENANCE, **j}),
                      workers)


def plan(limit: int | None, model: str, effort: str, workers: int) -> int:
    _, stop = plan_rows(plan_todo(_read_jsonl(WORK / "labels.jsonl"))[:limit], model, effort, workers)
    plan_stats()
    return 3 if stop else 0


FIELDS = ("usable", "caption_matches_frames", "frames_show", "on_screen", "phase", "scope")


def agreement(pairs: list[tuple[dict, dict]]) -> dict[str, float]:
    return {f: sum(a.get(f) == b.get(f) for a, b in pairs) / len(pairs) for f in FIELDS} if pairs else {}


def plan_stats() -> int:
    first = {r["key"]: r for r in _read_jsonl(OUT) if "scope" in r}
    second = {r["key"]: r for r in _read_jsonl(PLAN_OUT)}
    both = [(first[k], second[k]) for k in first.keys() & second.keys()]
    print(f"Opus has judged {len(second)}, {sum(r['usable'] for r in second.values())} usable; "
          f"{len(both)} also judged by the first pass")
    if both:
        kept = [p for p in both if p[0]["usable"]]
        print("  same answer: " + ", ".join(f"{f} {v:.0%}" for f, v in agreement(both).items()))
        if kept:
            print(f"  of {len(kept)} the first pass kept, Opus keeps {sum(b['usable'] for _, b in kept) / len(kept):.0%}")
    return 0


def efforts(n: int, model: str) -> int:
    """Does more thinking change the answers? The same clips at medium and xhigh effort, and twice at medium."""
    labels = _read_jsonl(WORK / "labels.jsonl")
    random.Random(1).shuffle(labels)
    runs: dict[str, dict[str, dict]] = {}
    for name, effort in (("medium", "medium"), ("medium again", "medium"), ("xhigh", "xhigh")):
        runs[name], use = {}, {"in": 0, "out": 0}
        for i in range(0, n, CLI_BATCH):
            got, u = judge_batch_plan(labels[i:min(i + CLI_BATCH, n)], model, effort)
            runs[name].update(got)
            use = {k: use[k] + u[k] for k in use}
        print(f"{name}: {len(runs[name])} clips, {use['in']:,} in, {use['out']:,} out", flush=True)
    for other in ("medium again", "xhigh"):
        keys = runs["medium"].keys() & runs[other].keys()
        got = agreement([(runs["medium"][k], runs[other][k]) for k in keys])
        print(f"medium vs {other} on {len(keys)}: " + ", ".join(f"{f} {v:.0%}" for f, v in got.items()))
    return 0


def _client():
    import anthropic

    from coach.env import require_env

    return anthropic.Anthropic(api_key=require_env("ANTHROPIC_API_KEY"))


def _append(path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _needs_redo(r: dict) -> bool:
    """Judge again: rows from before the context fields existed, and coaching rows with an empty cue."""
    if "scope" not in r:
        return True
    return r.get("caption_is_coaching", False) and not (r.get("cue") or "").strip()


def run(limit: int | None, model: str, max_total: int | None = None) -> int:
    labels = _read_jsonl(WORK / "labels.jsonl")
    judged = _read_jsonl(OUT)
    redo = {r["key"] for r in judged if _needs_redo(r)}
    if redo:  # drop them so the rerun's row is the only one
        _write_jsonl(OUT, [r for r in judged if r["key"] not in redo])
    done = {r["key"] for r in judged} - redo
    todo = [r for r in labels if key_of(r) not in done]
    if max_total is not None:  # spending cap: never judge more than max_total clips in all
        todo = todo[:max(0, max_total - len(done))]
    todo = todo[:limit]
    print(f"{len(done)} already judged, {len(todo)} to go with {model} on API credit", flush=True)
    client = _client()
    for i, row in enumerate(todo, 1):
        try:
            j = judge_one(client, row, model)
        except Exception as exc:  # one bad row must not stop the run
            print(f"  {key_of(row)}: {exc}", file=sys.stderr)
            continue
        _append(OUT, {"key": key_of(row), "model": model, "label": LABEL, "commercial_ok": False, **PROVENANCE,
                      **j.model_dump()})
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    return stats()


def audit(n: int) -> int:
    """Re-judge a random sample with the bigger model; report how often the cheap model agrees."""
    judged = {r["key"]: r for r in _read_jsonl(OUT)}
    labels = {key_of(r): r for r in _read_jsonl(WORK / "labels.jsonl")}
    keys = sorted(k for k in judged if k in labels)
    random.Random(0).shuffle(keys)
    client = _client()
    agree = {"usable": 0, "frames_show": 0, "on_screen": 0, "phase": 0}
    m = 0
    for k in keys[:n]:
        try:
            big = judge_one(client, labels[k], AUDIT_MODEL).model_dump()
        except Exception as exc:
            print(f"  {k}: {exc}", file=sys.stderr)
            continue
        _append(AUDIT_OUT, {"key": k, "model": AUDIT_MODEL, **big})
        m += 1
        for f in agree:
            agree[f] += judged[k][f] == big[f]
    if m:
        print(f"agreement with {AUDIT_MODEL} on {m} clips: " + ", ".join(f"{f} {v / m:.0%}" for f, v in agree.items()))
    return 0


def stats() -> int:
    rows = _read_jsonl(OUT)
    if not rows:
        print("nothing judged yet")
        return 0
    use = [r for r in rows if r["usable"]]
    print(f"{len(rows)} judged, {len(use)} usable ({len(use) / len(rows):.0%})")
    for f in ("sport", "frames_show", "on_screen", "phase", "level_hint"):
        c: dict[str, int] = {}
        for r in use:
            c[r[f]] = c.get(r[f], 0) + 1
        print(f"  {f}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items(), key=lambda x: -x[1])))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m strokebank.cuejudge")
    ap.add_argument("step", choices=("run", "audit", "stats", "plan", "plan-stats", "efforts"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", help=f"default: {MODEL} for run (API credit), {OPUS} for plan and efforts")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-total", type=int, help="spending cap: most clips ever judged")
    ap.add_argument("--effort", default="medium", help="plan only")
    ap.add_argument("--workers", type=int, default=2, help="plan only: questions in flight at once")
    a = ap.parse_args(argv)
    print(LABEL)
    if a.step == "run":
        return run(a.limit, a.model or MODEL, a.max_total)
    if a.step == "plan":
        return plan(a.limit, a.model or OPUS, a.effort, a.workers)
    if a.step == "plan-stats":
        return plan_stats()
    if a.step == "efforts":
        return efforts(a.n, a.model or OPUS)
    if a.step == "audit":
        return audit(a.n)
    return stats()


if __name__ == "__main__":
    raise SystemExit(main())
