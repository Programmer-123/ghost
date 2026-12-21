"""Check YouTube coaching-cue labels with a vision model. YouTube-derived: coaching model use only, no media shown.

The raw label from strokebank.youtube is one auto-caption sentence, and it is noisy: the sentence may not be about
what is on screen, and the person on screen may be showing the fault, the fix, or neither. This stage shows Claude
the caption and the clip's keyframes and asks it to sort that out, then rewrites the cue into one plain, canonical
instruction with a body part, a stroke phase and a direction, so cues from different coaches line up.

Claude only reads and sorts here; it measures nothing. No number from the skeleton is sent or returned.

    python -m strokebank.cuejudge run   [--limit N] [--model claude-sonnet-5-5]
    python -m strokebank.cuejudge audit [--n 200]  # re-judge a random sample with Opus to measure agreement
    python -m strokebank.cuejudge stats

Needs ANTHROPIC_API_KEY in .env.local at the repo root. Output: judged.jsonl (resumes; one row per label).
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

from strokebank.youtube import LABEL, PROVENANCE, WORK, _read_jsonl, _write_jsonl

MODEL = "claude-sonnet-5-5"  # cheap enough for tens of thousands of clips; audit with Opus
AUDIT_MODEL = "claude-opus-5-5"
OUT = WORK / "judged.jsonl"
AUDIT_OUT = WORK / "judged_audit.jsonl"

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
    sport: Literal["tennis", "golf", "cricket", "boxing", "squash", "badminton", "baseball", "softball", "other"]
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


# ---------------------------------------------------------------- Claude Code CLI backend (subscription usage)
CLI_BATCH = 8


def _cli_prompt(rows: list[dict]) -> str:
    schema = json.dumps(CueJudgement.model_json_schema())
    parts = [SYSTEM, "", f"Judge each of the {len(rows)} clips below. Use the Read tool to look at every still.",
             "Answer with ONLY a JSON array, one object per clip in the same order, each with a \"key\" field "
             "(copied exactly) plus every field of this JSON schema:", schema, ""]
    for r in rows:
        frames = [str(WORK / "frames" / f) for f in r.get("frames", []) if (WORK / "frames" / f).exists()]
        parts += [f"key: {key_of(r)}", f"sport searched: {r['sport']}", f"video title: {r.get('title', '')}",
                  f"caption sentence: \"{r['advice']}\"", "stills: " + ", ".join(frames), ""]
    return "\n".join(parts)


def _parse_cli(text: str, rows: list[dict]) -> dict[str, CueJudgement]:
    a, b = text.find("["), text.rfind("]")
    if a < 0 or b < a:
        return {}
    try:
        items = json.loads(text[a:b + 1])
    except json.JSONDecodeError:
        return {}
    keys, out = {key_of(r) for r in rows}, {}
    for it in items if isinstance(items, list) else []:
        k = it.pop("key", None) if isinstance(it, dict) else None
        if k in keys:
            try:
                out[k] = CueJudgement.model_validate(it)
            except Exception:
                pass
    return out


def cli_text(prompt: str, model: str, extra: list[str] | None = None, timeout: int = 900) -> str:
    """One `claude -p` call on the signed-in plan (API key stripped from its environment); returns the answer text."""
    import os
    import subprocess

    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    res = subprocess.run(["claude", "-p", prompt, "--output-format", "json", "--model", model] + (extra or []),
                         capture_output=True, text=True, timeout=timeout, env=env)
    try:
        out = json.loads(res.stdout)
    except json.JSONDecodeError:
        out = {"result": res.stdout}
    if res.returncode != 0 and not out.get("result"):
        raise RuntimeError(f"claude -p failed: {res.stderr[-300:]}")
    return out.get("result", "")


def judge_batch_cli(rows: list[dict], model: str) -> dict[str, CueJudgement]:
    """One `claude -p` call (the signed-in Claude Code plan, not API credit) for a batch of clips."""
    import subprocess

    cmd = ["claude", "-p", _cli_prompt(rows), "--output-format", "json", "--model", model,
           "--allowedTools", "Read", "--add-dir", str(WORK / "frames"), "--max-turns", str(4 * len(rows) + 4)]
    import os

    # Without an API key in its environment, claude -p uses the signed-in plan, never API credit.
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    try:
        text = json.loads(res.stdout).get("result", "")
    except json.JSONDecodeError:
        text = res.stdout
    if res.returncode != 0 and not text:
        raise RuntimeError(f"claude -p failed: {res.stderr[-300:]}")
    return _parse_cli(text, rows)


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


def run(limit: int | None, model: str, max_total: int | None = None, backend: str = "api") -> int:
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
    print(f"{len(done)} already judged, {len(todo)} to go with {model} ({backend})", flush=True)
    if backend == "cli":
        fails = 0
        for i in range(0, len(todo), CLI_BATCH):
            batch = todo[i:i + CLI_BATCH]
            try:
                got = judge_batch_cli(batch, model)
            except Exception as exc:
                print(f"  batch {i}: {exc}", file=sys.stderr)
                got = {}
            fails = fails + 1 if not got else 0
            if fails >= 5:
                print("5 empty batches in a row (usage limit?); stopping so the run can resume later", flush=True)
                break
            for k, j in got.items():
                _append(OUT, {"key": k, "model": f"cli:{model}", "label": LABEL, "commercial_ok": False, **PROVENANCE,
                              **j.model_dump()})
            print(f"  {min(i + CLI_BATCH, len(todo))}/{len(todo)} (+{len(got)})", flush=True)
        return stats()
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
    ap.add_argument("step", choices=("run", "audit", "stats"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-total", type=int, help="spending cap: most clips ever judged")
    ap.add_argument("--backend", choices=("api", "cli"), default="api",
                    help="api = Anthropic API credit; cli = the Mac's signed-in Claude Code plan (claude -p)")
    a = ap.parse_args(argv)
    print(LABEL)
    if a.step == "run":
        return run(a.limit, a.model, a.max_total, a.backend)
    if a.step == "audit":
        return audit(a.n)
    return stats()


if __name__ == "__main__":
    raise SystemExit(main())
