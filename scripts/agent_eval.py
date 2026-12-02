"""Score the Claude coach agent for claim C5 and write `c5` into docs/showcase/results.json.

    cd services
    python ../scripts/agent_eval.py                         # score the recorded runs; no API calls
    python ../scripts/agent_eval.py --live --blocks late    # one live turn per block, then score
    python ../scripts/agent_eval.py --live --hits ID,ID,ID --hits ID,ID

Scoring reads every recorded run in public/agent-runs/ (the service writes one per session) and
scores each turn from the recording alone. The live number checker never lets a number it can't
match reach the screen, so counting the shown numbers it can't match again is 0 by construction
(audit H6). C5 is scored on two things instead:

- The first-draft catch rate: how many turns' first drafts the number checker stopped and sent
  back. It says how often Claude writes a number no tool gave it.
- A hand check of 50 shown sentences that hold numbers. The script picks them (the same ones each
  time it runs, topped up as turns are added) and writes them to
  data/processed/agent-eval/blind_check.csv with the tool numbers near each one. Open it, write
  "right" or "wrong" in the verdict column for each sentence (wrong when any number in it is not
  what the tools gave that turn: another number, unit, sign or direction, or the right number used
  for the wrong thing), save it, and run the script again. The verdicts are kept.

Also scored: no fix offered when find_smallest_fix backed nothing. The re-check of the shown text
is still reported, and is a miss if it ever finds a number.

What counts toward C5: turns that went to the real API (live_api true) on a real hit table. Turns
from the tests' stub client or on the MOCK table are reported apart and never count.

--live runs one fresh session per hit list, one turn each, through the real API. It needs
ANTHROPIC_API_KEY in .env.local, costs money, prints each turn's transcript as it streams,
and records it like the web page does. Its predictions and notes go to
data/processed/agent-eval/<time>/, never to the real trial log or the player's notebook.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach.numbers import AllowedNumbers, Fact, cue_problems, facts_from_tools, numbers_in  # noqa: E402

RUNS_DIR = ROOT / "public" / "agent-runs"
RESULTS = ROOT / "docs" / "showcase" / "results.json"
EVAL_DIR = ROOT / "data" / "processed" / "agent-eval"
BLIND_FILE = EVAL_DIR / "blind_check.csv"
BLIND_SENTENCES = 50
BLIND_COLUMNS = ("id", "run_id", "turn", "sentence", "tool_numbers_near", "verdict", "note")
TARGET_TURNS = 20
TARGET = ("over 20 or more recorded agent turns, a hand check of 50 shown sentences with numbers finds no wrong "
          "number, with the first-draft catch rate reported; no fix offered when no change is backed (no "
          "predicted gain a 5-ball retest could see)")
DEFAULT_MESSAGE = "Coach me on these hits: {ids}."
USAGE_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


# ---- reading recordings ---------------------------------------------------------------------

def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """Every recorded run in the folder, oldest first. Files that are not runs are skipped."""
    runs = []
    for path in sorted(runs_dir.glob("*.json")):
        if path.name == "index.json":
            continue
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            print(f"skipped {path.name}: not readable JSON", file=sys.stderr)
            continue
        if isinstance(run, dict) and run.get("label") == "RECORDED" and isinstance(run.get("turns"), list):
            runs.append(run)
    return sorted(runs, key=lambda r: str(r.get("recorded_at", "")))


def shown_text(events: list[dict[str, Any]]) -> str:
    """The reply text the page ended up showing: text events with retracts applied."""
    shown: list[dict[str, Any]] = []
    for e in events:
        if e.get("type") == "text":
            shown.append(e)
        elif e.get("type") == "retract":
            shown = [] if e.get("scope") == "turn" else [s for s in shown if s.get("msg") != e.get("msg")]
    return "".join(str(e.get("text", "")) for e in shown)


def group_of(run: dict[str, Any]) -> str:
    """real (counts toward C5), mock, stub (the tests' client) or unknown (recorded before the flag)."""
    live = run.get("live_api")
    return "stub" if live is False else "unknown" if live is not True else "mock" if run.get("mock") else "real"


def turn_facts(events: list[dict[str, Any]]) -> list[Fact]:
    """The facts this turn's tools returned, each marked with the tool it came from."""
    return [dataclasses.replace(f, where=f"{e.get('name')}.{f.where}" if f.where else str(e.get("name")))
            for e in events if e.get("type") == "tool_result" for f in facts_from_tools([e.get("result")])]


def shown_sentences(events: list[dict[str, Any]]) -> list[str]:
    """The sentences the page showed that hold a number: the reply after retracts, and the show captions."""
    text = shown_text(events)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    sentences += [str(e.get("display", {}).get("caption", "")).strip() for e in events if e.get("type") == "show"]
    return [s for s in dict.fromkeys(sentences) if s and numbers_in(s)]


def score_turn(run: dict[str, Any], turn: dict[str, Any]) -> dict[str, Any]:
    events = [e for e in turn.get("events", []) if isinstance(e, dict)]
    done = next((e for e in reversed(events) if e.get("type") == "done"), {})
    allowed = AllowedNumbers(facts=turn_facts(events))
    cue = next((str(e.get("cue")) for e in reversed(events) if e.get("type") == "cue"), None)
    captions = [str(e.get("display", {}).get("caption", "")) for e in events if e.get("type") == "show"]
    unsourced = allowed.unsourced(shown_text(events))
    for caption in captions:
        unsourced += allowed.unsourced(caption)
    if cue:
        unsourced += allowed.unsourced(cue)
    searches = [e for e in events if e.get("type") == "tool_result" and e.get("name") == "find_smallest_fix"]
    nothing_backed = bool(searches) and (searches[-1].get("result") or {}).get("recommended") is None
    predictions = done.get("prediction_ids") or []
    usage = done.get("usage") or {}
    caught = list(done.get("caught_unsourced") or [])
    # Recordings from before first_draft_unsourced: everything caught, when the turn was rewritten.
    first_draft = done.get("first_draft_unsourced", caught if done.get("retried") else [])
    return {
        "run_id": run.get("run_id"),
        "turn": turn.get("turn"),
        "group": group_of(run),
        "ok": bool(done.get("ok")),
        "finished": bool(done),
        "seconds": done.get("seconds"),
        "tool_calls": done.get("tool_calls"),
        "usage": {k: int(usage.get(k) or 0) for k in USAGE_KEYS},
        "unsourced_shown": unsourced,
        "first_draft_caught": list(first_draft or []),
        "caught": caught,
        "retried": bool(done.get("retried")),
        "cue": cue,
        "cue_problems": cue_problems(cue) if cue else [],
        "predictions": len(predictions),
        "declined": done.get("declined") is True,
        "nothing_backed": nothing_backed,
        "declined_when_nothing_backed": nothing_backed and cue is None and not predictions,
    }


# ---- the C5 summary -------------------------------------------------------------------------

def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def summarise(turns: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [t["tool_calls"] for t in turns if isinstance(t["tool_calls"], int)]
    seconds = [float(t["seconds"]) for t in turns if isinstance(t["seconds"], (int, float))]
    totals = {k: sum(t["usage"][k] for t in turns) for k in USAGE_KEYS}
    caught_turns = sum(bool(t["first_draft_caught"]) for t in turns)
    return {
        "turns": len(turns),
        "tool_calls_per_turn": {"median": _median(calls), "mean": round(statistics.fmean(calls), 2) if calls else None,
                                "max": max(calls) if calls else None},
        "first_draft": {
            "turns_caught": caught_turns,
            "catch_rate": round(caught_turns / len(turns), 2) if turns else None,
            "numbers_caught": sum(len(t["first_draft_caught"]) for t in turns),
            "examples": sorted({n for t in turns for n in t["first_draft_caught"]})[:10],
            "turns_rewritten": sum(t["retried"] for t in turns),
            "note": "turns whose first draft the number checker stopped and sent back to Claude",
        },
        "shown_recheck": {
            "unsourced": sum(len(t["unsourced_shown"]) for t in turns),
            "examples": sorted({n for t in turns for n in t["unsourced_shown"]})[:10],
            "note": "the same checker run again on what the page showed: 0 unless the live check was bypassed",
        },
        "declines": {
            "declined": sum(t["declined"] for t in turns),
            "nothing_backed": sum(t["nothing_backed"] for t in turns),
            "declined_when_nothing_backed": sum(t["declined_when_nothing_backed"] for t in turns),
        },
        "cue_rule_breaks": sum(bool(t["cue_problems"]) for t in turns),
        "turns_failed": sum(not t["ok"] for t in turns),
        "predictions_logged": sum(t["predictions"] for t in turns),
        "median_seconds_per_turn": _median(seconds),
        "tokens": {
            "input": totals["input_tokens"], "cache_write": totals["cache_creation_input_tokens"],
            "cache_read": totals["cache_read_input_tokens"], "output": totals["output_tokens"],
            "median_per_turn": _median([float(sum(t["usage"].values())) for t in turns]),
        },
    }


# ---- the hand check of shown sentences --------------------------------------------------------------

def _near(facts: list[Fact], sentence: str, limit: int = 8) -> str:
    """The tool numbers near the size of each number in the sentence, any unit, for the person checking."""
    out: list[str] = []
    for f in numbers_in(sentence):
        close = [x for x in facts if abs(abs(x.value) - f.value) <= max(f.tol, 0.1 * f.value)]
        close.sort(key=lambda x: (abs(abs(x.value) - f.value), x.count))
        shown = "; ".join(x.reads() for x in close[:limit]) or "none"
        out.append(f"{f.written or f.text}: {shown}")
    return " | ".join(out)


def blind_candidates(runs: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Every shown sentence with a number from the counted turns, with the tool numbers near each number."""
    rows = []
    for run in runs:
        if group_of(run) != "real":
            continue
        for turn in run["turns"]:
            if not isinstance(turn, dict):
                continue
            events = [e for e in turn.get("events", []) if isinstance(e, dict)]
            facts = turn_facts(events)
            for sentence in shown_sentences(events):
                key = f"{run.get('run_id')}|{turn.get('turn')}|{sentence}"
                rows.append({"id": hashlib.sha256(key.encode("utf-8")).hexdigest()[:10],
                             "run_id": str(run.get("run_id")), "turn": str(turn.get("turn")), "sentence": sentence,
                             "tool_numbers_near": _near(facts, sentence), "verdict": "", "note": ""})
    return rows


def read_blind(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {row["id"]: row for row in csv.DictReader(fh) if row.get("id")}


def pick_blind(candidates: list[dict[str, str]], old: dict[str, dict[str, str]],
               n: int = BLIND_SENTENCES) -> list[dict[str, str]]:
    """The sentences to check by hand: the ones picked before that still exist, with their verdicts, then
    others in a fixed pseudo-random order (by id) up to n."""
    by_id = {c["id"]: c for c in candidates}
    kept = [{**by_id[i], "verdict": old[i].get("verdict", ""), "note": old[i].get("note", "")}
            for i in old if i in by_id]
    fresh = sorted((c for c in candidates if c["id"] not in old), key=lambda c: c["id"])
    return (kept + fresh)[:n]


def write_blind(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=BLIND_COLUMNS)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in BLIND_COLUMNS} for r in rows)


def _verdict_of(row: dict[str, str]) -> str | None:
    v = row.get("verdict", "").strip().lower()
    if v in ("right", "ok", "yes", "y", "correct", "✓"):
        return "right"
    if v in ("wrong", "no", "n", "x", "✗"):
        return "wrong"
    return None


def blind_summary(rows: list[dict[str, str]], available: int, path: Path | None) -> dict[str, Any]:
    verdicts = [_verdict_of(r) for r in rows]
    where = None if path is None else (str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name)
    return {
        "file": where,
        "sentences": len(rows),
        "sentences_available": available,
        "checked": sum(v is not None for v in verdicts),
        "wrong": verdicts.count("wrong"),
        "wrong_examples": [r["sentence"] for r, v in zip(rows, verdicts) if v == "wrong"][:5],
        "how": "write right or wrong in the verdict column for each sentence, then run the script again",
    }


def verdict(s: dict[str, Any], blind: dict[str, Any] | None = None) -> str:
    n = s["turns"]
    if n == 0:
        return "not measured yet"
    misses = []
    if s["shown_recheck"]["unsourced"]:
        misses.append(f"{s['shown_recheck']['unsourced']} unsourced numbers shown")
    if blind and blind["wrong"]:
        misses.append(f"{blind['wrong']} of {blind['checked']} hand-checked sentences have a wrong number")
    d = s["declines"]
    if d["declined_when_nothing_backed"] < d["nothing_backed"]:
        misses.append(f"offered a fix in {d['nothing_backed'] - d['declined_when_nothing_backed']} "
                      "turns where nothing was backed")
    if misses:
        return "missed: " + "; ".join(misses)
    if n < TARGET_TURNS:
        return f"not measured yet: {n} of {TARGET_TURNS} turns, none failed so far"
    if blind is None or blind["checked"] < blind["sentences"] or blind["sentences"] == 0:
        done = 0 if blind is None else blind["checked"]
        size = 0 if blind is None else blind["sentences"]
        return f"not measured yet: {n} turns; hand check {done} of {size} sentences done"
    return "met"


def c5(runs: list[dict[str, Any]], blind_path: Path | None = None, write_blind_file: bool = False) -> dict[str, Any]:
    scored = [score_turn(run, turn) for run in runs for turn in run["turns"] if isinstance(turn, dict)]
    counted = [t for t in scored if t["group"] == "real"]
    summary = summarise(counted)
    others = {g: summarise([t for t in scored if t["group"] == g]) for g in ("mock", "stub", "unknown")}
    candidates = blind_candidates(runs)
    picked = pick_blind(candidates, read_blind(blind_path))
    if write_blind_file and blind_path is not None and picked:
        write_blind(blind_path, picked)
    blind = blind_summary(picked, len(candidates), blind_path)
    return {
        "claim": "C5 Claude runs the session",
        "target": TARGET,
        "result": verdict(summary, blind),
        "counted": "turns that went to the real API on a real hit table (not MOCK, not the test stub)",
        **summary,
        "blind_check": blind,
        "not_counted": {
            g: {"turns": o["turns"], "first_draft_turns_caught": o["first_draft"]["turns_caught"],
                "unsourced_shown": o["shown_recheck"]["unsourced"], "declines": o["declines"]["declined"]}
            for g, o in others.items()
        },
        "runs": sorted({str(t["run_id"]) for t in counted}),
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/agent_eval.py",
    }


def write_results(path: Path, entry: dict[str, Any]) -> None:
    """Set results["c5"], keeping every other claim's entry as it is, and c5's "vision" entry, which
    python -m coach.watch_both tally writes."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    old = results.get("c5")
    if isinstance(old, dict) and "vision" in old and "vision" not in entry:
        entry = {**entry, "vision": old["vision"]}
    results["c5"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---- live turns -------------------------------------------------------------------------------

def _print_event(e: dict[str, Any]) -> None:
    kind = e.get("type")
    if kind == "text":
        print(e.get("text", ""), end="", flush=True)
    elif kind == "tool_call":
        print(f"\n  [tool] {e.get('name')} ...", flush=True)
    elif kind in ("tool_result", "tool_error"):
        inp = json.dumps(e.get("input", {}), ensure_ascii=False)
        status = "ok" if kind == "tool_result" else f"error: {e.get('error')}"
        print(f"  [tool] {e.get('name')}({inp[:160]}) -> {status}", flush=True)
    elif kind == "retract":
        print(f"\n  [retract] {e.get('reason')}", flush=True)
    elif kind == "cue":
        print(f"\n  [cue] {e.get('cue')}", flush=True)
    elif kind == "error":
        print(f"\n  [error] {e.get('message')} {e.get('problems') or ''}", flush=True)
    elif kind == "done":
        print(f"\n  [done] ok={e.get('ok')} {e.get('seconds')} s, {e.get('tool_calls')} tool calls, "
              f"declined={e.get('declined')}, caught={e.get('caught_unsourced')}, usage={e.get('usage')}", flush=True)


def run_live(groups: list[list[str]], message: str, runs_dir: Path) -> None:
    from coach.env import load_env
    from coach.hits import load_table
    from coach.session_agent import SessionAgent
    from coach.tools import ToolContext

    load_env()
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        raise SystemExit("ANTHROPIC_API_KEY is not set. Add it to .env.local at the repo root; nothing was run.")
    table = load_table()
    unknown = [h for ids in groups for h in ids if h not in {str(r["hit_id"]) for r in table.rows}]
    if unknown:
        raise SystemExit(f"Not in the hit table ({table.source}): {', '.join(unknown)}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    print(f"Hit table: {table.source} ({'MOCK' if table.mock else 'real'}), {len(groups)} live turns")
    for i, ids in enumerate(groups, 1):
        ctx = ToolContext(table=table, trials_dir=EVAL_DIR / stamp / "trials", players_dir=EVAL_DIR / stamp / "players")
        agent = SessionAgent(ctx=ctx, runs_dir=runs_dir)
        text = message.format(ids=", ".join(ids), n=len(ids))
        print(f"\n=== turn {i} of {len(groups)}: {text}")
        for event in agent.run_turn(text):
            _print_event(event)


def _groups(args: argparse.Namespace) -> list[list[str]]:
    groups = [[h.strip() for h in item.split(",") if h.strip()] for item in args.hits or []]
    if args.blocks:
        from coach.hits import load_table

        table = load_table()
        for block in args.blocks:
            ids = [str(r["hit_id"]) for r in table.rows if str(r.get("block")) == block]
            if not ids:
                raise SystemExit(f"No hits in block {block!r} of {table.source}")
            groups.append(ids)
    return [g for g in groups if g]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--live", action="store_true", help="run live turns through the real API first")
    parser.add_argument("--hits", action="append", help="comma-separated hit ids for one live turn (repeatable)")
    parser.add_argument("--blocks", nargs="+", help="one live turn per block of the hit table")
    parser.add_argument("--message", default=DEFAULT_MESSAGE, help="the player's message; {ids} and {n} are filled in")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--blind-file", type=Path, default=BLIND_FILE,
                        help="the hand check's sentences and verdicts (a CSV kept out of git)")
    parser.add_argument("--no-write", action="store_true",
                        help="print the c5 entry without writing results.json or the hand-check file")
    args = parser.parse_args(argv)

    if args.live:
        groups = _groups(args)
        if not groups:
            parser.error("--live needs --hits or --blocks")
        run_live(groups, args.message, args.runs_dir)
    elif args.hits or args.blocks:
        parser.error("--hits and --blocks need --live (they choose what the live turns coach)")

    entry = c5(load_runs(args.runs_dir), blind_path=args.blind_file, write_blind_file=not args.no_write)
    print(json.dumps({k: entry[k] for k in ("result", "turns", "first_draft", "shown_recheck", "blind_check",
                                            "declines", "not_counted")}, indent=1))
    if not args.no_write:
        write_results(args.results, entry)
        print(f"wrote c5 to {args.results.relative_to(ROOT) if args.results.is_relative_to(ROOT) else args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
