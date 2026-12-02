"""Score the Claude coach agent for claim C5 and write `c5` into docs/showcase/results.json.

    cd services
    python ../scripts/agent_eval.py                         # score the recorded runs; no API calls
    python ../scripts/agent_eval.py --live --blocks late    # one live turn per block, then score
    python ../scripts/agent_eval.py --live --hits ID,ID,ID --hits ID,ID

Scoring reads every recorded run in public/agent-runs/ (the service writes one per session)
and re-checks each turn from the recording alone: the text the page showed, after retracts,
plus the spoken cue and the show captions, against the numbers that turn's tools returned.
So "unsourced numbers shown" is counted again here, independently of the live checker.

What counts toward the C5 target (0 unsourced numbers over 20 or more turns, and no fix when
nothing clears zero): turns that went to the real API (live_api true) on a real hit table.
Turns from the tests' stub client or on the MOCK table are reported apart and never count.

--live runs one fresh session per hit list, one turn each, through the real API. It needs
ANTHROPIC_API_KEY in .env.local, costs money, prints each turn's transcript as it streams,
and records it like the web page does. Its predictions and notes go to
data/processed/agent-eval/<time>/, never to the real trial log or the player's notebook.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach.numbers import AllowedNumbers, cue_problems  # noqa: E402

RUNS_DIR = ROOT / "public" / "agent-runs"
RESULTS = ROOT / "docs" / "showcase" / "results.json"
EVAL_DIR = ROOT / "data" / "processed" / "agent-eval"
TARGET_TURNS = 20
TARGET = ("0 unsourced numbers over 20 or more recorded agent turns; no fix offered when every "
          "candidate's range includes no change")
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


def score_turn(run: dict[str, Any], turn: dict[str, Any]) -> dict[str, Any]:
    events = [e for e in turn.get("events", []) if isinstance(e, dict)]
    done = next((e for e in reversed(events) if e.get("type") == "done"), {})
    allowed = AllowedNumbers()
    for e in events:
        if e.get("type") == "tool_result":
            allowed.add_result(e.get("result"))
    cue = next((str(e.get("cue")) for e in reversed(events) if e.get("type") == "cue"), None)
    captions = [str(e.get("display", {}).get("caption", "")) for e in events if e.get("type") == "show"]
    unsourced = allowed.unsourced(shown_text(events))
    for caption in captions:
        unsourced += allowed.unsourced(caption)
    if cue:
        unsourced += allowed.unsourced(cue)
    searches = [e for e in events if e.get("type") == "tool_result" and e.get("name") == "find_smallest_fix"]
    nothing_cleared = bool(searches) and (searches[-1].get("result") or {}).get("recommended") is None
    predictions = done.get("prediction_ids") or []
    usage = done.get("usage") or {}
    live = run.get("live_api")
    return {
        "run_id": run.get("run_id"),
        "turn": turn.get("turn"),
        "group": "stub" if live is False else "unknown" if live is not True else "mock" if run.get("mock") else "real",
        "ok": bool(done.get("ok")),
        "finished": bool(done),
        "seconds": done.get("seconds"),
        "tool_calls": done.get("tool_calls"),
        "usage": {k: int(usage.get(k) or 0) for k in USAGE_KEYS},
        "unsourced_shown": unsourced,
        "caught": list(done.get("caught_unsourced") or []),
        "retried": bool(done.get("retried")),
        "cue": cue,
        "cue_problems": cue_problems(cue) if cue else [],
        "predictions": len(predictions),
        "declined": done.get("declined") is True,
        "nothing_cleared_zero": nothing_cleared,
        "declined_when_nothing_cleared": nothing_cleared and cue is None and not predictions,
    }


# ---- the C5 summary -------------------------------------------------------------------------

def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def summarise(turns: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [t["tool_calls"] for t in turns if isinstance(t["tool_calls"], int)]
    seconds = [float(t["seconds"]) for t in turns if isinstance(t["seconds"], (int, float))]
    totals = {k: sum(t["usage"][k] for t in turns) for k in USAGE_KEYS}
    return {
        "turns": len(turns),
        "tool_calls_per_turn": {"median": _median(calls), "mean": round(statistics.fmean(calls), 2) if calls else None,
                                "max": max(calls) if calls else None},
        "unsourced_numbers": {
            "shown": sum(len(t["unsourced_shown"]) for t in turns),
            "shown_examples": sorted({n for t in turns for n in t["unsourced_shown"]})[:10],
            "caught_before_showing": sum(len(t["caught"]) for t in turns),
            "turns_rewritten": sum(t["retried"] for t in turns),
        },
        "declines": {
            "declined": sum(t["declined"] for t in turns),
            "nothing_cleared_zero": sum(t["nothing_cleared_zero"] for t in turns),
            "declined_when_nothing_cleared_zero": sum(t["declined_when_nothing_cleared"] for t in turns),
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


def verdict(s: dict[str, Any]) -> str:
    n = s["turns"]
    if n == 0:
        return "not measured yet"
    misses = []
    if s["unsourced_numbers"]["shown"]:
        misses.append(f"{s['unsourced_numbers']['shown']} unsourced numbers shown")
    d = s["declines"]
    if d["declined_when_nothing_cleared_zero"] < d["nothing_cleared_zero"]:
        misses.append(f"offered a fix in {d['nothing_cleared_zero'] - d['declined_when_nothing_cleared_zero']} "
                      "turns where nothing cleared zero")
    if misses:
        return "missed: " + "; ".join(misses)
    if n < TARGET_TURNS:
        return f"not measured yet: {n} of {TARGET_TURNS} turns, none failed so far"
    return "met"


def c5(runs: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [score_turn(run, turn) for run in runs for turn in run["turns"] if isinstance(turn, dict)]
    counted = [t for t in scored if t["group"] == "real"]
    summary = summarise(counted)
    others = {g: summarise([t for t in scored if t["group"] == g]) for g in ("mock", "stub", "unknown")}
    return {
        "claim": "C5 Claude runs the session",
        "target": TARGET,
        "result": verdict(summary),
        "counted": "turns that went to the real API on a real hit table (not MOCK, not the test stub)",
        **summary,
        "not_counted": {
            g: {"turns": o["turns"], "unsourced_shown": o["unsourced_numbers"]["shown"],
                "caught_before_showing": o["unsourced_numbers"]["caught_before_showing"],
                "declines": o["declines"]["declined"]}
            for g, o in others.items()
        },
        "runs": sorted({str(t["run_id"]) for t in counted}),
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "scripts/agent_eval.py",
    }


def write_results(path: Path, entry: dict[str, Any]) -> None:
    """Set results["c5"], keeping every other claim's entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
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
    parser.add_argument("--no-write", action="store_true", help="print the c5 entry without writing results.json")
    args = parser.parse_args(argv)

    if args.live:
        groups = _groups(args)
        if not groups:
            parser.error("--live needs --hits or --blocks")
        run_live(groups, args.message, args.runs_dir)
    elif args.hits or args.blocks:
        parser.error("--hits and --blocks need --live (they choose what the live turns coach)")

    entry = c5(load_runs(args.runs_dir))
    print(json.dumps({k: entry[k] for k in ("result", "turns", "unsourced_numbers", "declines", "not_counted")}, indent=1))
    if not args.no_write:
        write_results(args.results, entry)
        print(f"wrote c5 to {args.results.relative_to(ROOT) if args.results.is_relative_to(ROOT) else args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
