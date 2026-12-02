"""Watch both, then check (Prompt 14): Claude watches one of the player's hits beside a reference hit and
names what it sees; the code measures each thing it names. Owner: aryan.

    python -m coach.watch_both run <hit_id> [--hits <id> ...] [--ref <ref_hit_id>] [--pros all|men|women]
                                         one live look (needs ANTHROPIC_API_KEY in .env.local)
    python -m coach.watch_both tally [--write] [--results PATH]
                                         count the live looks; --write sets c5.vision in results.json

One look is one turn of a WatchBothAgent: a SessionAgent (coach/session_agent.py) with two tools, zoom and
check_difference, and its own system prompt.

1. The code makes the contact sheet (reference/contact_sheet.py, through coach/reference_tools.py): the
   player's hit at five phases on the top row, above the reference hit whose launch speed is nearest the
   reference median. It goes to Claude as an image block in the turn's message.
2. Claude looks, with zoom where it helps, and names at most three differences, each as one
   check_difference call. The code measures each on the player's hits of the look (the clean hits of the
   looked-at hit's block, unless given) against the reference's clean hits: SUPPORTED, NOT SUPPORTED or
   CANNOT MEASURE (reference/difference.py).
3. Claude explains only the SUPPORTED ones and ends with one cue of at most twelve words with no numbers.
   With nothing SUPPORTED it says so and gives no cue.

The page shows every difference with its verdict (the "difference" events): a NOT SUPPORTED one struck
through, "looked different, measurement says no"; a CANNOT MEASURE one as "looked different, can't be
measured".

The checks are the coach's own: every sentence passes the number checker (coach/numbers.py) before it is
shown, so a number no tool returned in this turn never appears, and a reply that fails is sent back once.
The cue rule is watch-both's: at most one cue, required when a difference is SUPPORTED and refused when none
is. There is no prediction and no trial log here.

Each finished look appends one line to watch_both.jsonl (data/processed/sessions/<session>/, or
data/processed/mock/ for the MOCK table): the differences proposed, each with its verdict. Only the tally
writes results.json, under c5.vision, and it counts only live looks at real sessions' hits. Looks are
recorded for replay in public/agent-runs/watch-both/, apart from the coaching runs C5 scores.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from coach import vision_check
from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTableError
from coach.numbers import cue_problems
from coach.session_agent import RUNS_DIR, Event, SessionAgent, reference_tools, sheet_event
from coach.tools import ToolContext, ToolInputError

MAX_DIFFERENCES = 3
TOOL_NAMES = ("zoom", "check_difference")
LOG_NAME = "watch_both.jsonl"
MOCK_LOG = REPO_ROOT / "data" / "processed" / "mock" / LOG_NAME
WATCH_RUNS_DIR = RUNS_DIR / "watch-both"
RESULTS = REPO_ROOT / "docs" / "showcase" / "results.json"
SUPPORTED, NOT_SUPPORTED, CANNOT = "SUPPORTED", "NOT SUPPORTED", "CANNOT MEASURE"  # reference/difference.py's

WATCH_BOTH_PROMPT = """\
You compare one squash player's forehand drive with a reference player's, the way a coach watches two \
swings side by side, and the code checks what you say you see.

The picture is a contact sheet: the player's hit on the top row (orange skeleton) above a reference hit on \
the bottom row (violet skeleton), at five phases, left to right: backswing, top, forward, contact and \
finish. The reference is another player filmed the same way on the same court and measured by the same \
code; a left-hander's swing is mirrored, so both swing the same way round. The reference is a comparison, \
not a target.

1. Look. Use zoom on a panel where a detail matters. Look only: never read a number off the picture.
2. Name at most three differences you see, the ones that matter most for the drive, each as one \
check_difference call: a feature from its fixed list, the phase where you saw it, and the way the player \
differs from the reference. The code measures each one on the player's hits and the reference's clean \
hits, and answers SUPPORTED, NOT SUPPORTED or CANNOT MEASURE.
3. Explain only the differences the code calls SUPPORTED, in plain words. A NOT SUPPORTED one looked \
different but the measurement says no, and the screen shows it struck through: say in one short sentence \
that it did not hold up, and draw nothing from it. A CANNOT MEASURE one could not be checked: don't \
present it as a finding.
4. If at least one difference is SUPPORTED, end with the spoken cue on its own last line, written "Cue: " \
and then the cue: one sentence of plain words, at most twelve words, with no numbers, about the supported \
difference that matters most. If none is SUPPORTED, say plainly that nothing you saw held up when \
measured, and give no cue.

Numbers: you may only state a number that a tool returned in this turn. Quote it as the tool gave it, or \
rounded, in the tool's unit. When a number has a "direction" ("straighter", "further back", "less" and so \
on), say it that way round. Never work a number out yourself: no differences, sums, averages or unit \
conversions of your own. Write counts in words. A checker compares every number in your reply with this \
turn's tool results, by size, unit and direction, and a reply that fails is not shown.

Labels: the reference's numbers are MEASURED real hits, shown as REFERENCE. If a result says "mock": true, \
the hits are made up for testing: say so once.

Keep it short: a few sentences, then the cue.\
"""

PRO_PROMPT = """

check_difference with against="pro" compares a posture feature with PRO SHAPE's pro clips instead. That is \
shape only: never quote a pro speed, time or ball. When its group_note says the choice of men's or women's \
pros fell back to all pros, say so.\
"""


class WatchBothError(ValueError):
    """The look can't be made (no reference on file, no skeleton for the hit, an unknown hit)."""


def log_path_for(ctx: ToolContext) -> Path:
    t = ctx.table
    return MOCK_LOG if t.mock else ctx.sessions_dir / t.session / LOG_NAME


class WatchBothAgent(SessionAgent):
    """One look per call of look(). A new agent per look keeps each conversation to one contact sheet."""

    MODE = "watch_both"

    def __init__(self, ctx: ToolContext | None = None, client: Any = None, record: bool = True,
                 runs_dir: Path = WATCH_RUNS_DIR, clock: Callable[[], float] = time.monotonic,
                 reference: Any = "auto", log_path: Path | None = None) -> None:
        super().__init__(ctx=ctx, client=client, record=record, runs_dir=runs_dir, clock=clock, reference=reference)
        if self.reference is None:
            raise WatchBothError("there is no reference to compare with: build its template first "
                                 "(python -m reference.template <session>), or check GHOST_REFERENCE is not 0")
        self.reference.max_checks = MAX_DIFFERENCES
        self.log_path = log_path if log_path is not None else log_path_for(self.ctx)
        self._look: dict[str, Any] | None = None
        self._pending: list[dict[str, Any]] = []

    # ---- the agent's parts ---------------------------------------------------------------------

    def _make_reference(self) -> Any:
        return reference_tools(self.ctx, self.impl, asked=True)

    def _build_tools(self) -> list[Any]:
        return [t for t in super()._build_tools() if t.name in TOOL_NAMES]

    def _system_prompt(self) -> str:
        return WATCH_BOTH_PROMPT + (PRO_PROMPT if self.reference.pro is not None else "")

    def _turn_start(self) -> list[Event]:
        look = self._look
        if look is None:
            return []
        self.reference.look_hits = list(look["hit_ids"])
        self.reference.max_checks = MAX_DIFFERENCES
        # The hit ids are code facts given to Claude this turn: a reply may name them.
        self.ctx.allowed.add_result({"hit_ids": look["hit_ids"], "you": look["sheet"]["you"]["hit_id"],
                                     "reference": look["sheet"]["reference"]["hit_id"]})
        self._pending = [vision_check.image_block(look["jpeg"])]
        return [sheet_event(look["sheet"])]

    def _add_user_text(self, text: str) -> None:
        """The look's message carries the contact sheet as an image block in front of its text."""
        if not self._pending:
            super()._add_user_text(text)
            return
        blocks, self._pending = self._pending, []
        self.messages.append({"role": "user", "content": [*blocks, {"type": "text", "text": text}]})

    def _problems(self, gate: Any) -> list[str]:
        problems = []
        if gate.unsourced:
            problems.append("these numbers match no number from this turn's tool results, with the same unit and "
                            "direction: " + "; ".join(dict.fromkeys(gate.unsourced)))
        if len(gate.cues) > 1:
            problems.append("there is more than one cue line; give exactly one")
        supported = [c for c in self.reference.checks if c.get("verdict") == SUPPORTED]
        cue = gate.cue
        if cue is not None:
            problems.extend(cue_problems(cue))
            if not supported:
                problems.append("there is a cue but check_difference supported nothing: say that nothing you saw "
                                "held up when measured, and give no cue")
        elif supported:
            problems.append("check_difference supported a difference, so the reply must end with one line starting "
                            "'Cue: ' about it")
        return problems

    def _retry_message(self, problems: list[str]) -> str:
        lines = ["Your reply was not shown to the player, because:"]
        lines += [f"- {p}" for p in problems]
        lines.append("Write your whole reply again. Quote only numbers from this turn's tool results, in the tool's "
                     "unit and with its direction word when it has one, or use no numbers. Explain only the "
                     "SUPPORTED differences.")
        if self.reference.checks:
            lines.append("Do not call check_difference again: your checks are done.")
        return "\n".join(lines)

    # ---- one look ------------------------------------------------------------------------------

    def look(self, hit_id: str, hit_ids: list[str] | None = None, ref_hit_id: str | None = None) -> Iterator[Event]:
        """Make the contact sheet now (WatchBothError when it can't be made), then return the turn's events,
        as run_turn yields them. The look is logged once its turn has finished."""
        if self.turns:
            raise WatchBothError("one look per watch-both conversation: start a new one")
        try:
            sheet = self.reference.get_contact_sheet(hit_id, ref_hit_id)
            ids = self._look_hits(str(sheet["you"]["hit_id"]), hit_ids)
        except ToolInputError as exc:
            raise WatchBothError(str(exc)) from None
        jpeg = self.reference.images.pop(sheet["sheet_id"])
        self._look = {"sheet": sheet, "jpeg": jpeg, "hit_ids": ids}
        return self._events(self._message(sheet, ids))

    def _look_hits(self, hit_id: str, hit_ids: list[str] | None) -> list[str]:
        """The hits check_difference measures on: the ones given, else the clean hits of the hit's block."""
        if hit_ids:
            rows = self.impl._rows(hit_ids)
        else:
            row = self.impl._row(hit_id)
            same = [str(r["hit_id"]) for r in self.ctx.table.rows
                    if r.get("block") == row.get("block") and r.get("clean") is True]
            rows = self.impl._rows((same or [hit_id])[-30:])
        return [str(r["hit_id"]) for r in rows]

    def _message(self, sheet: dict[str, Any], ids: list[str]) -> str:
        you, ref = sheet["you"], sheet["reference"]
        lines = [
            f"Watch both. Top row: the player's hit {you['hit_id']}. Bottom row: reference hit {ref['hit_id']} "
            f"({ref.get('chosen', 'chosen by the code')}).",
            "check_difference measures on these hits of the player: " + ", ".join(ids) + ".",
        ]
        if you.get("source") == "skeleton" or ref.get("source") == "skeleton":
            lines.append("Panels without video show the skeleton alone, drawn from its 3D points as the phone sees "
                         "the swing from behind.")
        if ref.get("mirrored"):
            lines.append("The reference hits left-handed: their panels are mirrored so both swing the same way round.")
        if sheet.get("mock"):
            lines.append("These are MOCK hits, made up for testing.")
        lines.append("Name at most three differences, check each with check_difference, explain the SUPPORTED ones "
                     "and give one cue.")
        return "\n".join(lines)

    def _events(self, text: str) -> Iterator[Event]:
        done: Event | None = None
        for event in self.run_turn(text):
            if event.get("type") == "done":
                done = event
            yield event
        if done is not None:
            self._log(done)

    def _log(self, done: Event) -> dict[str, Any]:
        look = self._look or {}
        sheet = look.get("sheet") or {}
        checks = list(self.reference.checks)
        counts = {v: sum(1 for c in checks if c.get("verdict") == v) for v in (SUPPORTED, NOT_SUPPORTED, CANNOT)}
        t = self.ctx.table
        line = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id,
            "session": t.session, "mock": t.mock or self.reference.mock, "live_api": self.live_api,
            "hit_id": (sheet.get("you") or {}).get("hit_id"), "ref_hit_id": (sheet.get("reference") or {}).get("hit_id"),
            "sheet_id": sheet.get("sheet_id"), "reference_player": self.reference.source.ref.player,
            "reference_session": self.reference.source.ref.session, "hit_ids": look.get("hit_ids"),
            "differences": [{k: c.get(k) for k in ("feature", "phase", "direction", "against", "verdict")}
                            for c in checks],
            "proposed": len(checks), "supported": counts[SUPPORTED], "not_supported": counts[NOT_SUPPORTED],
            "cannot_measure": counts[CANNOT], "ok": bool(done.get("ok")), "cue": done.get("cue"),
            "label": self.reference.label,
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, ensure_ascii=False) + "\n")
        return line


# ---- the tally for c5.vision -------------------------------------------------------------------

def read_looks(sessions_dir: Path = PROCESSED_SESSIONS) -> list[dict[str, Any]]:
    """Every look logged in any session's watch_both.jsonl, oldest first (unreadable lines skipped)."""
    looks = []
    for path in sorted(sessions_dir.glob(f"*/{LOG_NAME}")) if sessions_dir.is_dir() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and isinstance(d.get("differences"), list):
                looks.append(d)
    return sorted(looks, key=lambda d: str(d.get("at", "")))


def tally(looks: list[dict[str, Any]]) -> dict[str, Any]:
    """The c5.vision entry: of the differences Claude proposed in live looks at real hits, how many the
    measurement supported. Stubbed or MOCK looks are not counted."""
    counted = [d for d in looks if d.get("live_api") is True and d.get("mock") is False]
    diffs = [x for d in counted for x in d["differences"] if isinstance(x, dict)]
    n = {v: sum(1 for x in diffs if x.get("verdict") == v) for v in (SUPPORTED, NOT_SUPPORTED, CANNOT)}
    by_feature: dict[str, dict[str, int]] = {}
    for x in diffs:
        f = by_feature.setdefault(str(x.get("feature")), {"proposed": 0, "supported": 0, "not_supported": 0,
                                                         "cannot_measure": 0})
        f["proposed"] += 1
        key = {SUPPORTED: "supported", NOT_SUPPORTED: "not_supported", CANNOT: "cannot_measure"}.get(x.get("verdict"))
        if key:
            f[key] += 1
    measured = n[SUPPORTED] + n[NOT_SUPPORTED]
    entry: dict[str, Any] = {
        "claim": "Watch both, then check: Claude names at most three differences it sees between the player and the "
                 "reference on a contact sheet, and the code measures each one before anything is explained.",
        "label": "MEASURED",
        "looks": len(counted),
        "proposed": len(diffs),
        "supported": n[SUPPORTED],
        "not_supported": n[NOT_SUPPORTED],
        "cannot_measure": n[CANNOT],
        "supported_of_measurable_pct": round(100.0 * n[SUPPORTED] / measured, 1) if measured else None,
        "by_feature": dict(sorted(by_feature.items())),
        "looks_failed_checks": sum(1 for d in counted if d.get("ok") is False),
        "cues": sum(1 for d in counted if d.get("cue")),
        "sessions": sorted({str(d.get("session")) for d in counted}),
        "not_counted": {"stubbed_or_mock": len(looks) - len(counted)},
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "python -m coach.watch_both tally --write",
    }
    if not counted:
        entry["result"] = "no live looks at real hits yet"
    else:
        entry["result"] = (f"{n[SUPPORTED]} of {len(diffs)} differences Claude proposed were SUPPORTED, "
                           f"{n[NOT_SUPPORTED]} NOT SUPPORTED and {n[CANNOT]} CANNOT MEASURE, over {len(counted)} "
                           f"look{'s' * (len(counted) != 1)}")
    return entry


def write_results(entry: dict[str, Any], path: Path = RESULTS) -> None:
    """Set results["c5"]["vision"], keeping everything else as it is (scripts/agent_eval.py keeps it too)."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    c5 = results.get("c5") if isinstance(results.get("c5"), dict) else {}
    results["c5"] = {**c5, "vision": entry}
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ---- command line ------------------------------------------------------------------------------

def _print(event: Event) -> None:
    kind = event.get("type")
    if kind == "text":
        print(event.get("text", ""), end="", flush=True)
    elif kind == "sheet":
        print(f"[sheet] {event.get('sheet_id')} ({event.get('label')})", flush=True)
    elif kind == "difference":
        d = event["difference"]
        print(f"\n  [check] {d.get('feature')} at {d.get('phase')}, {d.get('direction')}: {d.get('verdict')}"
              f" ({d.get('on_screen')})", flush=True)
    elif kind in ("tool_error", "error"):
        print(f"\n  [{kind}] {event.get('error') or event.get('message')}", flush=True)
    elif kind == "retract":
        print(f"\n  [retract] {event.get('reason')}", flush=True)
    elif kind == "cue":
        print(f"\nCue: {event.get('cue')}", flush=True)
    elif kind == "done":
        print(f"\n[done] ok={event.get('ok')} seconds={event.get('seconds')} tool_calls={event.get('tool_calls')}",
              flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coach.watch_both", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="one live look (needs ANTHROPIC_API_KEY)")
    run.add_argument("hit_id")
    run.add_argument("--hits", nargs="+", default=None, help="the hits to measure on (default: the hit's block)")
    run.add_argument("--ref", default=None, help="the reference hit (default: nearest the reference median speed)")
    run.add_argument("--pros", choices=("all", "men", "women"), default=None, help="compare me with (PRO SHAPE)")
    tl = sub.add_parser("tally", help="count the live looks for c5.vision")
    tl.add_argument("--write", action="store_true", help="write c5.vision into results.json")
    tl.add_argument("--results", type=Path, default=RESULTS)
    tl.add_argument("--sessions", type=Path, default=PROCESSED_SESSIONS)
    args = ap.parse_args(argv)
    if args.cmd == "tally":
        entry = tally(read_looks(args.sessions))
        print(json.dumps(entry, indent=1, ensure_ascii=False))
        if args.write:
            write_results(entry, args.results)
            print(f"wrote c5.vision to {args.results}")
        return 0
    from coach.env import load_env

    load_env()
    try:
        agent = WatchBothAgent(ctx=ToolContext.from_files())
        if args.pros:
            agent.reference.set_pro_group(args.pros)
        events = agent.look(args.hit_id, args.hits, args.ref)
    except (WatchBothError, HitTableError) as exc:
        print(f"can't look: {exc}", file=sys.stderr)
        return 1
    ok = False
    for event in events:
        _print(event)
        if event.get("type") == "done":
            ok = bool(event.get("ok"))
    return 0 if ok else 1


__all__ = ["MAX_DIFFERENCES", "PRO_PROMPT", "WATCH_BOTH_PROMPT", "WatchBothAgent", "WatchBothError", "log_path_for",
           "main", "read_looks", "tally", "write_results"]

if __name__ == "__main__":
    raise SystemExit(main())
