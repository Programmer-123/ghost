"""Score the blind trials for claim C1 and write `c1` into docs/showcase/results.json.

Run from services/, after the trials:

    python ../scripts/trial_report.py
    python ../scripts/trial_report.py --session 2026-12-09-trial
    python ../scripts/trial_report.py --svg ../docs/showcase/img/c1_scatter.svg

It checks the trial log's chain, checks the secret order (data/processed/trials/order.json, which
scripts/blind_trial.py writes before the trials) against the commitment written to the log before any
trial, and counts every trial whose block has balls in the trial session's hit table, so a trial played
with no answer is a miss, never a gap. The rules are in services/coach/trial_score.py and
docs/showcase/CLAIMS.md, written before any trial. Before there is an order or a trial, it writes "not
measured yet" with the targets.

Beside the main result it reports the predicted direction (c1.predicted_direction, with no bar), the error
with a 95% bootstrap interval (c1.error.agent_mae_bootstrap_95), the trial log's check (c1.chain), the
scatter of predicted against measured change (--svg draws it), who answered each trial (Claude, or the
code's top fix on an offline court), and Claude's REPLAYED turns on offline trials. Each row of c1.trials
carries the predicted and retest ranges, the measured change's SE and the log hashes of its decision and
retest. The key names are the ones the evidence page (/ghost/evidence) reads.

--mock scores the MOCK practice log (data/processed/mock/trials/) and --dry-run a blind_trial.py dry run
(data/processed/trials-dryrun/<session>/). Neither ever writes results.json, and a log whose lines say
dry_run is never written there either.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach import trial_log  # noqa: E402
from coach import trial_run  # noqa: E402
from coach.hits import HitTableError, load_table  # noqa: E402
from coach.tools import MOCK_DIR, PREDICTIONS_FILE, TRIALS_DIR  # noqa: E402
from coach.trial_score import (  # noqa: E402
    TRIAL_ID, TrialScoreError, not_measured, read_order, summarise, trial_records, trial_session,
)

RESULTS = ROOT / "docs" / "showcase" / "results.json"
ORDER_FILE = "order.json"


def played_trials(session: str, sessions_dir: Path | None = None) -> set[str]:
    """The trial blocks (T01 to T99) with at least one drive in the session's hit table."""
    table = load_table(session, sessions_dir=sessions_dir)
    if table.mock or table.session != session:
        raise HitTableError(f"no hit table for session {session}")
    return {str(r.get("block")).upper() for r in table.rows
            if TRIAL_ID.match(str(r.get("block")).upper()) and r.get("event", "drive") == "drive"}


def c1(order_path: Path, log_path: Path, *, session: str | None = None, sessions_dir: Path | None = None,
       allow_mock: bool = False) -> dict[str, Any]:
    """C1's entry. Raises trial_log.TrialLogError when the log's chain is broken, and TrialScoreError when
    the order or the log can't be scored."""
    lines = trial_log.verify_chain(log_path)
    if not order_path.is_file():
        return not_measured(f"no trial order yet: scripts/blind_trial.py (Prompt 12) writes {ORDER_FILE} before "
                            "the trials")
    order = read_order(order_path)
    entries = trial_log.read_log(log_path)
    session = session or trial_session(order, entries, allow_mock=allow_mock)
    if session is None:
        return not_measured("no trial has been answered in the trial log yet")
    commitment = trial_run.check_commitment(log_path, order_path, session=session)
    if commitment.get("verified") is False:
        raise TrialScoreError(f"the secret order does not match its commitment in the trial log "
                              f"({commitment['committed'][:16]}..., written {commitment.get('committed_at')}): "
                              "the order was changed after the trials began, so nothing is scored")
    played_from = "log"
    played: set[str] | None = None
    if not allow_mock:
        try:
            played, played_from = played_trials(session, sessions_dir), "hit table"
        except HitTableError:
            played_from = ("log (the session's hit table could not be read, so a trial played with no answer "
                           "can't be seen)")
    records = trial_records(order, entries, session=session, played=played, allow_mock=allow_mock)
    entry = summarise(records, played_from=played_from)
    entry["session"] = session
    entry["order_commitment"] = commitment
    entry["chain"] = chain(log_path, lines)
    entry["dry_run"] = any(e.get("dry_run") for e in entries if e.get("session") == session)
    if entry["dry_run"]:
        entry["result"] = f"DRY RUN on made-up or old hits, not a result: {entry['result']}"
    return entry


def chain(log_path: Path, lines: int) -> dict[str, Any]:
    """What the evidence page shows about the trial log: checked just now (c1 raises when it is broken)."""
    last = trial_log.read_log(log_path)[-1] if lines else {}
    log = log_path.resolve()
    return {"verified": True, "lines": lines, "last_hash": last.get("hash"),
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "log": str(log.relative_to(ROOT)) if log.is_relative_to(ROOT) else str(log_path)}


def scatter_svg(entry: dict[str, Any]) -> str:
    """The scatter of PREDICTED (x, cyan axis) against MEASURED (y, orange points) change in miss, as an SVG
    with no outside library. The dashed line is y = x: on it the prediction was exact."""
    pts = (entry.get("scatter") or {}).get("points") or []
    vals = [v for p in pts for v in (p["predicted_cm"], p["measured_cm"]) if v is not None] + [0.0, 10.0]
    lo, hi = min(vals), max(vals)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    size, m = 420, 56

    def x(v: float) -> float:
        return m + (v - lo) / (hi - lo) * (size - 2 * m)

    def y(v: float) -> float:
        return size - m - (v - lo) / (hi - lo) * (size - 2 * m)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}" '
           'font-family="Helvetica, Arial, sans-serif" font-size="12">',
           f'<rect width="{size}" height="{size}" fill="#0b0d10"/>',
           f'<line x1="{x(lo):.1f}" y1="{y(lo):.1f}" x2="{x(hi):.1f}" y2="{y(hi):.1f}" stroke="#9aa3ad" '
           'stroke-dasharray="4 4"/>',
           f'<line x1="{x(0):.1f}" y1="{m}" x2="{x(0):.1f}" y2="{size - m}" stroke="#333a42"/>',
           f'<line x1="{m}" y1="{y(0):.1f}" x2="{size - m}" y2="{y(0):.1f}" stroke="#333a42"/>',
           f'<text x="{size / 2}" y="{size - 16}" fill="#5BE7F0" text-anchor="middle">PREDICTED change in miss '
           '(cm closer)</text>',
           f'<text x="16" y="{size / 2}" fill="#FF8A3D" text-anchor="middle" transform="rotate(-90 16 {size / 2})">'
           'MEASURED change in miss (cm closer)</text>']
    for p in pts:
        if p.get("retest_gain_low_cm") is not None and p.get("retest_gain_high_cm") is not None:
            out.append(f'<line x1="{x(p["retest_gain_low_cm"]):.1f}" y1="{y(p["measured_cm"]):.1f}" '
                       f'x2="{x(p["retest_gain_high_cm"]):.1f}" y2="{y(p["measured_cm"]):.1f}" stroke="#5BE7F0" '
                       'stroke-opacity="0.5"/>')
        fill = "#FF8A3D" if p.get("compliant") else "none"
        out.append(f'<circle cx="{x(p["predicted_cm"]):.1f}" cy="{y(p["measured_cm"]):.1f}" r="5" fill="{fill}" '
                   f'stroke="#FF8A3D" stroke-width="2"><title>{p["trial"]}: predicted {p["predicted_cm"]} cm, '
                   f'measured {p["measured_cm"]} cm</title></circle>')
    label = "DRY RUN, not a result" if entry.get("dry_run") else f"{len(pts)} retested predictions"
    out.append(f'<text x="{m}" y="24" fill="#f4f5f7">C1: {label}. Filled = compliant retest. '
               'Bars = predicted retest range.</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_results(path: Path, entry: dict[str, Any]) -> None:
    """Set results["c1"], keeping every other claim's entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results["c1"] = entry
    path.write_text(json.dumps(dict(sorted(results.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", help="the trial session (default: the one session the log's trial lines name)")
    parser.add_argument("--order", type=Path, help=f"the secret order (default: {ORDER_FILE} beside the trial log)")
    parser.add_argument("--log", type=Path, help="the trial log (default: data/processed/trials/predictions.jsonl)")
    parser.add_argument("--sessions-dir", type=Path,
                        help="where the sessions' hit tables are (default: data/processed/sessions)")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--mock", action="store_true", help="score the MOCK practice log; never writes results.json")
    parser.add_argument("--dry-run", action="store_true",
                        help="score a blind_trial.py dry run (--session names it); never writes results.json")
    parser.add_argument("--no-write", action="store_true", help="print the c1 entry without writing results.json")
    parser.add_argument("--svg", type=Path, help="also draw the scatter of predicted against measured change here")
    args = parser.parse_args(argv)
    if args.dry_run:
        args.session = args.session or f"{date.today().isoformat()}-dryrun-trial"
        dry = trial_run.TrialPaths.dry(args.session)
        trials_dir, args.sessions_dir = dry.trials_dir, args.sessions_dir or dry.sessions_dir
    else:
        trials_dir = MOCK_DIR / "trials" if args.mock else TRIALS_DIR
    log_path = args.log or trials_dir / PREDICTIONS_FILE
    order_path = args.order or log_path.parent / ORDER_FILE
    try:
        entry = c1(order_path, log_path, session=args.session, sessions_dir=args.sessions_dir, allow_mock=args.mock)
    except (trial_log.TrialLogError, TrialScoreError) as exc:
        print(f"Not scored: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in entry.items() if k not in ("target", "trials", "scatter")}, indent=1))
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(scatter_svg(entry), encoding="utf-8")
        print(f"drew the scatter in {args.svg}")
    if args.mock or args.no_write or args.dry_run:
        return 0
    if entry.get("dry_run"):
        print("Not written: the trial log's lines say this was a dry run, and a dry run never goes into "
              "results.json.", file=sys.stderr)
        return 1
    write_results(args.results, entry)
    print(f"wrote c1 to {args.results.relative_to(ROOT) if args.results.is_relative_to(ROOT) else args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
