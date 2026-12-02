"""Score the blind trials for claim C1 and write `c1` into docs/showcase/results.json.

Run from services/, after the trials:

    python ../scripts/trial_report.py
    python ../scripts/trial_report.py --session 2026-12-09-trial

It checks the trial log's chain, reads the secret order (data/processed/trials/order.json, which
scripts/blind_trial.py writes before the trials, Prompt 12), and counts every trial whose block has
balls in the trial session's hit table, so a trial played with no answer is a miss, never a gap. The
rules are in services/coach/trial_score.py and docs/showcase/CLAIMS.md, written before any trial.
Before there is an order or a trial, it writes "not measured yet" with the targets.

--mock scores the MOCK practice log (data/processed/mock/trials/) and never writes results.json.
Prompt 12 adds the scatter of predicted against measured change and the bootstrap interval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach import trial_log  # noqa: E402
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
    trial_log.verify_chain(log_path)
    if not order_path.is_file():
        return not_measured(f"no trial order yet: scripts/blind_trial.py (Prompt 12) writes {ORDER_FILE} before "
                            "the trials")
    order = read_order(order_path)
    entries = trial_log.read_log(log_path)
    session = session or trial_session(order, entries, allow_mock=allow_mock)
    if session is None:
        return not_measured("no trial has been answered in the trial log yet")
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
    return entry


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
    parser.add_argument("--no-write", action="store_true", help="print the c1 entry without writing results.json")
    args = parser.parse_args(argv)
    trials_dir = MOCK_DIR / "trials" if args.mock else TRIALS_DIR
    log_path = args.log or trials_dir / PREDICTIONS_FILE
    order_path = args.order or log_path.parent / ORDER_FILE
    try:
        entry = c1(order_path, log_path, session=args.session, sessions_dir=args.sessions_dir, allow_mock=args.mock)
    except (trial_log.TrialLogError, TrialScoreError) as exc:
        print(f"Not scored: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in entry.items() if k not in ("target", "trials")}, indent=1))
    if args.mock or args.no_write:
        return 0
    write_results(args.results, entry)
    print(f"wrote c1 to {args.results.relative_to(ROOT) if args.results.is_relative_to(ROOT) else args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
