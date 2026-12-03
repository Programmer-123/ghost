"""What each sensor buys: the blind trials decided again with one sensor's numbers hidden. Beside C1, never in it.

Run from services/, once the 20 blind trials are over and scripts/trial_report.py has written c1:

    python ../scripts/trial_report.py
    python ../scripts/sensor_replay.py
    python ../scripts/sensor_replay.py --svg ../docs/showcase/img/sensor_ladder.svg

It asks the coach's own code each trial's question again, on that trial's baseline balls, in four worlds: the ball
only, the ball and the skeleton (no watch), the ball and the watch (no skeleton), and all three
(services/sensors/replay.py). Then it counts how often each world named the injected fault, on the fault trials C1
counts (services/sensors/score.py). It needs no Claude and no internet, and takes a minute or two. The rule was
written on 3 Dec 2026, before any trial: docs/showcase/CLAIMS.md (C1) and docs/showcase/TRIAL_RULES.md.

The order of things, so no answer can be fitted to the secret order:
1. It refuses to run, and decides and writes nothing, until the trial log (data/processed/trials/predictions.jsonl)
   says every one of T01 to T20 is finished: each has its "done" step. It decides this from the log alone.
   --trials-over is for a trial day that ran out of time. It says no more trials will be played; a trial that
   never got its baseline balls is then never decided, and it is a miss in every world if C1 counts it as played.
2. It decides every answer in one go and saves them, with their hash and the commit of the code that decided
   them, to data/processed/sensor-replay/<session>/answers.json, before it opens the order. Once that file is
   there nothing is decided again: a second run only scores the answers on file. The first answers stand.
3. Only then does it read the secret order (order.json beside the trial log), check it against the commitment
   written before the trials the way scripts/trial_report.py does (refused on a mismatch), and score.

It writes `sensor_replay` into docs/showcase/results.json only when `c1` there is this session's same count, so
the page never shows two counts for the coach: run scripts/trial_report.py first. It never writes from a dry run,
and it never writes the trial log.

--dry-run scores a blind_trial.py dry run (--session names it) and never writes results.json. A dry run's made-up
player and ball follow the coach's own RULES, so its counts say nothing about the real coach: it only shows that
the command runs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
sys.path.insert(0, str(ROOT / "scripts"))

import trial_report  # noqa: E402 - C1's own script: which trials count as played
from coach import eyes_score, trial_log  # noqa: E402
from coach import trial_run as tr  # noqa: E402
from coach.hits import HitTableError  # noqa: E402
from coach.trial_log import DECISIONS, STEP, TrialLogError  # noqa: E402
from coach.trial_score import TrialScoreError, read_order, trial_records  # noqa: E402
from sensors import replay as sr  # noqa: E402
from sensors import score as ss  # noqa: E402
from sensors.replay import ReplayError  # noqa: E402

RESULTS = ROOT / "docs" / "showcase" / "results.json"
ANSWERS_DIR = "sensor-replay"
ANSWERS_FILE = "answers.json"
SCRIPT = "scripts/sensor_replay.py"
# The files that decide an answer: the coach's code, the measurement code it builds on, and this script.
DECIDING_CODE = ("services", SCRIPT)


class SensorReplayError(ValueError):
    """The replay can't run or can't be scored."""


class NotFinished(SensorReplayError):
    """The trial log doesn't say every trial is finished yet."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _shown(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def answers_path_for(paths: tr.TrialPaths, session: str) -> Path:
    """Where the session's answers are kept: data/processed/sensor-replay/<session>/answers.json for the real
    trials, and inside the dry run's own folder for a dry run."""
    return paths.trials_dir.parent / ANSWERS_DIR / session / ANSWERS_FILE


def trial_session(entries: list[dict[str, Any]], session: str | None = None) -> str:
    """The one session whose trials the log holds, from the log alone (the order is not read for it)."""
    if session is not None:
        return session
    ids = set(tr.TRIAL_IDS)
    sessions = sorted({str(e.get("session")) for e in entries
                       if e.get("trial") in ids and not e.get("mock") and e.get("kind") in (*DECISIONS, STEP)})
    if len(sessions) > 1:
        raise NotFinished(f"the trial log holds trials of more than one session ({', '.join(sessions)}): name the "
                          "trial session with --session")
    if not sessions:
        raise NotFinished("no trial has been run in the trial log yet")
    return sessions[0]


def code_version(root: Path = ROOT) -> dict[str, Any] | None:
    """The commit of the code that decides the answers, and the deciding files that differ from it. The rule
    says the code is the one merged before the trials: this is what shows it. None when git can't say."""
    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)
        except OSError:
            return None
        return done.stdout if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    if not commit or not commit.strip():
        return None
    changed = git("status", "--porcelain", "--", *DECIDING_CODE)
    return {"commit": commit.strip(), "committed_at": (git("show", "-s", "--format=%cI", "HEAD") or "").strip() or None,
            "changed_files": None if changed is None else sorted(line[3:] for line in changed.splitlines() if line)}


@dataclass(frozen=True)
class Scored:
    entry: dict[str, Any]
    answers_path: Path
    decided_now: bool  # False: the answers were on file from an earlier run, and none was decided again


def run(paths: tr.TrialPaths, *, session: str | None = None, answers_path: Path | None = None,
        trials_over: bool = False, clock: Callable[[], datetime] = _now,
        out: Callable[[str], None] = print) -> Scored:
    """Check the trial log, decide every answer (unless they are on file), then read the order and score.
    Raises NotFinished (nothing decided or written), ReplayError, SensorReplayError, TrialLogError and
    HitTableError (nothing scored), and TrialScoreError (the answers are saved, nothing scored)."""
    trial_log.verify_chain(paths.log)
    entries = trial_log.read_log(paths.log)
    session = trial_session(entries, session)
    done, rest = sr.trials_finished(paths, session)
    if rest and not trials_over:
        raise NotFinished(f"{len(rest)} of {len(tr.TRIAL_IDS)} trials in session {session} aren't finished in the "
                          f"trial log: {', '.join(rest)}. If the trial day is over and no more will be played, "
                          "say so with --trials-over")
    out(f"Session {session}: {len(done)} of {len(tr.TRIAL_IDS)} trials are finished in the trial log"
        + (f"; --trials-over says {', '.join(rest)} will not be." if rest else "."))
    answers_path = answers_path or answers_path_for(paths, session)
    answers = sr.load_answers(answers_path, session)
    decided_now = answers is None
    if answers is None:
        out("Deciding each trial again in four worlds (ball only, ball and skeleton, ball and watch, all three)...")
        answers = sr.replay(paths, session, clock=clock)
        answers["code"] = code_version()
        answers["trials_not_finished_when_decided"] = rest
        sr.save_answers(answers_path, answers)
        out(f"Saved {len(answers['trials_decided'])} trials' answers to {_shown(answers_path)} "
            f"(sha256 {answers['sha256'][:16]}...). They are never decided again.")
    else:
        out(f"The answers are on file from {answers.get('decided_at')} ({_shown(answers_path)}): nothing is decided "
            "again.")
    # Every answer is saved. Only now is the secret order opened.
    order = read_order(paths.order)
    commitment = tr.check_commitment(paths.log, paths.order, session=session)
    if commitment.get("verified") is False:
        raise TrialScoreError(f"the secret order does not match its commitment in the trial log "
                              f"({commitment['committed'][:16]}..., written {commitment.get('committed_at')}): "
                              "the order was changed after the trials began, so nothing is scored")
    played = trial_report.played_trials(session, paths.sessions_dir)  # C1's own count of the trials played
    records = trial_records(order, entries, session=session, played=played)
    try:
        entry = ss.score(records, answers)
    except ss.SensorScoreError as exc:
        raise SensorReplayError(str(exc)) from None
    table_now = sr.hit_table_hash(paths.sessions_dir, session)
    entry.update({
        "session": session, "player": answers.get("player"),
        "dry_run": bool(paths.dry_run or any(e.get("dry_run") for e in entries if e.get("session") == session)),
        "trials_not_finished": list(answers.get("trials_not_finished_when_decided") or []),
        "order_commitment": commitment,
        "trial_log": _shown(paths.log), "trial_log_last_hash": entries[-1]["hash"] if entries else None,
        "answers_file": _shown(answers_path),
        "hit_table_changed_since_decided": table_now != (answers.get("inputs") or {}).get("hit_table_sha256"),
        "code": answers.get("code"),
        "script": SCRIPT, "scored_at": clock().isoformat(timespec="seconds"),
    })
    if entry["dry_run"]:
        entry["result"] = f"DRY RUN on made-up or old hits, not a result: {entry['result']}"
    return Scored(entry, answers_path, decided_now)


def report(entry: dict[str, Any], out: Callable[[str], None] = print) -> None:
    """The entry in a few lines: the sentence, the four worlds beside the court, the comparisons, the checks."""
    out("")
    out(entry["result"])
    out(entry["reading"])
    out("")
    out(f"  {'':24}  {'named':>9}  {'contact':>8}  {'face':>8}  {'declined':>8}  {'no answer':>9}")

    def line(name: str, named: dict[str, Any], family: dict[str, Any]) -> None:
        cells = [f"{named['right']} of {named['of']}"] + [f"{family[f]['right']} of {family[f]['of']}"
                                                         for f in ("contact", "face")]
        out(f"  {name:24}  {cells[0]:>9}  {cells[1]:>8}  {cells[2]:>8}  {named['declines']:>8}  "
            f"{named['no_answer']:>9}")

    for world in entry["worlds"].values():
        line(str(world["name"]), world["named_fault"], world["named_fault"]["by_family"])
    line("on court (C1)", entry["on_court"], entry["on_court"]["by_family"])
    out("")
    for step in entry["comparisons"]:
        out(f"  adding {step['adds']} to {ss.PLAIN[step['from']]}: {step['only_with']} more named, "
            f"{step['only_without']} fewer (exact McNemar p = {step['mcnemar_p']:.3f})"
            + ("  [the main comparison]" if step["primary"] else ""))
    same = entry["control_vs_court"]
    out(f"  the all-three world gave the court's answer on {same['same_answer']} of {same['of']} trials")
    checks = entry.get("baseline") or {}
    for key, words in (("baseline_reproduces_frozen", "the baseline built again is the frozen one"),
                       ("tables_copy_exactly", "the training tables copied exactly")):
        if checks.get(key) is not True:
            out(f"  CHECK FAILED: {words}: {checks.get(key)!r}. The all-three world is then not a clean control.")
    if entry.get("hit_table_changed_since_decided"):
        out("  NOTE: the trial session's hit table has changed since the answers were decided.")
    for trial in entry.get("answers_not_counted") or []:
        out(f"  NOTE: {trial} has replay answers but C1 doesn't count it as played, so it is not scored.")
    changed = (entry.get("code") or {}).get("changed_files")
    if changed:
        out(f"  NOTE: the deciding code differed from its commit in {len(changed)} file(s) when the answers were "
            "decided.")


def c1_in(results_path: Path) -> Any:
    """The `c1` entry scripts/trial_report.py wrote, or None when there is none to read."""
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return results.get("c1") if isinstance(results, dict) else None


def write_results(path: Path, entry: dict[str, Any]) -> None:
    """Set results["sensor_replay"], keeping every other entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results[ss.KEY] = entry
    path.write_text(json.dumps(dict(sorted(results.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, paths: tr.TrialPaths | None = None) -> int:
    """paths: the folders to work in, for tests; otherwise the real ones, or the dry run's with --dry-run."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--session", help="the trial session (default: the one session the log's trials name)")
    parser.add_argument("--trials-over", action="store_true",
                        help="the trial day is over though some trials were never finished: decide the rest now")
    parser.add_argument("--answers", type=Path,
                        help=f"the answers file (default: data/processed/{ANSWERS_DIR}/<session>/{ANSWERS_FILE})")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--dry-run", action="store_true",
                        help="score a blind_trial.py dry run (--session names it); never writes results.json")
    parser.add_argument("--no-write", action="store_true", help="print the result without writing results.json")
    parser.add_argument("--svg", type=Path, help="also draw the ladder of the four worlds here")
    args = parser.parse_args(argv)
    if paths is None:
        if args.dry_run:
            args.session = args.session or f"{date.today().isoformat()}-dryrun-trial"
            paths = tr.TrialPaths.dry(args.session)
        else:
            paths = tr.TrialPaths()
    try:
        scored = run(paths, session=args.session, answers_path=args.answers, trials_over=args.trials_over)
    except NotFinished as exc:
        print(f"Not run: {exc}. Nothing was decided or written.", file=sys.stderr)
        return 2
    except TrialScoreError as exc:
        print(f"The answers are saved, but not scored: {exc}", file=sys.stderr)
        return 1
    except (ReplayError, SensorReplayError, TrialLogError, HitTableError, tr.TrialRunError) as exc:
        print(f"Not run: {exc}", file=sys.stderr)
        return 1
    entry = scored.entry
    report(entry)
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(ss.ladder_svg(entry), encoding="utf-8")
        print(f"drew the ladder in {args.svg}")
    key = ss.KEY
    if args.dry_run or args.no_write or paths.dry_run:
        print("results.json not touched.")
        return 0
    if entry["dry_run"]:
        print(f"{key} not written: the trial log's lines say this was a dry run, and a dry run never goes into "
              "results.json.", file=sys.stderr)
        return 1
    waiting = eyes_score.c1_mismatch(c1_in(args.results), ss.c1_view(entry))
    if waiting is not None:
        print(f"{key} not written yet: {waiting}. It stands beside c1, so run scripts/trial_report.py first, then "
              "this again: nothing is decided twice.")
        return 0
    write_results(args.results, entry)
    print(f"wrote {key} to {_shown(args.results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
