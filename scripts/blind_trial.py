"""Run the 20 blind trials of claim C1 on court, one trial at a time (Prompt 12).

Run from services/, with the environment active:

    python ../scripts/blind_trial.py draw --session 2026-12-09-trial            # before the trial day, once
    python ../scripts/blind_trial.py run --session 2026-12-09-trial             # on court, with Claude
    python ../scripts/blind_trial.py run --session 2026-12-09-trial --offline   # on court with no internet
    python ../scripts/blind_trial.py replay --session 2026-12-09-trial          # later, online: Claude, REPLAYED
    python ../scripts/blind_trial.py status --session 2026-12-09-trial          # where each trial is (no conditions)

Rehearse at home (everything goes to data/processed/trials-dryrun/<session>/, never the real log):

    python ../scripts/blind_trial.py run --dry-run --offline                    # made-up hits, the code's top fix
    python ../scripts/blind_trial.py run --dry-run                              # made-up hits, Claude's real turn
    python ../scripts/blind_trial.py run --dry-run --hits ../data/processed/sessions/<old session>/hits.parquet

`draw` makes the secret order (four each of late contact, early contact, open face, closed face and play
normally, shuffled) ahead of the day, without starting a trial: it writes the order's commitment to the trial
log and to docs/showcase/trial-commitment.txt, which aryan commits and pushes before Sat 5 Dec
(docs/showcase/TRIAL_RULES.md). If there is no order on the day, the first run makes it the same way. The
order is never made twice and the coach never reads it.

The screen is a page on this computer (http://127.0.0.1:8765, F for full screen), or the terminal with
--screen terminal. Stop with Ctrl-C at any time and run the same command again: it carries on where each
trial was. The routine and its rules are in services/coach/trial_run.py, and the scoring in
scripts/trial_report.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach import trial_log  # noqa: E402
from coach import trial_run as tr  # noqa: E402
from coach.hits import load_table  # noqa: E402

COMMITMENT_FILE = ROOT / "docs" / "showcase" / "trial-commitment.txt"  # committed before the data day
DRY_COMMITMENT = "commitment.txt"  # a dry run's copy, in its own trials folder


def dry_session(name: str | None) -> str:
    return name or f"{date.today().isoformat()}-dryrun-trial"


def make_paths(args: argparse.Namespace) -> tuple[tr.TrialPaths, str]:
    if args.dry_run:
        session = dry_session(args.session)
        return tr.TrialPaths.dry(session), session
    if not args.session:
        raise SystemExit("name the trial session: --session 2026-12-09-trial (the session folder's name)")
    from measure.session_name import SessionNameError, parse  # a real run needs role trial; dry runs keep theirs

    try:
        parse(args.session, role="trial")
    except SessionNameError as exc:
        raise SystemExit(f"blind_trial.py: {exc}") from None
    return tr.TrialPaths(), args.session


def set_up_dry_run(args: argparse.Namespace, paths: tr.TrialPaths, session: str) -> object:
    """The dry run's made-up training session, baseline and court. Returns the court."""
    from coach import trial_court as tc  # noqa: PLC0415 - only a dry run needs it

    if args.fresh and tr.remove_dry_run(session):
        print(f"removed the old dry run {session}")
    if not (paths.baselines_dir / "player1.json").is_file():
        tc.make_training(tc.training_session_name(session), paths.sessions_dir, paths.baselines_dir,
                         seed=args.seed or 5)
    if not paths.order.exists():
        import random  # noqa: PLC0415

        line = tr.create_order(paths, session, rng=random.Random(args.seed) if args.seed is not None else None)
        print(f"made the dry run's secret order; commitment {line['sha256'][:16]}...")
    order = tr.read_secret_order(paths)
    if args.hits:
        return tc.RecordedCourt(session=session, sessions_dir=paths.sessions_dir, order=order,
                                trials_dir=paths.trials_dir, sources=tuple(Path(p) for p in args.hits),
                                pace_s=args.pace)
    return tc.SyntheticCourt(session=session, sessions_dir=paths.sessions_dir, order=order,
                             trials_dir=paths.trials_dir, seed=args.seed or 9, pace_s=args.pace)


def make_screen(args: argparse.Namespace):  # noqa: ANN201 - one of the trial_screen classes
    from coach import trial_screen as ts  # noqa: PLC0415

    if args.screen == "browser":
        screen = ts.BrowserScreen(port=args.port, open_browser=not args.no_open)
        print(f"The trial screen is at {screen.url} (press F there for full screen).")
        return screen
    if args.screen == "terminal":
        return ts.TerminalScreen()
    return tr.NullScreen()


def commitment_text(line: dict, session: str) -> str:
    """The text committed to git before the trials: the order's hash, never the order or its salt."""
    return (f"Ghost blind trials (claim C1): the commitment to the secret order, drawn before the trial day.\n"
            f"session: {session}\n"
            f"sha256: {line['sha256']}\n"
            f"drawn at: {line['time']} (UTC, by the drawing computer's clock)\n"
            f"trial log line: {line['id']}, line hash {line['hash']}\n"
            "The sha256 is SHA-256 of the order (sorted, compact JSON), a newline and its salt "
            "(services/coach/trial_run.py, commitment). The order and the salt stay unopened in "
            "data/processed/trials/ until the trials are over. Rules: docs/showcase/TRIAL_RULES.md.\n")


def cmd_draw(args: argparse.Namespace) -> int:
    """Make the secret order ahead of the trial day, without starting a trial, and print its commitment."""
    paths, session = make_paths(args)
    out = paths.trials_dir / DRY_COMMITMENT if args.dry_run else COMMITMENT_FILE
    if paths.order.exists():
        print(f"Not drawn: there is already a secret order for these trials ({paths.order}). It is never drawn "
              "twice; its commitment is the first order line in the trial log.", file=sys.stderr)
        return 1
    if out.exists():
        print(f"Not drawn: {out} already holds a commitment, so an order was drawn before. Find that order; never "
              "draw a new one.", file=sys.stderr)
        return 1
    try:
        line = tr.create_order(paths, session)
    except (tr.TrialRunError, trial_log.TrialLogError) as exc:
        print(f"Not drawn: {exc}", file=sys.stderr)
        return 1
    text = commitment_text(line, session)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:  # never overwrite a commitment
        f.write(text)
    print(text)
    print(f"Wrote {out}. The order is in {paths.order}: never open it before the trials are over.")
    if not args.dry_run:
        print("Now commit that file and push it, before the data day (docs/showcase/TRIAL_RULES.md has the commands).")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    paths, session = make_paths(args)
    court = set_up_dry_run(args, paths, session) if args.dry_run else None
    try:
        with tr.one_runner(paths):  # one runner per trial log: a second one is refused before it touches anything
            return run_trials(args, paths, session, court)
    except tr.RunnerBusy as exc:
        print(f"Not started: {exc}", file=sys.stderr)
        return 1


def run_trials(args: argparse.Namespace, paths: tr.TrialPaths, session: str, court: object) -> int:
    from coach import trial_screen as ts  # noqa: PLC0415

    if not args.offline:
        from coach.env import load_env  # noqa: PLC0415 - reads .env.local into the environment, prints nothing

        load_env()
    if not paths.order.exists():
        line = tr.create_order(paths, session)
        print(f"Made the secret order for {session} and wrote its commitment to the trial log "
              f"({line['sha256'][:16]}...). It is in {paths.order}: never open it before the trials are over.")
    problems = tr.preflight(paths, session, offline=args.offline)
    if problems:
        print("Not ready:\n- " + "\n- ".join(problems), file=sys.stderr)
        return 1
    agent = tr.CodeAgent() if args.offline else tr.ClaudeAgent(runs_dir=paths.runs_dir)
    operator = tr.AutoOperator(echo=print) if args.auto else ts.TerminalOperator()
    builder = None
    if args.build and not args.dry_run:
        builder = tr.Builder(paths.raw_sessions_dir / session, paths.sessions_dir / session / "hits.parquet")
    label = None
    if args.dry_run:
        label = f"DRY RUN: {getattr(court, 'label', 'made-up')} hits, not measurements"
    runner = tr.TrialRunner(paths, session, agent=agent, screen=make_screen(args),
                            speaker=ts.SaySpeaker() if args.voice == "say" else tr.NullSpeaker(),
                            operator=operator, court=court, builder=builder, poll_s=0.0 if args.auto else args.poll,
                            label=label)
    print(f"{session}: {'the code decides (offline); replay Claude later' if args.offline else 'Claude coaches'}. "
          "Ctrl-C stops; the same command carries on.")
    try:
        done = runner.run([t.upper() for t in args.trial] if args.trial else None)
    except tr.StopRequested:
        print("Stopped. Everything so far is in the trial log; run the same command to carry on.")
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Everything so far is in the trial log; run the same command to carry on.")
        return 2
    except tr.TrialRunError as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    times = [d["seconds"] for d in done if d.get("seconds") is not None]
    if times:
        print(f"{len(times)} trials this run, {sum(times) / len(times):.1f} s each on average.")
    print(trial_log.anchor_line(paths.log))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    paths, _session = make_paths(args)
    from coach.env import load_env  # noqa: PLC0415

    load_env()
    agent = tr.ClaudeAgent(runs_dir=paths.runs_dir)
    got = tr.replay(paths, _session, agent, trials=[t.upper() for t in args.trial] if args.trial else None)
    for g in got:
        print(json.dumps(g))
    if not got:
        print("Nothing to replay: no trial was decided offline, or every one is replayed already.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    paths, session = make_paths(args)
    print(f"trial log: {paths.log} ({trial_log.verify_chain(paths.log)} lines, chain checks out)")
    rows = tr.status(paths, session)
    for r in rows:
        print("  ".join(f"{k}={v}" for k, v in r.items()))
    try:
        table = load_table(session, sessions_dir=paths.sessions_dir)
        print(f"hit table: {len(table.rows)} hits")
    except Exception as exc:  # noqa: BLE001 - status only reports
        print(f"hit table: not readable yet ({exc})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run claim C1's 20 blind trials on court.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("draw", "run", "replay", "status"):
        p = sub.add_parser(name)
        p.add_argument("--session", help="the trial session, e.g. 2026-12-09-trial (dry run: <today>-dryrun-trial)")
        p.add_argument("--dry-run", action="store_true", help="rehearse in data/processed/trials-dryrun/")
        if name == "draw":
            continue
        p.add_argument("--trial", action="append", help="only this trial (repeat for more), e.g. --trial T07")
        if name != "run":
            continue
        p.add_argument("--offline", action="store_true",
                       help="no internet: log the code's top fix now, replay Claude's turn later")
        p.add_argument("--screen", choices=("browser", "terminal", "none"), default="browser")
        p.add_argument("--port", type=int, default=8765)
        p.add_argument("--no-open", action="store_true", help="don't open the browser (open the page yourself)")
        p.add_argument("--voice", choices=("say", "none"), default="say", help="speak the cue with macOS's say")
        p.add_argument("--build", action="store_true",
                       help="run measure.build on data/raw/sessions/<session> whenever a new clip arrives")
        p.add_argument("--poll", type=float, default=2.0, help="seconds between looks at the hit table")
        p.add_argument("--hits", nargs="+", help="dry run on these recorded hits.parquet files instead of made-up hits")
        p.add_argument("--auto", action="store_true", help="dry run with no key presses: the court hits at once")
        p.add_argument("--fresh", action="store_true", help="dry run: start again from an empty dry-run folder")
        p.add_argument("--seed", type=int, help="dry run: a fixed seed for the order and the made-up balls")
        p.add_argument("--pace", type=float, default=0.0,
                       help="dry run: seconds each ball takes to hit and measure (default 0: at once)")
    args = parser.parse_args(argv)
    if args.command == "run" and not args.dry_run and (args.auto or args.hits or args.fresh or args.pace
                                                       or args.seed is not None):
        parser.error("--auto, --hits, --fresh, --seed and --pace are for --dry-run only")
    return {"draw": cmd_draw, "run": cmd_run, "replay": cmd_replay, "status": cmd_status}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
