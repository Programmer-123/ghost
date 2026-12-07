"""python -m ghostgen.validate: every check, one line each, PASS, FAIL, REPORT or NOT RUN. Owner: aryan.

    python -m ghostgen.validate --synthetic [--seed-set K]    the checks with a known answer (MOCK swings)
    python -m ghostgen.validate --real [--pro-dir DIR]        P1 to P3 on the pro-swing skeletons (PREDICTED on
                                                              REFERENCE clips)
    python -m ghostgen.validate --court --train SAT --test SUN [--sessions-dir DIR]
                                                              the pre-registered court test (report only)
    ... --json [PATH]                                         also write the same table as JSON (default folder
                                                              data/processed/frontier/ghostgen/)

A line reads: the check's id, its status, its label, what it checks, the value, and the bar. A PASS within 10%
of its bar says MARGINAL. Seed set 0 is the first run's seeds; --seed-set 1 and up re-run every simulation on
fresh seeds, to show which results hold.

Exit codes: 1 when any check FAILs. Otherwise --real and --court exit 3 when any verdict row is NOT RUN (no pro
data, too few usable swings, too few court swings), because nothing was decided: they never exit 0 after
comparing nothing. 2 for a usage or file error, which includes --court with a session that is missing or
cannot be read. Else 0. Everything this prints is report only: nothing in the coach, the
trial runner or the measuring code reads it.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from pathlib import Path

from ghostgen import REPORT_ONLY, SOURCE, checks, io

EXIT_FAIL, EXIT_USAGE, EXIT_NOT_RUN = 1, 2, 3


def run(args: argparse.Namespace) -> list[checks.Check]:
    if args.synthetic:
        return checks.synthetic(checks.seed_set(args.seed_set))
    if args.real:
        return checks.real(Path(args.pro_dir) if args.pro_dir else io.PRO_DIR)
    if not (args.train and args.test):
        raise io.GhostIOError("--court needs --train SESSION and --test SESSION")
    return checks.court(args.train, args.test, Path(args.sessions_dir) if args.sessions_dir else None)


def exit_code(rows: list[checks.Check], synthetic: bool) -> int:
    """1 for any FAIL; else 3 for any NOT RUN outside --synthetic; else 0."""
    if any(c.verdict == checks.FAIL for c in rows):
        return EXIT_FAIL
    if not synthetic and (any(c.verdict == checks.NOT_RUN for c in rows)
                          or not any(c.verdict in (checks.PASS, checks.FAIL) for c in rows)):
        return EXIT_NOT_RUN
    return 0


def summary(rows: list[checks.Check]) -> str:
    def count(v: str) -> int:
        return sum(c.verdict == v for c in rows)

    fails = [c.id for c in rows if c.verdict == checks.FAIL]
    marg = [c.id for c in rows if c.marginal and c.verdict == checks.PASS]
    nr = [c.id for c in rows if c.verdict == checks.NOT_RUN]
    return (f"{len(rows)} lines: {count(checks.PASS)} PASS"
            + (f" ({len(marg)} MARGINAL: {', '.join(marg)})" if marg else "")
            + f", {len(fails)} FAIL" + (f" ({', '.join(fails)})" if fails else "")
            + f", {count(checks.REPORT)} REPORT, {len(nr)} NOT RUN" + (f" ({', '.join(nr)})" if nr else ""))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ghostgen.validate", description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="checks with a known answer, on MOCK swings")
    mode.add_argument("--real", action="store_true", help="P1 to P3 on the pro-swing skeletons")
    mode.add_argument("--court", action="store_true", help="the pre-registered court test")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is the first run's seeds; 1 and up are "
                                                            "fresh seeds")
    ap.add_argument("--train", help="--court: the session to fit on")
    ap.add_argument("--test", help="--court: the session to rebuild")
    ap.add_argument("--sessions-dir", help="--court: where the sessions are (default data/processed/sessions)")
    ap.add_argument("--pro-dir", help="--real: the pro_shape folder (default data/processed/pro_shape)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"also write the table as JSON (default folder {io.OUT_DIR.relative_to(io.REPO_ROOT)})")
    args = ap.parse_args(argv)
    if args.seed_set < 0:
        ap.error("--seed-set must be 0 or more")
    t0 = time.perf_counter()
    mode_name = "synthetic" if args.synthetic else "real" if args.real else "court"
    head = {"synthetic": f"every number is MOCK (the planted settings are ASSUMED); seed set {args.seed_set}"
                         + (" (the first run's seeds)" if args.seed_set == 0 else " (fresh seeds)"),
            "real": "the pro clips are REFERENCE data; this package's numbers from them are PREDICTED",
            "court": "court sessions: the ghost model's rebuilds are PREDICTED (MOCK on a made-up session)"}[mode_name]
    for text in textwrap.wrap(f"ghostgen.validate --{mode_name}: {head}; report only", width=checks.WIDTH,
                              subsequent_indent="    "):
        print(text)
    print("id   status  [label] what: value [bar]")
    try:
        rows = run(args)
    except ValueError as exc:
        print(f"ghostgen.validate: {exc}", file=sys.stderr)
        return EXIT_USAGE
    for c in rows:
        for text in c.lines():
            print(text)
    code = exit_code(rows, args.synthetic)
    seconds = time.perf_counter() - t0
    for text in textwrap.wrap(f"{summary(rows)}; {seconds:.0f} s; exit {code}", width=checks.WIDTH,
                              subsequent_indent="    "):
        print(text)
    if args.json is not None:
        name = f"validate_{mode_name}" + (f"_set{args.seed_set}" if args.synthetic else "") + ".json"
        try:
            path = io.write_json(args.json or io.OUT_DIR / name,
                                 {"source": SOURCE, "report_only": REPORT_ONLY, "mode": mode_name,
                                  "seed_set": args.seed_set if args.synthetic else None, "exit_code": code,
                                  "seconds": round(seconds, 1), "summary": summary(rows),
                                  "checks": [c.to_dict() for c in rows]})
        except ValueError as exc:
            print(f"ghostgen.validate: {exc}", file=sys.stderr)
            return EXIT_USAGE
        print(f"written: {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
