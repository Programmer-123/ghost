"""python -m ghostgen.validate: every check, one line each, PASS, FAIL or REPORT. Owner: aryan.

    python -m ghostgen.validate --synthetic                 the checks with a known answer (MOCK swings)
    python -m ghostgen.validate --real                      P1 to P3 on the pro-swing skeletons (PREDICTED)
    python -m ghostgen.validate --court --train SAT --test SUN [--sessions-dir DIR]
                                                            the pre-registered court test (report only)
    ... --json PATH                                         also write the same table as JSON

Exit code 1 when any check FAILs. Everything this prints is report only: nothing in the coach, the trial
runner or the measuring code reads it.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from ghostgen import REPORT_ONLY, SOURCE, checks, io


def run(args: argparse.Namespace) -> list[checks.Check]:
    if args.synthetic:
        return checks.simulate() + checks.more_swings() + checks.edits() + checks.thinning()
    if args.real:
        return checks.real(Path(args.pro_dir) if args.pro_dir else io.PRO_DIR)
    if not (args.train and args.test):
        raise io.GhostIOError("--court needs --train SESSION and --test SESSION")
    return checks.court(args.train, args.test, Path(args.sessions_dir) if args.sessions_dir else None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ghostgen.validate", description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="checks with a known answer, on MOCK swings")
    mode.add_argument("--real", action="store_true", help="P1 to P3 on the pro-swing skeletons")
    mode.add_argument("--court", action="store_true", help="the pre-registered court test")
    ap.add_argument("--train", help="--court: the session to fit on")
    ap.add_argument("--test", help="--court: the session to rebuild")
    ap.add_argument("--sessions-dir", help="--court: where the sessions are (default data/processed/sessions)")
    ap.add_argument("--pro-dir", help="--real: the pro_shape folder (default data/processed/pro_shape)")
    ap.add_argument("--json", help="also write the table as JSON to this path")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        rows = run(args)
    except ValueError as exc:
        print(f"ghostgen.validate: {exc}", file=sys.stderr)
        return 2
    mode_name = "synthetic" if args.synthetic else "real" if args.real else "court"
    print(f"ghostgen validate --{mode_name}   report only: nothing here changes what the coach or the trials do")
    for c in rows:
        print(c.line())
    fails = [c.id for c in rows if c.verdict == checks.FAIL]
    print(f"{len(rows)} lines, {sum(c.verdict == checks.PASS for c in rows)} PASS, {len(fails)} FAIL"
          f"{' (' + ', '.join(fails) + ')' if fails else ''}, {sum(c.verdict == checks.REPORT for c in rows)} REPORT, "
          f"{time.perf_counter() - t0:.0f} s")
    if args.json:
        path = io.write_json(args.json, {"source": SOURCE, "report_only": REPORT_ONLY, "mode": mode_name,
                                         "checks": [c.to_dict() for c in rows]})
        print(f"written: {path}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
