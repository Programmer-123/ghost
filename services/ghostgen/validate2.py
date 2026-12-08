"""python -m ghostgen.validate2: ghostgen v2's checks, one line each, PASS, FAIL, REPORT or NOT RUN. Owner: aryan.

    python -m ghostgen.validate2 --synthetic [--seed-set K]   VS1 to VS4 on MOCK players
    python -m ghostgen.validate2 --real [--half H] [--pro-dir DIR]
                                                              the pro clips (REFERENCE; v2's numbers PREDICTED):
                                                              V1 to V4 on the SCORE half, T rows on TUNE (tuned on),
                                                              A rows on all usable swings (a look, not a test).
                                                              --half tune, score or all runs one of them only
    python -m ghostgen.validate2 --court --train SAT --test SUN [--sessions-dir DIR] [--pro-dir DIR]
                                                              the pre-registered court test (report only; the
                                                              first clean test of v2, not run in this build)
    ... --json [PATH]                                         also write the table as JSON (default folder
                                                              data/processed/frontier/ghostgen/)

v1's command (python -m ghostgen.validate) is unchanged and prints exactly what it printed before.

Exit codes: 1 when any check FAILs. Otherwise --real and --court exit 3 when any verdict row is NOT RUN (no pro
data, too few swings, a court session that is missing or cannot be read), because nothing was decided: they
never exit 0 after comparing nothing. 2 for a usage error (such as --court without --train and --test). Else 0.
Everything this prints is report only: nothing in the coach, the trial runner or the measuring code reads it.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time
from pathlib import Path

from ghostgen import REPORT_ONLY, SOURCE, checks, checks2, io, split
from ghostgen.validate import EXIT_USAGE, exit_code, summary

HALVES = {"tune": (split.TUNE,), "score": (split.SCORE,), "all": ("ALL",), "every": (split.TUNE, split.SCORE, "ALL")}


def run(args: argparse.Namespace) -> list[checks.Check]:
    if args.synthetic:
        return checks2.synthetic(args.seed_set)
    if args.real:
        log = (lambda m: print(f"    ... {m}", file=sys.stderr, flush=True)) if args.verbose else None
        return checks2.real(Path(args.pro_dir) if args.pro_dir else io.PRO_DIR, HALVES[args.half], log=log)
    if not (args.train and args.test):
        raise io.GhostIOError("--court needs --train SESSION and --test SESSION")
    return checks2.court(args.train, args.test, Path(args.sessions_dir) if args.sessions_dir else None,
                         Path(args.pro_dir) if args.pro_dir else io.PRO_DIR)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ghostgen.validate2", description=__doc__.split("\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="VS1 to VS4 on MOCK players")
    mode.add_argument("--real", action="store_true", help="the pro clips, half by half")
    mode.add_argument("--court", action="store_true", help="the pre-registered court test")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0, 1, ... (each moves every seed)")
    ap.add_argument("--half", choices=sorted(HALVES), default="every", help="--real: which half (default every)")
    ap.add_argument("--train", help="--court: the session the player's own level is learnt on")
    ap.add_argument("--test", help="--court: the session to rebuild")
    ap.add_argument("--sessions-dir", help="--court: where the sessions are (default data/processed/sessions)")
    ap.add_argument("--pro-dir", help="the pro_shape folder (default data/processed/pro_shape)")
    ap.add_argument("--verbose", action="store_true", help="--real: say which player is being scored")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"also write the table as JSON (default folder {io.OUT_DIR.relative_to(io.REPO_ROOT)})")
    args = ap.parse_args(argv)
    if args.seed_set < 0:
        ap.error("--seed-set must be 0 or more")
    t0 = time.perf_counter()
    mode_name = "synthetic" if args.synthetic else "real" if args.real else "court"
    head = {"synthetic": f"every number is MOCK (the generator's settings are ASSUMED); seed set {args.seed_set}",
            "real": "the pro clips are REFERENCE data; v2's numbers from them are PREDICTED; bars on the SCORE half",
            "court": "court sessions: v2's rebuilds are PREDICTED (MOCK on a made-up session)"}[mode_name]
    for text in textwrap.wrap(f"ghostgen.validate2 --{mode_name}: {head}; report only", width=checks.WIDTH,
                              subsequent_indent="    "):
        print(text)
    print("id   status  [label] what: value [bar]")
    try:
        rows = run(args)
    except ValueError as exc:
        print(f"ghostgen.validate2: {exc}", file=sys.stderr)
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
        name = f"validate2_{mode_name}" + (f"_set{args.seed_set}" if args.synthetic else "") + (
            f"_{args.half}" if args.real and args.half != "every" else "") + ".json"
        try:
            path = io.write_json(args.json or io.OUT_DIR / name,
                                 {"source": SOURCE, "version": 2, "report_only": REPORT_ONLY, "mode": mode_name,
                                  "seed_set": args.seed_set if args.synthetic else None, "exit_code": code,
                                  "seconds": round(seconds, 1), "summary": summary(rows),
                                  "checks": [c.to_dict() for c in rows]})
        except ValueError as exc:
            print(f"ghostgen.validate2: {exc}", file=sys.stderr)
            return EXIT_USAGE
        print(f"written: {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
