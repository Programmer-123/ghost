"""The command line: `python -m rallytrack validate ...` and `python -m rallytrack run ...` (SPEC 8). Owner: aryan.

Exit codes (BARS.md 7): 0 pass, 1 a bar failed (or, synthetic, was NOT RUN), 2 bad arguments or an input that cannot
be read or must not be opened, 3 a real bar is NOT RUN. A run that makes rows exits 0.
"""

from __future__ import annotations

import argparse
import sys

from . import core


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m rallytrack", description="rallytrack: report only (MOCK until real "
                                "hand clicks exist)")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="the registered bars")
    g = v.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true", help="the MOCK bars (validate seed set 0 is the registered run)")
    g.add_argument("--real", action="store_true", help="the real bars: NOT RUN until hand clicks exist")
    v.add_argument("--seed-set", type=int, default=0)
    v.add_argument("--session")
    v.add_argument("--versus")
    v.add_argument("--json")
    r = sub.add_parser("run", help="one session end to end")
    r.add_argument("session", nargs="?")
    r.add_argument("--mock", action="store_true", help="a rendered session, labelled MOCK")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--clip")
    r.add_argument("--no-sound", action="store_true")
    r.add_argument("--no-watch", action="store_true")
    r.add_argument("--json")
    r.add_argument("--sport", default="tennis")
    r.add_argument("--surface", default="hard")
    r.add_argument("--air-temp-c", type=float)
    r.add_argument("--hfov-deg", type=float, default=69.4)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from . import run, validate

    try:
        if args.cmd == "validate":
            if args.synthetic:
                if args.session or args.versus:
                    raise core.InputError("--session and --versus go with --real, not --synthetic")
                code, _ = validate.synthetic(args.seed_set, args.json)
            else:
                code, _ = validate.real(args.session, args.versus, args.json)
            return code
        if args.mock and args.session:
            raise core.InputError("give a session or --mock, not both")
        code, _ = run.main_run(args.session, clip=args.clip, sound=not args.no_sound, watch=not args.no_watch,
                               json_path=args.json, surface=args.surface, air_temp_c=args.air_temp_c,
                               hfov_deg=args.hfov_deg, mock=args.mock, seed=args.seed, sport_name=args.sport)
        return code
    except core.RallyError as exc:
        print(f"rallytrack: {exc}", file=sys.stderr)
        return core.EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
