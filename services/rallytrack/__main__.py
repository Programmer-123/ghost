"""The command line: `python -m rallytrack validate ...` and `python -m rallytrack run ...` (SPEC 8). Owner: aryan.

Exit codes (BARS.md 7): 0 pass, 1 a bar failed (or, synthetic, was NOT RUN), 2 bad arguments or an input that cannot
be read or must not be opened, 3 a real bar is NOT RUN. A run that makes rows exits 0.

Added for filming (RALLYTRACK.md section 11): `place` (where to stand the phone, PREDICTED), `click` (the court
click page) and `marks` (the ball truth page); `validate --real` with marks files runs realscore.py's R rows. The
`validate --synthetic` path is as registered.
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
    v.add_argument("--phases", help="--real only: tracker phases, comma separated, 0 first (default 0,1,2,3)")
    v.add_argument("--hfov-deg", type=float, help="--real only: the field of view prior (default 69.4, ASSUMED)")
    v.add_argument("--surface", help="--real only: the court surface for the contact model (default hard)")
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
    pl = sub.add_parser("place", help="where to stand the phone: PREDICTED frame and map checks")
    pl.add_argument("--height-m", type=float, help="lens height above the court")
    pl.add_argument("--behind-m", type=float, help="how far behind the near baseline")
    pl.add_argument("--side-m", type=float, default=1.0, help="right of the centre line, as the camera looks")
    pl.add_argument("--lens", default="1x", choices=("1x", "0.5x"))
    pl.add_argument("--frame", default="1920x1080", choices=("1920x1080", "3840x2160"))
    pl.add_argument("--hfov-deg", type=float, help="the lens's horizontal field of view (else the lens table's)")
    pl.add_argument("--aim-y", type=float, default=15.0, help="the centre line point the phone aims at (m up)")
    pl.add_argument("--grid", action="store_true", help="search heights 1.5 to 4 m and 0 to 6 m behind")
    for name, what in (("click", "the court click page (court_clicks.yaml)"),
                       ("marks", "the ball truth page (rally_marks.yaml)")):
        c = sub.add_parser(name, help=what)
        c.add_argument("clip")
        c.add_argument("--by", required=True, help="the name of the person clicking (written as clicked_by)")
        c.add_argument("--frame", type=int)
        c.add_argument("--port", type=int, default=8781 if name == "click" else 8782)
        c.add_argument("--no-open", action="store_true", help="print the address; do not open a browser")
        if name == "click":
            c.add_argument("--hfov-deg", type=float, default=69.4)
        else:
            c.add_argument("--surface", default="hard")
    return p


def _phases(text: str | None) -> tuple[int, ...]:
    if text is None:
        return (0, 1, 2, 3)
    try:
        return tuple(int(x) for x in text.split(",") if x.strip())
    except ValueError as exc:
        raise core.InputError("--phases: a comma separated list such as 0,1,2,3") from exc


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    from . import run, validate

    try:
        if args.cmd == "validate":
            if args.synthetic:
                if args.session or args.versus:
                    raise core.InputError("--session and --versus go with --real, not --synthetic")
                if args.phases is not None or args.hfov_deg is not None or args.surface is not None:
                    raise core.InputError("--phases, --hfov-deg and --surface go with --real, not --synthetic")
                code, _ = validate.synthetic(args.seed_set, args.json)
            else:
                from . import realscore

                code, _ = realscore.real(args.session, args.versus, args.json, phases=_phases(args.phases),
                                         hfov_deg=69.4 if args.hfov_deg is None else args.hfov_deg,
                                         surface=args.surface or "hard")
            return code
        if args.cmd == "place":
            from . import place

            return place.main(args)
        if args.cmd in ("click", "marks"):
            from . import clickpage, markspage

            return (clickpage if args.cmd == "click" else markspage).main(args)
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
