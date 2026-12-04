"""Assumed against measured: was the hackathon's physics right? (showcase add-on, beside claim C2)

From inside services/, with the Python environment active:

    python ../scripts/physics_check.py 2026-12-05-data1                      # Saturday: run it and look
    python ../scripts/physics_check.py 2026-12-05-data1 2026-12-06-data2     # Sunday: both data days

It reads the sessions' hit tables (coach.hits.load_table: my clean forehand drives only, never a reference
player's) and sets two measurements beside the two numbers the hackathon assumed:

- the launch angle of a forehand (ASSUMED 12 degrees, services/physics/compare.py);
- how far the launch drops for each degree the forearm rolls over (ASSUMED 0.3 degrees,
  services/coach/rules_fix.py), as the slope within blocks with an 80% block-bootstrap interval.

The method and its fixed numbers are in services/coach/physics_check.py. It prints what it found and writes
`physics_check` into docs/showcase/results.json, keeping every other entry.

Reported only (docs/showcase/CLAIMS.md, C2). Nothing this script finds changes what the coach predicts: its
RULES height model keeps the ASSUMED -0.3 through the data days and the blind trials, whatever the fit says.
The script says where the fitted slope's 80% interval lies against -0.3 (it includes it, is steeper, is
shallower, reaches zero, or has the other sign) and writes that beside the numbers.

There is no --lock any more. A rule fixed early on 3 Dec 2026 let the fitted slope replace -0.3 at Sunday's
lock; it was dropped later that day, before any counted data. Run with --lock, the script stops, says so and
writes nothing. It never reads or writes a lock file.

Never from made-up data: results.json is written only when every session is a real data session dated
2026-12-05 or later. A pilot or a rehearsal (DRY RUN) and --mock (made-up drives with a known slope, for
building the page) print their numbers and write only to a --results path you give that is not the real one.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach import physics_check as pc  # noqa: E402
from coach.hits import PROCESSED_SESSIONS, HitTableError, load_table  # noqa: E402

# What a run with --lock says. The flag is still read, so an old command gets this and not a usage error.
NO_LOCK = (f"There is no --lock any more, and nothing was read or written. The fitted slope is reported only: the "
           f"coach's RULES height model keeps the ASSUMED {pc.ASSUMED_SLOPE:g} through the data days and the blind "
           f"trials, whatever the fit says (docs/showcase/CLAIMS.md, C2). Run the same command without --lock to see "
           f"the fit.")


def _rel(p: Path) -> Path:
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def summary(entry: dict[str, Any]) -> str:
    """What the run found, in plain lines."""
    i, launch, slope = entry["inputs"], entry["launch"], entry["slope"]
    dropped = ", ".join(f"{k} {v}" for k, v in i["dropped"].items()) or "none"
    out = [f"Sessions: {', '.join(i['sessions'])} ({i['player']}). {i['rows']} rows, {i['drives']} drives, "
           f"{i['clean_drives']} clean drives in {len(i['blocks'])} blocks. Left out: {dropped}. Label: {entry['label']}.",
           "", f"1. Launch angle: {launch['label']} against ASSUMED"]
    if launch["reported"]:
        lo, hi = launch["median_interval80_deg"]
        out += [f"   measured: median {launch['median_deg']:g} deg over {launch['n_hits']} drives in "
                f"{launch['n_blocks']} blocks (10th to 90th percentile {launch['p10_deg']:g} to {launch['p90_deg']:g} deg)",
                f"   80% interval of the median: {lo:g} to {hi:g} deg",
                f"   assumed: {launch['assumed_deg']:g} deg, which is "
                f"{'inside' if launch['assumed_inside_interval'] else 'outside'} that interval"]
        n = launch.get("normal_blocks")
        if n:
            out.append(f"   Normal blocks alone: median {n['median_deg']:g} deg over {n['n_hits']} drives")
    else:
        out.append(f"   not enough yet: {launch['why']}")
    out += ["   Reported only: it changes no prediction.", "",
            "2. Launch per degree of forearm roll, within blocks: FITTED against ASSUMED"]
    if slope["reported"]:
        lo, hi = slope["interval80"]
        m = entry["method"]
        out += [f"   fitted: {slope['slope']:g} over {slope['n_hits']} drives in {slope['n_blocks']} blocks",
                f"   80% interval: {lo:g} to {hi:g} ({m['draws']:,} block-bootstrap draws, seed {m['seed']})",
                f"   assumed: {slope['assumed']:g} (its range {slope['assumed_range'][0]:g} to {slope['assumed_range'][1]:g})"]
    else:
        out.append(f"   not enough yet: {slope['why']}")
    for block, why in slope["blocks_left_out"].items():
        out.append(f"   block left out: {block}, {why}")
    words = entry["verdict"]["words"]  # starts "reported only: ..."
    out += [f"   {words[:1].upper()}{words[1:]}.", "",
            "Both checks are reported only (docs/showcase/CLAIMS.md, C2). Nothing here is read back into the coach."]
    return "\n".join(out)


def run(args: argparse.Namespace, clock: Callable[[], datetime] | None = None) -> int:
    clock = clock or (lambda: datetime.now(timezone.utc))
    sessions_dir = Path(args.sessions_dir) if args.sessions_dir else PROCESSED_SESSIONS
    results = Path(args.results) if args.results else pc.RESULTS
    try:
        if args.mock:
            from model import synthetic  # noqa: PLC0415 - only for the made-up run
            tables = [synthetic.session()]
        else:
            tables = [load_table(s, sessions_dir=sessions_dir, player=args.player) for s in args.sessions]
        entry = pc.check(tables, clock=clock)
    except (HitTableError, pc.PhysicsCheckError) as exc:
        print(f"Can't run the check: {exc}\nNothing was written.")
        return 2
    print(summary(entry))

    real_file = results.resolve() == pc.RESULTS.resolve()
    if args.no_write:
        print("\nresults.json not touched (--no-write).")
        return 0
    if entry["label"] != "MEASURED" and real_file:
        print(f"\nresults.json not touched: these rows are {entry['label']}, and only real clean drives from data "
              f"sessions dated {pc.CLAIM_FROM.isoformat()} or later go there. Give --results another path to keep a copy.")
        return 0
    try:
        pc.write_results(results, entry)
    except (pc.PhysicsCheckError, ValueError, OSError) as exc:
        print(f"\nCan't write {_rel(results)}: {exc}")
        return 4
    print(f"\nWrote {pc.KEY} in {_rel(results)}.")
    return 0


def main(argv: list[str] | None = None, clock: Callable[[], datetime] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sessions", nargs="*", help="the data sessions, as named in data/processed/sessions")
    ap.add_argument("--lock", action="store_true", help=argparse.SUPPRESS)  # dropped on 3 Dec 2026: refused below
    ap.add_argument("--mock", action="store_true", help="made-up drives with a known slope; never the real results.json")
    ap.add_argument("--player", help="whose rows (default: the session's player)")
    ap.add_argument("--sessions-dir", help="where the session folders are (default data/processed/sessions)")
    ap.add_argument("--results", help=f"results.json (default {_rel(pc.RESULTS)})")
    ap.add_argument("--no-write", action="store_true", help="print only")
    args = ap.parse_args(argv)
    if args.lock:
        print(NO_LOCK)
        return 2
    if args.mock and args.sessions:
        ap.error("--mock takes no sessions")
    if not args.mock and not args.sessions:
        ap.error("name the data sessions, for example 2026-12-05-data1 2026-12-06-data2")
    return run(args, clock)


if __name__ == "__main__":
    raise SystemExit(main())
