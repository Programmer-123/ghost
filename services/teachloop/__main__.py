"""python -m teachloop run | power | check: the command line. Owner: aryan.

    run     the coach-the-teacher protocol in simulation (--people-per-arm 3 --demos 50 --seeds 1 2 3)
    power   how often small studies detect a true coaching effect, and the group size for 80 % power
    check   validate a teach-episode-v1 JSON-lines file (exit 1 when it is invalid)

Reports (JSON plus, for run, the episode log) go to --out, by default data/processed/frontier/teachloop/.
Every number is MOCK (simulated people) and every report carries "report_only": true.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from teachloop import experiment, io, power
from teachloop.episode import EpisodeError


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m teachloop", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="the protocol in simulation")
    r.add_argument("--people-per-arm", type=int, default=3)
    r.add_argument("--demos", type=int, default=50, help="demos per block")
    r.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    r.add_argument("--cue-scale", type=float, default=1.0, help="multiply the true cue effect (0 = cues do nothing)")
    r.add_argument("--out", type=Path, default=io.REPORT_DIR)
    p = sub.add_parser("power", help="the power study")
    p.add_argument("--pool", type=int, default=30, help="simulated people in the calibration pool")
    p.add_argument("--studies", type=int, default=4000, help="simulated studies per table cell")
    p.add_argument("--sizes", type=int, nargs="+", default=[3, 5, 10, 20, 40], help="people per arm")
    p.add_argument("--effects", type=float, nargs="+", default=[0, 5, 10, 15, 20], help="true effects, points")
    p.add_argument("--demos", type=int, default=50)
    p.add_argument("--out", type=Path, default=io.REPORT_DIR)
    c = sub.add_parser("check", help="validate a teaching-episode file")
    c.add_argument("path", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.people_per_arm < 1 or a.demos < 2:
            ap.error("--people-per-arm must be at least 1 and --demos at least 2")
        report, log = experiment.run(a.seeds, a.people_per_arm, a.demos, cue_scale=a.cue_scale)
        print(experiment.table(report))
        print(f"report: {io.write_json(a.out, 'run_report.json', report)}")
        print(f"episodes: {io.write_episodes(a.out, 'run_episodes.jsonl', log)}")
        return 0
    if a.cmd == "power":
        if min(a.sizes) < 2 or a.pool < 3 or a.studies < 10:
            ap.error("--sizes must be at least 2, --pool at least 3 and --studies at least 10")
        report = power.run_power(a.pool, a.studies, a.sizes, a.effects, a.demos)
        print(power.table(report))
        print(f"report: {io.write_json(a.out, 'power_report.json', report)}")
        return 0
    try:
        n = len(io.read_episodes(a.path))
    except EpisodeError as exc:
        print(f"INVALID: {exc}")
        return 1
    print(f"VALID: {n} lines, teach-episode-v1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
