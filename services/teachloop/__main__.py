"""python -m teachloop run | power | check: the command line. Owner: aryan.

    run     the coach-the-teacher protocol in simulation (--people-per-arm 3 --demos 50 --seeds 1 2 3)
    power   how often small studies detect a true coaching effect, and the group size for 80 % power
    check   validate a teach-episode-v1 JSON-lines file (exit 1 when it is invalid)
    session new | cue | score | pool   the real study with people (see session.py and TEACHLOOP.md section 8)
    page-check   golden final poses of scripted pushes, to compare with the page's physics in a browser console

Reports (JSON plus, for run, the episode log) go to --out, by default data/processed/frontier/teachloop/.
run and power numbers are MOCK (simulated people); session numbers come from real people on the simulated task.
Every report carries "report_only": true.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from teachloop import experiment, io, power
from teachloop import session as study
from teachloop.episode import EpisodeError

SESSION_FILE, EPISODE_FILE, CUE_FILE, SCORE_FILE = "session.json", "episodes.jsonl", "cue.json", "score.json"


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
    s = sub.add_parser("session", help="the real study with people")
    ss = s.add_subparsers(dest="scmd", required=True)
    sn = ss.add_parser("new", help="a session file for the page, with a seeded cue order")
    sn.add_argument("--participant", required=True, help="a code like P01, never a name")
    sn.add_argument("--seed", type=int, required=True, help="use 1, 2, 3, ... in participant order")
    sn.add_argument("--demos", type=int, default=50, help="attempts per block")
    sn.add_argument("--out", type=Path, required=True, help="a new folder for this session, e.g. ../data/study/P01")
    sc = ss.add_parser("cue", help="measure the block before the cue, seal the forecast, write cue.json")
    sc.add_argument("--session", type=Path, required=True)
    sc.add_argument("--demos", type=Path, nargs="+", required=True)
    so = ss.add_parser("score", help="robots per block, results, the forecast's score")
    so.add_argument("--session", type=Path, required=True)
    so.add_argument("--demos", type=Path, nargs="+", required=True)
    sp = ss.add_parser("pool", help="the pre-registered crossover test across people")
    sp.add_argument("--sessions", type=Path, nargs="+", required=True)
    sp.add_argument("--out", type=Path, default=None, help="also write pool_report.json here")
    sub.add_parser("page-check", help="golden values for checking the page's physics by hand")
    a = ap.parse_args(argv)
    if a.cmd == "session":
        try:
            return session_cmd(a)
        except (study.SessionError, EpisodeError, ValueError, FileExistsError) as exc:
            print(f"ERROR: {exc}")
            return 1
    if a.cmd == "page-check":
        print(study.page_check())
        return 0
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


def session_cmd(a: argparse.Namespace) -> int:
    if a.scmd == "new":
        folder = a.out
        if (folder / SESSION_FILE).exists():
            raise FileExistsError(f"{folder / SESSION_FILE} already exists: give a new folder for each session")
        sess = study.new_session(a.participant, a.seed, a.demos)
        log = study.first_seals(sess)
        io.write_new_json(folder / SESSION_FILE, sess, indent=None)
        io.append_episodes(folder / EPISODE_FILE, log.lines)
        text = study.instructions(sess, str(folder))
        io.write_new(folder / "instructions.txt", text + "\n")
        print(text)
        print(f"\nsession: {folder / SESSION_FILE}\nepisodes: {folder / EPISODE_FILE} ({len(log.lines)} seal lines)")
        return 0
    if a.scmd == "cue":
        sess = io.read_json(a.session / SESSION_FILE)
        lines = io.read_episodes(a.session / EPISODE_FILE)
        cue, entry, summary = study.make_cue(sess, lines, [io.read_json(p) for p in a.demos])
        if (a.session / CUE_FILE).exists():
            raise FileExistsError(f"{a.session / CUE_FILE} already exists")
        line = io.append_episodes(a.session / EPISODE_FILE, [entry])[0]  # sealed BEFORE the page sees the cue
        cue["seal_hash"] = line["hash"]
        io.write_new_json(a.session / CUE_FILE, cue)
        print(f"Ghost's cue for block {cue['before_block']} ({summary['cue']}): {summary['text']}")
        print(f"forecast sealed in {a.session / EPISODE_FILE} (hash {line['hash'][:12]}); its value stays hidden "
              "until scoring")
        if summary["parity_gap_m"] > study.PARITY_WARN:
            print(f"WARNING: page and task.py physics differ by {summary['parity_gap_m']:.2e} m (task.py is used)")
        print(f"now load {a.session / CUE_FILE} in the page")
        return 0
    if a.scmd == "score":
        sess = io.read_json(a.session / SESSION_FILE)
        lines = io.read_episodes(a.session / EPISODE_FILE)
        if (a.session / SCORE_FILE).exists():
            raise FileExistsError(f"{a.session / SCORE_FILE} already exists: this session is already scored")
        report, entries = study.score_session(sess, lines, [io.read_json(p) for p in a.demos])
        io.append_episodes(a.session / EPISODE_FILE, entries)
        io.write_new_json(a.session / SCORE_FILE, report)
        print(study.score_text(report))
        print(f"score: {a.session / SCORE_FILE}")
        return 0
    scores = []
    for folder in a.sessions:
        io.read_episodes(folder / EPISODE_FILE)  # the chain must still be intact
        scores.append(io.read_json(folder / SCORE_FILE))
    report = study.pool_scores(scores)
    print(study.pool_text(report))
    if a.out is not None:
        print(f"report: {io.write_json(a.out, 'pool_report.json', report)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
