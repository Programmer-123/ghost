"""python -m strike.validate --synthetic | --new-packs | --real | --calibrate PACK [--json [PATH]]: the pass bars.
Owner: aryan.

    --synthetic   K1 to K7 on the synthetic worlds and the MOCK fixture (every number MOCK), the five newer packs'
                  checks included (new_pack_checks), in about seven minutes
    --new-packs   only the five newer packs' checks: K3 (planted and null), K4 (with the perfect predictor and on
                  every shift) and KD (determinism) for each, ids ending in the pack's code (NEW_CODES)
    --real        the pre-registered check (docs/frontier/STRIKE.md): K1 and K2 on a real court session's hit table,
                  --session NAME (by default the newest under data/processed/sessions). With no session at all it
                  says so (R0, REPORT). When both model.evaluate and the kernel refuse the table (fewer than two
                  usable strikes), R1 is NOT RUN: nothing was compared
    --calibrate   how often a perfect predictor picks each candidate fault's planted fix: how the faults were chosen

One line per check: id | what | value | bar | PASS, FAIL, REPORT or NOT RUN. The exit code is 1 when any line FAILs,
else 3 when any line is NOT RUN, else 0. --json writes the lines as a report (report_only) to PATH, by default
data/processed/frontier/strike/; its label is NOT RUN when no real number was compared.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from coach.hits import PROCESSED_SESSIONS
from model import synthetic
from strike import io as strike_io
from strike.checks import (ALL_SHIFTS_SEED, NOT_RUN, Check, calibrate, fix_trials, k1, k2, k3_null, k3_planted, k4,
                           k4_all, k4_matches_repo, k5_imports, k5_lint, k5_report_only, k5_words, k6, k7, kd,
                           null_runs, odd_rows, odd_table, planted)
from strike.kernel.event import MEASURED, MOCK
from strike.kernel.learn import SHUFFLES
from strike.kernel.search import DRAWS
from strike.packs import NEW, packs, squash

EXTRA_SHUFFLES = 200  # K1b and K1c: the fixture and the odd rows
PLAYERS = {"squash": (8, 1), "golf_iron": (15, 15), "tennis_serve": (10, 5)}  # pack -> (per fault, perfect ones)
NEW_PLAYERS = (10, 5)  # the same for each of the five newer packs
NEW_CODES = {"tennis_forehand": "tf", "badminton_smash": "bs", "cricket_bowling": "cb", "boxing_punch": "bp",
             "javelin_throw": "jt"}
CALIBRATION_SEEDS = 40
ALL_SHIFTS_PLAYERS = 5  # K4ba and K4ca: players per shift, every shift with the perfect predictor beside the GP
SQUASH_NULL_RUNS = 150  # K3f: fewer than the toy worlds' 600, because one squash session takes about 0.5 s to make
NOT_RUN_EXIT = 3  # not 1 (a FAIL) and not 2 (argparse's own code for a bad command line)
Emit = Callable[[Check], None]


def run_demo() -> tuple[str, int]:
    """python -m strike.demo itself, in a child process from services/: (what it printed, its exit code)."""
    done = subprocess.run([sys.executable, "-m", "strike.demo"], cwd=strike_io.SERVICES_DIR, capture_output=True,
                          text=True, timeout=600, check=False)
    return done.stdout + (f"\n{done.stderr}" if done.returncode else ""), done.returncode


def synthetic_checks(emit: Emit) -> list[Check]:
    """K1 to K7. Everything is MOCK: model/synthetic.py's session, the fixture, the toy worlds."""
    out: list[Check] = []

    def add(*checks: Check) -> None:
        for c in checks:
            out.append(c)
            emit(c)

    table, fixture = synthetic.session(), strike_io.mock_table()
    odd = odd_table(table)
    first = k1(table, SHUFFLES, "K1", "squash: kernel = model.evaluate (average, ridge, GP; leave one block out) "
                                     "on model.synthetic.session() (MOCK)")
    add(first)
    add(k1(fixture, EXTRA_SHUFFLES, "K1b", "squash: the same on the MOCK fixture (coach/tests/fixtures)"))
    add(k1(odd, EXTRA_SHUFFLES, "K1c", "squash: the same on odd rows (shadow swings, None, NaN, text, numpy "
                                       "numbers) (MOCK)"))
    add(k2([table, fixture, odd], odd_rows(table), what="squash rows round trip through the adapter (synthetic, "
                                                       "fixture and odd rows) (MOCK)"))
    if first.status == "PASS":
        add(k3_planted("squash", first.data["evaluation"]["shuffle"]["gp"], first.data["strikes"], "K3a"))
    by_name = packs()
    for cid, name in (("K3b", "golf_iron"), ("K3c", "tennis_serve")):
        result, strikes = planted(by_name[name])
        add(k3_planted(name, result, strikes, cid))
    for cid, name in (("K3d", "golf_iron"), ("K3e", "tennis_serve")):
        add(k3_null(by_name[name], null_runs(by_name[name]), cid))
    add(k3_null(squash.PACK, null_runs(squash.PACK, runs=SQUASH_NULL_RUNS), "K3f"))
    add(k4_matches_repo([table, fixture], DRAWS, "K4r"))
    for cid, name in (("K4a", "squash"), ("K4b", "golf_iron"), ("K4c", "tennis_serve")):
        per_fault, perfect = PLAYERS[name]
        pack = squash.pack_keeping_sessions() if name == "squash" else by_name[name]
        add(*k4(pack, fix_trials(pack, per_fault, perfect), cid, per_fault if name == "squash" else None))
        if tuple(pack.world.faults) != tuple(pack.world.candidates):
            add(k4_all(pack, fix_trials(pack, ALL_SHIFTS_PLAYERS, ALL_SHIFTS_PLAYERS, first_seed=ALL_SHIFTS_SEED,
                                        faults=pack.world.candidates), cid + "a"))
    out.extend(new_pack_checks(emit))
    add(k5_words(), k5_imports(), k5_report_only(), k5_lint())
    add(k6(*run_demo()))
    add(*k7())
    return out


def new_pack_checks(emit: Emit, names: tuple[str, ...] = NEW) -> list[Check]:
    """For each of the five newer packs, the bars the first toy worlds pass: K3 planted (the GP finds the world's
    relations on held-out blocks), K3 null, K4 (the planted fix, with the perfect predictor beside it), K4 on every
    shift (REPORT) and KD (determinism). Ids: K3<code>, K3<code>n, K4<code>, K4<code>o, K4<code>a, KD<code>."""
    out: list[Check] = []

    def add(*checks: Check) -> None:
        for c in checks:
            out.append(c)
            emit(c)

    by_name = packs()
    for name in names:
        pack, code = by_name[name], NEW_CODES[name]
        result, strikes = planted(pack)
        add(k3_planted(name, result, strikes, f"K3{code}"))
        add(k3_null(pack, null_runs(pack), f"K3{code}n"))
        per_fault, perfect = NEW_PLAYERS
        add(*k4(pack, fix_trials(pack, per_fault, perfect), f"K4{code}"))
        if tuple(pack.world.faults) != tuple(pack.world.candidates):
            add(k4_all(pack, fix_trials(pack, ALL_SHIFTS_PLAYERS, ALL_SHIFTS_PLAYERS, first_seed=ALL_SHIFTS_SEED,
                                        faults=pack.world.candidates), f"K4{code}a"))
        add(kd(pack, f"KD{code}"))
    return out


def real_checks(emit: Emit, session: str | None = None, sessions_dir: Path | None = None) -> list[Check]:
    """The pre-registered check on real data: K1 and K2 on a court session's hit table, or a plain REPORT that
    none exists yet. R1 is NOT RUN when both sides refuse the table (fewer than two usable strikes)."""
    name = strike_io.find_session(session, sessions_dir)
    if name is None:
        where = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
        checks = [Check("R0", "a real court session's hit table for the pre-registered check",
                        f"no court session with a hit table exists yet ({where} holds no hits.parquet)",
                        "runs on the first session", "REPORT")]
    else:
        table = strike_io.load_session(name, sessions_dir)
        checks = [k1(table, SHUFFLES, "R1", f"squash: kernel = model.evaluate on the real session {name} "
                                            f"({table.data_label}; predictions PREDICTED)"),
                  k2([table], (), "R2", f"squash: the rows of {name} round trip through the adapter")]
    for c in checks:
        emit(c)
    return checks


def calibration_checks(emit: Emit, pack_name: str, seeds: int) -> list[Check]:
    checks = calibrate(packs()[pack_name], seeds)
    for c in checks:
        emit(c)
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m strike.validate", description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="K1 to K7 on synthetic worlds (MOCK)")
    mode.add_argument("--new-packs", action="store_true", help="only the five newer packs' checks (MOCK)")
    mode.add_argument("--real", action="store_true", help="the pre-registered check on a real hit table")
    mode.add_argument("--calibrate", choices=sorted(packs()), metavar="PACK",
                      help=f"how each candidate fault was judged ({', '.join(sorted(packs()))})")
    parser.add_argument("--session", help="--real: the session to read (default: the newest)")
    parser.add_argument("--sessions-dir", type=Path, help="--real: where sessions live (default data/processed/"
                                                          "sessions)")
    parser.add_argument("--seeds", type=int, default=CALIBRATION_SEEDS, help="--calibrate: players per fault")
    parser.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                        help="write the checks as JSON (default: data/processed/frontier/strike/validate-<mode>.json)")
    args = parser.parse_args(argv)
    start = time.monotonic()
    name = "synthetic" if args.synthetic else "new-packs" if args.new_packs else \
        ("real" if args.real else f"calibrate-{args.calibrate}")
    print(f"strike validate --{name.split('-')[0] if name.startswith('calibrate') else name}: report only. "
          + ("Every number is MOCK (synthetic worlds); none is MEASURED." if not args.real else
             "Real data is MEASURED; the kernel's predictions on it are PREDICTED."))
    print("id   | what | value | bar | status", flush=True)

    def emit(c: Check) -> None:
        print(c.line(), flush=True)

    try:
        if args.synthetic:
            checks = synthetic_checks(emit)
        elif args.new_packs:
            checks = new_pack_checks(emit)
        elif args.real:
            checks = real_checks(emit, args.session, args.sessions_dir)
        else:
            checks = calibration_checks(emit, args.calibrate, args.seeds)
    except ValueError as exc:
        print(f"strike validate stopped: {exc}", file=sys.stderr)
        return 1
    failed = [c.id for c in checks if c.status == "FAIL"]
    seconds = time.monotonic() - start
    not_run = [c.id for c in checks if c.status == NOT_RUN]
    print(f"{len(checks)} checks: {sum(c.status == 'PASS' for c in checks)} PASS, {len(failed)} FAIL, "
          f"{sum(c.status == 'REPORT' for c in checks)} REPORT, {len(not_run)} NOT RUN, in {seconds:.0f} s")
    if not_run and not failed:
        print(f"NOT RUN: {', '.join(not_run)} compared nothing. Name a session with at least two clean drives: "
              f"--session NAME. Exit code {NOT_RUN_EXIT}.")
    if args.json is not None:
        path = Path(args.json) if args.json else strike_io.REPORT_DIR / f"validate-{name}.json"
        report: dict[str, Any] = {"report_only": True, "command": "python -m strike.validate " + " ".join(
            sys.argv[1:] if argv is None else argv), "label": report_label(args.real, checks),
            "checks": [c.to_json() for c in checks], "failed": failed, "not_run": not_run,
            "seconds": round(seconds, 1)}
        print(f"wrote {strike_io.write_json(path, report)}")
    return 1 if failed else (NOT_RUN_EXIT if not_run else 0)


def report_label(real: bool, checks: Sequence[Check]) -> str:
    """The JSON report's label: MOCK for synthetic worlds; for --real, NOT RUN when no real number was compared
    (no session, R0, or a table both sides refuse), else the table's own label, MEASURED for a court session (the
    kernel's predictions on it are PREDICTED)."""
    if not real:
        return MOCK
    compared = [c for c in checks if c.id == "R1" and c.status in ("PASS", "FAIL")]
    if not compared:
        return NOT_RUN
    return str(compared[0].data.get("label") or MEASURED)


if __name__ == "__main__":
    sys.exit(main())
