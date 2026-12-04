"""The checks, as a command: every pass bar on simulated swings, and the no-truth checks on real ones. Owner: aryan.

    python -m fusion.validate --synthetic                    bars F1 to F13 on 200 simulated swings (MOCK)
    python -m fusion.validate --real PATH [PATH ...]         checks R1, R3, R4 on swing .json files (recorded
                                                             inputs are MEASURED; a made-up file stays MOCK)
    python -m fusion.validate --real --session NAME          every hit of a session with its watch window (adds R2,
                                                             the court test)
    python -m fusion.validate --real --pro 20                swing windows cut from the professional pose files

One line per check: an id, PASS, FAIL or REPORT (no bar), the value, the bar, plain words and a label (with
recorded inputs, a line that reads the fused estimate is PREDICTED, as it is the estimator's output for a real
swing; a line that reads only the recordings is MEASURED; made-up inputs are MOCK). The exit code is 1
when any check FAILs; otherwise 3 when --session asked for the court test R2 and it gave no verdict (no hit with
a usable watch window, or fewer than 10), with the reason for each hit that dropped out; otherwise 0.
--json PATH also writes the table, with labels, to that new file; --out [DIR] writes it into a folder
(data/processed/frontier/fusion when no folder is named). Nothing is written otherwise, and a
file that exists is never replaced. Everything here is REPORT ONLY: no number it prints goes to the coach, the
trial runner or docs/showcase/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from fusion import checks
from fusion.checks import Check
from fusion.config import MEASURED, MOCK, FusionError

DEFAULT_SWINGS = 200
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "processed" / "frontier" / "fusion"  # git-ignored


def synthetic(swings: int = DEFAULT_SWINGS, first_seed: int = 0, progress: bool = False) -> list[Check]:
    """Every simulated bar on `swings` swings (seeds first_seed, first_seed + 1, ...)."""
    runs = []
    started = time.perf_counter()
    for i in range(swings):
        runs.append(checks.run_seed(first_seed + i))
        if progress and (i + 1) % 20 == 0:
            took = time.perf_counter() - started
            print(f"  ... {i + 1} of {swings} swings, {took:.0f} s", file=sys.stderr, flush=True)
    out = checks.table(runs)
    out.append(checks.rigid_forearm_check())
    out.append(checks.toy_source_check())
    out += checks.model_truth_check(max(2, min(swings, 60)))
    out += checks.smoothing_bias_check(runs, 60)
    return out


def write_json(path: Path, mode: str, table: Sequence[Check], extra: dict[str, object] | None = None) -> None:
    """Write the table to `path`. An existing file is never replaced."""
    if path.exists():
        raise FusionError(f"{path} already exists; give a new path, this command never replaces a file")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "report_only": True, "package": "fusion", "mode": mode,
        "failed": [c.id for c in table if c.verdict == "FAIL"],
        "checks": [{"id": c.id, "words": c.words, "value": c.value, "bar": c.bar, "verdict": c.verdict,
                    "label": c.label or None, "report_only": True} for c in table],
        **(extra or {}),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fusion.validate", description=__doc__.split("\n")[0])
    parser.add_argument("--synthetic", action="store_true", help="the pass bars on simulated swings (MOCK)")
    parser.add_argument("--swings", type=int, default=DEFAULT_SWINGS, help="how many simulated swings (default 200)")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--real", nargs="*", metavar="PATH", help="swing .json files (inputs MEASURED)")
    parser.add_argument("--session", help="with --real: a session name under data/processed/sessions")
    parser.add_argument("--processed", default=None, help="with --session: the folder of processed sessions")
    parser.add_argument("--raw", default=None, help="with --session: the folder of raw sessions")
    parser.add_argument("--pro", type=int, default=0, metavar="N",
                        help="with --real: N swing windows from the professional pose files")
    parser.add_argument("--pro-dir", default=None, help="with --pro: the pro_shape folder")
    parser.add_argument("--json", default=None, metavar="PATH", help="also write the table to this new file")
    parser.add_argument("--out", nargs="?", const=str(DEFAULT_OUT), default=None, metavar="DIR",
                        help="also write the table into this folder (default data/processed/frontier/fusion)")
    args = parser.parse_args(argv)
    if args.synthetic == (args.real is not None):
        parser.error("give exactly one of --synthetic and --real")
    started = time.perf_counter()
    extra: dict[str, object] = {}
    try:
        if args.synthetic:
            mode, label = "synthetic", MOCK
            table = synthetic(args.swings, args.first_seed, progress=True)
            extra = {"swings": args.swings, "first_seed": args.first_seed, "inputs_label": MOCK}
        else:
            from fusion import real  # here, so that --synthetic never touches a file

            mode = "real"
            table, extra = real.run(args.real, session=args.session, processed=args.processed, pro=args.pro,
                                    pro_dir=args.pro_dir, raw=args.raw)
            label = str(extra.get("inputs_label", MEASURED))  # MOCK as soon as one swing or watch is made up
    except FusionError as err:
        print(f"fusion.validate: {err}", file=sys.stderr)
        return 2
    print(f"fusion.validate --{mode}: report only; inputs {label}"
          + ("; lines that read the fused estimate are PREDICTED" if label == MEASURED else ""))
    for check in table:
        print(check.line())
    for note in extra.get("notes", []) or []:  # why the court test gave no verdict, hit by hit
        print(note)
    failed = [c.id for c in table if c.verdict == "FAIL"]
    no_verdict = mode == "real" and extra.get("r2_status") in ("not_run", "too_few")
    seconds = time.perf_counter() - started
    print(f"{len(table)} lines, {sum(c.verdict == 'PASS' for c in table)} PASS, {len(failed)} FAIL"
          + (f" ({', '.join(failed)})" if failed else "") + f", {seconds:.0f} s"
          + ("; the court test R2 gave no verdict (exit code 3)" if no_verdict and not failed else ""))
    target = Path(args.json) if args.json else (Path(args.out) / f"fusion_validate_{mode}.json" if args.out else None)
    if target is not None:
        try:
            write_json(target, mode, table, {**extra, "seconds": round(seconds, 1)})
        except FusionError as err:
            print(f"fusion.validate: {err}", file=sys.stderr)
            return 2
        print(f"wrote {target}")
    return 1 if failed else (3 if no_verdict else 0)


if __name__ == "__main__":
    sys.exit(main())
