"""Command line: python -m targetmode check <raw session folder> | mock --out <folder> [--shots]. Owner: aryan.

    python -m targetmode check ../data/raw/sessions/<session>
        prints each block's target from session.yaml in plain words (exit 0), or what is wrong with it (exit 2).
        With shot types (targets.py), each block's shot and target, which parts the camera spot can score
        (coverage.py: session.yaml's camera_spot:, or both named spots when it has none; PREDICTED by placement's
        model, run as a command) and the squash spec's rules for each shot (shots.py)
    python -m targetmode mock --out <folder>
        writes the MOCK two-block session (targetmode/mock.py) under <folder>: processed/ and raw/
    python -m targetmode mock --out <folder> --shots
        writes the MOCK five-shot session (targetmode/shotmock.py) instead
    python -m targetmode pace [--write]
        prints how high to aim for each landing depth at each pace (targetmode/pace.py, PREDICTED); --write puts the
        table where the web page reads it (app/ghost/target/pace.json)

Reads only session.yaml; writes nothing for check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from targetmode import coverage, mock, pace, shotmock
from targetmode.shots import SHOTS
from targetmode.targets import Plan, TargetError, check_lines, plan


def check(folder: Path) -> tuple[int, str]:
    p = folder / "session.yaml" if folder.is_dir() else folder
    if not p.is_file():
        return 2, f"targetmode: no session.yaml in {folder} (give the raw session folder)"
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        raw = raw if isinstance(raw, dict) else {}
        pl = plan(raw)
        spot = coverage.parse_spot(raw.get("camera_spot")) if pl.has_shots else None
    except yaml.YAMLError as exc:
        return 2, f"targetmode: {p} is not readable YAML ({exc})"
    except TargetError as exc:
        return 2, f"targetmode: {exc}"
    head = f"Targets in {p}:"
    lines = check_lines(pl)
    code = 2 if pl.unknown else 0
    tail = ([f"Fix: {', '.join(pl.unknown)} under targets: is not a block named in blocks:."] if pl.unknown else [])
    if pl.has_shots:
        lines += camera_lines(pl, spot, str(raw.get("hand") or "right")) + rule_lines(pl)
    return code, "\n".join([head, *[f"  {ln}" for ln in lines], *tail])


def camera_lines(pl: Plan, spot: coverage.Spot | None, hand: str) -> list[str]:
    """Which parts of each block's target the camera spot can score (coverage.py), in words."""
    names = list(dict.fromkeys(pl.blocks + list(pl.shot_targets)))
    sts = {b: st for b in names if (st := pl.shot_for(b)) is not None}
    if spot is not None:
        spots = [spot]
        out = ["", "Camera (PREDICTED by placement's pinhole model, from ASSUMED spot numbers):"]
    else:
        spots = list(coverage.SPOTS.values())
        out = ["", "session.yaml has no camera_spot:, so here is what each named spot would see (PREDICTED by "
                   "placement's pinhole model, from ASSUMED spot numbers). Add camera_spot: to score by it:"]
    yes = {True: "yes", False: "no"}
    for cov in coverage.check(sts, spots, hand):
        s = cov.spot
        if s is None:
            continue
        out.append(f"{s.words} (camera_spot: {s.id}; {s.detail}, ASSUMED)" if s.id in coverage.SPOTS else
                   f"{s.words} ({s.detail})")
        if not cov.checked:
            out.append(f"  not checked: {cov.why}")
            continue
        c = cov.checks
        out.append(f"  front wall map can be solved: {yes[bool(c.get('wall_map'))]}; floor map: "
                   f"{yes[bool(c.get('floor_map'))]}; whole body at the forehand drive's contact spot in view: "
                   f"{yes[bool(c.get('body'))]}")
        for b, st in sts.items():
            for part in st.parts:
                out.append(f"  Block {b}: {coverage.verdict_line(cov, st, part)}")
    return out


def rule_lines(pl: Plan) -> list[str]:
    """The squash spec's rules for each block's shot (shots.py), or that there are none yet."""
    out = ["", "Rules for each shot, from the squash spec only (nothing here is advice):"]
    for b, st in pl.shot_targets.items():
        words = SHOTS[st.shot].rules_words() if st.shot else "no shot named, so no shot-specific rules"
        out.append(f"  Block {b} ({st.shot_words}): {words}.")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m targetmode", description="Per-block target zones")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="print each block's target in plain words")
    c.add_argument("folder", help="the raw session folder (with session.yaml)")
    m = sub.add_parser("mock", help="write the MOCK two-block session (or, with --shots, the five-shot one)")
    m.add_argument("--out", required=True, help="a new folder")
    m.add_argument("--shots", action="store_true", help="the MOCK session with a shot type per block")
    pc = sub.add_parser("pace", help="print how high to aim for each landing depth at each pace (PREDICTED)")
    pc.add_argument("--write", action="store_true", help="write the web page's copy (app/ghost/target/pace.json)")
    a = ap.parse_args(argv)
    if a.cmd == "pace":
        text = pace.as_json(pace.table())
        if a.write:
            pace.WEB_TABLE.write_text(text, encoding="utf-8")
            print(f"wrote {pace.WEB_TABLE}")
        else:
            print(text, end="")
        return 0
    if a.cmd == "check":
        code, text = check(Path(a.folder).expanduser())
        print(text, file=sys.stdout if code == 0 else sys.stderr)
        return code
    maker = shotmock if a.shots else mock
    try:
        proc, raw = maker.write(Path(a.out).expanduser())
    except FileExistsError as exc:
        print(f"targetmode: {exc.filename} already exists: give a new --out", file=sys.stderr)
        return 2
    print(f"MOCK session {maker.NAME}:\n  processed: {proc}\n  raw: {raw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
