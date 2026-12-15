"""Command line: python -m targetmode check <raw session folder> | mock --out <folder>. Owner: aryan.

    python -m targetmode check ../data/raw/sessions/<session>
        prints each block's target from session.yaml in plain words (exit 0), or what is wrong with it (exit 2)
    python -m targetmode mock --out <folder>
        writes the MOCK two-block session (targetmode/mock.py) under <folder>: processed/ and raw/

Reads only session.yaml; writes nothing for check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from targetmode import mock
from targetmode.targets import TargetError, check_lines, plan


def check(folder: Path) -> tuple[int, str]:
    p = folder / "session.yaml" if folder.is_dir() else folder
    if not p.is_file():
        return 2, f"targetmode: no session.yaml in {folder} (give the raw session folder)"
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        pl = plan(raw if isinstance(raw, dict) else {})
    except yaml.YAMLError as exc:
        return 2, f"targetmode: {p} is not readable YAML ({exc})"
    except TargetError as exc:
        return 2, f"targetmode: {exc}"
    head = f"Targets in {p}:"
    lines = check_lines(pl)
    code = 2 if pl.unknown else 0
    tail = ([f"Fix: {', '.join(pl.unknown)} under targets: is not a block named in blocks:."] if pl.unknown else [])
    return code, "\n".join([head, *[f"  {ln}" for ln in lines], *tail])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m targetmode", description="Per-block target zones")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="print each block's target in plain words")
    c.add_argument("folder", help="the raw session folder (with session.yaml)")
    m = sub.add_parser("mock", help="write the MOCK two-block session")
    m.add_argument("--out", required=True, help="a new folder")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        code, text = check(Path(a.folder).expanduser())
        print(text, file=sys.stdout if code == 0 else sys.stderr)
        return code
    try:
        proc, raw = mock.write(Path(a.out).expanduser())
    except FileExistsError as exc:
        print(f"targetmode: {exc.filename} already exists: give a new --out", file=sys.stderr)
        return 2
    print(f"MOCK session {mock.NAME}:\n  processed: {proc}\n  raw: {raw}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
