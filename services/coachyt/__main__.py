"""Command line for coachyt. Owner: aryan.

    python -m coachyt inventory --data <youtube_poc folder> [--out file.json]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from coachyt import files
from coachyt.inventory import inventory


def emit(obj: dict, out: str | None) -> None:
    """Print one line of JSON, then its checksum. The checksum shows whether a pasted copy is complete."""
    text = files.canonical(obj)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print("CHECK", files.stamp(obj), len(text))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m coachyt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("inventory", help="counts only, read only")
    inv.add_argument("--data", required=True)
    inv.add_argument("--sample", type=int, default=400)
    inv.add_argument("--out")
    a = ap.parse_args(argv)
    root = Path(a.data).expanduser()
    if not (root / "labels.jsonl").exists() or not (root / "judged.jsonl").exists():
        print(f"no labels.jsonl and judged.jsonl in {root}", file=sys.stderr)
        return 2
    if a.out and root.resolve() in Path(a.out).expanduser().resolve().parents:
        print("refusing to write inside the dataset folder", file=sys.stderr)
        return 2
    emit(inventory(root, a.sample), a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
