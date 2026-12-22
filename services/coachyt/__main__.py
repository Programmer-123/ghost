"""Command line for coachyt. Owner: aryan.

    python -m coachyt inventory --data <youtube_poc folder> [--out file.json] [--before <older copy>]
    python -m coachyt pack --data <youtube_poc folder> --work <own folder>
    python -m coachyt test --data <youtube_poc folder> --work <own folder> [--no-network] [--shuffle] [--device mps]
    python -m coachyt measures --data <youtube_poc folder> --work <own folder>    (asks Claude, text only)
    python -m coachyt rescore --data <youtube_poc folder> --work <own folder> [--name results_no_words]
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
    inv.add_argument("--before", help="an older copy of the dataset; also counts rows from channels new since then")
    for name, text in (("pack", "skeletons to arrays, once"), ("test", "the frozen test on unseen channels")):
        q = sub.add_parser(name, help=text)
        q.add_argument("--data", required=True)
        q.add_argument("--work", required=True)
    q.add_argument("--no-network", action="store_true")
    q.add_argument("--shuffle", action="store_true", help="control: every clip gets someone else's movement")
    q.add_argument("--no-words", action="store_true", help="hide the cue sentence (added after the first result)")
    q.add_argument("--device", default="auto")
    q.add_argument("--copies", type=int, default=3)
    q.add_argument("--epochs", type=int, default=30)
    q.add_argument("--practice", type=int, default=15)
    q.add_argument("--named", action="store_true", help="the fault question looks straight at the named body part")
    q.add_argument("--pairs", type=float, default=0.0, help="weight of ranking a fault above a fix from its own video")
    q.add_argument("--measures", action="store_true", help="use measured.jsonl, made by the measures command")
    q.add_argument("--tag", default="", help="added to the result's file name")
    q = sub.add_parser("rescore", help="score saved answers again, for a question added later")
    q.add_argument("--data", required=True)
    q.add_argument("--work", required=True)
    q.add_argument("--name", default="results", help="the result file's name without .json")
    q = sub.add_parser("measures", help="ask Claude, on the signed-in plan, to say each fault in measurements")
    q.add_argument("--data", required=True)
    q.add_argument("--work", required=True)
    q.add_argument("--model", default="opus")
    q.add_argument("--effort", default="medium")
    q.add_argument("--limit", type=int, default=0, help="ask about at most this many rows")
    a = ap.parse_args(argv)
    root = Path(a.data).expanduser()
    if not (root / "labels.jsonl").exists() or not (root / "judged.jsonl").exists():
        print(f"no labels.jsonl and judged.jsonl in {root}", file=sys.stderr)
        return 2
    target = a.out if a.cmd == "inventory" else a.work
    if target:
        t = Path(target).expanduser().resolve()
        if root.resolve() == t or root.resolve() in t.parents:
            print("refusing to write inside the dataset folder", file=sys.stderr)
            return 2
    if a.cmd == "inventory":
        emit(inventory(root, a.sample, Path(a.before).expanduser() if a.before else None), a.out)
        return 0
    from coachyt import run

    work, say = Path(a.work).expanduser(), lambda *x: print(*x, file=sys.stderr, flush=True)
    if a.cmd == "pack":
        emit(run.pack_all(root, work, say), None)
        return 0
    if a.cmd == "rescore":
        emit(run.rescore(root, work, a.name), None)
        return 0
    if a.cmd == "measures":
        from coachyt import ask

        emit(ask.run(root, work, a.model, a.effort, limit=a.limit, log=say), None)
        return 0
    cfg = None
    if not a.no_network:
        from coachyt import net

        cfg = net.Config(copies=a.copies, epochs=a.epochs, practice_epochs=a.practice, named=a.named,
                         pairs=a.pairs)
    emit(run.test(root, work, cfg, a.device, shuffle=a.shuffle, log=say, use_words=not a.no_words,
                  look_at_part=a.named, tag=a.tag, use_measures=a.measures), None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
