"""The trial log: predictions written down before the retest, chained so they cannot be edited later.

data/processed/trials/predictions.jsonl holds one JSON object per line. Each line carries
the hash of the line before it ("prev_hash") and its own hash ("hash"): the SHA-256 of the
line's canonical JSON without the "hash" field. Changing, removing or reordering any
earlier line breaks every hash after it, which verify_chain() reports.

Three kinds of line answer and score a trial: "prediction" (log_prediction), "decline" (a blind
trial's turn that searched for a fix and named none) and "retest" (compare_retest, pointing at the
prediction it scores). A trial gets one decision: its first prediction or decline is the one C1
scores (coach/trial_score.py), and log_prediction refuses a second. scripts/blind_trial.py
(coach/trial_run.py) adds three more: "order_commitment" (the secret order's hash, written before
any trial), "trial_step" (each step of a trial as it finishes, never naming the condition) and
"replay" (Claude's turn on an offline trial's baseline balls, run later and labelled REPLAYED; it
never answers the trial). The file is git-ignored with the rest of data/.

The chain only proves the lines weren't edited one by one: the whole file could be written
again with fresh hashes. So after every trial, put the last hash somewhere with a time stamp
you don't control (audit H7), for example a commit pushed to a private GitHub repo:

    python -m coach.trial_log verify        # check every hash and link
    python -m coach.trial_log anchor        # print the line to put outside this computer

Add --mock for the MOCK practice log, or --log PATH for another file.

Two writers at once (the trial runner and the web coach, or two of the service's threads) would both chain a
line to the same last line, and the chain would be broken for good: every later append refuses a broken chain,
so no later trial could be logged. So append() holds the log's lock while it reads the last line and writes the
next: a lock file beside the log (predictions.jsonl.lock), locked by the operating system where it can (fcntl,
on the Mac), and a lock for the threads of one process everywhere.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any

try:
    import fcntl
except ImportError:  # Windows: no fcntl; the thread lock still covers the threads of one process
    fcntl = None  # type: ignore[assignment]

GENESIS = "0" * 64
DECISIONS = ("prediction", "decline")  # the kinds of line that answer a trial
ORDER = "order_commitment"  # the secret order's commitment (coach/trial_run.py)
STEP = "trial_step"  # one step of a trial, written as it finishes
REPLAY = "replay"  # Claude's turn on an offline trial, run later: REPLAYED, never the trial's answer
LOCK_SUFFIX = ".lock"  # the log's lock file: predictions.jsonl.lock beside predictions.jsonl
LOCK_WAIT_S = 15.0  # how long an append waits for another writer before it gives up (writing a line takes ms)
_THREAD_LOCK = threading.Lock()


class TrialLogError(ValueError):
    """The log is unreadable, or its chain is broken."""


def _canonical(entry: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in entry.items() if k != "hash"}, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def entry_hash(entry: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(entry).encode("utf-8")).hexdigest()


def read_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise TrialLogError(f"{path.name} line {i} is not JSON") from exc
    return out


def verify_chain(path: Path) -> int:
    """Number of entries, after checking every hash and link. Raises TrialLogError if broken."""
    prev = GENESIS
    entries = read_log(path)
    for i, e in enumerate(entries, start=1):
        if e.get("prev_hash") != prev:
            raise TrialLogError(f"{path.name} entry {i} does not follow the entry before it")
        if e.get("hash") != entry_hash(e):
            raise TrialLogError(f"{path.name} entry {i} was changed after it was written")
        prev = e["hash"]
    return len(entries)


def flock(handle: IO[bytes], wait_s: float) -> bool:
    """Lock an open file for this process alone, waiting up to wait_s (0: don't wait). True once locked, False
    when another process still holds it. The lock goes when the file is closed, or when the process ends, even
    by a crash, so it is never left behind. Always True where the system has no fcntl (Windows)."""
    if fcntl is None:
        return True
    deadline = time.monotonic() + wait_s
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)


@contextlib.contextmanager
def log_lock(path: Path, wait_s: float | None = None) -> Iterator[None]:
    """Hold the log's lock (see the module doc). Raises TrialLogError when another writer holds it too long."""
    wait = LOCK_WAIT_S if wait_s is None else wait_s
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _THREAD_LOCK.acquire(timeout=wait):
        raise TrialLogError(f"another writer held {path.name} for {wait:.0f} s, so nothing was written")
    try:
        with open(path.with_name(path.name + LOCK_SUFFIX), "a+b") as handle:
            if not flock(handle, wait):
                raise TrialLogError(f"{path.name}{LOCK_SUFFIX} stayed locked for {wait:.0f} s (another program is "
                                    "writing the trial log), so nothing was written")
            yield  # closing the file lets the lock go
    finally:
        _THREAD_LOCK.release()


def append(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Append one entry, chained to the last one, under the log's lock. Refuses to write onto a broken chain."""
    with log_lock(path):
        verify_chain(path)
        entries = read_log(path)
        entry = {**entry, "prev_hash": entries[-1]["hash"] if entries else GENESIS}
        entry["hash"] = entry_hash(entry)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())  # on disk before the trial moves on: a flat battery mid-trial loses nothing logged
    return entry


def find(path: Path, entry_id: str, kind: str = "prediction") -> dict[str, Any]:
    verify_chain(path)
    for e in read_log(path):
        if e.get("id") == entry_id and e.get("kind") == kind:
            return e
    raise TrialLogError(f"no {kind} {entry_id!r} in {path.name}")


def decided(path: Path, session: str, trial: str) -> dict[str, Any] | None:
    """A trial's first prediction or decline line, or None when it has neither yet."""
    for e in read_log(path):
        if e.get("kind") in DECISIONS and e.get("session") == session and e.get("trial") == trial:
            return e
    return None


def anchor_line(path: Path) -> str:
    """One line naming the log's last hash, for a place with a time stamp you don't control."""
    n = verify_chain(path)
    if n == 0:
        raise TrialLogError(f"{path.name} is empty: nothing to anchor yet")
    last = read_log(path)[-1]
    return (f"ghost trial log {path.name}: {n} lines, last hash {last['hash']}, last line {last.get('kind')} "
            f"{last.get('id')} written {last.get('time')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m coach.trial_log",
                                     description="Check the trial log's chain, or print its last hash to put outside "
                                                 "this computer after every trial.")
    parser.add_argument("command", choices=("verify", "anchor"))
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--mock", action="store_true", help="the MOCK practice log instead of the real one")
    where.add_argument("--log", type=Path, help="another log file")
    args = parser.parse_args(argv)
    from coach.tools import MOCK_DIR, PREDICTIONS_FILE, TRIALS_DIR  # noqa: PLC0415 - tools imports this module

    path = args.log or ((MOCK_DIR / "trials" if args.mock else TRIALS_DIR) / PREDICTIONS_FILE)
    try:
        if args.command == "verify":
            print(f"OK: {path} has {verify_chain(path)} lines, and every hash and link checks out.")
        else:
            print(anchor_line(path))
            print("Put this line somewhere with a time stamp you don't control, after every trial: for example "
                  "commit it to a private GitHub repo and push.", file=sys.stderr)
    except TrialLogError as exc:
        print(f"Not OK: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = ["DECISIONS", "GENESIS", "LOCK_SUFFIX", "LOCK_WAIT_S", "ORDER", "REPLAY", "STEP", "TrialLogError",
           "anchor_line", "append", "decided", "entry_hash", "find", "flock", "log_lock", "main", "read_log",
           "verify_chain"]


if __name__ == "__main__":
    raise SystemExit(main())
