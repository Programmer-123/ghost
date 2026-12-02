"""The trial log: predictions written down before the retest, chained so they cannot be edited later.

data/processed/trials/predictions.jsonl holds one JSON object per line. Each line carries
the hash of the line before it ("prev_hash") and its own hash ("hash"): the SHA-256 of the
line's canonical JSON without the "hash" field. Changing, removing or reordering any
earlier line breaks every hash after it, which verify_chain() reports.

Two kinds of line: "prediction" (log_prediction) and "retest" (compare_retest, pointing at
the prediction it scores). The file is git-ignored with the rest of data/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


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


def append(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Append one entry, chained to the last one. Refuses to write onto a broken chain."""
    verify_chain(path)
    entries = read_log(path)
    entry = {**entry, "prev_hash": entries[-1]["hash"] if entries else GENESIS}
    entry["hash"] = entry_hash(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    return entry


def find(path: Path, entry_id: str, kind: str = "prediction") -> dict[str, Any]:
    verify_chain(path)
    for e in read_log(path):
        if e.get("id") == entry_id and e.get("kind") == kind:
            return e
    raise TrialLogError(f"no {kind} {entry_id!r} in {path.name}")


__all__ = ["GENESIS", "TrialLogError", "append", "entry_hash", "find", "read_log", "verify_chain"]
