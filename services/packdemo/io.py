"""Every file packdemo reads or writes, and the paths it refuses. Owner: aryan.

Reads: a session file (json). Writes: only new files (O_EXCL, never an overwrite), under the folder given with
--out. Writing under data/raw, data/processed/trials or docs/showcase is refused, and under data/processed anything
outside data/processed/frontier/. Nothing under data/processed/trials is ever read. Copied from cricketpack/io.py.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)


class PackdemoError(ValueError):
    """Anything packdemo refuses to do; the message says what to fix (command-line exit code 2)."""


def _posix(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix().lower() + "/"


def check_read(path: str | Path) -> Path:
    posix = _posix(path)
    for bad in NO_READ:
        if f"/{bad}/" in posix:
            raise PackdemoError(f"packdemo never opens anything under {bad} (the blind trials' files)")
    p = Path(path).expanduser()
    if not p.is_file():
        raise PackdemoError(f"{p} is not a file: check the path")
    return p


def check_out(path: str | Path) -> Path:
    posix = _posix(path)
    for bad in NO_WRITE:
        if f"/{bad}/" in posix:
            raise PackdemoError(f"packdemo never writes under {bad}: give --out a folder outside it")
    if "/data/processed/" in posix and "/data/processed/frontier/" not in posix:
        raise PackdemoError("under data/processed, packdemo writes only inside data/processed/frontier/")
    return Path(path).expanduser().resolve()


def read_json(path: str | Path) -> Any:
    p = check_read(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackdemoError(f"{p}: not readable json ({exc})") from None


def plain(value: Any) -> Any:
    """A JSON-safe copy: tuples to lists, numpy numbers to Python, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def new_name(folder: Path, stem: str, suffix: str) -> Path:
    """folder/stem.suffix, or stem_2, stem_3, ... when it exists (never an overwrite)."""
    p = folder / f"{stem}{suffix}"
    k = 2
    while p.exists() or p.is_symlink():
        p = folder / f"{stem}_{k}{suffix}"
        k += 1
    return p


def write_new(path: str | Path, text: str) -> Path:
    """Write text to a new plain file; refused when it is there or is a symlink."""
    given = Path(path).expanduser()
    if given.is_symlink():
        raise PackdemoError(f"{given} is a symlink: packdemo writes only new, plain files")
    p = check_out(given)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise PackdemoError(f"{p} exists: packdemo never overwrites a file") from exc
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def write_json(path: str | Path, data: Any) -> Path:
    return write_new(path, json.dumps(plain(data), indent=1) + "\n")


__all__ = ["PackdemoError", "REPO", "check_out", "check_read", "new_name", "plain", "read_json", "write_json",
           "write_new"]
