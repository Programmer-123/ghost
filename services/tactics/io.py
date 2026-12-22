"""Every file tactics reads or writes, and the paths it refuses. Owner: aryan.

Reads: rallytrack's JSON (its rows), a SwingVision import folder written by svimport (shots.csv, points.csv), and
the hand-typed points.yaml, as files only: no other package's code is loaded. Writes: only new files (O_EXCL, never
an overwrite) under the folder given with --out. Writing under data/raw, data/processed/trials or docs/showcase is
refused, and under data/processed anything outside data/processed/frontier/. Nothing under data/processed/trials is
ever read.
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import yaml

NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)


class TacticsError(ValueError):
    """Anything tactics refuses to do; the message says what to fix (command-line exit code 2)."""


def _posix(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix().lower() + "/"


def check_read(path: str | Path, folder: bool = False) -> Path:
    posix = _posix(path)
    for bad in NO_READ:
        if f"/{bad}/" in posix:
            raise TacticsError(f"tactics never opens anything under {bad} (the blind trials' files)")
    p = Path(path).expanduser()
    if folder and not p.is_dir():
        raise TacticsError(f"{p} is not a folder: check the path")
    if not folder and not p.is_file():
        raise TacticsError(f"{p} is not a file: check the path")
    return p


def check_out(path: str | Path) -> Path:
    posix = _posix(path)
    for bad in NO_WRITE:
        if f"/{bad}/" in posix:
            raise TacticsError(f"tactics never writes under {bad}: give --out a folder outside it")
    if "/data/processed/" in posix and "/data/processed/frontier/" not in posix:
        raise TacticsError("under data/processed, tactics writes only inside data/processed/frontier/")
    return Path(path).expanduser().resolve()


def read_json(path: str | Path) -> Any:
    p = check_read(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TacticsError(f"{p}: not readable JSON ({exc})") from None


def read_yaml(path: str | Path) -> Any:
    p = check_read(path)
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise TacticsError(f"{p}: not readable YAML ({exc})") from None


def read_csv(path: str | Path) -> list[dict[str, str]]:
    p = check_read(path)
    try:
        with p.open(encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise TacticsError(f"{p}: not readable CSV ({exc})") from None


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
        raise TacticsError(f"{given} is a symlink: tactics writes only new, plain files")
    p = check_out(given)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise TacticsError(f"{p} exists: tactics never overwrites a file") from exc
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def write_json(path: str | Path, data: Any) -> Path:
    return write_new(path, json.dumps(plain(data), indent=1, allow_nan=False) + "\n")


__all__ = ["TacticsError", "check_out", "check_read", "new_name", "plain", "read_csv", "read_json", "read_yaml",
           "write_json", "write_new"]
