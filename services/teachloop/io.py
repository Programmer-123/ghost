"""All of teachloop's file reading and writing: reports and teaching-episode JSON lines. Owner: aryan.

Reports go only where --out says (by default data/processed/frontier/teachloop/, which git ignores). A report
never overwrites a file: it takes the next free name instead. Nothing here reads or writes data/raw or
data/processed/trials/. Episode files are read and appended through the teach-episode-v1 validator.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from teachloop.episode import EpisodeError, Log, check, parse_lines

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
REPORT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "teachloop"


def free_path(folder: Path, name: str) -> Path:
    """folder/name, or folder/stem-2.suffix, -3, ... when that file already exists."""
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    k = 2
    while p.exists():
        p = folder / f"{Path(name).stem}-{k}{Path(name).suffix}"
        k += 1
    return p


def write_json(folder: Path, name: str, obj: dict[str, Any]) -> Path:
    p = free_path(folder, name)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def write_episodes(folder: Path, name: str, log: Log) -> Path:
    """A whole episode log as a new JSON-lines file (checked first)."""
    check(log.lines)
    p = free_path(folder, name)
    p.write_text("".join(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n" for e in log.lines),
                 encoding="utf-8")
    return p


def read_episodes(path: Path) -> list[dict[str, Any]]:
    """The lines of an episode file after validation; raises EpisodeError when anything is wrong."""
    if not Path(path).is_file():
        raise EpisodeError(f"{path} does not exist: give the path of a teach-episode-v1 JSON-lines file")
    lines = parse_lines(Path(path).read_text(encoding="utf-8"))
    check(lines)
    return lines


def append_episode(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Chain one seal or result line onto an episode file (created if missing). Refuses a broken file.
    One writer at a time: there is no lock, unlike coach/trial_log.py."""
    log = Log(read_episodes(path) if Path(path).is_file() else [])
    line = log.add(entry)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return line


def read_json(path: Path) -> Any:
    """One JSON file; raises ValueError in plain words when it is missing or not JSON."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"{p} does not exist: check the path")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        raise ValueError(f"{p} is not valid JSON: was the download cut short?") from None


def write_new(path: Path, text: str) -> Path:
    """Write a file that must not exist yet (session files are never overwritten)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8") as f:
        f.write(text)
    return p


def write_new_json(path: Path, obj: Any, indent: int | None = 2) -> Path:
    return write_new(path, json.dumps(obj, indent=indent, sort_keys=True) + "\n")


def append_episodes(path: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chain several lines onto an episode file, all checked before any is written."""
    log = Log(read_episodes(path) if Path(path).is_file() else [])
    new = [log.add(e) for e in entries]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as f:
        f.write("".join(json.dumps(line, sort_keys=True, ensure_ascii=False) + "\n" for line in new))
        f.flush()
        os.fsync(f.fileno())
    return new
