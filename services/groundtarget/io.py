"""Every file groundtarget reads or writes, and the paths it refuses. Owner: aryan.

The rules are serve's and bowltarget's (copied, since neither may be imported):

Reads (read only): session.yaml, and rallytrack's JSON output (by default looked up under
data/processed/frontier/rallytrack/, rallytrack's own output folder; any other path may be given). rallytrack is
never imported: its rows are read from the file it wrote, and the file must say "report_only": true and carry a
`rows` list. Anything under data/processed/trials is never opened.

Writes: only new files, under a folder given with --out (default data/processed/frontier/groundtarget/, which git
ignores). Writing under data/raw, data/processed/trials or docs/showcase is refused, and so is any other place under
data/processed outside data/processed/frontier/. Paths are resolved (symlinks, case) before the check. A file is
never overwritten: each output is created with O_EXCL under a new name (_2, _3, ... when taken).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "groundtarget"
RALLYTRACK_DIR = REPO / "data" / "processed" / "frontier" / "rallytrack"
NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)
NEEDED = ("shot_id", "rally_id", "hitter", "hit_end", "landing_x_m", "landing_y_m", "landing_sd_x_m",
          "landing_sd_y_m", "in_out", "bounce_method", "label")


class GroundError(ValueError):
    """Anything groundtarget refuses to do; the message says what to fix (command-line exit code 2)."""


class UnsafePathError(GroundError):
    """A path groundtarget must never read or write."""


def _norm(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix().lower() + "/"


def check_read(path: str | Path) -> Path:
    posix = _norm(path)
    for bad in NO_READ:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"groundtarget never opens anything under {bad} (the blind trials' files)")
    p = Path(path).expanduser()
    if not p.exists():
        raise GroundError(f"{p} does not exist: check the path")
    return p


def check_file(path: str | Path) -> Path:
    p = check_read(path)
    if not p.is_file():
        raise GroundError(f"{p} is a folder, not a file: give the file itself")
    return p


def check_out(path: str | Path) -> Path:
    posix = _norm(path)
    for bad in NO_WRITE:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"groundtarget never writes under {bad}: give --out a folder outside it, such as "
                                  f"{DEFAULT_OUT}")
    if "/data/processed/" in posix and "/data/processed/frontier/" not in posix:
        raise UnsafePathError("under data/processed, groundtarget writes only inside data/processed/frontier/")
    return Path(path).expanduser().resolve()


def out_folder(out: str | Path | None) -> Path:
    d = check_out(out if out is not None else DEFAULT_OUT)
    if d.suffix:
        raise GroundError(f"--out is a folder, not a file ({d.name})")
    return d


def new_name(folder: Path, stem: str, suffix: str) -> Path:
    """folder/stem.suffix, or stem_2, stem_3, ... when it exists (never an overwrite)."""
    p = folder / f"{stem}{suffix}"
    k = 2
    while p.exists() or p.is_symlink():
        p = folder / f"{stem}_{k}{suffix}"
        k += 1
    return p


def plain(value: Any) -> Any:
    """JSON-safe copy: tuples to lists, non-finite floats to None."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item") and callable(value.item):  # a numpy number
        return plain(value.item())
    return value


def _create(path: Path, text: str) -> Path:
    given = Path(path).expanduser()
    if given.is_symlink():
        raise UnsafePathError(f"{given} is a symlink: groundtarget writes only new, plain files")
    p = check_out(given)
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise GroundError(f"{p} exists: groundtarget never overwrites a file; choose a new path") from exc
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    return p


def write_json(path: str | Path, report: dict[str, Any]) -> Path:
    """A labelled, report-only JSON file, created new."""
    if report.get("report_only") is not True or not report.get("label"):
        raise GroundError("a groundtarget output must carry \"report_only\": true and a label before it is written")
    return _create(Path(path), json.dumps(plain(report), indent=1, allow_nan=False) + "\n")


def write_text(path: str | Path, text: str) -> Path:
    return _create(Path(path), text)


def read_json(path: str | Path) -> Any:
    p = check_file(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GroundError(f"{p} is not valid JSON ({exc})") from exc


def read_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    p = check_file(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise GroundError(f"{p} is not readable YAML ({exc})") from exc
    if not isinstance(data, dict):
        raise GroundError(f"{p}: expected a mapping at the top")
    return data


def session_yaml(folder: str | Path) -> tuple[Path, dict[str, Any]]:
    """(path, contents) of session.yaml in a raw session folder (or the file itself)."""
    p = Path(folder).expanduser()
    p = p / "session.yaml" if p.is_dir() else p
    if not p.is_file():
        raise GroundError(f"no session.yaml at {p}: give the raw session folder that holds it")
    return p, read_yaml(p)


def find_rallytrack(given: str | Path, base: Path | None = None) -> Path:
    """rallytrack's JSON: the path as given, else beside session.yaml (base), else under RALLYTRACK_DIR."""
    p = Path(given).expanduser()
    tries = [p] if p.is_absolute() else [p, *(([base / p]) if base else []), RALLYTRACK_DIR / p]
    for t in tries:
        if t.is_file():
            return check_file(t)
    raise GroundError(f"rallytrack's JSON {given} was not found (looked at {', '.join(str(t) for t in tries)}); run "
                      "python -m rallytrack run <session> first, or give --rallytrack")


def read_rallytrack(path: str | Path) -> dict[str, Any]:
    """rallytrack's JSON, checked for the shape this package reads (rows with the columns in NEEDED)."""
    d = read_json(path)
    if not isinstance(d, dict) or not isinstance(d.get("rows"), list):
        raise GroundError(f"{path}: not rallytrack's output (no rows list); give the JSON python -m rallytrack run "
                          "wrote")
    if d.get("report_only") is not True:
        raise GroundError(f"{path}: rallytrack's files say \"report_only\": true, this one does not")
    for i, r in enumerate(d["rows"]):
        if not isinstance(r, dict):
            raise GroundError(f"{path}: row {i} is not a mapping")
        miss = [c for c in NEEDED if c not in r]
        if miss:
            raise GroundError(f"{path}: row {i} has no {', '.join(miss)}: not a rallytrack shot row")
    return d


__all__ = ["DEFAULT_OUT", "GroundError", "NEEDED", "RALLYTRACK_DIR", "REPO", "UnsafePathError", "check_file",
           "check_out", "check_read", "find_rallytrack", "new_name", "out_folder", "plain", "read_json",
           "read_rallytrack", "read_yaml", "session_yaml", "write_json", "write_text"]
