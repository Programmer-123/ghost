"""Every file placement writes, and the guards around them. placement reads no file at all. Owner: aryan.

It writes only two files, into the folder given with --out (default data/processed/frontier/placement/, which is
git-ignored): index.html (the page) and placement.json (the same numbers), or one JSON file given with --json. A
write is refused when the path (as given, or with its links followed) has a folder named trials or lies under
data/raw or docs/showcase, when the file or its own folder is a symlink, or when it would replace a file that
placement did not write. The new text goes to a temporary file
beside the target, then replaces it in one step.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "placement"
HTML_MARK = '<meta name="generator" content="ghost-placement">'
TOOL = "placement"
FORBIDDEN_UNDER = (REPO / "data" / "raw", REPO / "docs" / "showcase", REPO / "data" / "processed" / "trials")


class OutputError(ValueError):
    """A place placement will not write to: the message says why and what to give instead."""


def _check_path(path: Path) -> Path:
    p = Path(os.path.abspath(path))
    for q in (p, p.resolve()):
        if any(part.lower() == "trials" for part in q.parts):
            raise OutputError(f"refusing {p}: nothing is written under a folder named trials; give another --out")
        for bad in FORBIDDEN_UNDER:
            if q == bad or bad in q.parents:
                raise OutputError(f"refusing {p}: placement never writes under {bad}; give another --out")
    for q in (p, p.parent):  # the file and its own folder (a system folder above may be a link, as /mnt is)
        if q.is_symlink():
            raise OutputError(f"refusing {p}: {q} is a symlink; give a real folder")
    if p.name in ("results.json",):
        raise OutputError(f"refusing {p}: only scripts that measure write results.json")
    return p


def _ours(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    if path.suffix == ".html":
        return HTML_MARK in text
    try:
        obj = json.loads(text)
    except ValueError:
        return False
    return isinstance(obj, dict) and obj.get("tool") == TOOL and obj.get("report_only") is True


def write_text(path: Path, text: str) -> Path:
    """Write text to path, after the guards (module doc)."""
    p = _check_path(path)
    if p.exists() and (p.is_dir() or not _ours(p)):
        raise OutputError(f"refusing {p}: it exists and placement did not write it; give another --out")
    if p.parent.exists() and not p.parent.is_dir():
        raise OutputError(f"refusing {p}: {p.parent} is not a folder")
    p.parent.mkdir(parents=True, exist_ok=True)
    _check_path(p)  # again, now the folders exist
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return p


def write_json(path: Path, obj: dict[str, Any]) -> Path:
    if obj.get("tool") != TOOL or obj.get("report_only") is not True:
        raise OutputError("a placement record must carry tool: placement and report_only: true")
    return write_text(path, json.dumps(obj, indent=1, sort_keys=False) + "\n")


def write_page(out_dir: Path, html: str, record: dict[str, Any]) -> tuple[Path, Path]:
    """index.html and placement.json into out_dir."""
    if HTML_MARK not in html:
        raise OutputError("the page lacks placement's generator mark")
    d = Path(out_dir)
    return write_text(d / "index.html", html), write_json(d / "placement.json", record)
