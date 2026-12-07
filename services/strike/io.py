"""All of strike's file reading and writing: CSV files, column maps, sources, hit tables and reports. Owner: aryan.

Reports go only where --json says (by default data/processed/frontier/strike/, which git ignores). A report never
overwrites a file under data/processed: it takes the next free name instead. Nothing here writes inside data/raw,
and nothing reads or writes data/processed/trials/ (the blind trials' secret order).
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTable, load_mock, load_table, newest_session
from strike.kernel.event import StrikeError

PACKAGE_DIR = Path(__file__).resolve().parent
SERVICES_DIR = PACKAGE_DIR.parent
REPORT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "strike"
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def parse_csv(text: str) -> tuple[list[str], list[dict[str, str]]]:
    """(header, rows) of CSV text; blank lines are skipped and short rows padded with empty cells."""
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise StrikeError("the CSV file is empty: it needs a header row") from None
    rows = []
    for line, cells in enumerate(reader, start=2):
        if not any(c.strip() for c in cells):
            continue
        if len(cells) > len(header):
            raise StrikeError(f"line {line} of the CSV file has {len(cells)} cells, but its header has {len(header)}")
        rows.append({h: cells[i] if i < len(cells) else "" for i, h in enumerate(header)})
    return header, rows


def format_csv(header: Sequence[str], rows: Sequence[dict[str, str]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    for r in rows:
        writer.writerow([r.get(h, "") for h in header])
    return out.getvalue()


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """A CSV export as (header, rows); a byte-order mark at the start is dropped."""
    return parse_csv(Path(path).read_text(encoding="utf-8-sig"))


def write_csv(path: Path, header: Sequence[str], rows: Sequence[dict[str, str]]) -> Path:
    path = report_path(path)
    path.write_text(format_csv(header, rows), encoding="utf-8")
    return path


def read_column_map(path: Path) -> Any:
    """A column map as the plain dict the kernel checks (strike/kernel/columns.py), from a YAML file."""
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise StrikeError(f"{path} is not valid YAML: {exc}") from exc


def read_source(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def kernel_files() -> list[Path]:
    """The kernel's own source files."""
    return sorted((PACKAGE_DIR / "kernel").glob("*.py"))


def pack_file(name: str, world: bool = False) -> Path:
    """packs/<name>.py, or its world, packs/<name>_world.py."""
    return PACKAGE_DIR / "packs" / f"{name}{'_world' if world else ''}.py"


def service_files() -> list[Path]:
    """Every Python module of the repo outside strike: services/ (skipping virtual environments and caches) and
    scripts/."""
    out = []
    for root in (SERVICES_DIR, REPO_ROOT / "scripts"):
        for p in sorted(root.rglob("*.py")) if root.is_dir() else []:
            parts = p.relative_to(root).parts
            if root == SERVICES_DIR and parts[0] == "strike":
                continue
            if any(x.startswith(".") or x in ("__pycache__", "site-packages", "node_modules") for x in parts):
                continue
            out.append(p)
    return out


def repo_packages() -> set[str]:
    """The top-level packages under services/ other than strike: the repo's own code."""
    return {p.name for p in SERVICES_DIR.iterdir() if (p / "__init__.py").is_file()} - {"strike"}


def module_file(module: str) -> Path | None:
    """The source file of one of the repo's own modules (a dotted name under services/), or None."""
    if module.split(".")[0] not in repo_packages():
        return None
    base = SERVICES_DIR.joinpath(*module.split("."))
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.is_file():
            return p
    return None


def mock_table() -> HitTable:
    """The MOCK fixture, coach/tests/fixtures/mock_hits.json, read by coach.hits.load_mock."""
    return load_mock()


def find_session(session: str | None = None, sessions_dir: Path | None = None) -> str | None:
    """The session to read: the one named, else the newest under data/processed/sessions with a hits.parquet,
    else None. A named session without a hits.parquet is refused."""
    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    if session is None:
        return newest_session(sessions_dir)
    if not (sessions_dir / session / "hits.parquet").is_file():
        raise StrikeError(f"session {session!r} has no hits.parquet in {sessions_dir}")
    return session


def load_session(session: str, sessions_dir: Path | None = None) -> HitTable:
    """A real session's hit table, through coach.hits.load_table (one player's rows, the contract checked)."""
    return load_table(session, sessions_dir=sessions_dir)


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def report_path(path: Path) -> Path:
    """Where a report may go: never inside data/raw or data/processed/trials*, and never over a file that already
    exists under data/processed (the next free name, <stem>-2, -3 and so on, is used instead)."""
    path = Path(path).resolve()
    processed = PROCESSED_DIR.resolve()
    if path.is_relative_to(RAW_DIR.resolve()):
        raise StrikeError(f"{path} is inside data/raw, where strike never writes; choose another path")
    if path.is_relative_to(processed):
        parts = path.relative_to(processed).parts
        if parts and parts[0].startswith("trials"):
            raise StrikeError(f"{path} is inside data/processed/{parts[0]}, which strike never touches")
        n = 2
        free = path
        while free.exists():
            free = path.with_name(f"{path.stem}-{n}{path.suffix}")
            n += 1
        return free
    return path


def write_json(path: Path, obj: Any) -> Path:
    """obj as JSON (numpy numbers as plain ones, NaN and infinities as null); returns where it went."""
    path = report_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(obj), indent=2) + "\n", encoding="utf-8")
    return path


__all__ = ["REPORT_DIR", "SERVICES_DIR", "find_session", "format_csv", "kernel_files", "load_session", "mock_table",
           "module_file", "pack_file", "parse_csv", "read_column_map", "read_csv", "read_source", "repo_packages",
           "report_path", "service_files", "write_csv", "write_json"]
