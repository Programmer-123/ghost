"""All of plantfault's file reading and writing: decks, keys, answer sheets, prompts, reports. Owner: aryan.

Reports go only where --out says (by default data/processed/frontier/plantfault/, which git ignores). Nothing here
writes inside data/raw, nothing writes over an existing file under data/processed, and nothing opens
data/processed/trials/ (the blind trials' secret order).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from plantfault.params import PlantError

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORT_DIR = PROCESSED_DIR / "frontier" / "plantfault"


def canonical(obj: Any) -> str:
    """The one JSON spelling that hashes are taken over: sorted keys, no spaces."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("ascii")).hexdigest()


def out_path(path: Path | str) -> Path:
    """A path a report may be written to: never inside data/raw or data/processed/trials, and never over an
    existing file under data/processed."""
    p = Path(path).resolve()
    for bad in (RAW_DIR, PROCESSED_DIR / "trials"):
        if p == bad or bad in p.parents:
            raise PlantError(f"{p} is inside {bad}, which this package never writes to; give another --out")
    if PROCESSED_DIR in p.parents and p.exists():
        raise PlantError(f"{p} already exists under data/processed; give a new --out folder")
    return p


def write_text(path: Path | str, text: str) -> Path:
    p = out_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def write_json(path: Path | str, obj: Any) -> Path:
    return write_text(path, json.dumps(obj, indent=1, sort_keys=False) + "\n")


def read_json(path: Path | str) -> Any:
    p = Path(path)
    if not p.is_file():
        raise PlantError(f"no file at {p}; check the path")
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        raise PlantError(f"{p} is not valid JSON ({e}); fix the file or export it again") from None


def read_text(path: Path | str) -> str:
    p = Path(path)
    if not p.is_file():
        raise PlantError(f"no file at {p}; check the path")
    return p.read_text(encoding="utf-8-sig")


def to_csv(header: list[str], rows: list[dict[str, Any]]) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if r.get(h) is None else r.get(h) for h in header])
    return out.getvalue()


def from_csv(text: str) -> list[dict[str, str]]:
    return [dict(r) for r in csv.DictReader(io.StringIO(text)) if any((v or "").strip() for v in r.values())]


__all__ = ["PROCESSED_DIR", "RAW_DIR", "REPORT_DIR", "REPO_ROOT", "canonical", "from_csv", "out_path", "read_json",
           "read_text", "sha256", "to_csv", "write_json", "write_text"]
