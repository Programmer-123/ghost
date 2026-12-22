"""All of coachmodel's file reading and writing: results JSON, network weights, run folders. Owner: aryan.

Reports go only where --out or --json says, by default a new run folder under data/processed/frontier/coachmodel/
(git-ignored). Nothing here writes inside data/raw, nothing writes over an existing file under data/processed, and
nothing opens the blind trials' folder under data/processed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from coachmodel.params import CoachModelError

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
REPORT_DIR = PROCESSED_DIR / "frontier" / "coachmodel"
_TRIALS = PROCESSED_DIR / ("tri" + "als")


def out_path(path: Path | str) -> Path:
    """A path a report may be written to: never inside data/raw or the trials folder, and never over an existing
    file under data/processed."""
    p = Path(path).resolve()
    for bad in (RAW_DIR, _TRIALS):
        if p == bad or bad in p.parents:
            raise CoachModelError(f"{p} is inside {bad}, which this package never writes to; give another --out")
    if PROCESSED_DIR in p.parents and p.exists():
        raise CoachModelError(f"{p} already exists under data/processed; give a new --out folder or --json path")
    return p


def run_dir(mode: str, seed: int, base: Path | str | None = None) -> Path:
    """A new folder bakeoff-<mode>-seed<seed>-<n> (the first n not yet used) under `base`."""
    root = Path(base) if base else REPORT_DIR
    n = 1
    while (root / f"bakeoff-{mode}-seed{seed}-{n}").exists():
        n += 1
    return out_path(root / f"bakeoff-{mode}-seed{seed}-{n}")


def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    return obj


def write_text(path: Path | str, text: str) -> Path:
    p = out_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def write_json(path: Path | str, obj: Any) -> Path:
    return write_text(path, json.dumps(jsonable(obj), indent=1) + "\n")


def write_bytes(path: Path | str, data: bytes) -> Path:
    p = out_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def read_json(path: Path | str) -> Any:
    p = Path(path)
    if not p.is_file():
        raise CoachModelError(f"no file at {p}; check the path")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise CoachModelError(f"{p} is not valid JSON ({e}); give a results.json written by the bakeoff") from None


def read_bytes(path: Path | str) -> bytes:
    p = Path(path)
    if not p.is_file():
        raise CoachModelError(f"no file at {p}; run `python -m coachmodel bakeoff --quick` (or --full) first, or "
                              "give --weights")
    return p.read_bytes()


def latest_weights(pack: str, base: Path | None = None) -> Path:
    """The newest bake-off run folder holding weights for pack's specialist (full runs before quick ones)."""
    root = base or REPORT_DIR
    for mode in ("full", "quick"):
        runs = sorted(root.glob(f"bakeoff-{mode}-seed*-*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for r in runs:
            f = r / "weights" / f"specialist_{pack}.pt"
            if f.is_file():
                return r / "weights"
    raise CoachModelError(f"no trained weights for {pack} under {root}; run `python -m coachmodel bakeoff --quick` "
                          "(or --full) first, or give --weights DIR")


__all__ = ["PROCESSED_DIR", "RAW_DIR", "REPORT_DIR", "REPO_ROOT", "jsonable", "latest_weights", "out_path",
           "read_bytes", "read_json", "run_dir", "write_bytes", "write_json", "write_text"]
