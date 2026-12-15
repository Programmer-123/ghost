"""stroke-row-v1: one row per stroke, the same shape for every source and sport."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from strokebank import ROW_SCHEMA
from strokebank.sources import source_info

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "data" / "processed" / "strokebank"   # git-ignored
ROWS_DIR = OUT_ROOT / "rows"

SKILLS = ("beginner", "recreational", "intermediate", "expert", "elite")


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def make_row(*, source: str, sport: str, family: str, stroke: str, subject: str, skill: str,
             clip: str, fps: float, features: dict, quality: dict, outcome: dict,
             ball: str) -> dict:
    """One stroke. Licence fields are copied from sources.json, never typed per row."""
    info = source_info(source)
    if skill not in SKILLS:
        raise ValueError(f"Unknown skill level {skill!r}; use one of {SKILLS}")
    return {
        "schema": ROW_SCHEMA,
        "source": source,
        "licence": info["licence"],
        "commercial_ok": bool(info["commercial_ok"]),
        "sport": sport,
        "family": family,
        "stroke": stroke,
        "subject": f"{source}:{subject}",
        "skill": skill,
        "clip": clip,
        "fps": _clean(float(fps)),
        "features": {k: _clean(v) for k, v in features.items()},
        "quality": quality,
        "outcome": {k: _clean(v) for k, v in outcome.items()},
        "ball": ball,
    }


def write_rows(source: str, rows: list[dict]) -> Path:
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    path = ROWS_DIR / f"{source}.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def read_rows(paths: list[Path] | None = None) -> list[dict]:
    paths = paths if paths is not None else sorted(ROWS_DIR.glob("*.jsonl"))
    out = []
    for p in paths:
        with p.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("schema") != ROW_SCHEMA:
                        raise ValueError(f"{p}: row is not {ROW_SCHEMA}")
                    out.append(r)
    return out


def commercial_only(rows: list[dict]) -> list[dict]:
    """Rows Ghost may use in something it sells. Re-checks sources.json, not just the row."""
    return [r for r in rows if r["commercial_ok"] and source_info(r["source"])["commercial_ok"]]
