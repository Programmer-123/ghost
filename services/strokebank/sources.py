"""The source catalogue (sources.json): every dataset considered, its licence and status."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).with_name("sources.json")
REQUIRED = ("id", "name", "sport", "url", "licence", "commercial_ok", "licence_checked",
            "what", "skill_levels", "outcome", "status")


@lru_cache(maxsize=1)
def catalogue() -> dict[str, dict]:
    data = json.loads(PATH.read_text())
    out = {}
    for s in data["sources"]:
        missing = [k for k in REQUIRED if k not in s]
        if missing:
            raise ValueError(f"sources.json entry {s.get('id')!r} lacks {missing}")
        if not isinstance(s["commercial_ok"], bool):
            raise ValueError(f"{s['id']}: commercial_ok must be true or false")
        if s["id"] in out:
            raise ValueError(f"duplicate source id {s['id']}")
        out[s["id"]] = s
    return out


def source_info(source_id: str) -> dict:
    try:
        return catalogue()[source_id]
    except KeyError:
        raise KeyError(f"{source_id!r} is not in sources.json; add it with its licence first") from None
