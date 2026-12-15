"""map-hash-v1: which wall or floor map a calibration was made with, checked against the session now. Owner: aryan.

A calibration measured on court holds only for the map it was measured with. bounce.courttest (optionally, since
15 Dec 2026) and mapclick.walltest (always) write "map_hash": {"of": "floor_px" or "wall_px", "spot", "sha256"}, the
hash of that spot's pilot_eye.yaml block (frontier-specs/wall-calibration-v1.md, "map-hash-v1"): every two-number
click and line click as 3-decimal text, provenance left out, as sorted compact JSON, sha256. shotq works out the same
hash from the session's pilot_eye.yaml as it is now and refuses a calibration whose hash differs. Neither package is
imported: the rule is the contract's, and each package's tests check the contract's test vector.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

OF = ("wall_px", "floor_px")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MapHashError(ValueError):
    """A map_hash that is not map-hash-v1's shape."""


def _pair_text(v: Any) -> list[str] | None:
    def num(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(num(x) for x in v):
        return [f"{float(v[0]):.3f}", f"{float(v[1]):.3f}"]
    return None


def digest(block: Any, of: str) -> str | None:
    """The sha256 of one spot's block by map-hash-v1, or None without a block."""
    if not isinstance(block, dict):
        return None
    points: dict[str, list[str]] = {}
    lines: dict[str, list[list[str]]] = {}
    for k, v in block.items():
        if str(k) == "lines" and isinstance(v, dict):
            for name, qs in v.items():
                got = [q for q in (_pair_text(x) for x in qs) if q is not None] if isinstance(qs, (list, tuple)) else []
                if got:
                    lines[str(name)] = got
            continue
        q = _pair_text(v)
        if q is not None:
            points[str(k)] = q
    text = json.dumps({"of": of, "points": points, "lines": lines}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def block_for(eye: dict[str, Any], of: str, spot: str) -> Any:
    """The spot's block of pilot_eye.yaml's wall_px or floor_px, found as measure finds it (key stripped, upper)."""
    blocks = eye.get(of) if isinstance(eye.get(of), dict) else {}
    return {str(k).strip().upper(): v for k, v in blocks.items()}.get(str(spot).strip().upper())


def parse(value: Any, of: str) -> dict[str, str]:
    """A map_hash field checked for its shape (MapHashError in plain words otherwise)."""
    if (not isinstance(value, dict) or set(value) != {"of", "spot", "sha256"} or value.get("of") != of
            or not isinstance(value.get("spot"), str) or not value["spot"].strip()
            or not isinstance(value.get("sha256"), str) or not HEX64.match(value["sha256"])):
        raise MapHashError(f"map_hash is {value!r}; it must be {{\"of\": \"{of}\", \"spot\": <phone spot>, "
                           "\"sha256\": <64 lower-case hex digits>}} (map-hash-v1)")
    return {"of": of, "spot": value["spot"].strip().upper(), "sha256": value["sha256"]}


def mismatch(stored: dict[str, str], eye: dict[str, Any]) -> str:
    """'' when the session's pilot_eye.yaml block now has the stored hash, else why not in plain words."""
    of, spot = stored["of"], stored["spot"]
    now = digest(block_for(eye, of, spot), of)
    if now is None:
        return (f"it was made with pilot_eye.yaml {of} spot {spot}, which the session no longer has: the map it "
                "measured is gone, so its scales say nothing about this session's numbers")
    if now != stored["sha256"]:
        return (f"it was made with a different {of} spot {spot} than the session's pilot_eye.yaml holds now (map_hash "
                f"{stored['sha256'][:12]}..., now {now[:12]}...): the map changed after the court test, so rerun the "
                "court test on the session as it is now")
    return ""
