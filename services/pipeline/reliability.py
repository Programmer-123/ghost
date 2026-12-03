"""The reliability log for claim C6: one line per uploaded clip, success or failure. Owner: aryan.

    log_path()          where the log is: GHOST_RELIABILITY_LOG, else data/processed/reliability.jsonl
    line(...)           the line for one clip (the fields are below)
    append(entry)       add the line to the log: one write, flushed to disk before the reply goes out

Every clip the phone sends to PUT /capture (pipeline/capture_route.py) gets exactly one line, whether it
gave hit rows or stopped at some stage. Nothing is ever removed from the log, and nothing here reads it
back: scripts/reliability_count.py does that, and writes `c6` into docs/showcase/results.json.

A line's fields:

    schema           "ghost-reliability/2" (3 Dec 2026: adds the per-hit numbers and hits played; a /1 line,
                     written before, can't show them, so reliability_count.py leaves it out of C6)
    at_utc           when the reply went out (laptop clock, ISO 8601)
    source           "capture" (the live upload route)
    session, clip    the session folder's name and the clip's file name (None when not known yet)
    block            the clip's block (its sidecar's, else session.yaml's or its GhostCapture name's), so
                     session.yaml's `played:` can be matched to it when C6 is counted
    complete         true only when no stage failed: every stage ran, the clip gave hit rows, every row has
                     its numbers (measure/coverage.py), and its row count equals the hits played when a count
                     was given. With no count it is complete as far as the route can tell (played_checked false)
    numbers_complete true when everything but the hits-played check passed (the one check whose input can
                     come after the upload), so reliability_count.py can check the count again when it counts
    stage_failed     None, or the first stage that failed, one of STAGES
    reason           None, or why that stage failed, in the same words every time (the part before any
                     ':' can be counted)
    hits             hit rows the clip gave (0 when it stopped before measuring)
    body_measured    hits whose body numbers came out (pose ran and found the player)
    played           the hits a person says were played in the clip, or None
    played_source    "upload" (the `played` query parameter), "session.yaml" (its `played:` entry at upload
                     time), or None
    played_checked   true when the row count was checked against a count
    rows_match_played  true or false when it was, None when not
    coverage         the clip's per-hit numbers (measure/coverage.py small_coverage): rows, rows_complete,
                     watch_required, wall_points, missing (hits missing each group: contact, wall, watch,
                     body) and missing_hits (their hit numbers). None when the clip stopped before measuring
    seconds          from the first byte of the clip to the reply, on the laptop
    since_stop_s     from the moment the phone stopped recording (the sidecar's clock: first sound
                     sample plus the recording's length) to the reply. It compares the phone's clock
                     with the laptop's, so it is only as good as their agreement (both set by the network)
    stages           seconds per stage: upload, media, sound, watch, pose, other
    fps_real, frames_source   the clip's real frame rate and where its frame times came from
    sidecar_app      the sidecar's "app" (GhostCapture writes "GhostCapture")
    label            "MEASURED", or "MOCK" when the session or its watch data is MOCK
    real             true only for a real session clip: an upload that passed the token check, real (not MOCK)
                     data, and a GhostCapture sidecar, or, when the clip failed before any sidecar could be read,
                     a GhostCapture file name (GC_...). reliability_count.py counts only these lines
    not_real         why a line isn't real (empty when it is)
    warnings         things worth knowing that didn't stop the clip (the sidecar's own check, for example)
"""

from __future__ import annotations

import json
import math
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "ghost-reliability/2"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG = REPO_ROOT / "data" / "processed" / "reliability.jsonl"
# In the order a clip meets them. "wall" is a hit with no wall numbers (measure/coverage.py). "measure" is an
# error measure didn't expect (a bug, never a clip problem).
STAGES = ("upload", "sidecar", "session", "frames", "sound", "hits", "wall", "watch", "pose", "measure")
TIMED = ("upload", "media", "sound", "watch", "pose", "other")
GHOSTCAPTURE_APP = "GhostCapture"
PLAYED_SOURCES = (None, "upload", "session.yaml")
_LOCK = threading.Lock()


def log_path() -> Path:
    return Path(os.environ.get("GHOST_RELIABILITY_LOG") or DEFAULT_LOG)


def is_ghostcapture_name(clip: str | None) -> bool:
    """True for a file GhostCapture named: GC_<time>_<block> (apps/GhostCapture, measure/session.py)."""
    return bool(clip) and Path(str(clip)).name.startswith("GC_")


def _round(value: Any, places: int = 3) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return round(float(value), places)


def line(*, clip: str | None, session: str | None, stage_failed: str | None = None, reason: str | None = None,
         hits: int = 0, body_measured: int = 0, seconds: float | None = None, since_stop_s: float | None = None,
         stages: dict[str, float] | None = None, fps_real: float | None = None, frames_source: str | None = None,
         sidecar_app: str | None = None, mock: bool = False, authenticated: bool = True,
         warnings: list[str] | None = None, block: str | None = None, played: int | None = None,
         played_source: str | None = None, rows_match_played: bool | None = None,
         numbers_complete: bool | None = None, coverage: dict[str, Any] | None = None) -> dict[str, Any]:
    """The log line for one clip. stage_failed None means the clip is complete. numbers_complete defaults to
    complete; pass True for a clip that failed only the hits-played check."""
    if stage_failed is not None and stage_failed not in STAGES:
        raise ValueError(f"unknown stage {stage_failed!r}: one of {', '.join(STAGES)}")
    if stage_failed is not None and not reason:
        raise ValueError("a failed stage needs a reason")
    if played is not None and (isinstance(played, bool) or not isinstance(played, int)):
        raise ValueError(f"played must be a whole number of hits, not {played!r}")
    if played_source not in PLAYED_SOURCES:
        raise ValueError(f"unknown played_source {played_source!r}: one of {PLAYED_SOURCES}")
    not_real = []
    if not authenticated:
        not_real.append("the upload token was refused, so this can't be told apart from a stranger's request")
    if sidecar_app is None:
        # It failed before a sidecar could be read (none sent, a broken one, a clip sent twice). It still counts
        # when GhostCapture named it, so a real clip's early failure is never left out of C6.
        if not is_ghostcapture_name(clip):
            not_real.append("no sidecar and not a GhostCapture file name (GC_...)")
    elif sidecar_app != GHOSTCAPTURE_APP:
        not_real.append(f"the sidecar was written by {sidecar_app!r}, not GhostCapture")
    if mock:
        not_real.append("MOCK data")
    return {
        "schema": SCHEMA,
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "source": "capture",
        "session": session,
        "clip": clip,
        "block": block,
        "complete": stage_failed is None,
        "numbers_complete": (stage_failed is None) if numbers_complete is None else bool(numbers_complete),
        "stage_failed": stage_failed,
        "reason": reason if stage_failed is not None else None,
        "hits": int(hits),
        "body_measured": int(body_measured),
        "played": played,
        "played_source": played_source,
        "played_checked": played is not None,
        "rows_match_played": None if played is None else rows_match_played,
        "coverage": coverage,
        "seconds": _round(seconds),
        "since_stop_s": _round(since_stop_s),
        "stages": {k: _round(v) for k, v in (stages or {}).items()},
        "fps_real": _round(fps_real),
        "frames_source": frames_source,
        "sidecar_app": sidecar_app,
        "label": "MOCK" if mock else "MEASURED",
        "real": not not_real,
        "not_real": not_real,
        "warnings": list(warnings or []),
    }


def append(entry: dict[str, Any], path: Path | None = None) -> Path:
    """Append one line to the log (made with its folder when missing), flushed and synced to disk."""
    path = log_path() if path is None else Path(path)
    text = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    if "\n" in text:
        raise ValueError("a log line must be one line")
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(text + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    return path
