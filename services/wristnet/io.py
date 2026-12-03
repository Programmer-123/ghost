"""All of wristnet's file reading and writing: a real session's windows from the repo's own watch alignment, and reports. Owner: aryan.

windows(session) reads the session's hit table (coach/hits.py), the watch clock fit that measure/build.py wrote for
each clip (data/processed/sessions/<session>/sync/<clip stem>.json), and the watch export each fit names. It puts
each contact on the watch's clock exactly as measure/watch.watch_numbers does (contact less the sound delay, through
the fitted clock line) and cuts the window there. Whatever is missing is said in plain words, never guessed.
It never opens data/processed/trials/ and never writes under data/raw/.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT, HitTableError, load_table
from measure.watch import Track, clock_fit_from_sync, sound_delay_s, sync_unc_s
from wristnet.windows import Window, WindowSet, cut

SERVICES = REPO_ROOT / "services"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "frontier" / "wristnet"
SATURDAY = "2026-12-05-data1"  # docs/showcase/SHOWCASE.md: the two court sessions
SUNDAY = "2026-12-06-data2"


class SessionDataError(ValueError):
    """A session whose windows can't be cut; the message says what is missing and where it should be."""


@dataclass
class SessionWindows:
    """A real session's usable windows, the matching hit-table rows, and what was left out."""

    session: str
    label: str  # "MOCK" when the hit table is the mock fixture or a clock fit says MOCK, else "MEASURED"
    windows: WindowSet
    rows: list[dict[str, Any]]  # hit-table rows in the same order as windows.windows
    missing: list[str] = field(default_factory=list)  # plain statements of what was not there


def session_exists(session: str, sessions_dir: Path | None = None) -> bool:
    """True when data/processed/sessions/<session>/hits.parquet is there."""
    base = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    return (base / session / "hits.parquet").is_file()


def find_syncs(session: str, sessions_dir: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    """Clip file name (lower case) -> (sync json path, its contents), as scripts/virtual_watch_check.py reads them."""
    out: dict[str, tuple[Path, dict[str, Any]]] = {}
    for p in sorted((sessions_dir / session / "sync").glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        clip = (data.get("source") or {}).get("clip") if isinstance(data, dict) else None
        if clip:
            out.setdefault(Path(str(clip)).name.lower(), (p, data))
    return out


def resolve_watch(named: str, session: str, raw_dir: Path) -> Path | None:
    """The watch export a clock fit names: as written, from services/ or the repo, or by name in the session's raw folder."""
    p = Path(named)
    candidates = [p] if p.is_absolute() else [SERVICES / p, REPO_ROOT / p, Path.cwd() / p]
    candidates += [raw_dir / session / sub / p.name for sub in ("watch", "phone", "")]
    for c in candidates:
        if c.exists():
            return c
    return None


def windows(session: str, sessions_dir: Path | None = None, raw_dir: Path | None = None,
            rows: list[dict[str, Any]] | None = None) -> SessionWindows:
    """Cut every hit's window for a real session, reusing the repo's watch alignment (see the module docstring)."""
    from wrist.load import LoadError, load_recording

    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)
    raw_dir = RAW_SESSIONS if raw_dir is None else Path(raw_dir)
    if not session:
        raise SessionDataError("name a session: wristnet never falls back to the mock hit table")
    try:
        table = load_table(session, sessions_dir=sessions_dir)
    except HitTableError as exc:
        raise SessionDataError(f"no hit table for session {session}: {exc}. Run measure/build.py on the session "
                               f"first (it writes {sessions_dir / session / 'hits.parquet'}).") from exc
    rows = table.rows if rows is None else rows
    syncs = find_syncs(session, sessions_dir)
    missing: list[str] = []
    if not syncs:
        missing.append(f"no watch clock fits in {sessions_dir / session / 'sync'}: measure/build.py writes one per "
                       "clip when the clip has a watch file")
    recordings: dict[Path, Any] = {}
    kept: list[Window] = []
    kept_rows: list[dict[str, Any]] = []
    left_out: list[dict[str, str]] = []
    label = "MOCK" if table.mock else "MEASURED"
    for row in rows:
        hid, block = str(row.get("hit_id")), str(row.get("block"))
        t_contact = row.get("t_contact_s")
        found = syncs.get(Path(str(row.get("clip"))).name.lower())
        why = None
        if not isinstance(t_contact, (int, float)) or not math.isfinite(float(t_contact)):
            why = "no contact time in the hit table"
        elif found is None:
            why = f"no watch clock fit for clip {row.get('clip')}"
        if why is None and found is not None:
            sync_path, sync = found
            if sync.get("label") == "MOCK":
                label = "MOCK"
            named = (sync.get("source") or {}).get("watch")
            path = resolve_watch(str(named), session, raw_dir) if named else None
            if path is None:
                why = (f"{sync_path.name} names watch file {named!r}, which is not there; put it in "
                       f"{raw_dir / session / 'watch'}") if named else f"{sync_path.name} does not name its watch file"
            else:
                try:
                    if path not in recordings:
                        recordings[path] = load_recording(path, device="auto")
                    rec = recordings[path]
                except (LoadError, OSError, ValueError) as exc:
                    rec, why = None, f"watch file {path.name} unreadable: {exc}"
                if rec is not None and rec.device != "watch":
                    why = f"{path.name} holds the phone's own sensors, not the watch's"
                elif rec is not None:
                    if rec.mock:
                        label = "MOCK"
                    track = Track(rec=rec, fit=clock_fit_from_sync(sync), rots=None, orientation="none", sign=1,
                                  sync=sync)
                    t_hit = float(t_contact) - sound_delay_s(track)  # the moment of contact, as watch_numbers reads
                    tw = float(track.fit.to_watch(t_hit))
                    w = cut(rec.t, rec.gyro, rec.acc, tw, getattr(rec, "gaps", ()), hit_id=hid, block=block,
                            sync_unc_ms=round(1000.0 * sync_unc_s(track, t_hit), 3), label=label)
                    if w.usable:
                        kept.append(w)
                        kept_rows.append(row)
                        continue
                    why = "; ".join(w.reasons) or "window could not be cut"
        left_out.append({"hit": hid, "why": str(why)})
    if rows and not kept:
        missing.append("no hit had a usable watch window: " + "; ".join(sorted({d["why"] for d in left_out})[:3]))
    for w in kept:
        w.label = label
    return SessionWindows(session=session, label=label, windows=WindowSet(session, label, kept, left_out),
                          rows=kept_rows, missing=missing)


def write_report(report: dict[str, Any], path: Path) -> Path:
    """Write a JSON report (the caller passes --json PATH or the default folder, which git ignores)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1, default=_plain) + "\n", encoding="utf-8")
    return path


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


__all__ = ["DEFAULT_OUT", "SATURDAY", "SUNDAY", "SessionDataError", "SessionWindows", "find_syncs", "resolve_watch",
           "session_exists", "windows", "write_report"]
