"""One court session's inputs: session.yaml, the phone clips with their sidecars, and the watch files. Owner: aryan.

    load_session(folder)    the Session: its geometry, its player and one Take per clip, in time order

A session folder is data/raw/sessions/<date>-<role>/ (docs/showcase/SHOWCASE.md, "Data layout"):

    session.yaml            court facts (services/acoustic/geometry.py) and the keys below
    phone/                  the clips (.mov, .mp4, .m4v, or a .wav with sound only) and their .json sidecars
    watch/                  watch files

Its name follows the rule in measure/session_name.py, such as 2026-12-05-data1. An older folder named
otherwise is still read: Session.name_warning says what is wrong with the name, and measure.build prints it
and keeps it in summary.json's `warnings`.

session.yaml keys read here, beyond the ones acoustic/geometry.py reads (all optional):

    player: player1             # the session player's short id, never a name (default player1)
    players:                    # another player's id for one block or clip (a reference player's REF blocks)
      REF-L1: ref2
    blocks:                     # the block of a clip that has no GhostCapture sidecar
      IMG_0412: A1
    player_height_m: 1.78       # tape-measured standing height: sets the skeleton's size (scale_source height)
    phone: {spot: A, ...}       # cam_spot: A back wall centre, B back corner on the hitting side
    warmup_end: "10:42"         # when the warm-up ended, local time on the session's date (or a full ISO
                                # time); without it, the end of the last clip in a block named warmup

A clip's block is its GhostCapture sidecar's `block`, else its `blocks:` entry, else the block at the end
of a GhostCapture name (GC_<time>_<block>), else the clip's own name. A name in `feeds:`, `hands:` and
`players:` matches a block, or a clip by its file name with or without the extension, or the block at
the end of a GhostCapture name, as acoustic.geometry.feed_type does.

A clip's watch files are the folder its sidecar names (watch.motion_folder), else <clip>_watch, as a
folder or as the .zip the phone's Share button makes, in phone/ or watch/. When watch/ holds exactly one
watch export and no clip has its own, every clip uses that one (one long recording from another app);
the clock fit then finds each clip inside it. The exception is a clip whose clock time is more than
CLOCK_SLACK_S away from anything the export recorded (a morning clip and an evening export): the fit
could only match knocks there by chance, so that clip gets no watch file, and Take.watch_source says
how far apart they were.

When watch/ has files but none of them is a motion export, or is empty, Take.watch_source says so,
so "no watch file" never hides a Sensor Logger export the code could not read (python -m
wrist.watch_export on the file says why).

Sensor Logger exports go in watch/ as they come, folder or .zip, under the names Sensor Logger gives them
(2026-12-03_10-15-00.zip). An export counts when it has the Apple Watch's WristMotion.csv or a phone's
Accelerometer.csv and Gyroscope.csv (a phone strapped to the forearm). With several exports (one per
block), each clip without its own uses the export recorded over it: the one whose first and last
samples' clock times overlap the clip most. The clip's clock time is its sidecar's first sound sample,
else the file's creation time; a clip with neither, or that no export overlaps, gets no watch file, and
Take.watch_source says why.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from acoustic.geometry import Geometry, load_geometry
from coach.hit_table import DEFAULT_PLAYER_ID, FEED_VALUES
from measure.session_name import warning as name_warning

CLIP_SUFFIXES = (".mov", ".mp4", ".m4v", ".wav")
WARMUP_BLOCKS = ("warmup", "warm-up", "warm up", "warm_up")
LOCAL_TZ = ZoneInfo("Europe/London")  # the court's time zone, for warmup_end given as a clock time
CAM_SPOTS = ("A", "B")
PLAYER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CLOCK_SLACK_S = 5.0  # a clip's and an export's clock times can each be a second or two out (creation time is to the second)


class SessionError(ValueError):
    """A session folder measure.build can't read: no session.yaml, no clips, a bad value."""


@dataclass
class Take:
    """One clip and what belongs with it."""

    clip: Path
    sidecar: dict[str, Any] | None
    block: str
    block_source: str
    watch: Path | None
    watch_source: str
    feed: str | None = None
    hand: str = "right"
    player_id: str = DEFAULT_PLAYER_ID

    @property
    def name(self) -> str:
        return self.clip.name


@dataclass
class Session:
    name: str
    folder: Path
    geo: Geometry
    raw: dict[str, Any]
    takes: list[Take] = field(default_factory=list)
    player: str = DEFAULT_PLAYER_ID
    player_height_m: float | None = None
    cam_spot: str | None = None
    warmup_end_utc_s: float | None = None
    warmup_end_basis: str = "not known"
    name_warning: str | None = None  # the folder's name breaks measure/session_name.py's rule: what and the fix


def _lookup(raw: dict[str, Any], key: str, block: str | None, clip: Path) -> Any | None:
    """A `key:` map entry for this block or clip (see the module doc), or None."""
    per = raw.get(key) or {}
    if not isinstance(per, dict):
        raise SessionError(f"session.yaml: {key} must map a block or clip name to a value")
    if block:
        for k, v in per.items():
            if str(k).strip().lower() == block.strip().lower():
                return v
    stem = clip.stem.lower()
    for k, v in per.items():
        if Path(str(k)).stem.lower() == stem:
            return v
    for k, v in per.items():
        if stem.endswith("_" + str(k).strip().lower()):
            return v
    return None


def _player_id(value: Any, where: str) -> str:
    pid = str(value).strip()
    if not PLAYER_ID_RE.match(pid):
        raise SessionError(f"session.yaml: {where} must be a short id (letters, digits, - or _), not {value!r}")
    return pid


def _feed(raw: dict[str, Any], block: str, clip: Path) -> str | None:
    value = _lookup(raw, "feeds", block, clip)
    where = "feeds"
    if value is None:
        value, where = raw.get("feed"), "feed"
    if value is None:
        return None
    feed = str(value).strip().lower()
    if feed not in FEED_VALUES:
        raise SessionError(f"session.yaml: {where} must be one of {', '.join(FEED_VALUES)}, not {value!r}")
    return feed


def _gc_block(stem: str) -> str | None:
    """The block at the end of a GhostCapture name, GC_<time>_<block>, or None."""
    parts = stem.split("_", 2)
    if len(parts) == 3 and parts[0] == "GC" and parts[2]:
        return parts[2]
    return None


def _block(raw: dict[str, Any], clip: Path, sidecar: dict[str, Any] | None) -> tuple[str, str]:
    if sidecar is not None and str(sidecar.get("block") or "").strip():
        return str(sidecar["block"]).strip(), "GhostCapture sidecar"
    given = _lookup(raw, "blocks", None, clip)
    if given is not None and str(given).strip():
        return str(given).strip(), "session.yaml blocks"
    gc = _gc_block(clip.stem)
    if gc:
        return gc, "GhostCapture file name"
    return clip.stem, "the clip's name (no block given)"


def _read_sidecar(clip: Path) -> dict[str, Any] | None:
    from capture.sidecar import SCHEMA

    path = clip.with_suffix(".json")
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionError(f"{path.name}: not a readable JSON sidecar ({exc})") from exc
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    return data


def _is_watch_export(path: Path) -> bool:
    """A Sensor Logger style motion export: the watch's layout, or a phone's (wrist.watch_export.sensor_layout)."""
    from wrist.watch_export import sensor_layout

    try:
        return bool(sensor_layout(path))
    except Exception:  # noqa: BLE001 - anything unreadable is simply not a watch export
        return False


def _export_span(path: Path) -> tuple[float, float] | None:
    from wrist.watch_export import export_span_unix_s

    try:
        return export_span_unix_s(path)
    except Exception:  # noqa: BLE001 - an export whose times can't be read is matched to nothing
        return None


def _clip_span(clip: Path, sidecar: dict[str, Any] | None) -> tuple[float, float] | None:
    """(start, end) Unix seconds of the clip: the sidecar's first sound sample, else the file's creation time."""
    from sync.run import media_info, phone_start_unix_s

    info = media_info(clip)
    start, _ = phone_start_unix_s(clip, info)
    if start is None:
        return None
    rec = (sidecar or {}).get("recording") or {}
    duration = rec.get("duration_s") if isinstance(rec.get("duration_s"), (int, float)) else info.get("duration_s")
    return start, start + float(duration or 0.0)


def _apart_s(clip: tuple[float, float], span: tuple[float, float]) -> float:
    """Seconds between a clip and an export's recording, 0 when they overlap. A clip of unknown length
    (start == end) is apart only when it started after the export ended."""
    if clip[1] == clip[0]:
        return max(0.0, clip[0] - span[1])
    return max(0.0, span[0] - clip[1], clip[0] - span[1])


def _how_far(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 60:.0f} min" if seconds >= 60 else f"{seconds:.0f} s"


def _one_export(takes: list[Take], export: Path) -> None:
    """Every clip uses the session's one export, unless the clock times say it wasn't recording then."""
    span = _export_span(export)
    for t in takes:
        clip = _clip_span(t.clip, t.sidecar) if span is not None else None
        apart = _apart_s(clip, span) if clip is not None else 0.0
        if apart > CLOCK_SLACK_S:
            t.watch_source = (f"none: the session's one watch export was recording {_how_far(apart)} away from "
                              f"this clip's clock time")
        else:
            t.watch, t.watch_source = export, "the session's one watch export"


def _match_by_time(takes: list[Take], exports: list[Path]) -> None:
    """Give each take without a watch file the export recorded over it (see the module docstring)."""
    spans = {e: _export_span(e) for e in exports}
    for t in takes:
        if t.watch is not None:
            continue
        clip = _clip_span(t.clip, t.sidecar)
        if clip is None:
            t.watch_source = "none: no clock time for this clip to pick a watch export by"
            continue
        best, best_overlap = None, 0.0
        for e, span in spans.items():
            if span is None:
                continue
            overlap = min(clip[1], span[1]) - max(clip[0], span[0])
            if clip[1] == clip[0]:  # length unknown: the export must cover the start
                overlap = 1.0 if span[0] <= clip[0] <= span[1] else 0.0
            if overlap > best_overlap:
                best, best_overlap = e, overlap
        if best is None:
            t.watch_source = "none: no watch export was recording at this clip's clock time"
        else:
            t.watch, t.watch_source = best, "the watch export recorded over this clip (clock times)"


def _watch_for(clip: Path, sidecar: dict[str, Any] | None, dirs: list[Path]) -> Path | None:
    w = (sidecar or {}).get("watch")
    named = w.get("motion_folder") if isinstance(w, dict) else None
    names = ([named] if isinstance(named, str) and named and Path(named).name == named else []) + [f"{clip.stem}_watch"]
    for d in dirs:
        for n in names:
            if (d / n).is_dir():
                return d / n
            if (d / f"{n}.zip").is_file():
                return d / f"{n}.zip"
    return None


def _clips(phone: Path) -> list[Path]:
    return sorted(p for p in phone.iterdir()
                  if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES and not p.name.startswith("."))


def _start_key(clip: Path, sidecar: dict[str, Any] | None) -> tuple[float, str]:
    """Sort key: the first sound sample's clock time when the sidecar has it, else the name order."""
    from capture.sidecar import first_audio_utc_ms

    ms = first_audio_utc_ms(sidecar) if sidecar is not None else None
    return (float(ms) / 1000.0 if ms is not None else float("inf"), clip.name)


def _warmup_end(raw: dict[str, Any], name: str) -> tuple[float | None, str]:
    value = raw.get("warmup_end")
    if value is None:
        return None, "not given"
    text = str(value).strip()
    try:
        if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", text):
            day = date.fromisoformat(name[:10])
            clock = time.fromisoformat(text if text.count(":") == 2 else text + ":00")
            when = datetime.combine(day, clock, tzinfo=LOCAL_TZ)
        else:
            when = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if when.tzinfo is None:
                when = when.replace(tzinfo=LOCAL_TZ)
    except ValueError as exc:
        raise SessionError(f"session.yaml: warmup_end must be a clock time such as 10:42 (on the session's date, "
                           f"from a folder named YYYY-MM-DD-...) or an ISO time, not {value!r}") from exc
    return when.astimezone(timezone.utc).timestamp(), f"session.yaml warmup_end {text}"


def load_session(folder: str | Path) -> Session:
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise SessionError(f"{folder}: no such session folder")
    yaml_path = folder / "session.yaml"
    if not yaml_path.is_file():
        raise SessionError(f"no session.yaml in {folder}: write the court facts first (docs/showcase/SHOWCASE.md)")
    try:
        geo = load_geometry(yaml_path)
    except ValueError as exc:
        raise SessionError(f"{yaml_path}: {exc}") from exc
    raw = geo.raw
    phone = folder / "phone" if (folder / "phone").is_dir() else folder
    watch_dir = folder / "watch"
    dirs = [phone] + ([watch_dir] if watch_dir.is_dir() else [])
    clips = _clips(phone)
    if not clips:
        raise SessionError(f"no clips in {phone} (.mov, .mp4, .m4v or .wav)")

    player = _player_id(raw.get("player") or DEFAULT_PLAYER_ID, "player")
    height = raw.get("player_height_m")
    if height is not None:
        try:
            height = float(height)
        except (TypeError, ValueError) as exc:
            raise SessionError(f"session.yaml: player_height_m must be a number of metres, not {height!r}") from exc
        if not 1.0 <= height <= 2.3:
            raise SessionError(f"session.yaml: player_height_m {height} m is not a person's height")
    spot = (raw.get("phone") or {}).get("spot")
    if spot is not None:
        spot = str(spot).strip().upper()
        if spot not in CAM_SPOTS:
            raise SessionError(f"session.yaml: phone.spot must be A (back wall centre) or B (back corner), not {spot!r}")

    from reference.hands import hand_for

    takes: list[Take] = []
    for clip in clips:
        sidecar = _read_sidecar(clip)
        block, block_source = _block(raw, clip, sidecar)
        watch = _watch_for(clip, sidecar, dirs)
        hand = hand_for(geo, block, clip)
        pid = _lookup(raw, "players", block, clip)
        takes.append(Take(
            clip=clip, sidecar=sidecar, block=block, block_source=block_source,
            watch=watch, watch_source="beside the clip" if watch is not None else "none",
            feed=_feed(raw, block, clip), hand=hand,
            player_id=_player_id(pid, "players") if pid is not None else player,
        ))
    takes.sort(key=lambda t: _start_key(t.clip, t.sidecar))

    if watch_dir.is_dir() and any(t.watch is None for t in takes):
        own = {t.watch.resolve() for t in takes if t.watch is not None}
        entries = [p for p in sorted(watch_dir.iterdir()) if not p.name.startswith(".") and p.resolve() not in own]
        exports = [p for p in entries if _is_watch_export(p)]
        if len(exports) == 1 and not own:
            _one_export(takes, exports[0])
        elif exports:
            _match_by_time(takes, exports)
        else:
            names = ", ".join(p.name for p in entries[:3]) + (", ..." if len(entries) > 3 else "")
            why = ("none: watch/ is empty" if not entries and not own else
                   "none: watch/ has no export for this clip" if not entries else
                   f"none: nothing in watch/ is a motion export ({names}), check it with python -m wrist.watch_export")
            for t in takes:
                if t.watch is None:
                    t.watch_source = why

    end, basis = _warmup_end(raw, folder.name)
    return Session(name=folder.name, folder=folder, geo=geo, raw=raw, takes=takes, player=player,
                   player_height_m=height, cam_spot=spot, warmup_end_utc_s=end, warmup_end_basis=basis,
                   name_warning=name_warning(folder.name))


def is_warmup(block: str) -> bool:
    return block.strip().lower() in WARMUP_BLOCKS
