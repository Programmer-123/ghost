"""All of the discovery package's file reading and writing, in one place. Owner: aryan.

Three kinds of file:
- the registry (a JSONL file and its small head file): read_lines, append_line, write_text;
- reports the commands write under --out or --json: write_json;
- a real session: load_session builds the Day (swing files, watch windows, sound snippets) and its Outcomes
  from the repo's own readers. It runs where the recordings are (the owner's Mac). Sound is cut from the clip
  in memory and is never copied or saved.

Nothing here opens data/processed/trials/, .env or .env.local.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from discovery.errors import DataError


def read_lines(path: Path) -> list[str]:
    """The file's text split at newlines, exactly as stored (the last entry is '' when the file ends in one)."""
    try:
        return Path(path).read_text(encoding="utf-8").split("\n")
    except FileNotFoundError:
        raise DataError(f"{path} does not exist") from None
    except UnicodeDecodeError:
        return ["� not text"]


def file_size(path: Path) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def append_line(path: Path, line: str, durable: bool = True) -> int:
    """Add one line to the end of the file. durable=True waits until it is on disk. Returns the bytes added."""
    data = (line + "\n").encode("utf-8")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as fh:
        fh.write(data)
        if durable:
            fh.flush()
            os.fsync(fh.fileno())
    return len(data)


def write_text(path: Path, text: str, durable: bool = True) -> None:
    """Replace a small file. durable=True does it in one safe step: write a neighbour, sync, rename it over."""
    path = Path(path)
    if not durable:                 # simulations: thousands of small writes, no crash to survive
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        if durable:
            fh.flush()
            os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DataError(f"{path} does not exist") from None
    except ValueError as exc:
        raise DataError(f"{path} is not valid JSON: {exc}") from None


def write_json(path: Path, value: Any) -> None:
    """A report file: pretty JSON, NaN never written (a missing number is null)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    write_text(Path(path), json.dumps(value, indent=2, sort_keys=False, allow_nan=False) + "\n", durable=False)


# ---- a real session ---------------------------------------------------------------------------------

def sessions_dir_default() -> Path:
    from coach.hits import PROCESSED_SESSIONS
    return PROCESSED_SESSIONS


def default_out_dir() -> Path:
    """Where the commands write unless told otherwise: data/processed/frontier/discovery (git-ignored)."""
    from coach.hits import REPO_ROOT
    return REPO_ROOT / "data" / "processed" / "frontier" / "discovery"


def session_exists(session: str, sessions_dir: Path | None = None) -> bool:
    """True when the session has a hit table on this machine."""
    base = sessions_dir_default() if sessions_dir is None else Path(sessions_dir)
    return (base / session / "hits.parquet").is_file()


def check_session(table: Any, role: str) -> None:
    """Refuse days this package must not use: blind-trial tables always, and a held-out day as the discovery
    day. role is "discovery" or "confirmation"."""
    from coach.analysis import read_heldout
    from coach.tools import is_blind_table

    if is_blind_table(table):
        raise DataError(f"{table.session} is a blind-trial session: the discovery loop never reads those")
    if role == "discovery" and read_heldout().holds(table.session):
        raise DataError(f"{table.session} is a held-out day: it may confirm, it may never be the discovery day. "
                        "Run discovery on the day before it")


def _number(value: Any) -> float | None:
    """A finite float, or None (bools and text are not numbers here)."""
    if value is None or isinstance(value, (bool, str, bytes)):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def read_swing(path: Path, t_contact_s: Any, hand: str) -> dict[str, Any] | None:
    """One swing file as the arrays an instrument reads, or None when the file is missing or unusable.

    times are seconds from the moment of contact (the file's own clock is the clip's, which would let an
    instrument tell early hits from late ones). The moment is the file's metadata.t_hit_s when it has one
    (t_contact_s less the sound's travel, written by measure.hit_files), else the time of its contactFrame
    (a file whose contact came from an index), else t_contact_s less the file's sound_travel_s."""
    import numpy as np
    from measure.timing import moment_of_contact
    from physics.skeleton import to_array

    try:
        swing = json.loads(Path(path).read_text(encoding="utf-8"))
        frames = swing["frames"]
        joints = to_array(swing)[:, :33, :]
        times = np.array([float(f["t"]) for f in frames], dtype=float)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
        return None
    if len(times) < 3 or not np.isfinite(times).all():
        return None
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    contact = swing.get("contactFrame")
    contact_ok = isinstance(contact, int) and not isinstance(contact, bool) and 0 <= contact < len(times)
    hit = _number(meta.get("t_hit_s"))
    if hit is None and contact_ok:
        hit = float(times[contact])
    if hit is None and _number(meta.get("sound_travel_s")) is not None:
        hit = moment_of_contact(t_contact_s, swing)
    if hit is None:
        return None
    if not contact_ok:
        contact = int(np.argmin(np.abs(times - hit)))
    side = str(meta.get("hand") or hand).lower()
    return {"times": times - hit, "joints": joints, "contact": int(contact),
            "hand": "left" if side.startswith("l") else "right"}


def sound_delay_s(sync: dict[str, Any]) -> float:
    """The racket sound's travel time the watch clock was fitted with: the sync file's sound_delay_ms in
    seconds, 0 when it has none. The same rule as measure.watch.sound_delay_s."""
    v = _number(sync.get("sound_delay_ms"))
    return 0.0 if v is None else v / 1000.0


def watch_windows(table: Any, rows: list[dict[str, Any]], sessions_dir: Path,
                  half_window_s: float) -> tuple[list[dict[str, Any] | None], str]:
    """The watch samples around each hit, on a clock that is 0 at the moment of contact, or None per hit.

    Uses the session's sync files (data/processed/sessions/<session>/sync/*.json), the measuring code's own
    clock line (measure.watch.clock_fit_from_sync) and the repo's watch reader. The watch is read at the
    hit table's t_contact_s less the sync file's sound delay, exactly as measure.watch.watch_numbers reads it.
    A hit whose window touches a recording gap gets None."""
    import numpy as np
    from measure.watch import clock_fit_from_sync
    from wrist.load import load_recording

    syncs: dict[str, dict[str, Any]] = {}
    for p in sorted((Path(sessions_dir) / table.session / "sync").glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        clip = (data.get("source") or {}).get("clip") if isinstance(data, dict) else None
        if clip:
            syncs.setdefault(Path(str(clip)).name.lower(), data)
    out: list[dict[str, Any] | None] = [None] * len(rows)
    if not syncs:
        return out, "no watch windows: this session has no sync files on this machine"
    recordings: dict[str, Any] = {}
    for i, row in enumerate(rows):
        sync = syncs.get(Path(str(row.get("clip"))).name.lower())
        source = ((sync or {}).get("source") or {}).get("watch")
        heard = _number(row.get("t_contact_s"))
        if sync is None or not source or heard is None:
            continue
        try:
            if source not in recordings:
                recordings[source] = load_recording(source)
            rec = recordings[source]
            centre = float(clock_fit_from_sync(sync).to_watch(heard - sound_delay_s(sync)))
        except (OSError, ValueError, TypeError, KeyError):
            recordings.setdefault(source, None)
            continue
        if rec is None or rec.gap_overlapping(centre - half_window_s, centre + half_window_s):
            continue
        keep = (rec.t >= centre - half_window_s) & (rec.t <= centre + half_window_s)
        if keep.sum() < 10:
            continue
        out[i] = {"t": np.asarray(rec.t[keep], float) - centre, "gyro": np.asarray(rec.gyro[keep], float),
                  "acc": np.asarray(rec.acc[keep], float),
                  "quat": None if rec.quat is None else np.asarray(rec.quat[keep], float)}
    found = sum(w is not None for w in out)
    return out, f"watch windows for {found} of {len(rows)} hits"


def sound_snippets(table: Any, rows: list[dict[str, Any]], raw_dir: Path, before_s: float,
                   after_s: float) -> tuple[list[dict[str, Any] | None], str]:
    """The sound of each hit, from `before_s` before the racket hit to `after_s` after it, or None per hit.

    Cut in memory from the clip's own sound (acoustic.audio.load_audio) at the hit table's t_contact_s, which
    is when the racket's sound is heard on the clip. One clip is read at a time and dropped again; nothing is
    copied or saved. A hit whose clip is missing, or that load_audio refuses, gets None; the note counts the
    clips read, refused (with load_audio's reason) and missing, separately."""
    import numpy as np
    from acoustic.audio import load_audio

    out: list[dict[str, Any] | None] = [None] * len(rows)
    folder = Path(raw_dir) / table.session / "phone"
    by_clip: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        if row.get("clip"):
            by_clip.setdefault(str(row["clip"]), []).append(i)
    missing: list[str] = []
    refused: list[str] = []
    for clip, members in by_clip.items():
        path = folder / Path(clip).name
        if not path.is_file():
            missing.append(Path(clip).name)
            continue
        try:
            audio = load_audio(path)
        except (OSError, ValueError, RuntimeError) as exc:
            refused.append(f"{Path(clip).name}: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        rate = float(audio.rate)
        lead, length = int(round(before_s * rate)), int(round((before_s + after_s) * rate))
        for i in members:
            try:
                start = int(round(float(rows[i]["t_contact_s"]) * rate)) - lead
            except (TypeError, ValueError):
                continue
            if start < 0 or start + length > len(audio.samples):
                continue
            out[i] = {"rate_hz": rate, "samples": np.array(audio.samples[start:start + length], dtype=float),
                      "hit_index": lead}
        del audio
    found = sum(s is not None for s in out)
    clips = len(by_clip)
    note = (f"sound for {found} of {len(rows)} hits; clips: {clips - len(missing) - len(refused)} of {clips} read, "
            f"{len(refused)} refused by load_audio, {len(missing)} not on this machine (looked in {folder})")
    if refused:
        note += "; refused: " + "; ".join(refused[:3]) + ("; ..." if len(refused) > 3 else "")
    return out, note


def day_from_table(table: Any, sessions_dir: Path | None = None, raw_dir: Path | None = None,
                   with_sound: bool = True) -> tuple[Any, Any]:
    """(Day, Outcomes) from a loaded hit table: the clean drives that have all nine features and a swing file.

    A hit does not need an outcome to be in the Day (the tools describe every hit); the gate later uses the
    hits whose outcome is a number. The label is MOCK for a made-up table and PREDICTED otherwise: an
    instrument's value is Claude's code applied to a pose estimate, so it is never called MEASURED."""
    import numpy as np
    from coach.hits import RAW_SESSIONS, finite
    from discovery.day import SOUND_AFTER_S, SOUND_BEFORE_S, WATCH_HALF_WINDOW_S, Day, Outcomes
    from measure.hit_files import swing_path
    from model.data import FEATURES, OUTCOMES, select_rows

    base = sessions_dir_default() if sessions_dir is None else Path(sessions_dir)
    raw = RAW_SESSIONS if raw_dir is None else Path(raw_dir)
    usable, counts = select_rows(table.rows, FEATURES, outcomes=(), require_clean=True, leave_out=False)  # all nine
    hand = str(getattr(getattr(table, "geometry", None), "hand", "right") or "right")
    rows, swings = [], []
    for row in usable:
        swing = read_swing(swing_path(table.session, str(row["hit_id"]), base), row.get("t_contact_s"), hand)
        if swing is not None:
            rows.append(row)
            swings.append(swing)
    notes = [f"{len(rows)} of {counts['rows']} rows are clean drives with all nine features and a swing file"]
    if len(rows) < 30:
        raise DataError(f"{table.session} has only {len(rows)} usable hits (clean drives with all nine features "
                        f"and a swing file under {base / table.session / 'swings'}): the gate needs at least 30")
    watch, note = watch_windows(table, rows, base, WATCH_HALF_WINDOW_S)
    notes.append(note)
    if with_sound:
        sound, note = sound_snippets(table, rows, raw, SOUND_BEFORE_S, SOUND_AFTER_S)
        notes.append(note)
    else:
        sound = [None] * len(rows)
    features = np.array([[float(row[f]) for f in FEATURES] for row in rows], dtype=float)
    values = np.array([[np.nan if finite(row.get(c)) is None else float(row[c]) for c in OUTCOMES] for row in rows],
                      dtype=float)
    day = Day(session=table.session, label="MOCK" if table.mock else "PREDICTED",
              hit_ids=[str(row["hit_id"]) for row in rows], blocks=[str(row.get("block")) for row in rows],
              features=features, feature_names=tuple(FEATURES), arrays=(swings, watch, sound), notes=notes)
    return day, Outcomes(names=tuple(OUTCOMES), values=values)


def load_session(session: str, role: str, sessions_dir: Path | None = None, raw_dir: Path | None = None,
                 player: str | None = None, with_sound: bool = True) -> tuple[Any, Any]:
    """Load a real session as (Day, Outcomes) after checking it may play this role (see check_session)."""
    from coach.hits import HitTableError, load_table

    if not session_exists(session, sessions_dir):
        raise DataError(f"there is no session {session} on this machine: no hits.parquet under "
                        f"{(sessions_dir_default() if sessions_dir is None else Path(sessions_dir)) / session}")
    try:
        table = load_table(session, sessions_dir=sessions_dir, player=player)
    except HitTableError as exc:
        raise DataError(f"the hit table of {session} could not be read: {exc}") from None
    check_session(table, role)
    return day_from_table(table, sessions_dir, raw_dir, with_sound)
