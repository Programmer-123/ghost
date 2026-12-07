"""Every file the fusion package reads is read here: swing files, pose files and the watch. Owner: aryan.

    load_swing_json(path or dict)          a swing file (measure/hit_files.py's contract) as arrays
    load_watch_window(session, hit_row)    the watch's gyro around one hit, on the swing file's clock, or None
    load_session_hits(session)             a session's hit rows that have a swing file
    load_pro_windows(folder, count)        swing windows cut from the professional pose files

Nothing here writes. The watch reader is an ADAPTER (marked below): it is the one place that knows where a
session keeps its watch recording and its clock fit, and it was written before any court session with a watch
existed, from the measuring code and its tests alone.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from fusion.config import MEASURED, MOCK, N_LANDMARKS, FusionError, WatchWindow, nominal_mounting

Y_UP = np.array([-1.0, -1.0, 1.0])  # MediaPipe's world axes (y down) to the swing file's (y up): half a turn about z
WINDOW_S = (-0.6, 0.4)  # the frames kept around a professional swing's peak, as a swing file keeps them
WATCH_MARGIN_S = 0.1  # gyro kept this far beyond the swing's first and last frame


@dataclass(frozen=True)
class SwingArrays:
    """One swing file as arrays."""

    times: np.ndarray  # (K,) frame times, s
    joints: np.ndarray  # (K, 33, 3) m, hip-centred, y up, z depth; NaN where the joint is missing
    visibility: np.ndarray | None  # (K, 33) the pose model's confidence, when every frame has it
    hand: str | None  # "R" or "L" when the file says
    t_contact: float | None  # the moment of contact on the frames' clock
    full_rate: tuple[int, int] | None  # the first and last frame of the full-rate stretch, when the file says
    swing: dict[str, Any]  # the file itself, for FusionResult.to_swing_json
    label: str  # MEASURED, or MOCK when the file says it is made up
    source: str


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _hand(value: Any) -> str | None:
    text = str(value).strip().lower() if value is not None else ""
    return {"r": "R", "right": "R", "l": "L", "left": "L"}.get(text)


def load_swing_json(source: str | Path | Mapping[str, Any]) -> SwingArrays:
    """A swing file, or the dict it holds, as arrays. A joint written [0, 0, 0] is missing (NaN here)."""
    if isinstance(source, Mapping):
        swing, name = dict(source), str(source.get("id", "swing dict"))
    else:
        path = Path(source)
        try:
            swing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise FusionError(f"{path}: cannot read this swing file ({err})") from err
        name = str(path)
    frames = swing.get("frames") if isinstance(swing, dict) else None
    if not isinstance(frames, list) or len(frames) < 4:
        raise FusionError(f"{name}: a swing needs a list of at least 4 frames")
    try:
        joints = np.array([f["joints"] for f in frames], dtype=float)
    except (KeyError, TypeError, ValueError) as err:
        raise FusionError(f"{name}: every frame needs 33 joints of 3 numbers ({err})") from err
    if joints.ndim != 3 or joints.shape[1] < N_LANDMARKS or joints.shape[2] != 3:
        raise FusionError(f"{name}: joints have shape {joints.shape}, not (frames, 33, 3)")
    joints = joints[:, :N_LANDMARKS].copy()
    joints[np.all(joints == 0.0, axis=2) | ~np.isfinite(joints).all(axis=2)] = np.nan
    stamps = [_finite(f.get("t")) for f in frames]
    fps = _finite(swing.get("fpsReal")) or _finite(swing.get("fps"))
    if all(s is not None for s in stamps):
        times = np.array(stamps, dtype=float)
    elif fps:
        times = np.arange(len(frames)) / fps
    else:
        raise FusionError(f"{name}: frames have no time t and the file has no fps")
    if np.any(np.diff(times) <= 0):
        raise FusionError(f"{name}: frame times must increase")
    vis = None
    if all(isinstance(f.get("visibility"), list) and len(f["visibility"]) >= N_LANDMARKS for f in frames):
        vis = np.array([f["visibility"][:N_LANDMARKS] for f in frames], dtype=float)
    meta = swing.get("metadata") if isinstance(swing.get("metadata"), dict) else {}
    t_contact = _finite(meta.get("t_hit_s"))
    contact_frame = swing.get("contactFrame")
    if t_contact is None and isinstance(contact_frame, int) and 0 <= contact_frame < len(times):
        t_contact = float(times[contact_frame])
    if t_contact is not None and not times[0] <= t_contact <= times[-1]:
        t_contact = None
    run = meta.get("full_rate_frames")
    full = (int(run[0]), int(run[1])) if isinstance(run, (list, tuple)) and len(run) == 2 else None
    mock = bool(meta.get("mock")) or str(meta.get("label", "")).upper() == MOCK or bool(swing.get("mock"))
    return SwingArrays(times=times, joints=joints, visibility=vis, hand=_hand(meta.get("hand") or swing.get("hand")),
                       t_contact=t_contact, full_rate=full, swing=swing, label=MOCK if mock else MEASURED, source=name)


# ---- the professional pose files ----------------------------------------------------------------------------------

def load_pro_windows(folder: str | Path, count: int = 20) -> list[SwingArrays]:
    """Up to `count` swing windows from the professional pose files: one per clip, the clip's first swing that
    passed its own quality check, from 0.6 s before the swing's peak to 0.4 s after.

    folder holds swings.json and raw/<clip>.npz (services/proshape). The pose files are in MediaPipe's own axes
    (y down); they are turned into the swing file's axes here."""
    folder = Path(folder)
    listing = folder / "swings.json"
    try:
        clips = json.loads(listing.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise FusionError(f"{listing}: cannot read the list of professional swings ({err})") from err
    out: list[SwingArrays] = []
    for clip in clips if isinstance(clips, list) else []:
        if len(out) >= count:
            break
        good = [s for s in clip.get("swings", []) if (s.get("quality") or {}).get("ok") and _hand(s.get("hand"))]
        path = folder / "raw" / f"{clip.get('clip')}.npz"
        if not good or not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as z:
            t, world, vis = np.asarray(z["t"], float), np.asarray(z["world"], float), np.asarray(z["vis"], float)
        swing = good[0]
        peak = int(swing["peak_frame"])
        if not 0 <= peak < len(t):
            continue
        keep = np.flatnonzero((t >= t[peak] + WINDOW_S[0]) & (t <= t[peak] + WINDOW_S[1]) & np.isfinite(t))
        keep = keep[np.concatenate([[True], np.diff(t[keep]) > 0])] if len(keep) else keep
        if len(keep) < 12:
            continue
        joints = world[keep, :N_LANDMARKS] * Y_UP
        joints[np.all(joints == 0.0, axis=2) | ~np.isfinite(joints).all(axis=2)] = np.nan
        out.append(SwingArrays(times=t[keep], joints=joints, visibility=vis[keep, :N_LANDMARKS],
                               hand=_hand(swing["hand"]), t_contact=float(t[peak]), full_rate=None, swing={},
                               label=MEASURED, source=str(swing.get("id", path.stem))))
    return out


# ---- sessions -----------------------------------------------------------------------------------------------------

def _session_folders(session: str, processed: str | Path | None, raw: str | Path | None) -> tuple[Path, Path]:
    from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS  # the repo's own idea of where sessions live

    return ((Path(processed) if processed else PROCESSED_SESSIONS) / session,
            (Path(raw) if raw else RAW_SESSIONS) / session)


def load_session_hits(session: str, processed: str | Path | None = None, raw: str | Path | None = None
                      ) -> list[tuple[dict[str, Any], SwingArrays]]:
    """Each hit of a session that has a swing file: (the hit table's row, the swing as arrays).

    Never opens data/processed/trials. processed and raw are the folders that hold the session folders
    (default: the repo's data/processed/sessions and data/raw/sessions)."""
    from coach.hits import read_parquet

    folder, _ = _session_folders(session, processed, raw)
    table = folder / "hits.parquet"
    if not table.is_file():
        raise FusionError(f"{table}: no hit table for session {session!r}; run python -m measure.build first")
    out = []
    for row in read_parquet(table):
        path = folder / "swings" / f"{row.get('hit_id')}.json"
        if path.is_file():
            out.append((dict(row), load_swing_json(path)))
    return out


# ====================================================================================================================
# ADAPTER: the watch on disk.
#
# Inferred from measure/build.py (_watch, write_syncs), measure/watch.py (watch_track, clock_fit_from_sync,
# watch_numbers), measure/session.py (Take.watch) and wrist/load.py:
#   - data/raw/sessions/<session>/ holds the clips and the watch exports; measure.session.load_session pairs
#     each clip with its export (Take.clip, Take.watch) and the racket hand (Take.hand); session.yaml's watch.crown
#     is read by watch_crown() below, the way reference/watch.py's watch_wear reads it. Only coach/reference_tools.py
#     and measure may import the reference package (reference/tests/test_mirror.py), so this package does not;
#   - data/processed/sessions/<session>/sync/<clip stem>.json is sync.run's clock fit for that clip, which maps a
#     time on the phone's audio clock (the swing file's clock) to the watch recording's clock;
#   - wrist.load.load_recording(export) gives the gyro in rad/s about the watch's own axes on that clock.
# The hit row needs "clip" and may carry "sync_unc_ms". Tested against a synthetic session only
# (tests/test_io.py); the first court session with a watch may show a detail this gets wrong.
# ====================================================================================================================

CROWN_SIDES = ("right", "left")


def watch_crown(geo: Any) -> str:
    """session.yaml's watch.crown (right when it is not given), checked as reference/watch.py's watch_wear checks it.
    geo: measure.session's loaded geometry (its .raw is session.yaml) or session.yaml as a dict."""
    raw = geo if isinstance(geo, Mapping) else (getattr(geo, "raw", None) or {})
    watch = raw.get("watch") or {}
    if not isinstance(watch, Mapping):
        raise ValueError("session.yaml: watch must be a mapping, for example {crown: right}")
    crown = str(watch.get("crown", "right")).strip().lower()
    if crown not in CROWN_SIDES:
        raise ValueError(f"session.yaml: watch.crown must be right or left, not {watch.get('crown')!r}")
    return crown


def load_watch_window(session: str, hit_row: Mapping[str, Any], *, times: np.ndarray | None = None,
                      processed: str | Path | None = None, raw: str | Path | None = None) -> WatchWindow | None:
    """The watch's gyro around one hit, on the swing file's clock, or None when the hit has no usable watch.

    hit_row: the hit table's row (it needs "clip"). times: the swing's frame times; without them the window is
    the hit's t_contact_s less 0.7 s to plus 0.5 s. None is returned, never an error, when there is no clock
    fit, no watch file, a gap in the recording inside the window, or a phone was strapped on in place of a watch
    (its axes are not the watch's). watch_window_or_reason() says which."""
    return watch_window_or_reason(session, hit_row, times=times, processed=processed, raw=raw)[0]


def watch_window_or_reason(session: str, hit_row: Mapping[str, Any], *, times: np.ndarray | None = None,
                           processed: str | Path | None = None, raw: str | Path | None = None
                           ) -> tuple[WatchWindow | None, str]:
    """load_watch_window(), with the reason in plain words when there is no window ("" when there is one)."""
    from measure.session import load_session
    from measure.watch import clock_fit_from_sync
    from sync.interp import time_unc_s
    from wrist.load import load_recording

    clip = hit_row.get("clip")
    if not clip:
        return None, "the hit table's row names no clip"
    folder, raw_folder = _session_folders(session, processed, raw)
    sync_path = folder / "sync" / f"{Path(str(clip)).stem}.json"
    if not sync_path.is_file():
        return None, f"no clock fit {sync_path.name} for this clip (run sync first)"
    if not raw_folder.is_dir():
        return None, f"no raw session folder {raw_folder}"
    try:
        sync = json.loads(sync_path.read_text(encoding="utf-8"))
        fit = clock_fit_from_sync(sync)
        loaded = load_session(raw_folder)
        take = next((t for t in loaded.takes if Path(t.clip).name == Path(str(clip)).name), None)
        if take is None or take.watch is None:
            return None, f"no watch export paired with clip {clip}"
        recording = load_recording(take.watch, device="auto")
        wrist, crown = take.hand, watch_crown(loaded.geo)  # measure.session sets Take.hand from the session's hands
    except (OSError, ValueError, KeyError) as err:  # the repo's readers raise ValueError subclasses
        raise FusionError(f"session {session!r}, clip {clip}: the watch could not be read ({err})") from err
    if recording.device != "watch":  # a strapped-on phone's axes: the mounting is not known
        return None, f"the motion file is from a {recording.device}, not a watch: its mounting is not known"
    if crown != "right":  # an unchecked crown setting: the watch's axes are turned and the mounting is not known
        return None, f"the watch's crown is {crown!r}, not 'right': the nominal mounting would be wrong"
    if times is not None and len(times):
        first, last = float(np.min(times)), float(np.max(times))
    else:
        contact = _finite(hit_row.get("t_contact_s"))
        if contact is None:
            return None, "no frame times and no t_contact_s to place the window"
        first, last = contact - 0.7, contact + 0.5
    lo, hi = (float(fit.to_watch(first - WATCH_MARGIN_S)), float(fit.to_watch(last + WATCH_MARGIN_S)))
    if recording.gap_overlapping(lo, hi) is not None:
        return None, "the watch recording has a gap inside the swing's window"
    keep = (recording.t >= lo) & (recording.t <= hi)
    if keep.sum() < 4:
        return None, f"the watch recording holds {int(keep.sum())} samples in the swing's window (needs 4)"
    unc = _finite(hit_row.get("sync_unc_ms"))
    middle = 0.5 * (first + last)
    unc_s = unc / 1000.0 if unc is not None else float(
        time_unc_s(fit, middle)[0] if sync.get("pairs") else fit.line_unc_s(middle))
    hand = _hand(wrist) or "R"
    return WatchWindow(t=np.asarray(fit.to_phone(recording.t[keep]), dtype=float),
                       gyro=np.asarray(recording.gyro[keep], dtype=float), sync_unc_s=float(unc_s),
                       mounting=nominal_mounting(hand), mock=bool(recording.mock) or sync.get("label") == MOCK,
                       source=f"{take.watch} via {sync_path.name}"), ""


__all__ = ["SwingArrays", "load_pro_windows", "load_session_hits", "load_swing_json", "load_watch_window",
           "watch_window_or_reason"]
