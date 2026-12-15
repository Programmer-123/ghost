"""Turn one court session into the hit table: one row per racket hit. Owner: aryan.

Run from services/:

    python -m measure.build ../data/raw/sessions/2026-12-03-pilot
    python -m measure.build ../data/raw/sessions/2026-12-03-pilot --only GC_20261203-101500_A1

Plan v3 Prompt 8, part 1. For each clip in the session (measure/session.py says how a session
folder is read, and the session.yaml keys it adds):

1. The clip's GhostCapture sidecar, when it has one: its frame times and frame rate are trusted,
   and the slow-motion factor is never guessed (measure/frames.py).
2. Racket and wall sounds (acoustic.run.analyse), measured with the geometry of the hand that hit
   the block (reference.hands).
3. One row per racket hit, in the hit table contract's columns (coach/hit_table.py and
   docs/showcase/SHOWCASE.md), plus `flags`.
4. data/processed/sessions/<name>/hits.parquet and summary.json, and a summary on screen: hits
   found, clean hits, the top reasons a hit isn't clean, and the first rows. Each clip whose watch
   clock was fitted also gets sync/<clip stem>.json there, in sync.run's own format, which
   scripts/virtual_watch_check.py reads.
5. With pose, each posed hit's skeleton in swings/<hit_id>.json there (measure/hit_files.py): the frames
   posed for its body numbers plus a follow-through to 400 ms after contact, with contactFrame at the
   moment of contact. The model's "hackathon physics" baseline, its fix search and coach/own_swing.py read
   them. A rebuild removes the skeleton files an earlier build wrote for hits it no longer has one for.

A number this build can't measure stays empty, and `flags` says why: short reasons separated by
"; ", the same words every time so they can be counted. `clean` is true only when every number
the model reads (FEATURE_COLUMNS and OUTCOME_COLUMNS in coach/hit_table.py) is there, no source
failed, and nothing marks the hit as doubtful (a possible feed, an arm that wasn't swinging, a
ball that met the side wall first).

What it measures so far:

- the identity and recording columns, and the contact and wall times from the sound: when each sound
  reached the phone. contact_frame is the moment of contact, the racket sound's time less its travel
  to the phone, and the watch and body numbers are read at that moment too (measure/timing.py);
- flight time and ball speed (acoustic.flight), with the taped hitting spot as the contact point
  and the session's target as the wall point until the video gives both;
- the watch numbers at contact (measure/watch.py): the watch's clock fitted to the clip's sounds
  (sync.run), forearm roll from the clip's calibration pose, roll rate, heading change, peak
  rotation speed and the clock's uncertainty. With the clock fitted, the sound is labelled again
  with the watch's turning speed, so a racket sound with the arm still is flagged not swinging.
- the body numbers at contact (measure/body.py): pose only on the frames around each contact (every
  frame from 150 ms before to 100 ms after, every 4th frame for the second before that), then the
  elbow, shoulder turn, stance, hand against the front foot, hand speed and contact height, scaled to
  session.yaml's player_height_m when it is given. A clip with no video, or a build run with
  --no-pose, keeps the "body not measured yet" flag. A hand speed fitted over a wider window than the
  240 fps rule's (below about 81 fps) is noted last in its row's flags, "wrist pace reads low against
  240 fps: fitted over +-29.2 ms" at 60 fps; the note never stops a hit being clean.

Still to come, leaving its columns empty with a "not measured yet" flag until then: the contact spot on
the floor (contact_x_m, contact_z_m). The wall point with its uncertainty and miss distance comes from a hand
click (measure/fixes.py) or, only when session.yaml says wall_points: auto or --wall-points auto is given, from
the video at the wall sound (measure/wall_point.py, after the hand fixes, which always win). It is off by
default until it has been checked on the pilot footage. With a wall point the speed is solved again with it,
and the launch angles (launch_elev_deg, launch_dir_deg) are solved from the contact point, the wall point and
the flight time (measure/launch.py); a hit with no wall point keeps both angles empty under "wall point not
measured yet".

--only checks some clips and prints their rows without writing anything (unless --out is given),
so a quick look never replaces the session's table with part of it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from coach.hit_table import EXTRA_COLUMNS, FEATURE_COLUMNS, HIT_TABLE_COLUMNS, OUTCOME_COLUMNS, unit_of
from coach.hits import PROCESSED_SESSIONS
from measure.body import HAND_SPEED_HALF_S, PoseFn, add_body
from measure.hit_files import AFTER_S, HitFileError, swing_record, write_swings
from measure.fixes import apply_fixes
from measure.frames import FrameClock, FrameError, frame_clock
from measure.session import Session, SessionError, Take, is_warmup, load_session
from measure.timing import travel_s
from measure.wall_point import WallPointError, add_wall_points, mode_for, summary_line
from measure.watch import Track, WatchError, Zero, roll_zero, watch_numbers, watch_track

TABLE_COLUMNS = HIT_TABLE_COLUMNS + EXTRA_COLUMNS
INT_COLUMNS = ("hit_no", "contact_frame")
BOOL_COLUMNS = ("side_wall_first", "clean")
SEP = "; "

# Reasons that make a hit doubtful whatever else was measured (they come from acoustic.run).
DOUBT_REASONS = ("possible feed", "not swinging")
# A note, never a doubt, on a row whose hand speed was fitted over a wider window than the 240 fps rule's
# (below about 81 fps, measure/body.py hand_speed_half_s): such a speed reads lower than 240 fps would on a
# sharply peaked swing, so it can't be mixed silently with 240 fps ones. Worded without the words
# services/report matches a missing column's reason on (hand, speed, wall, foot, body, watch, pose, a "y" ...),
# so the report can't give it as why another number is missing; it goes last in flags, after `clean` is decided.
WIDE_SPEED_NOTE = "wrist pace reads low against 240 fps"
# Columns each later stage fills; until then they stay empty with this reason. Once the body stage has
# run on a hit, its empty columns carry measure/body.py's own reasons instead of "body not measured yet".
NOT_YET = {
    "body not measured yet": ("elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m", "hand_speed_mps",
                               "contact_height_m", "scale_source"),
    "contact spot not measured yet": ("contact_x_m", "contact_z_m"),
    "wall point not measured yet": ("wall_x_m", "wall_y_m", "wall_unc_m", "miss_m", "launch_elev_deg", "launch_dir_deg"),
}
TOP_REASONS = 8


class BuildError(RuntimeError):
    """Nothing to write: no clip could be measured, or no hits were found."""


def column_type(column: str) -> str:
    """'int', 'bool', 'float' or 'str': how a column is stored in hits.parquet."""
    if column in INT_COLUMNS:
        return "int"
    if column in BOOL_COLUMNS:
        return "bool"
    if column == "fps_real" or unit_of(column) is not None:
        return "float"
    return "str"


def empty_row() -> dict[str, Any]:
    return {c: None for c in TABLE_COLUMNS}


def finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


# ---- ball speed ---------------------------------------------------------------------------------

def ball_numbers(geo: Any, t_contact_s: float, contact_unc_s: float, t_wall_s: float, wall_unc_s: float, *,
                 contact_xyz: np.ndarray | None = None, wall_xyz: np.ndarray | None = None,
                 wall_unc_m: float | None = None) -> tuple[dict[str, Any], list[str]]:
    """Flight time and speeds for one hit (acoustic.flight) and, with a measured wall point, its launch angles
    (measure/launch.py), and the caveats that go in its flags.

    contact_xyz: where contact happened (court x, y, z) from the video; None = the taped hitting spot.
    wall_xyz: where the ball struck the front wall, from the video or a hand click; None = the session's target
    point, and then no launch angles (an assumed wall point would make them assumed too).
    """
    from acoustic.flight import estimate_flight
    from measure.launch import LAUNCH_TAPED, NO_LAUNCH_TIME, launch_angles

    reasons: list[str] = []
    g = geo
    if contact_xyz is not None:
        g = dataclasses.replace(geo, contact=np.asarray(contact_xyz, float))
    else:
        reasons.append("speed uses the taped hitting spot")
    if wall_xyz is None:
        reasons.append("speed assumes the ball hit the target")
    try:
        est = estimate_flight(t_contact_s, t_wall_s, g, contact_unc_s, wall_unc_s,
                              wall_point=wall_xyz, wall_point_unc_m=wall_unc_m)
    except ValueError as exc:
        return {}, [f"no ball speed: {exc}"] + ([] if wall_xyz is None else [NO_LAUNCH_TIME])
    out: dict[str, Any] = {
        "flight_time_s": round(est.flight_time_s, 6),
        "speed_launch_mps": round(est.speed_launch_mps, 4),
        "speed_launch_unc_mps": round(est.speed_launch_unc_mps, 4),
        "speed_wall_mps": round(est.speed_wall_mps, 4),
    }
    if wall_xyz is not None:
        angles, why = launch_angles(g.contact, wall_xyz, est.flight_time_s)
        out.update(angles)
        reasons += why
        if angles and contact_xyz is None:
            reasons.append(LAUNCH_TAPED)
    return out, reasons


# ---- one clip -------------------------------------------------------------------------------------

def _start_utc_s(take: Take, info: dict[str, Any]) -> tuple[float | None, str]:
    from sync.run import phone_start_unix_s

    return phone_start_unix_s(take.clip, info)


def _duration_s(take: Take, sound: dict[str, Any] | None) -> float | None:
    rec = (take.sidecar or {}).get("recording") or {}
    if finite(rec.get("duration_s")):
        return float(rec["duration_s"])
    if sound is not None and finite(sound.get("duration_s")):
        return float(sound["duration_s"])
    return None


def sound_rows(session: Session, take: Take, sound: dict[str, Any], frames: FrameClock | None,
               geo: Any) -> list[dict[str, Any]]:
    """One row per racket hit the sound analysis found, with what the sound alone can say.

    t_contact_s and t_wall_s stay the heard times (acoustic.flight's flight time needs them so); contact_frame
    is the frame at the moment of contact, the racket sound's time less its travel to the phone."""
    t2, _ = travel_s(geo)
    rows = []
    for h in sound["hits"]:
        row = empty_row()
        reasons: list[str] = []
        row.update({
            "session": session.name,
            "player_id": take.player_id,
            "block": take.block,
            "event": "drive",
            "clip": take.clip.name,
            "fps_real": None if frames is None else round(frames.fps, 3),
            "cam_spot": session.cam_spot,
            "feed": take.feed,
            "t_contact_s": h["t_racket_s"],
            "src_contact": "auto",
        })
        if frames is None:
            reasons.append("no video (sound only)")
        else:
            row["contact_frame"] = frames.index_of(h["t_racket_s"] - t2)
            if row["contact_frame"] is None:
                reasons.append("contact outside the video")
        if h.get("t_wall_s") is None:
            row["src_wall_time"] = "failed"
            reasons.append("no wall sound")
        else:
            row["t_wall_s"] = h["t_wall_s"]
            row["src_wall_time"] = "auto"
            ball, why = ball_numbers(geo, h["t_racket_s"], (h.get("t_racket_unc_ms") or 0.0) / 1000.0,
                                     h["t_wall_s"], (h.get("t_wall_unc_ms") or 0.0) / 1000.0)
            row.update(ball)
            reasons += why
        reasons += [f for f in h.get("flags", []) if f in DOUBT_REASONS]
        row["_reasons"] = reasons
        row["_take"] = take
        rows.append(row)
    return rows


def measure_take(session: Session, take: Take, *, analyse_fn: Callable[..., dict] | None = None,
                 media_fn: Callable[[Path], dict] | None = None,
                 sync_fn: Callable[..., dict] | None = None, pose: bool = True,
                 pose_fn: PoseFn | None = None, wall_points: str = "off",
                 skeletons: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(rows, report) for one clip. A clip that can't be measured gives no rows and says why in its report.
    pose=False skips the body numbers; pose_fn stands in for measure.body.pose_clip (tests). wall_points="auto"
    finds each hit's ball on the front wall in the video (measure/wall_point.py). skeletons: also pose each hit's
    follow-through and leave its pose on the row for its skeleton file (finish_rows, build_session)."""
    from acoustic.audio import SlowedAudioError
    from reference.hands import geometry_for

    if analyse_fn is None:
        from acoustic.run import analyse as analyse_fn
    if media_fn is None:
        from sync.run import media_info as media_fn

    report: dict[str, Any] = {
        "clip": take.clip.name, "block": take.block, "block_source": take.block_source, "feed": take.feed,
        "hand": take.hand, "player_id": take.player_id, "sidecar": take.sidecar is not None,
        "watch": None if take.watch is None else take.watch.name, "watch_source": take.watch_source,
        "hits": 0, "problem": None,
    }
    geo = geometry_for(session.geo, take.hand)
    t2, t3 = travel_s(geo)
    report["sound_travel_ms"] = {"racket": round(1000 * t2, 2), "wall": round(1000 * t3, 2),
                                 "basis": f"session geometry: hitting spot and target to the phone at {geo.c:.1f} m/s"}
    info = media_fn(take.clip)
    start, start_basis = _start_utc_s(take, info)
    report.update({"start_utc_s": start, "start_basis": start_basis})
    try:
        frames = frame_clock(take.clip, take.sidecar, info)
    except FrameError as exc:
        frames = None
        report["frames_problem"] = str(exc)
    report.update({"fps_real": None if frames is None else round(frames.fps, 3),
                   "frames_source": None if frames is None else frames.source})
    try:
        sound = analyse_fn(take.clip, geometry=geo, feed=take.feed)
    except SlowedAudioError as exc:
        report["problem"] = f"slowed-down sound, refused: {exc}"
        report["duration_s"] = _duration_s(take, None)
        return [], report
    except (OSError, ValueError, RuntimeError) as exc:
        report["problem"] = f"sound could not be read: {exc}"
        report["duration_s"] = _duration_s(take, None)
        return [], report
    report["duration_s"] = _duration_s(take, sound)
    track, zero, watch_why = _watch(session, take, geo, report, sync_fn)
    if track is not None:
        from sync.interp import turn_dps_at

        # Again, with the watch: a racket sound with the arm barely turning is labelled not swinging.
        sound = analyse_fn(take.clip, geometry=geo, feed=take.feed, watch_turn_dps=turn_dps_at(track.fit, track.rec))
    report["sound_counts"] = sound.get("counts")
    rows = sound_rows(session, take, sound, frames, geo)
    if (fixed := apply_fixes(rows, session, take, frames, geo, sound)) is not None:  # /ghost/fix's hand clicks
        report["hand_fixes"] = fixed
    if wall_points == "auto":  # after the hand fixes, which always win (measure/wall_point.py)
        report["wall_points"] = add_wall_points(rows, session, take, frames, geo, sound)
    for row in rows:
        row["_start_utc_s"] = start
        if track is None:
            row["_reasons"].append(watch_why)
        else:
            nums, why = watch_numbers(track, row["t_contact_s"], zero)
            row.update(nums)
            row["_reasons"] += why
    if pose and frames is not None and rows:
        report["body"] = add_body(rows, take.clip, frames, take.hand, session.player_height_m, pose_fn=pose_fn,
                                  sound_delay_s=t2, follow_s=AFTER_S if skeletons else 0.0)
    report["hits"] = len(rows)
    return rows, report


def _watch(session: Session, take: Take, geo: Any, report: dict[str, Any],
           sync_fn: Callable[..., dict] | None) -> tuple[Track | None, Zero | None, str]:
    """The clip's watch track and its roll zero, or why there is none (the reason every row gets)."""
    from reference.watch import watch_wear

    if take.watch is None:
        why = "no watch file" + (f": {take.watch_source[6:]}" if take.watch_source.startswith("none: ") else "")
        report["watch_problem"] = why
        return None, None, why
    try:
        wrist, crown = watch_wear(session.geo, take.block, take.clip)
        track = watch_track(take.clip, take.watch, geo, wrist, crown, report.get("duration_s"), sync_fn=sync_fn)
    except (WatchError, ValueError, OSError) as exc:
        why = str(exc) if str(exc).startswith("watch") else f"watch file unreadable: {exc}"
        report["watch_problem"] = why
        return None, None, reason_key(why)
    zero = roll_zero(track)
    sync = track.sync
    report["_sync"] = sync  # the whole fit, for sync/<clip stem>.json; build_session takes it out of the summary
    report["watch_sync"] = {k: sync.get(k) for k in ("label", "method", "n_impacts", "rms_ms", "worst_ms", "offset_mid_unc_ms",
                                                      "drift_ppm", "drift_fitted", "sound_delay_ms")}
    report["watch_orientation"] = track.orientation
    report["watch_device"] = track.rec.device  # "watch", or "phone" (a phone's own sensors: no roll columns)
    report["watch_rate_hz"] = track.rec.rate_hz
    report["watch_gaps_s"] = [[round(a, 2), round(b, 2)] for a, b in track.rec.gaps]  # watch clock, no samples
    report["calibration_poses"] = [{"watch_s": [round(p.t0, 2), round(p.t1, 2)], "tilt_deg": round(p.tilt_deg, 1)}
                                   for p in track.poses]
    report["roll_zero"] = None if zero.pose is None else {"watch_s": [round(zero.pose.t0, 2), round(zero.pose.t1, 2)],
                                                          "slip_deg": None if zero.slip_deg is None else round(zero.slip_deg, 1)}
    report["mock"] = report.get("mock", False) or sync.get("label") == "MOCK"
    return track, zero, ""


# ---- the session ------------------------------------------------------------------------------------

def warmup_end(session: Session, reports: list[dict[str, Any]]) -> tuple[float | None, str]:
    """session.yaml's warmup_end, else the end of the last clip in a block named warmup."""
    if session.warmup_end_utc_s is not None:
        return session.warmup_end_utc_s, session.warmup_end_basis
    ends = [r["start_utc_s"] + r["duration_s"] for r in reports
            if is_warmup(r["block"]) and finite(r.get("start_utc_s")) and finite(r.get("duration_s"))]
    if ends:
        return max(ends), "the end of the last warmup clip"
    return None, "not known: no warmup_end in session.yaml and no clip in a block named warmup"


def finish_rows(session: Session, rows: list[dict[str, Any]], warmup_utc_s: float | None,
                posed: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None) -> list[dict[str, Any]]:
    """Number the hits in time order, fill the session-wide columns, and decide `clean`. Given a dict as `posed`,
    each hit whose pose add_body left on its row is put there as hit_id -> (row, pose) for skeleton_records."""
    rows = sorted(rows, key=lambda r: (r["_start_utc_s"] if finite(r["_start_utc_s"]) else math.inf,
                                       r["clip"], r["t_contact_s"]))
    n = 0
    out = []
    for row in rows:
        reasons = list(row.pop("_reasons"))
        row.pop("_take", None)
        start = row.pop("_start_utc_s")
        body_ran = row.pop("_body", False)
        skeleton = row.pop("_skeleton", None)
        speed_half = row.pop("_speed_half_s", None)
        if row["event"] == "drive":
            n += 1
            row["hit_no"] = n
        row["hit_id"] = f"{session.name}-{row['hit_no'] if row['hit_no'] is not None else len(out) + 1:03d}"
        if posed is not None and skeleton is not None:
            posed[row["hit_id"]] = (row, skeleton)
        if warmup_utc_s is not None and finite(start):
            row["minutes_since_warmup"] = round((start + row["t_contact_s"] - warmup_utc_s) / 60.0, 3)
        for reason, cols in NOT_YET.items():
            if all(row[c] is None for c in cols) and not (body_ran and reason == "body not measured yet"):
                reasons.append(reason)
        if row["src_wall_point"] is None and row["wall_x_m"] is None:
            row["src_wall_point"] = "failed"
        row["clean"] = is_clean(row, reasons)
        if row["hand_speed_mps"] is not None and (note := wide_speed_note(speed_half)):  # never a doubt: after clean
            reasons.append(note)
        row["flags"] = SEP.join(dict.fromkeys(reasons)) or None
        out.append(row)
    return out


def is_clean(row: dict[str, Any], reasons: list[str]) -> bool:
    if any(not finite(row.get(c)) for c in FEATURE_COLUMNS + OUTCOME_COLUMNS):
        return False
    if any(row.get(c) == "failed" for c in ("src_contact", "src_wall_time", "src_wall_point")):
        return False
    if row.get("side_wall_first") is True:
        return False
    return not any(r in DOUBT_REASONS for r in reasons)


def wide_speed_note(half_s: float | None) -> str | None:
    """The note for a row whose hand speed was fitted over contact +-half_s, or None at the 240 fps rule's window
    (hand_speed_half_s returns HAND_SPEED_HALF_S itself from about 81 fps up, so 120 and 240 fps never get it)."""
    if half_s is None or half_s == HAND_SPEED_HALF_S:
        return None
    return f"{WIDE_SPEED_NOTE}: fitted over +-{1000.0 * half_s:.1f} ms"


def clean_blockers(row: dict[str, Any]) -> list[str]:
    """Why is_clean says no for a finished row, in the clean rule's own terms (empty for a clean row): each empty
    feature or outcome column, a failed source, the side wall first, a doubt reason. Many flags (the taped hitting
    spot, the contact spot not measured yet) never stop a hit being clean; these are the ones that do."""
    out = [f"{c} empty" for c in FEATURE_COLUMNS + OUTCOME_COLUMNS if not finite(row.get(c))]
    out += [f"{c} failed" for c in ("src_contact", "src_wall_time", "src_wall_point") if row.get(c) == "failed"]
    if row.get("side_wall_first") is True:
        out.append("side wall first")
    return out + [r for r in (row.get("flags") or "").split(SEP) if r in DOUBT_REASONS]


def reason_key(reason: str) -> str:
    """The countable part of a reason: the words before any ':' detail."""
    return reason.split(":", 1)[0].strip()


def summarise(session: Session, rows: list[dict[str, Any]], reports: list[dict[str, Any]],
              warmup_basis: str) -> dict[str, Any]:
    reasons = Counter(reason_key(r) for row in rows for r in (row["flags"] or "").split(SEP) if r)
    by_block: dict[str, dict[str, int]] = {}
    for row in rows:
        b = by_block.setdefault(row["block"], {"hits": 0, "clean": 0})
        b["hits"] += 1
        b["clean"] += int(bool(row["clean"]))
    empty = {c: sum(row[c] is None for row in rows) for c in HIT_TABLE_COLUMNS}
    return {
        "session": session.name,
        "warnings": [session.name_warning] if session.name_warning else [],  # an old name (measure/session_name.py)
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "MOCK" if any(r.get("mock") for r in reports) else "MEASURED",
        "clips": len(reports),
        "clips_with_problems": [{"clip": r["clip"], "problem": r["problem"]} for r in reports if r.get("problem")],
        "hits": len(rows),
        "clean": sum(bool(r["clean"]) for r in rows),
        "by_block": by_block,
        "top_reasons": reasons.most_common(TOP_REASONS),
        "not_clean_because": Counter(b for row in rows for b in clean_blockers(row)).most_common(TOP_REASONS),
        "empty_columns": {c: k for c, k in empty.items() if k},
        "warmup_end": warmup_basis,
        "recordings": reports,
    }


def build_session(folder: str | Path, *, only: list[str] | None = None,
                  analyse_fn: Callable[..., dict] | None = None,
                  media_fn: Callable[[Path], dict] | None = None,
                  sync_fn: Callable[..., dict] | None = None,
                  syncs: dict[str, dict[str, Any] | None] | None = None, pose: bool = True,
                  pose_fn: PoseFn | None = None, wall_points: str | None = None,
                  progress: Callable[[str], None] | None = None,
                  swings: dict[str, dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(rows, summary) for the session folder; nothing is written. Given a dict as `syncs`, it also
    collects each clip's watch clock fit (sync.run's result, or None) by clip file name for write_syncs.
    Given a dict as `swings` (and pose), it poses each hit's follow-through too and collects its skeleton file
    record by hit_id for hit_files.write_swings; summary["skeletons"] counts them and says why any posed hit
    has none. progress, when given, gets one line as each clip is done (main prints them, so a long build with
    pose never looks stuck). wall_points: "auto" or "off" overrides session.yaml's wall_points (default off)."""
    session = load_session(folder)
    try:
        wall_mode, wall_basis = mode_for(session.raw, wall_points)
    except WallPointError as exc:
        raise SessionError(str(exc)) from exc
    takes = session.takes
    if only:
        wanted = {Path(o).name.lower() for o in only} | {Path(o).stem.lower() for o in only}
        takes = [t for t in takes if t.clip.name.lower() in wanted or t.clip.stem.lower() in wanted]
        if not takes:
            raise SessionError(f"none of {only} is a clip in {session.folder}")
    rows: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for k, take in enumerate(takes, 1):
        started = time.monotonic()
        r, rep = measure_take(session, take, analyse_fn=analyse_fn, media_fn=media_fn, sync_fn=sync_fn, pose=pose,
                              pose_fn=pose_fn, wall_points=wall_mode, skeletons=swings is not None)
        if progress is not None:
            progress(f"[{k}/{len(takes)}] {take.clip.name}: {len(r)} hits, {time.monotonic() - started:.1f} s"
                     + (" (not measured: see the summary)" if rep.get("problem") else ""))
        fit = rep.pop("_sync", None)  # never in summary.json: it lists every matched pair
        if syncs is not None:
            syncs[take.clip.name] = fit
        rows += r
        reports.append(rep)
    w_end, w_basis = warmup_end(session, reports)
    posed: dict[str, tuple[dict[str, Any], dict[str, Any]]] | None = None if swings is None else {}
    rows = finish_rows(session, rows, w_end, posed)
    summary = summarise(session, rows, reports, w_basis)
    summary["wall_points"] = {"mode": wall_mode, "basis": wall_basis}
    if swings is not None and posed is not None:
        summary["skeletons"] = skeleton_records(session, posed, swings)
    return rows, summary


def skeleton_record(session_name: str, row: dict[str, Any], skeleton: dict[str, Any]) -> dict[str, Any]:
    """One hit's skeleton file record (measure/hit_files.py swing_record), from its row once it has a hit_id and
    the pose add_body left on it (row["_skeleton"], from measure_take(..., skeletons=True)): the posed frames
    scaled like its body numbers, contact at the row's t_contact_s less the racket sound's travel (a
    hand-clicked contact included). Write it with hit_files.write_swing, or a whole session's with
    hit_files.write_swings. Raises HitFileError when the frames can't make one."""
    pose = skeleton["pose"]
    meta = {"session": session_name, "clip": row.get("clip"), "block": row.get("block"),
            "player_id": row.get("player_id"), "contact_frame": row.get("contact_frame"),
            "src_contact": row.get("src_contact"), "scale": round(float(skeleton["scale"]), 5),
            "scale_source": skeleton["scale_source"],
            "frames_posed": "every frame from 150 ms before contact to 100 ms after, every 4th frame outside that"}
    if getattr(pose, "note", None):  # frames wider than 1920 px: posed on a crop around the player (measure/body.py)
        meta["pose_input"] = pose.note
    return swing_record(str(row["hit_id"]), pose.t, np.asarray(pose.world, float) * float(skeleton["scale"]),
                        t_contact_s=row.get("t_contact_s"), sound_travel_s=skeleton["sound_travel_s"],
                        fps=skeleton["fps"], hand=skeleton["hand"], clip_frames=pose.index, px=pose.img,
                        visibility=pose.vis, metadata=meta)


def skeleton_records(session: Session, posed: dict[str, tuple[dict[str, Any], dict[str, Any]]],
                     swings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """skeleton_record for each posed hit into swings by hit_id. Returns the counts for summary["skeletons"]."""
    problems = []
    for hid, (row, sk) in posed.items():
        try:
            swings[hid] = skeleton_record(session.name, row, sk)
        except HitFileError as exc:
            problems.append({"hit_id": hid, "why": str(exc)})
    return {"posed_hits": len(posed), "records": len(posed) - len(problems), "not_written": problems}


# ---- writing -------------------------------------------------------------------------------------------

def _arrow_schema():
    import pyarrow as pa

    kinds = {"int": pa.int64(), "bool": pa.bool_(), "float": pa.float64(), "str": pa.string()}
    return pa.schema([(c, kinds[column_type(c)]) for c in TABLE_COLUMNS])


def _cell(column: str, value: Any) -> Any:
    if value is None:
        return None
    kind = column_type(column)
    if kind == "float":
        v = float(value)
        return v if math.isfinite(v) else None
    if kind == "int":
        return int(value)
    if kind == "bool":
        return bool(value)
    return str(value)


def _replace(path: Path, write: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(fd)
    try:
        write(Path(tmp))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_table(rows: list[dict[str, Any]], path: Path) -> Path:
    """Write the hit table at once: a temporary file in the same folder, then os.replace. A row that doesn't say
    its row_source is a build row: "build", with no ready_utc.

    PUT /capture adds "live" rows to the same file between builds (measure/live_rows.py, under its lock file).
    A build doesn't take that lock and replaces the whole table, live rows and their ids included, so don't
    build a session while the phone is uploading to it: a clip measured meanwhile can be missing from the
    table the build writes until the next build."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise BuildError("no hits to write: hits.parquet is never written empty")
    table = pa.Table.from_pylist([{c: _cell(c, (r.get(c) or "build") if c == "row_source" else r.get(c))
                                   for c in TABLE_COLUMNS} for r in rows], schema=_arrow_schema())
    _replace(path, lambda tmp: pq.write_table(table, tmp))
    return path


def write_summary(summary: dict[str, Any], path: Path) -> Path:
    data = json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    _replace(path, lambda tmp: tmp.write_text(data + "\n", encoding="utf-8"))
    return path


def write_syncs(syncs: dict[str, dict[str, Any] | None], folder: Path) -> list[Path]:
    """Each clip's watch clock fit as folder/<clip stem>.json. A clip with no fit this time loses any
    older file, so the virtual watch check never reads a stale clock."""
    from sync.run import write_sync_json

    written = []
    for clip, fit in syncs.items():
        path = folder / f"{Path(clip).stem}.json"
        if fit is None:
            path.unlink(missing_ok=True)
        else:
            written.append(write_sync_json(path, fit))
    return written


# ---- the screen ----------------------------------------------------------------------------------------

SHOWN = ("hit_id", "block", "contact_frame", "t_contact_s", "flight_time_s", "speed_launch_mps",
         "speed_launch_unc_mps", "clean")


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.1f}"
    return str(v)


def watch_line(rep: dict[str, Any]) -> str:
    """One line on a clip's watch file: its clock fit, or why there is none."""
    sync = rep.get("watch_sync")
    if not sync:
        return f"watch: {rep.get('watch_problem') or ('not used: the clip has a problem' if rep.get('problem') else 'not used')}"
    fit = (f"{sync['n_impacts']} knocks matched, rms {sync['rms_ms']:.1f} ms" if sync.get("rms_ms") is not None
           else str(sync.get("method")))
    gaps = rep.get("watch_gaps_s") or []
    mid = sync.get("offset_mid_unc_ms")
    return (f"watch: {rep.get('watch_device', 'watch')} sensors at {rep.get('watch_rate_hz', 0):.0f} Hz, clock {fit}, "
            + (f"+-{mid:.1f} ms mid-clip; " if mid is not None else "")
            + f"{len(rep.get('calibration_poses') or [])} calibration "
            f"pose(s); " + (f"{len(gaps)} gap(s) with no samples" if gaps else "no gaps"))


def speed_window_line(body: dict[str, Any]) -> str | None:
    """One line on a clip's hand-speed window (measure/body.py hand_speed_half_s), only when it is not the 240 fps
    rule's +-12.5 ms: below about 81 fps the fit reaches further from contact, and the screen says so."""
    win = body.get("hand_speed_window_ms")
    mixed = body.get("hand_speed_windows_ms")
    rule = round(1000.0 * HAND_SPEED_HALF_S, 2)
    if win is None or (win == rule and not mixed):
        return None
    most = "most hits " if mixed else ""
    line = (f"hand speed: {most}fitted over contact +-{win:.1f} ms, not the 240 fps rule's +-{rule:.1f} ms (3 or 4 "
            f"frames at this frame rate)" if win != rule else f"hand speed: {most}fitted over contact +-{win:.1f} ms")
    if mixed:
        line += "; hits by window: " + ", ".join(f"+-{w} ms {n}" for w, n in mixed.items())
    return line


def format_summary(summary: dict[str, Any], rows: list[dict[str, Any]], n_rows: int = 10) -> str:
    lines = [f"Session {summary['session']}: {summary['hits']} hits in {summary['clips']} clips, "
             f"{summary['clean']} clean."]
    lines += [f"WARNING: {w}" for w in summary.get("warnings") or []]
    for rep in summary["recordings"]:
        extra = f" PROBLEM: {rep['problem']}" if rep.get("problem") else ""
        body = rep.get("body")
        if body:
            extra += (f", body: {body['problem']}" if body.get("problem")
                      else f", body {body['measured']}/{body['hits']} ({body['posed_frames']} frames posed)")
        if rep.get("hand_fixes"):
            extra += f", {rep['hand_fixes']['applied']} hand fix(es) from fixes.jsonl"
        if rep.get("wall_points"):
            extra += summary_line(rep["wall_points"])
        fps = f"{rep['fps_real']:.1f} fps" if rep.get("fps_real") else "no frames"
        lines.append(f"  {rep['clip']}: block {rep['block']}, {rep['hits']} hits, {fps}, "
                     f"feed {rep['feed'] or 'not given'}, watch {rep['watch'] or 'none'}{extra}")
        if rep.get("watch") or rep.get("watch_problem"):
            lines.append(f"    {watch_line(rep)}")
        if (rep.get("wall_points") or {}).get("sound_timing"):  # below 240 fps: summary.json had it, the screen didn't
            lines.append(f"    weak turns timed by sound: {rep['wall_points']['sound_timing']}")
        if body and (speed := speed_window_line(body)):
            lines.append(f"    {speed}")
    if summary.get("not_clean_because"):
        lines.append("What stops a hit being clean (the clean rule):")
        lines += [f"  {k}: {n}" for k, n in summary["not_clean_because"]]
    if summary["top_reasons"]:
        lines.append("Top reasons a hit isn't clean (every flag; not all of them stop a hit being clean):")
        lines += [f"  {k}: {n}" for k, n in summary["top_reasons"]]
    lines.append(f"Warm-up end: {summary['warmup_end']}")
    if rows:
        shown = rows[:n_rows]
        widths = [max(len(c), *(len(_fmt(r.get(c))) for r in shown)) for c in SHOWN]
        lines.append("")
        lines.append("  ".join(c.ljust(w) for c, w in zip(SHOWN, widths)))
        for r in shown:
            lines.append("  ".join(_fmt(r.get(c)).ljust(w) for c, w in zip(SHOWN, widths)))
        if len(rows) > n_rows:
            lines.append(f"... and {len(rows) - n_rows} more")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.build", description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="the session folder, data/raw/sessions/<date>-<name>")
    ap.add_argument("--out", help="where to write (default data/processed/sessions/<name>)")
    ap.add_argument("--only", nargs="+", metavar="CLIP", help="only these clips; prints without writing unless --out is given")
    ap.add_argument("--rows", type=int, default=10, help="rows to print (default 10)")
    ap.add_argument("--no-pose", action="store_true", help="skip the body numbers (no pose model run)")
    ap.add_argument("--wall-points", choices=("auto", "off"),
                    help="find each hit's ball on the front wall in the video (default: session.yaml's wall_points, "
                         "else off; measure/wall_point.py)")
    args = ap.parse_args(argv)
    syncs: dict[str, dict[str, Any] | None] = {}
    writing = not (args.only and not args.out)
    swings: dict[str, dict[str, Any]] | None = {} if writing and not args.no_pose else None
    try:
        rows, summary = build_session(args.session, only=args.only, syncs=syncs, pose=not args.no_pose,
                                      wall_points=args.wall_points,
                                      progress=lambda line: print(line, file=sys.stderr, flush=True), swings=swings)
    except SessionError as exc:
        print(f"measure.build: {exc}", file=sys.stderr)
        if str(exc).startswith("no session.yaml"):  # the pilot evening's order: the questions come before the build
            print(f"For the pilot, answer the court questions first: python -m measure.pilot ask {args.session}",
                  file=sys.stderr)
        return 2
    print(format_summary(summary, rows, args.rows))
    if args.only and not args.out:
        print("\n(--only: nothing written)")
        return 0 if rows else 1
    out = Path(args.out) if args.out else PROCESSED_SESSIONS / summary["session"]
    write_summary(summary, out / "summary.json")
    fits = write_syncs(syncs, out / "sync")
    if not rows:
        print(f"\nNo hits found, so no hits.parquet. Summary: {out / 'summary.json'}", file=sys.stderr)
        return 1
    write_table(rows, out / "hits.parquet")
    skeletons = [] if swings is None else write_swings(summary["session"], swings, out / "swings")
    print(f"\nWrote {out / 'hits.parquet'} and {out / 'summary.json'}"
          + (f", and {len(fits)} watch clock fit(s) in {out / 'sync'}" if fits else "")
          + (f", and {len(skeletons)} skeleton file(s) in {out / 'swings'}" if swings is not None else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
