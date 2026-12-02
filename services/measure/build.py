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
   found, clean hits, the top reasons a hit isn't clean, and the first rows.

A number this build can't measure stays empty, and `flags` says why: short reasons separated by
"; ", the same words every time so they can be counted. `clean` is true only when every number
the model reads (FEATURE_COLUMNS and OUTCOME_COLUMNS in coach/hit_table.py) is there, no source
failed, and nothing marks the hit as doubtful (a possible feed, an arm that wasn't swinging, a
ball that met the side wall first).

What it measures so far: the identity and recording columns, contact and wall times from the
sound, and flight time and ball speed (acoustic.flight) with the taped hitting spot as the contact
point and the session's target as the wall point until the video gives both. Still to come, each
leaving its columns empty with a "not measured yet" flag until then: the watch numbers, the body
numbers and the wall point with miss distance and launch angles.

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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from coach.hit_table import EXTRA_COLUMNS, FEATURE_COLUMNS, HIT_TABLE_COLUMNS, OUTCOME_COLUMNS, unit_of
from coach.hits import PROCESSED_SESSIONS
from measure.frames import FrameClock, FrameError, frame_clock
from measure.session import Session, SessionError, Take, is_warmup, load_session

TABLE_COLUMNS = HIT_TABLE_COLUMNS + EXTRA_COLUMNS
INT_COLUMNS = ("hit_no", "contact_frame")
BOOL_COLUMNS = ("side_wall_first", "clean")
SEP = "; "

# Reasons that make a hit doubtful whatever else was measured (they come from acoustic.run).
DOUBT_REASONS = ("possible feed", "not swinging")
# Columns each later stage fills; until then they stay empty with this reason.
NOT_YET = {
    "watch not measured yet": ("forearm_roll_deg", "roll_rate_dps", "heading_change_deg", "peak_rot_dps", "sync_unc_ms"),
    "body not measured yet": ("elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m", "hand_speed_mps",
                               "contact_height_m", "contact_x_m", "contact_z_m", "scale_source"),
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
    """Flight time and speeds for one hit (acoustic.flight), and the caveats that go in its flags.

    contact_xyz: where contact happened (court x, y, z) from the video; None = the taped hitting spot.
    wall_xyz: where the ball struck the front wall, from the video; None = the session's target point.
    """
    from acoustic.flight import estimate_flight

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
        return {}, [f"no ball speed: {exc}"]
    return {
        "flight_time_s": round(est.flight_time_s, 6),
        "speed_launch_mps": round(est.speed_launch_mps, 4),
        "speed_launch_unc_mps": round(est.speed_launch_unc_mps, 4),
        "speed_wall_mps": round(est.speed_wall_mps, 4),
    }, reasons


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
    """One row per racket hit the sound analysis found, with what the sound alone can say."""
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
            row["contact_frame"] = frames.index_of(h["t_racket_s"])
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
                 media_fn: Callable[[Path], dict] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(rows, report) for one clip. A clip that can't be measured gives no rows and says why in its report."""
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
    report["sound_counts"] = sound.get("counts")
    rows = sound_rows(session, take, sound, frames, geo)
    for row in rows:
        row["_start_utc_s"] = start
    report["hits"] = len(rows)
    return rows, report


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


def finish_rows(session: Session, rows: list[dict[str, Any]], warmup_utc_s: float | None) -> list[dict[str, Any]]:
    """Number the hits in time order, fill the session-wide columns, and decide `clean`."""
    rows = sorted(rows, key=lambda r: (r["_start_utc_s"] if finite(r["_start_utc_s"]) else math.inf,
                                       r["clip"], r["t_contact_s"]))
    n = 0
    out = []
    for row in rows:
        reasons = list(row.pop("_reasons"))
        row.pop("_take", None)
        start = row.pop("_start_utc_s")
        if row["event"] == "drive":
            n += 1
            row["hit_no"] = n
        row["hit_id"] = f"{session.name}-{row['hit_no'] if row['hit_no'] is not None else len(out) + 1:03d}"
        if warmup_utc_s is not None and finite(start):
            row["minutes_since_warmup"] = round((start + row["t_contact_s"] - warmup_utc_s) / 60.0, 3)
        for reason, cols in NOT_YET.items():
            if all(row[c] is None for c in cols):
                reasons.append(reason)
        if row["src_wall_point"] is None and row["wall_x_m"] is None:
            row["src_wall_point"] = "failed"
        row["clean"] = is_clean(row, reasons)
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
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": "MEASURED",
        "clips": len(reports),
        "clips_with_problems": [{"clip": r["clip"], "problem": r["problem"]} for r in reports if r.get("problem")],
        "hits": len(rows),
        "clean": sum(bool(r["clean"]) for r in rows),
        "by_block": by_block,
        "top_reasons": reasons.most_common(TOP_REASONS),
        "empty_columns": {c: k for c, k in empty.items() if k},
        "warmup_end": warmup_basis,
        "recordings": reports,
    }


def build_session(folder: str | Path, *, only: list[str] | None = None,
                  analyse_fn: Callable[..., dict] | None = None,
                  media_fn: Callable[[Path], dict] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(rows, summary) for the session folder; nothing is written."""
    session = load_session(folder)
    takes = session.takes
    if only:
        wanted = {Path(o).name.lower() for o in only} | {Path(o).stem.lower() for o in only}
        takes = [t for t in takes if t.clip.name.lower() in wanted or t.clip.stem.lower() in wanted]
        if not takes:
            raise SessionError(f"none of {only} is a clip in {session.folder}")
    rows: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for take in takes:
        r, rep = measure_take(session, take, analyse_fn=analyse_fn, media_fn=media_fn)
        rows += r
        reports.append(rep)
    w_end, w_basis = warmup_end(session, reports)
    rows = finish_rows(session, rows, w_end)
    return rows, summarise(session, rows, reports, w_basis)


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
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise BuildError("no hits to write: hits.parquet is never written empty")
    table = pa.Table.from_pylist([{c: _cell(c, r.get(c)) for c in TABLE_COLUMNS} for r in rows], schema=_arrow_schema())
    _replace(path, lambda tmp: pq.write_table(table, tmp))
    return path


def write_summary(summary: dict[str, Any], path: Path) -> Path:
    data = json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    _replace(path, lambda tmp: tmp.write_text(data + "\n", encoding="utf-8"))
    return path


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


def format_summary(summary: dict[str, Any], rows: list[dict[str, Any]], n_rows: int = 10) -> str:
    lines = [f"Session {summary['session']}: {summary['hits']} hits in {summary['clips']} clips, "
             f"{summary['clean']} clean."]
    for rep in summary["recordings"]:
        extra = f" PROBLEM: {rep['problem']}" if rep.get("problem") else ""
        fps = f"{rep['fps_real']:.1f} fps" if rep.get("fps_real") else "no frames"
        lines.append(f"  {rep['clip']}: block {rep['block']}, {rep['hits']} hits, {fps}, "
                     f"feed {rep['feed'] or 'not given'}, watch {rep['watch'] or 'none'}{extra}")
    if summary["top_reasons"]:
        lines.append("Top reasons a hit isn't clean:")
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
    args = ap.parse_args(argv)
    try:
        rows, summary = build_session(args.session, only=args.only)
    except SessionError as exc:
        print(f"measure.build: {exc}", file=sys.stderr)
        return 2
    print(format_summary(summary, rows, args.rows))
    if args.only and not args.out:
        print("\n(--only: nothing written)")
        return 0 if rows else 1
    out = Path(args.out) if args.out else PROCESSED_SESSIONS / summary["session"]
    write_summary(summary, out / "summary.json")
    if not rows:
        print(f"\nNo hits found, so no hits.parquet. Summary: {out / 'summary.json'}", file=sys.stderr)
        return 1
    write_table(rows, out / "hits.parquet")
    print(f"\nWrote {out / 'hits.parquet'} and {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
