"""Frozen copies of the measure code fix/handspeed-60-out changed, verbatim from main 990379d (after #152), for
the identity tests: at 120 and 240 fps the new code must give exactly what these give, bit for bit.

Each copy runs among its module's current names: the helpers it calls (_fit_speed, contact_period_s, _points,
sound_rows, summarise and the rest) are unchanged since 990379d, and the copies here stand in for the changed ones
(a frozen function calls the frozen copies of body_numbers, add_body, is_clean and the others, never the new ones).
To run old code end to end, swap these in with monkeypatch (test_build_speed_left_out.py). Don't edit them.
"""
# flake8: noqa  (verbatim copies, with their original line lengths and names)

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from measure import body as _body
from measure import build as _build

# The current modules' names (unchanged helpers, constants and imports), then the frozen copies over the changed ones.
globals().update({k: v for k, v in vars(_body).items() if not k.startswith("__") and k not in ("annotations",)})
globals().update({k: v for k, v in vars(_build).items() if not k.startswith("__") and k not in ("annotations",)})

# ---- measure/body.py at 990379d --------------------------------------------------------------------------------


def hand_speed_half_s(period: float) -> float:
    """Half the hand-speed fit's window, seconds, for pose frames period seconds apart (see the module doc).

    HAND_SPEED_HALF_S whenever a frame is no longer than HAND_SPEED_HALF_S / 1.01 (from about 81 fps up: 120 and
    240 fps, exactly as before). For longer frames the old rule fell back to +- 1.01 frames, which at 60 fps holds
    the frames either side of contact only, 2, so hand speed was never measured. Now it is +- LOW_RATE_HALF_FRAMES
    frames: a contact within a quarter frame of a frame gets that frame and its neighbours (3), any other the 4
    around it, so the fitted frames' middle (where a straight-line fit's velocity belongs) is never more than a
    quarter frame from contact, 4.2 ms at 60 fps, as at 120 fps (3 frames, half a 120 fps frame)."""
    if 1.01 * period > HAND_SPEED_HALF_S:
        return LOW_RATE_HALF_FRAMES * period
    return HAND_SPEED_HALF_S


def body_numbers(pose: Pose, t_contact_s: float, hand: str, height_m: float | None = None,
                 fps: float | None = None) -> tuple[dict[str, Any], list[str]]:
    """The hit table's body columns for one hit (see the module doc), and the reasons any is empty.

    hand: "R" or "L". fps: the clip's real frame rate, for "contact between posed frames" (default from pose.t).
    """
    if hand not in ARM:
        raise ValueError(f"hand must be 'R' or 'L', not {hand!r}")
    out: dict[str, Any] = {c: None for c in BODY_COLUMNS}
    out["scale_source"] = None
    t = np.asarray(pose.t, float)
    if t.size < 2:
        return out, ["no pose frames at contact"]
    order = np.argsort(t)
    pose = pose.take(order)
    t = t[order]
    tc = float(t_contact_s)
    ci = int(np.argmin(np.abs(t - tc)))
    period = contact_period_s(t, tc, fps)
    if abs(t[ci] - tc) > 0.75 * period:
        return out, ["no pose frames at contact"]
    P = _points(pose)
    j = ARM[hand]
    at = P[ci]
    if not _ok(at[L_HIP], at[R_HIP], at[L_SH], at[R_SH]):
        return out, ["body not seen at contact"]
    try:
        up = up_vector(P)
    except ValueError:
        return out, ["body not seen at contact"]
    k, source, _ = body_scale(P, height_m)
    if source is None:
        return out, ["body not seen at contact"]
    reasons: list[str] = []

    if _ok(at[j["sh"]], at[j["el"]], at[j["wr"]]):
        out["elbow_deg"] = round(float(elbow_angle(P, hand)[ci]), 2)

    yaw = shoulder_yaw(P, up)
    top, turn = shoulder_coil(yaw, ci)
    if np.isfinite(yaw[ci]) and top != ci and top > 0 and abs(turn) <= 180.0:  # more is an unwrap across a gap
        out["shoulder_turn_deg"] = round(abs(float(turn)), 2)
    elif np.isfinite(yaw[ci]) and top == 0:
        reasons.append("backswing top not in the posed second")

    s = stance_angle(P, hand, ci, up)
    if math.isfinite(s):
        out["stance_deg"] = round(abs(float(s)), 2)

    if _ok(at[j["wr"]]) and (_ok(at[L_ANKLE]) or _ok(at[R_ANKLE])):
        v = hand_vs_front_foot(P, hand, ci, up)
        if math.isfinite(v):
            out["hand_vs_front_foot_m"] = round(k * v, 4)

    sp = _fit_speed(P[:, j["wr"]], t, tc, period)
    if sp is not None:
        out["hand_speed_mps"] = round(k * sp, 3)

    feet = [f for f in FEET if _ok(at[f])]
    if _ok(at[j["wr"]]) and feet:
        lowest = min(float(at[f] @ up) for f in feet)
        out["contact_height_m"] = round(k * (float(at[j["wr"]] @ up) - lowest), 4)

    for c in BODY_COLUMNS:
        if out[c] is None and not (c == "shoulder_turn_deg" and "backswing top not in the posed second" in reasons):
            reasons.append(NOT_MEASURED[c])
    if any(out[c] is not None for c in BODY_COLUMNS):
        out["scale_source"] = source
    return out, reasons


def add_body(rows: list[dict[str, Any]], clip: Path, frames: Any, hand: str, height_m: float | None, *,
             pose_fn: PoseFn | None = None, sound_delay_s: float = 0.0, follow_s: float = 0.0) -> dict[str, Any]:
    """Fill each row's body columns in place, and add the reasons to row["_reasons"]. Returns a report for the
    clip's summary entry. rows: one clip's rows (t_contact_s on the audio clock, when the racket's sound reached
    the phone); frames: its measure.frames.FrameClock. hand: "right" or "left" (session.yaml words).
    sound_delay_s: the racket sound's travel time to the phone (measure/timing.py). The body is posed around,
    and read at, the moment of contact, t_contact_s - sound_delay_s.
    follow_s: pose the follow-through too (pose_plan) and leave each posed hit's pose on its row as
    row["_skeleton"] for measure.build's skeleton file, with the scale its body numbers used. The body numbers
    are read from the frames they always were, so they are the same with or without it.
    Each row with a hand speed also gets row["_speed_half_s"], the half window its fit used (hand_speed_half_s),
    for measure.build's note on a hand speed fitted wider than the 240 fps rule's."""
    side = {"right": "R", "left": "L"}.get(str(hand).lower(), "R")
    report: dict[str, Any] = {"hits": len(rows), "posed_frames": 0, "measured": 0, "problem": None}
    for r in rows:
        r["_body"] = True
    if frames is None:
        for r in rows:
            r["_reasons"].append("body not measured: no video")
        report["problem"] = "no video"
        return report
    t_hit = [float(r["t_contact_s"]) - sound_delay_s if r.get("t_contact_s") is not None else math.nan for r in rows]
    plans = [pose_plan(frames.t, t, follow_s) for t in t_hit]
    todo = [i for i, p in enumerate(plans) if p.size]
    for i, r in enumerate(rows):
        if not plans[i].size:
            r["_reasons"].append("no pose frames at contact")
    if not todo:
        return report
    fn = pose_fn or (lambda c, p, t: pose_clip(c, p, t))
    try:
        poses = fn(clip, [plans[i] for i in todo], frames.t)
    except (PoseError, ImportError, OSError, RuntimeError, ValueError) as exc:  # one clip's failure never stops the build
        why = f"pose not run: {exc}"
        for i in todo:
            rows[i]["_reasons"].append(why)
        report["problem"] = str(exc)
        return report
    heights, sources, windows = [], [], []
    for i, pose in zip(todo, poses):
        core = pose if follow_s <= 0 else pose.take(np.isin(pose.index, pose_plan(frames.t, t_hit[i])))
        nums, why = body_numbers(core, t_hit[i], side, height_m, frames.fps)
        rows[i].update(nums)
        rows[i]["_reasons"] += why
        if len(core.t) >= 2:  # the window this hit's speed fit used, worked out as body_numbers does
            period = contact_period_s(np.sort(np.asarray(core.t, float)), t_hit[i], frames.fps)
            half = hand_speed_half_s(period)
            windows.append(round(1000.0 * half, 2))
            if nums["hand_speed_mps"] is not None:  # measure.build notes a hand speed fitted wider than 240 fps's
                rows[i]["_speed_half_s"] = half
        report["posed_frames"] += int(len(pose.t))
        report["measured"] += int(any(nums[c] is not None for c in BODY_COLUMNS))
        sources.append(nums["scale_source"])
        _, _, own = body_scale(_points(core), None)
        if own is not None:
            heights.append(own)
        if follow_s > 0:
            k, source, _ = body_scale(_points(core), height_m)
            rows[i]["_skeleton"] = {"pose": pose, "t_hit_s": t_hit[i], "fps": float(frames.fps), "hand": side,
                                    "sound_travel_s": float(sound_delay_s), "scale": float(k), "scale_source": source}
    # The pose model's own idea of the player's height (its world landmarks assume an average body): a check
    # on CHAIN_PER_HEIGHT and on the model, beside session.yaml's tape-measured height.
    report["pose_height_m"] = None if not heights else round(float(np.median(heights)), 3)
    report["scale_source"] = sorted({s for s in sources if s})
    # The hand speed's window, contact +- this (hand_speed_half_s): 12.5 ms at 120 and 240 fps, 29.17 at 60 fps.
    # One value for a clip at one frame rate; if its hits' frame spacing differed, how many hits used each.
    if windows:
        used = Counter(windows)
        report["hand_speed_window_ms"] = used.most_common(1)[0][0]
        if len(used) > 1:
            report["hand_speed_windows_ms"] = {f"{w:g}": n for w, n in sorted(used.items())}
    return report


# ---- measure/build.py at 990379d -------------------------------------------------------------------------------

WIDE_SPEED_NOTE = "wrist pace reads low against 240 fps"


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
