"""Which numbers each hit row has: the per-hit half of a complete clip (claim C6). Owner: aryan.

The one place that says what "every row has its numbers" means. PUT /capture (pipeline/capture_route.py)
judges each clip with it, and scripts/reliability_count.py reads hits played through it.

    GROUPS                         the column groups a row needs: contact, wall, watch, body
    row_gaps(row, watch_required)  the groups a row is missing, in the order a clip meets them
    clip_coverage(rows, ...)       a clip's summary: counts, the hits missing each group, and each hit's gaps
    first_gap(cover)               (stage, reason) for the first group some hit is missing, or None
    hits_played(raw, ...)          the hits played in a clip: the upload's count, else session.yaml `played:`

A clip is complete when every stage ran, it gave at least one hit row, every row has its numbers below, and
its row count equals the hits a person says were played in it (docs/showcase/CLAIMS.md, C6).

The groups come from what the coach and the model read:

- contact: t_contact_s and contact_frame, and src_contact not failed. The contact moment is where every other
  number is read (the body at contact_frame, the watch at the moment of contact).
- wall: t_wall_s, wall_x_m and wall_y_m, and neither src_wall_time nor src_wall_point failed. The wall point
  with the target gives miss_m (measure/fixes.py, measure/wall_point.py), the outcome the blind trials score
  and the model predicts (OUTCOME_COLUMNS). The wall point is found in the video only when session.yaml says
  `wall_points: auto` (measure/wall_point.py, off until it is checked on the pilot footage), or by a hand click
  on /ghost/fix, so until then no clip can be complete, and the reason says so in plain words.
- watch: the watch at contact (hit_table.WATCH), only when session.yaml has a `watch:` entry. forearm_roll_deg
  is how the coach tells an open face from a closed one (coach/rules_fix.py's height rule), roll_rate_dps and
  heading_change_deg are model features, sync_unc_ms is claim C3's timing, and peak_rot_dps comes with them.
- body: the body at contact the coach and the model read, hit_table.FEATURE_COLUMNS that are body columns:
  elbow_deg (the straight-arm rule), shoulder_turn_deg and hand_vs_front_foot_m (the aim rule: turn the
  shoulders, meet it earlier or later), stance_deg (change from the usual swing), contact_height_m (where the
  ball is flown from) and hand_speed_mps (the model). contact_x_m and contact_z_m are not in it: nothing
  measures them yet, and the coach flies the ball from the taped hitting spot without them.

shoulder_turn_deg is required, with one exception. body.py leaves it empty, flagged "backswing top not in the
posed second", when the top of the backswing came before the second of frames posed before contact
(SHOWCASE.md). That empty is measured, not missing: it says the player held the racket back longer than the
posed second, which is the swing's own timing, not the pipeline failing. Counting it against C6 would make the
claim measure how the player prepares rather than whether the pipeline works. Every other empty shoulder turn
(shoulders not seen, a turn that can't be unwrapped) is missing. A row with that exception still isn't `clean`,
so the model leaves it out, and the coach still has the elbow, the stance, the hand against the front foot and
the forearm roll it calls the trial faults with.

hand_speed_mps is not required below about 81 fps either. measure/body.py leaves it out at 4K60 on purpose, flagged
with coach/hit_table.py LEFT_OUT's reason ("hand speed not measured below 81 fps (60 fps is too coarse for it)"):
it is the session's frame rate, chosen before the session, not the pipeline failing. Unlike the shoulder-turn
exception, such a row can still be `clean` (measure/build.py is_clean), and the watch's turn rate at contact is the
swing-speed number.

Hits played is a count a person gives: the `played` query parameter on the clip's upload, else session.yaml's
`played:` entry for the clip's block or the clip, matched the way `feeds:`, `hands:` and `players:` are
(measure/session.py). It may be added to session.yaml after the upload: reliability_count.py reads it when it
counts. A count is a whole number from 1 to MAX_PLAYED.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any

from coach.hit_table import BODY, FEATURE_COLUMNS, LEFT_OUT, WATCH as WATCH_COLUMNS

CONTACT: tuple[str, ...] = ("t_contact_s", "contact_frame")
WALL: tuple[str, ...] = ("t_wall_s", "wall_x_m", "wall_y_m")
WATCH: tuple[str, ...] = WATCH_COLUMNS
BODY_AT_CONTACT: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c in BODY)
# In the order a clip meets them in measure.build: the contact frame, the wall point (after the sound and the
# hand fixes), the watch, then pose.
GROUPS: dict[str, tuple[str, ...]] = {"contact": CONTACT, "wall": WALL, "watch": WATCH, "body": BODY_AT_CONTACT}
SOURCES: dict[str, tuple[str, ...]] = {"contact": ("src_contact",), "wall": ("src_wall_time", "src_wall_point")}
# The reliability log's stage (pipeline/reliability.py STAGES) for each group.
STAGE: dict[str, str] = {"contact": "frames", "wall": "wall", "watch": "watch", "body": "pose"}
WORDS: dict[str, str] = {"contact": "contact numbers", "wall": "wall numbers", "watch": "watch numbers",
                         "body": "body numbers"}
# A column body.py leaves empty on purpose, with this flag (see the module doc).
LEGIT_EMPTY: dict[str, str] = {"shoulder_turn_deg": "backswing top not in the posed second",
                               "hand_speed_mps": LEFT_OUT["hand_speed_mps"]}
# Words that pick a row's flags that explain each group's gap (only for the detail after the reason's ':').
WHY_WORDS: dict[str, tuple[str, ...]] = {
    "contact": ("video",),
    "wall": ("wall sound", "wall point"),
    "watch": ("watch", "calibration", "roll", "strap", "in the second before contact"),
    "body": ("body", "pose", "elbow", "shoulder", "stance", "hand", "contact height"),
}
WALL_POINT_COLUMNS = ("wall_x_m", "wall_y_m")
WALL_POINTS_OFF = ("wall point off for this session: switch on wall_points: auto in session.yaml after the pilot "
                   "check")
MAX_PLAYED = 500
PLAYED_RULE = f"a whole number of hits from 1 to {MAX_PLAYED}"
SEP = "; "


def _present(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return True


def _flags(row: dict[str, Any]) -> list[str]:
    return [f.strip() for f in str(row.get("flags") or "").split(SEP) if f.strip()]


def missing_columns(row: dict[str, Any], group: str) -> list[str]:
    """The columns of one group this row is missing (a failed source counts as its own entry)."""
    flags = _flags(row)
    gaps = [c for c in GROUPS[group] if not _present(row.get(c)) and LEGIT_EMPTY.get(c) not in flags]
    gaps += [s for s in SOURCES.get(group, ()) if row.get(s) == "failed" and s not in gaps]
    return gaps


def required_groups(watch_required: bool) -> tuple[str, ...]:
    return tuple(g for g in GROUPS if watch_required or g != "watch")


def row_gaps(row: dict[str, Any], watch_required: bool) -> list[str]:
    """The groups this row is missing, in the order a clip meets them. The watch only when session.yaml has
    a `watch:` entry."""
    return [g for g in required_groups(watch_required) if missing_columns(row, g)]


def hit_number(row: dict[str, Any], index: int) -> int:
    """The row's hit_no (numbered within the clip on a live upload), else its place in the clip from 1."""
    n = row.get("hit_no")
    return int(n) if isinstance(n, int) and not isinstance(n, bool) else index + 1


def clip_coverage(rows: list[dict[str, Any]], *, watch_required: bool, wall_points: str = "off") -> dict[str, Any]:
    """A clip's coverage: how many rows have every number, how many miss each group and at which hits, and
    each hit's gaps (per_hit, for the reply; small_coverage drops it for the log line).

    wall_points: the session's wall point mode ("auto" or "off", wall_points_mode), so a missing wall point
    can be put down to the stage being off."""
    groups = required_groups(watch_required)
    per_hit, missing_hits = [], {g: [] for g in groups}
    why: dict[str, Counter] = {g: Counter() for g in groups}
    wall_point_missing = 0
    for i, row in enumerate(rows):
        n = hit_number(row, i)
        cols = {g: missing_columns(row, g) for g in groups}
        gaps = [g for g in groups if cols[g]]
        for g in gaps:
            missing_hits[g].append(n)
            why[g].update(f.split(":", 1)[0] for f in _flags(row) if any(w in f for w in WHY_WORDS[g]))
        if any(c in cols.get("wall", ()) for c in WALL_POINT_COLUMNS):
            wall_point_missing += 1
        per_hit.append({"hit_no": n, "missing": gaps, "columns": [c for g in gaps for c in cols[g]]})
    return {
        "rows": len(rows),
        "rows_complete": sum(not h["missing"] for h in per_hit),
        "watch_required": bool(watch_required),
        "wall_points": wall_points,
        "wall_point_missing": wall_point_missing,
        "missing": {g: len(missing_hits[g]) for g in groups},
        "missing_hits": {g: hits for g, hits in missing_hits.items() if hits},
        "why": {g: [k for k, _ in why[g].most_common(2)] for g in groups if why[g]},
        "per_hit": per_hit,
    }


def small_coverage(cover: dict[str, Any] | None) -> dict[str, Any] | None:
    """The coverage for the reliability log line: the counts and the hit numbers missing each group."""
    if cover is None:
        return None
    return {k: cover[k] for k in ("rows", "rows_complete", "watch_required", "wall_points", "missing",
                                  "missing_hits")}


def _hits_text(hits: list[int], n: int) -> str:
    shown = ", ".join(str(h) for h in hits[:12]) + (", ..." if len(hits) > 12 else "")
    return f"{len(hits)} of {n} hits (hit{'s' if len(hits) > 1 else ''} {shown})"


def first_gap(cover: dict[str, Any]) -> tuple[str, str] | None:
    """(stage, reason) for the first group, in the order a clip meets them, that some hit is missing; None when
    every row has every number. The countable words come before the first ':'."""
    n = cover["rows"]
    for group, hits in cover["missing_hits"].items():
        if group == "wall" and cover.get("wall_points") != "auto" and cover.get("wall_point_missing"):
            return STAGE[group], (f"{WALL_POINTS_OFF}; {cover['wall_point_missing']} of {n} hits have no wall "
                                  "point")
        why = cover.get("why", {}).get(group) or []
        return STAGE[group], (f"{WORDS[group]} missing: {_hits_text(hits, n)}"
                              + (f" ({', '.join(why)})" if why else ""))
    return None


# ---- session.yaml -------------------------------------------------------------------------------------

def session_raw(folder: str | Path) -> dict[str, Any]:
    """session.yaml as a dict ({} when it can't be read)."""
    import yaml

    try:
        raw = yaml.safe_load((Path(folder) / "session.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError, UnicodeDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def wall_points_mode(raw: dict[str, Any]) -> str:
    """"auto" or "off": whether measure.build finds the wall point in the video for this session (session.yaml
    `wall_points`, by measure/wall_point.py's own rule; off by default). A value that rule refuses is "off" here:
    measure.build refuses the session anyway, so the clip stops at the session stage."""
    from measure.wall_point import WallPointError, mode_for

    try:
        return mode_for(raw)[0]
    except WallPointError:
        return "off"


def parse_played(value: Any) -> int | None:
    """A count of hits played (a whole number from 1 to MAX_PLAYED, as a number or digits), or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, str) and value.strip().isdigit():
        n = int(value.strip())
    else:
        return None
    return n if 1 <= n <= MAX_PLAYED else None


def played_entry(raw: dict[str, Any], block: str | None, clip: str | Path) -> tuple[int | None, str | None]:
    """(session.yaml `played:` for this block or clip, or None; why an entry there can't be used, or None)."""
    from measure.session import SessionError, _lookup

    if raw.get("played") is None:
        return None, None
    try:
        value = _lookup(raw, "played", block, Path(str(clip)))
    except SessionError:
        return None, "session.yaml: played must map a block or clip name to the hits played in it"
    if value is None:
        return None, None
    n = parse_played(value)
    if n is None:
        return None, f"session.yaml: played for {block or Path(str(clip)).stem} must be {PLAYED_RULE}, not {value!r}"
    return n, None


def hits_played(raw: dict[str, Any], block: str | None, clip: str | Path, uploaded: int | None) -> dict[str, Any]:
    """{played, source ("upload", "session.yaml" or None), warnings} for one clip. The upload's count wins."""
    if uploaded is not None:
        return {"played": uploaded, "source": "upload", "warnings": []}
    n, problem = played_entry(raw, block, clip)
    warnings = [] if problem is None else [problem]
    if n is not None:
        return {"played": n, "source": "session.yaml", "warnings": warnings}
    warnings.append(f"hits played not given: C6 counts this clip only once session.yaml has played: for it "
                    f"(block {block or Path(str(clip)).stem})")
    return {"played": None, "source": None, "warnings": warnings}


__all__ = [
    "BODY_AT_CONTACT", "CONTACT", "GROUPS", "LEGIT_EMPTY", "MAX_PLAYED", "PLAYED_RULE", "STAGE", "WALL",
    "WALL_POINTS_OFF", "WATCH", "clip_coverage", "first_gap", "hit_number", "hits_played", "missing_columns",
    "parse_played", "played_entry", "required_groups", "row_gaps", "session_raw", "small_coverage",
    "wall_points_mode",
]
