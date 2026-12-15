"""Wall marks: where a person sees each hit's ball meet the front wall, for the wall point's court test. Owner: aryan.

The page (wallpage.py) walks the hits of one clip from the hit table. For each hit with a wall sound it opens the
frames around the moment the ball met the wall: the wall sound's time less LEAD_S (the sound's travel back to the
phone, up to 30 ms), HALF_S either side. It says whether measure.wall_point found a point for the hit, never where:
the hit table's wall_x_m, wall_y_m and wall_unc_m never reach the page, so the person's mark is their own. The person
clicks the ball's centre at the impact (where its streak turns), or says it is not visible or unclear.

Saved to data/processed/mapclick/<session>/wall_marks.yaml (SCHEMA): source hand-clicked, clicked_by, date, the clip
and spot, and per hit {frame, u, v, status}. Resuming, refusing another person's file without --replace, the backup
and the changed-on-disk guard are the bounce marks' own (mapclick.marks.MarkSession). mapclick.walltest scores it.
mapclick cannot verify who marked, or that a mark is on the ball.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from mapclick import io
from mapclick import marks as mk
from mapclick import maps

SCHEMA = "mapclick-wall-marks-v1"
OUT_FILE = "wall_marks.yaml"
VISIBLE = mk.VISIBLE
NOT_MARKED = mk.NOT_MARKED
STATUSES = (VISIBLE, "not_visible", "unclear")
STATUS_WORDS = {VISIBLE: "the ball's centre clicked at its front-wall impact", "not_visible": "impact not visible",
                "unclear": "unclear", NOT_MARKED: "not marked yet"}
LEAD_S = mk.HEARD_LEAD_S  # the ball met the wall up to this long before its sound reached the phone (10 m)
HALF_S = 0.10  # frames shown either side of that moment (measure.wall_point reads 83 ms either side)
NOTE = ("a person's marks, made with mapclick; mapclick cannot verify who marked them or that each mark is on the "
        "ball. measure.wall_point's own wall points were hidden while marking")
HIDDEN_COLUMNS = ("wall_x_m", "wall_y_m", "wall_unc_m", "miss_m")  # never read into the page


def _why_failed(row: dict[str, Any]) -> str:
    for part in str(row.get("flags") or "").split(";"):
        p = part.strip()
        if p.startswith("wall point"):
            return p
    return "no reason in flags"


def hit_note(row: dict[str, Any]) -> str:
    """What the page says about wall_point on this hit: whether it found a point, never where."""
    src = str(row.get("src_wall_point") or "")
    if src == "auto":
        return "measure.wall_point found a wall point for this hit; its point is hidden, so your mark is your own"
    if src == "failed":
        return f"measure.wall_point found no wall point ({_why_failed(row)})"
    if src == "hand":
        return "a hand wall click (fixes.jsonl) is in force for this hit, so the court test leaves it out"
    return f"measure.wall_point did not run on this hit ({_why_failed(row)})"


def hits_from_table(rows: list[dict[str, Any]], clip_name: str, clock: Any,
                    n_frames: int) -> tuple[list[mk.Hit], list[dict[str, str]]]:
    """The hits of clip_name with a wall sound: HALF_S either side of the wall moment (the sound less LEAD_S), and
    the hits left out with why. Nothing of wall_point's point is kept."""
    out: list[mk.Hit] = []
    left: list[dict[str, str]] = []
    for r in rows:
        if not mk._same_clip(r.get("clip"), clip_name):
            continue
        hid = str(r.get("hit_id"))
        tw = r.get("t_wall_s")
        if not (isinstance(tw, (int, float)) and math.isfinite(tw)):
            left.append({"hit_id": hid, "why": "no wall sound"})
            continue
        made = float(tw) - LEAD_S
        i = clock.index_of(made)
        if i is None or i >= n_frames:
            left.append({"hit_id": hid, "why": "the wall moment is outside this clip's frames"})
            continue
        t0, t1 = float(clock.t[0]), float(clock.t[-1])
        first = clock.index_of(max(made - HALF_S, t0))
        last = clock.index_of(min(made + HALF_S, t1))
        first = int(i) if first is None else int(first)
        last = min(n_frames - 1, int(i) if last is None else int(last))
        out.append(mk.Hit(hid, first, max(last, int(i)), int(i), None, hit_note(r)))
    if not out and not left:
        raise io.MapClickError(f"the hit table has no hits in clip {clip_name}")
    return out, left


class WallMarkSession(mk.MarkSession):
    """One page's wall marks: the bounce marks' session with the wall's statuses and file, and no held-out points."""

    SCHEMA = SCHEMA
    OUT_FILE = OUT_FILE
    STATUSES = STATUSES
    STATUS_WORDS = STATUS_WORDS
    NOTE = NOTE
    MODE = "wall"

    def _floor_points_in_fit(self) -> list[str]:
        return []

    def held_out(self, name: Any, xy: Any, frame: Any) -> None:
        raise io.MapClickError("wall marks take no held-out points (they are for the floor map's test)")

    def problems(self) -> list[str]:
        if not self.marks:
            return ["nothing marked yet: mark a hit"]
        return []

    def state(self) -> dict[str, Any]:
        out = super().state()
        out["held_items"], out["held"] = [], {}
        return out

    def document(self, date: str) -> dict[str, Any]:
        """The wall marks file's content (module doc)."""
        hits = {}
        for hid in self.hit_ids:
            m = self.marks.get(hid)
            if m is None:
                hits[hid] = {"status": NOT_MARKED, "frame": None, "u": None, "v": None}
            elif m["status"] == VISIBLE:
                hits[hid] = {"status": VISIBLE, "frame": int(m["frame"]), "u": float(m["xy"][0]),
                             "v": float(m["xy"][1])}
            else:
                hits[hid] = {"status": m["status"], "frame": None, "u": None, "v": None}
        return {"schema": SCHEMA, "report_only": True, "what": NOTE, "source": maps.SOURCE, "clicked_by": self.by,
                "verified_by_mapclick": False, "date": date, "session": self.folder.name, "spot": self.spot,
                "clip": self.clip, "image_size": list(self.size), "fps": round(self.fps, 4),
                "hits_from": self.hits_from, "statuses": dict(STATUS_WORDS), "hits": hits,
                "left_out_hits": self.left_out, "counts": self.counts()}


def save_message(res: dict[str, Any]) -> str:
    c = res["counts"]
    parts = [f"Saved the wall marks to {res['path']}" + (f" (backup {res['backup']})" if res.get("backup") else ""),
             f"{c[VISIBLE]} marked visible, {c['not_visible']} not visible, {c['unclear']} unclear, "
             f"{c[NOT_MARKED]} not marked yet"]
    if res.get("machine_words"):
        parts.append(f"mapclick.walltest will call them PREDICTED: {res['machine_words']}")
    parts.append("These are a person's marks; mapclick cannot verify them")
    return ". ".join(parts) + "."


def marks_path(name: str, processed_root: Path = io.PROCESSED) -> Path:
    return mk.marks_path(name, processed_root, OUT_FILE)
