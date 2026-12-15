"""Bounce marks: where a person sees each hit's ball first touch the floor, for bounce's court test. Owner: aryan.

The page (markpage.py) walks the hits of one clip. For each it opens the frames after the wall moment, from
bounce's bounces.json (its t_wall_made_s) or, without one, from the hit table's wall sound. When bounce found a
bounce it shows only the frame window around bounce's frame (FOUND_HALF either side), never bounce's pixel or floor
point, so the person's mark is their own. The person clicks the ball's centre at its first floor contact, or says
the bounce is not visible, the ball was gathered on the racket, or it is unclear. The person may also click painted
floor points to hold out of the floor map for Metric B (bounce.courttest refits the map without them).

Saved to data/processed/mapclick/<session>/bounce_marks.yaml (SCHEMA): source hand-clicked, clicked_by, date, clip,
and per hit {frame, u, v, status}, plus held_out {name: {frame, u, v}}. A marks file already there is resumed when it
is the same person's for the same clip and spot; anyone else's is refused unless --replace. The first save over a
file that was there before the page opened writes a backup beside it; a file that changed on disk while the page was
open is never overwritten. mapclick cannot verify who marked, or that a mark is on the ball.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mapclick import floormap as fm
from mapclick import io
from mapclick import maps
from mapclick import points as pt
from mapclick.session import ClickSession

SCHEMA = "mapclick-bounce-marks-v1"
OUT_FILE = "bounce_marks.yaml"
VISIBLE = "visible"
NOT_MARKED = "not_marked"
STATUSES = (VISIBLE, "not_visible", "gathered_on_racket", "unclear")
STATUS_WORDS = {VISIBLE: "the ball's centre clicked at its first floor contact", "not_visible": "bounce not visible",
                "gathered_on_racket": "ball gathered on the racket", "unclear": "unclear",
                NOT_MARKED: "not marked yet"}
WINDOW_S = 1.0  # the frames shown after the wall moment (bounce.finder.WINDOW_S)
START_FRAMES = 2  # the window opens this many frames after the wall moment (bounce.finder.START_FRAMES)
FOUND_HALF = 3  # bounce's found frame is shown only as a window this many frames either side (its sheets' -3..+3)
HEARD_LEAD_S = 0.03  # without bounces.json: the ball met the wall up to this long before its sound (10 m at 343 m/s)
NOTE = ("a person's marks, made with mapclick; mapclick cannot verify who marked them or that each mark is on the "
        "ball. bounce's own floor points were hidden while marking")
HELD_NOTE = ("painted floor points clicked to test the floor map (Metric B); bounce.courttest refits the map without "
             "them, so a point that is also in the session's floor_px is left out of that fit")


@dataclass(frozen=True)
class Hit:
    """One hit to mark: the frames to show, and bounce's found frame window (never its point)."""

    id: str
    first: int
    last: int
    wall_frame: int | None
    found_window: tuple[int, int] | None
    note: str


# ---- the hits to mark -------------------------------------------------------------------------------------------

def read_json(path: Path) -> dict[str, Any]:
    p = io.no_trials(Path(path).expanduser())
    if p.is_symlink() or not p.is_file():
        raise io.MapClickError(f"{p}: no such file (give bounce's bounces.json, or leave out --bounces)")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise io.MapClickError(f"{p}: cannot read it as JSON ({exc})") from exc
    if not isinstance(data, dict) or not isinstance(data.get("bounces"), list):
        raise io.MapClickError(f"{p}: not a bounces.json (no bounces list): give the file python -m bounce wrote")
    return data


def read_hit_rows(path: Path) -> list[dict[str, Any]]:
    from coach.hits import read_parquet

    p = io.no_trials(Path(path).expanduser())
    if not p.is_file():
        raise io.MapClickError(f"{p}: no hit table (build the session with python -m measure.build, or give --hits)")
    return read_parquet(p)


def default_hits(folder: Path) -> Path:
    from measure.fixes import processed_dir_for

    proc = processed_dir_for(folder)
    if proc is None:
        raise io.MapClickError(f"{folder} is not under data/raw/sessions: give --hits <hits.parquet>")
    return proc / "hits.parquet"


def _same_clip(a: Any, b: str) -> bool:
    return Path(str(a or "")).stem.lower() == Path(b).stem.lower()


def _window(clock: Any, made: float, n_frames: int, lead: int) -> tuple[int, int, int] | None:
    i = clock.index_of(made)
    if i is None or i >= n_frames:
        return None
    end = clock.index_of(min(made + WINDOW_S, float(clock.t[-1])))
    last = min(n_frames - 1, n_frames - 1 if end is None else end)
    return int(i), min(int(i) + lead, last), last


def hits_from_bounces(data: dict[str, Any], clip_name: str, clock: Any, n_frames: int,
                      hit_clips: dict[str, str] | None = None) -> tuple[list[Hit], list[dict[str, str]]]:
    """The hits of clip_name in bounce's bounces.json, and those left out with why. Only the found frame is kept from
    each bounce (as a window): its pixel and floor point are never read into the page."""
    clips = [str(c) for c in (data.get("clips") or {})]
    if clips and not any(_same_clip(c, clip_name) for c in clips):
        raise io.MapClickError(f"bounces.json was made from {', '.join(clips)}, not {clip_name}: give that clip")
    rows = [r for r in data["bounces"] if isinstance(r, dict)]
    if len(clips) > 1:
        if hit_clips is None:
            raise io.MapClickError(f"bounces.json covers {len(clips)} clips: give --hits <hits.parquet> so mapclick "
                                   f"knows which hits are in {clip_name}")
        rows = [r for r in rows if _same_clip(hit_clips.get(str(r.get("hit_id")), ""), clip_name)]
    out: list[Hit] = []
    left: list[dict[str, str]] = []
    for r in rows:
        hid = str(r.get("hit_id"))
        made = r.get("t_wall_made_s")
        w = _window(clock, float(made), n_frames, START_FRAMES) if isinstance(made, (int, float)) and math.isfinite(
            made) else None
        if w is None:
            left.append({"hit_id": hid, "why": f"no wall moment in this clip (bounce: {r.get('why') or 'none'})"})
            continue
        fw = None
        if r.get("found") is True and isinstance(r.get("frame"), int):
            f = int(r["frame"])
            fw = (max(0, f - FOUND_HALF), min(n_frames - 1, f + FOUND_HALF))
        note = (f"bounce found a bounce in frames {fw[0]} to {fw[1]}; its floor point is hidden, so your mark is "
                "your own" if fw else "bounce found no bounce for this hit")
        out.append(Hit(hid, w[1], w[2], w[0], fw, note))
    return out, left


def hits_from_table(rows: list[dict[str, Any]], clip_name: str, clock: Any,
                    n_frames: int) -> tuple[list[Hit], list[dict[str, str]]]:
    """The hits of clip_name in the hit table (no bounces.json): the frames from HEARD_LEAD_S before the wall sound
    to WINDOW_S after it."""
    out: list[Hit] = []
    left: list[dict[str, str]] = []
    for r in rows:
        if not _same_clip(r.get("clip"), clip_name):
            continue
        hid = str(r.get("hit_id"))
        tw = r.get("t_wall_s")
        w = _window(clock, float(tw) - HEARD_LEAD_S, n_frames, 0) if isinstance(tw, (int, float)) and math.isfinite(
            tw) else None
        if w is None:
            left.append({"hit_id": hid, "why": "no wall sound in this clip"})
            continue
        out.append(Hit(hid, w[1], w[2], w[0], None, "no bounces.json: the frames after the wall sound"))
    if not out and not left:
        raise io.MapClickError(f"the hit table has no hits in clip {clip_name}")
    return out, left


# ---- one page's marks -------------------------------------------------------------------------------------------

def marks_path(name: str, processed_root: Path = io.PROCESSED, out_file: str = OUT_FILE) -> Path:
    return io._no_links(Path(processed_root), io.OUT_DIR, name, out_file)


def provenance_words(by: str) -> str:
    """bounce's own words when the marks would not count as a person's ('' when they would)."""
    return fm.machine_made({"source": maps.SOURCE, "clicked_by": by})


class MarkSession:
    """One page's bounce marks. The class attributes are what a marks file of this kind is (mapclick.wallmarks's
    WallMarkSession sets its own); with these, nothing here differs from the bounce marks as first written."""

    SCHEMA = SCHEMA
    OUT_FILE = OUT_FILE
    STATUSES = STATUSES
    STATUS_WORDS = STATUS_WORDS
    NOTE = NOTE
    MODE = "bounce"

    def __init__(self, frames: Any, folder: Path, spot: str, by: str, *, clip_name: str, hits: list[Hit],
                 hits_from: str, left_out: list[dict[str, str]] | None = None, replace: bool = False,
                 start_frame: int = 0, raw_root: Path = io.RAW_SESSIONS, processed_root: Path = io.PROCESSED):
        self.frames = frames
        self.folder = Path(folder)
        self.spot = io.check_spot(spot)
        self.by = io.check_by(by)
        self.clip = clip_name
        self.replace = bool(replace)
        self.raw = io.read_session(self.folder)
        self.out = marks_path(self.folder.name, processed_root, self.OUT_FILE)
        self.eye = io.eye_path(self.folder, raw_root)
        self.size = tuple(int(v) for v in frames.size)
        self.n_frames = int(frames.n_frames)
        self.fps = float(frames.fps)
        self.hits = list(hits)
        self.hit_ids = [h.id for h in self.hits]
        if len(set(self.hit_ids)) != len(self.hit_ids):
            raise io.MapClickError("the hit list names a hit twice: fix the hit table first")
        self.hits_from = hits_from
        self.left_out = list(left_out or [])
        self.start_frame = min(max(0, int(start_frame)), self.n_frames - 1)
        self.in_fit = self._floor_points_in_fit()
        self.marks: dict[str, dict[str, Any]] = {}
        self.held: dict[str, tuple[float, float, int]] = {}
        self.history: list[tuple[str, str, Any]] = []
        self.saved: list[dict[str, Any]] = []
        self.version = 0
        self.lock = threading.RLock()
        self.before = self.out.read_bytes() if self.out.exists() else None
        self.written: bytes | None = None
        self.resumed = False
        if self.before is not None:
            self._resume_or_refuse()

    def _floor_points_in_fit(self) -> list[str]:
        """The floor points in the session's floor_px for this spot (bounce fits its map from them)."""
        data = io.read_yaml_text(self.eye)[1]
        block = next((v for k, v in (data.get("floor_px") or {}).items() if io.same_spot(k, self.spot)), None)
        return sorted(k for k in block if k in fm.FLOOR_POINTS) if isinstance(block, dict) else []

    def _resume_or_refuse(self) -> None:
        old = io.read_yaml_text(self.out)[1]
        same = (old.get("schema") == self.SCHEMA and old.get("clicked_by") == self.by and old.get("clip") == self.clip
                and str(old.get("spot")) == self.spot)
        if self.replace:
            return
        if not same:
            raise io.MapClickError(f"{self.out} already holds {self.MODE} marks (clicked_by {old.get('clicked_by')!r}, "
                                   f"clip {old.get('clip')!r}, spot {old.get('spot')!r}): pass --replace to start "
                                   "again (the old file is backed up on the first save)")
        for hid, m in (old.get("hits") or {}).items():
            hid = str(hid)
            if hid not in self.hit_ids or not isinstance(m, dict) or m.get("status") not in self.STATUSES:
                continue
            if m["status"] == VISIBLE:
                self.marks[hid] = {"status": VISIBLE, "frame": self._frame(m.get("frame")),
                                   "xy": self._xy([m.get("u"), m.get("v")])}
            else:
                self.marks[hid] = {"status": m["status"], "frame": None, "xy": None}
        for name, q in (old.get("held_out") or {}).items():
            if name in fm.FLOOR_POINTS and isinstance(q, dict):
                u, v = self._xy([q.get("u"), q.get("v")])
                self.held[str(name)] = (u, v, self._frame(q.get("frame")))
        self.resumed = True

    # ---- inputs (the click page's own checks) -------------------------------------------------------------------

    def _xy(self, xy: Any) -> tuple[float, float]:
        return ClickSession._xy(self, xy)  # type: ignore[arg-type]  # uses only size

    def _frame(self, frame: Any) -> int:
        return ClickSession._frame(self, frame)  # type: ignore[arg-type]  # uses only n_frames

    def _hit(self, hit: Any) -> str:
        if str(hit) not in self.hit_ids:
            raise io.MapClickError(f"unknown hit {hit!r}")
        return str(hit)

    def _changed(self) -> None:
        self.version += 1

    def mark(self, hit: Any, xy: Any, frame: Any) -> None:
        """The ball's centre at its first floor contact, on this frame."""
        with self.lock:
            hid = self._hit(hit)
            q, f = self._xy(xy), self._frame(frame)
            self.history.append(("hit", hid, self.marks.get(hid)))
            self.marks[hid] = {"status": VISIBLE, "frame": f, "xy": q}
            self._changed()

    def set_status(self, hit: Any, status: Any) -> None:
        with self.lock:
            hid = self._hit(hit)
            if status not in self.STATUSES or status == VISIBLE:
                raise io.MapClickError(f"status must be one of {', '.join(self.STATUSES[1:])} (or click the ball), got "
                                       f"{status!r}")
            self.history.append(("hit", hid, self.marks.get(hid)))
            self.marks[hid] = {"status": str(status), "frame": None, "xy": None}
            self._changed()

    def held_out(self, name: Any, xy: Any, frame: Any) -> None:
        """A painted floor point clicked to test the floor map (Metric B)."""
        with self.lock:
            if name not in fm.FLOOR_POINTS:
                raise io.MapClickError(f"unknown floor point {name!r}: held-out points are painted floor points")
            q, f = self._xy(xy), self._frame(frame)
            self.history.append(("held", str(name), self.held.get(str(name))))
            self.held[str(name)] = (q[0], q[1], f)
            self._changed()

    def undo(self) -> str:
        with self.lock:
            if not self.history:
                return "nothing to undo"
            kind, key, old = self.history.pop()
            store: dict[str, Any] = self.marks if kind == "hit" else self.held
            if old is None:
                store.pop(key, None)
            else:
                store[key] = old
            self._changed()
            return f"undid the {'mark of hit' if kind == 'hit' else 'held-out click on'} {key}"

    # ---- state and saving ---------------------------------------------------------------------------------------

    def counts(self) -> dict[str, int]:
        out = {s: 0 for s in (*self.STATUSES, NOT_MARKED)}
        for hid in self.hit_ids:
            out[self.marks.get(hid, {}).get("status", NOT_MARKED)] += 1
        return out

    def problems(self) -> list[str]:
        if not self.marks and not self.held:
            return ["nothing marked yet: mark a hit (or click a held-out floor point)"]
        return []

    def state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "meta": {"mode": self.MODE, "session": self.folder.name, "spot": self.spot, "clip": self.clip,
                         "size": list(self.size), "n_frames": self.n_frames, "fps": self.fps, "by": self.by,
                         "start_frame": self.start_frame, "writes": [str(self.out)], "mock": bool(self.raw.get("mock")),
                         "note": self.NOTE, "hits_from": self.hits_from, "left_out": self.left_out,
                         "resumed": self.resumed, "machine_words": provenance_words(self.by)},
                "hits": [asdict(h) for h in self.hits],
                "marks": {k: {"status": m["status"], "frame": m["frame"], "xy": None if m["xy"] is None else list(
                    m["xy"])} for k, m in self.marks.items()},
                "held_items": [{"name": n, "help": pt.HELP[n], "in_fit": n in self.in_fit} for n in pt.FLOOR_ORDER],
                "held": {k: {"xy": [u, v], "frame": f} for k, (u, v, f) in self.held.items()},
                "counts": self.counts(), "problems": self.problems(), "can_save": not self.problems(),
                "saved": self.saved, "version": self.version,
            }

    def document(self, date: str) -> dict[str, Any]:
        """The marks file's content (module doc)."""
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
        held = {k: {"frame": int(f), "u": float(u), "v": float(v)} for k, (u, v, f) in sorted(self.held.items())}
        return {"schema": SCHEMA, "report_only": True, "what": NOTE, "source": maps.SOURCE, "clicked_by": self.by,
                "verified_by_mapclick": False, "date": date, "session": self.folder.name, "spot": self.spot,
                "clip": self.clip, "image_size": list(self.size), "fps": round(self.fps, 4),
                "hits_from": self.hits_from, "statuses": dict(STATUS_WORDS), "hits": hits, "held_out": held,
                "held_out_note": HELD_NOTE, "floor_points_in_fit": list(self.in_fit), "left_out_hits": self.left_out,
                "counts": self.counts()}

    def save(self) -> dict[str, Any]:
        import yaml

        with self.lock:
            if self.problems():
                raise io.MapClickError("not saved: " + "; ".join(self.problems()))
            date = datetime.now(timezone.utc).isoformat(timespec="seconds")
            doc = self.document(date)
            data = yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, allow_unicode=False).encode("utf-8")
            if yaml.safe_load(data) != doc:
                raise io.MapClickError("the marks did not read back as written, so nothing was saved")
            if self.out.is_symlink():
                raise io.UnsafePathError(f"{self.out} is a symlink: mapclick never writes through one")
            now = self.out.read_bytes() if self.out.exists() else None
            expect = self.written if self.written is not None else self.before
            if now is not None and now != expect:
                raise io.MapClickError(f"{self.out} changed on disk while the page was open: nothing was written; "
                                       "stop the page and start it again")
            backup = None
            if now is not None and self.written is None:
                backup = str(io.backup(self.out, now))
            self.out.parent.mkdir(parents=True, exist_ok=True)
            if now is None:
                with open(self.out, "xb") as f:
                    f.write(data)
            else:
                io._replace(self.out, data)
            if yaml.safe_load(self.out.read_bytes()) != doc:  # read back; the old file goes back if it differs
                if now is None:
                    self.out.unlink()
                else:
                    io._replace(self.out, now)
                raise io.MapClickError("the saved marks did not read back: the old file was put back")
            self.written = data
            res = {"path": str(self.out), "backup": backup, "date": date, "counts": doc["counts"],
                   "held_out": sorted(self.held), "machine_words": provenance_words(self.by)}
            self.saved.append(res)
            return res


def save_message(res: dict[str, Any]) -> str:
    c = res["counts"]
    parts = [f"Saved the bounce marks to {res['path']}" + (f" (backup {res['backup']})" if res.get("backup") else ""),
             f"{c[VISIBLE]} marked visible, {c['not_visible']} not visible, {c['gathered_on_racket']} gathered on "
             f"the racket, {c['unclear']} unclear, {c[NOT_MARKED]} not marked yet; {len(res['held_out'])} held-out "
             "floor points"]
    if res.get("machine_words"):
        parts.append(f"bounce.courttest will call them PREDICTED: {res['machine_words']}")
    parts.append("These are a person's marks; mapclick cannot verify them")
    return ". ".join(parts) + "."
