"""One page's work: the clicks for one session, phone spot and clip, their undo, the live check and the save.
Owner: aryan.

The clicks live in memory while the page is open (a reload keeps them; stopping the command loses unsaved ones).
Save writes only what mapclick/io.py allows, re-reads it through measure's and bounce's own readers, and refuses
to save while either map lacks points or a click is flagged (unless the person says to save with flagged clicks).
A block this same page wrote earlier may be saved over again (each time after a new backup); any other existing
block for the spot needs --replace.
"""

from __future__ import annotations

import math
import threading
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from measure.fixes import wall_map
from measure.pilot import load_eye

from mapclick import floormap as fm
from mapclick import io
from mapclick import maps
from mapclick import points as pt

MAX_LINE_CLICKS = 20


class ClickSession:
    def __init__(self, frames: Any, folder: Path, spot: str, by: str, *, clip_name: str, apply: bool = False,
                 replace: bool = False, start_frame: int = 0, raw_root: Path = io.RAW_SESSIONS,
                 processed_root: Path = io.PROCESSED):
        self.frames = frames
        self.folder = Path(folder)
        self.spot = io.check_spot(spot)
        self.by = io.check_by(by)
        self.clip = clip_name
        self.apply, self.replace = bool(apply), bool(replace)
        self.raw = io.read_session(self.folder)
        self.out = io.out_path(self.folder.name, processed_root)
        self.eye = io.eye_path(self.folder, raw_root)
        if self.apply and not (self.folder / "session.yaml").is_file():
            raise io.MapClickError(f"--apply needs {self.folder}/session.yaml (bounce reads it to check the floor "
                                   "map): answer the session questions first (python -m measure.pilot ask)")
        self.eye_before = self.eye.read_bytes() if self.eye.exists() else None
        if self.apply and not self.replace:
            there = io.existing_spots(io.read_yaml_text(self.eye)[1], self.spot, ["wall_px", "floor_px"])
            if there:
                raise io.MapClickError(f"{self.eye} already has spot {self.spot} in {', '.join(there)}: pass "
                                       "--replace to replace it (a backup is written first), or leave out --apply")
        self.size = tuple(int(v) for v in frames.size)
        self.n_frames = int(frames.n_frames)
        self.start_frame = min(max(0, int(start_frame)), self.n_frames - 1)
        self.items = pt.items()
        self.point_ids = {i.id for i in self.items if i.kind == "point"}
        self.points: dict[str, tuple[float, float]] = {}
        self.point_frame: dict[str, int] = {}
        self.lines: dict[str, list[tuple[float, float, int]]] = {}
        self.skipped: set[str] = set()
        self.history: list[tuple[Any, ...]] = []
        self.saved: list[dict[str, Any]] = []
        self.ours: dict[str, dict[str, Any]] = {}  # file -> the blocks this page last wrote there
        self.version = 0
        self._check: tuple[int, dict[str, Any]] | None = None
        self.lock = threading.RLock()

    # ---- inputs -----------------------------------------------------------------------------------------------

    def _xy(self, xy: Any) -> tuple[float, float]:
        try:
            u, v = (float(c) for c in xy)
        except (TypeError, ValueError) as exc:
            raise io.MapClickError(f"a click must be [x, y] pixels, got {xy!r}") from exc
        w, h = self.size
        if not (math.isfinite(u) and math.isfinite(v) and -0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5):
            raise io.MapClickError(f"the click [{u}, {v}] is outside the frame ({w} x {h})")
        return round(u, 2), round(v, 2)

    def _frame(self, frame: Any) -> int:
        try:
            f = int(frame)
        except (TypeError, ValueError) as exc:
            raise io.MapClickError(f"frame must be a whole number, got {frame!r}") from exc
        if not 0 <= f < self.n_frames:
            raise io.MapClickError(f"frame {f} is outside the clip (0 to {self.n_frames - 1})")
        return f

    def _changed(self) -> None:
        self.version += 1

    def click(self, name: Any, xy: Any, frame: Any) -> None:
        with self.lock:
            if name not in self.point_ids:
                raise io.MapClickError(f"unknown point {name!r}")
            q, f = self._xy(xy), self._frame(frame)
            self.history.append(("point", name, self.points.get(name), self.point_frame.get(name),
                                 name in self.skipped))
            self.points[name], self.point_frame[name] = q, f
            self.skipped.discard(name)
            self._changed()

    def line(self, name: Any, xy: Any, frame: Any) -> None:
        with self.lock:
            if name not in pt.LINE_ORDER:
                raise io.MapClickError(f"unknown line {name!r}")
            have = self.lines.setdefault(str(name), [])
            if len(have) >= MAX_LINE_CLICKS:
                raise io.MapClickError(f"line {name} already has {MAX_LINE_CLICKS} clicks")
            q, f = self._xy(xy), self._frame(frame)
            have.append((q[0], q[1], f))
            self.history.append(("line", name))
            self._changed()

    def skip(self, name: Any) -> None:
        with self.lock:
            if name not in self.point_ids:
                raise io.MapClickError(f"unknown point {name!r}")
            self.history.append(("skip", name, self.points.get(name), self.point_frame.get(name),
                                 name in self.skipped))
            self.points.pop(name, None)
            self.point_frame.pop(name, None)
            self.skipped.add(name)
            self._changed()

    def undo(self) -> str:
        with self.lock:
            if not self.history:
                return "nothing to undo"
            h = self.history.pop()
            if h[0] == "line":
                self.lines[h[1]].pop()
                if not self.lines[h[1]]:
                    del self.lines[h[1]]
                self._changed()
                return f"undid a click on line {h[1]}"
            _, name, q, f, was_skipped = h
            if q is None:
                self.points.pop(name, None)
                self.point_frame.pop(name, None)
            else:
                self.points[name], self.point_frame[name] = q, f
            if was_skipped:
                self.skipped.add(name)
            else:
                self.skipped.discard(name)
            self._changed()
            return f"undid {'the skip of' if h[0] == 'skip' else 'the click on'} {name}"

    # ---- the check --------------------------------------------------------------------------------------------

    def line_pixels(self) -> dict[str, list[tuple[float, float]]]:
        return {k: [(u, v) for u, v, _ in qs] for k, qs in self.lines.items() if qs}

    def check(self) -> dict[str, Any]:
        with self.lock:
            if self._check is None or self._check[0] != self.version:
                self._check = (self.version, maps.check(dict(self.points), self.line_pixels(), self.size,
                                                        raw=self.raw, by=self.by))
            return self._check[1]

    def state(self) -> dict[str, Any]:
        with self.lock:
            return {
                "meta": {"session": self.folder.name, "spot": self.spot, "clip": self.clip, "size": list(self.size),
                         "n_frames": self.n_frames, "fps": self.frames.fps, "by": self.by, "apply": self.apply,
                         "replace": self.replace, "start_frame": self.start_frame,
                         "writes": [str(self.out)] + ([str(self.eye)] if self.apply else []),
                         "mock": bool(self.raw.get("mock")), "note": maps.PLAIN_NOTE},
                "items": [asdict(i) for i in self.items],
                "points": {k: {"xy": list(q), "frame": self.point_frame[k]} for k, q in self.points.items()},
                "skipped": sorted(self.skipped),
                "lines": {k: [{"xy": [u, v], "frame": f} for u, v, f in qs] for k, qs in self.lines.items()},
                "check": self.check(), "saved": self.saved, "version": self.version,
            }

    # ---- saving -----------------------------------------------------------------------------------------------

    def _frames_used(self) -> list[int]:
        return list(self.point_frame.values()) + [f for qs in self.lines.values() for _, _, f in qs]

    def _may_replace(self, path: Path, blocks: dict[str, dict[str, Any]]) -> bool:
        """--replace, or the spot's blocks in the file are still exactly the ones this page wrote."""
        if self.replace:
            return True
        last = self.ours.get(str(path))
        if last is None:
            return False
        data = io.read_yaml_text(path)[1]
        now = {t: next((v for k, v in (data.get(t) or {}).items() if io.same_spot(k, self.spot)), None)
               for t in last}
        return now == last

    def _verify_file(self, path: Path) -> dict[str, Any]:
        data = io.read_yaml_text(path)[1]
        wm, why = wall_map(data, self.spot)
        if wm is None:
            raise io.MapClickError(f"measure.fixes.wall_map refuses it: {why}")
        m = fm.read_back_file(path, self.folder, self.raw, self.spot, self.size)
        return {"measure_wall_map": wm.basis, "bounce_floor_map_as_a_file": m.label,
                "bounce_floor_why": m.details.get("why_label", "")}

    def _verify_session(self, path: Path) -> dict[str, Any]:
        wm, why = wall_map(load_eye(self.folder), self.spot)
        if wm is None:
            raise io.MapClickError(f"measure.fixes.wall_map refuses the session's pilot_eye.yaml: {why}")
        m = fm.read_back_session(self.folder, self.spot, self.size)
        prov = m.details.get("provenance", {})
        if prov.get("clicked_by") != self.by or prov.get("source") != maps.SOURCE:
            raise io.MapClickError(f"bounce read the provenance back as {prov}, not what was written")
        return {"measure_wall_map": wm.basis, "bounce_floor_map": m.label, "bounce_floor_why": m.details.get(
                "why_label", ""), "bounce_numbers_label": fm.bounce_label(self.raw, m), "rms_px": m.rms_px}

    def save(self, allow_flagged: bool = False) -> dict[str, Any]:
        with self.lock:
            c = self.check()
            if not c["can_save"]:
                raise io.MapClickError("not saved: " + "; ".join(c["problems"]))
            if c["flagged"] and not allow_flagged:
                raise io.MapClickError(
                    "not saved: these clicks are far from where the other clicks put them: "
                    + ", ".join(c["flagged"]) + ". Re-click them or mark them not in view, or save with flagged "
                    "clicks if you are sure they are on the right marks")
            frames = self._frames_used()
            frame = maps.most_used_frame(frames)
            date = datetime.now(timezone.utc).isoformat(timespec="seconds")
            flagged = c["flagged"] if allow_flagged else []
            lines = self.line_pixels()
            wall, floor = maps.blocks(self.points, lines, by=self.by, clip=self.clip, frame=frame,
                                      frames=frames, date=date, flagged=flagged)
            once = maps.read_blocks(wall, floor, self.spot, self.size, self.raw)
            record = {"report_only": True, "what": maps.PLAIN_NOTE, "source": maps.SOURCE, "clicked_by": self.by,
                      "verified_by_mapclick": False, "clip": self.clip, "frame": frame, "frames": sorted(set(frames)),
                      "date": date, "image_size": list(self.size), "flag_px": c["flag_px"], "flagged": c["flagged"],
                      "saved_with_flagged_clicks": bool(flagged), "skipped": sorted(self.skipped),
                      "wall_errors_px": c["wall"]["errors"], "floor_errors_px": c["floor"]["errors"],
                      "floor_rms_px": c["floor"].get("rms_px"), "once_in_the_session": once}
            if c["wall"].get("cross"):
                record["cross"] = c["wall"]["cross"]
            result: dict[str, Any] = {"spot": self.spot, "date": date, "flagged": flagged, "once_in_the_session": once}
            blocks = {"wall_px": wall, "floor_px": floor, "mapclick": record}
            result["file"] = io.write_spot(self.out, self.spot, blocks, replace=self._may_replace(self.out, blocks),
                                           verify=self._verify_file)
            self.ours[str(self.out)] = {t: v[self.spot] for t, v in io.expected({}, self.spot, blocks).items()}
            if self.apply:
                eb = {"wall_px": wall, "floor_px": floor}
                result["session"] = io.write_spot(self.eye, self.spot, eb, replace=self._may_replace(self.eye, eb),
                                                  verify=self._verify_session, before=self.eye_before)
                self.eye_before = self.eye.read_bytes()
                self.ours[str(self.eye)] = {t: v[self.spot] for t, v in io.expected({}, self.spot, eb).items()}
            self.saved.append(result)
            return result
