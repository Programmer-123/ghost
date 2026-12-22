"""The box's notebook: one line per hit, written to disk before anything else happens. Owner: aryan.

A session is a folder: shots.jsonl (one JSON object per line, only ever added to), session.json (what the box was
told) and iq/ (the raw radar samples of every hit, so a better reader can go back over old sessions). A set is the
coach's word for a run of balls: "before", "after" or "other", which is what the report compares. A mark is the
coach's own call on one ball, in the target or not, tapped on the page: it is a line of its own in shots.jsonl.
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import core

SHOT_SCHEMA = "coachkit-shot-v1"
MARK_SCHEMA = "coachkit-mark-v1"
SETS = ("before", "after", "other")
MARKS = ("in", "out", "")
CSV_COLUMNS = ("shot", "set", "player", "t_unix_s", "speed_mph", "speed_mps", "sd_mps", "read", "why", "by_hand",
               "label")


class Store:
    """One session on disk. Every write is flushed to the card, so pulling the power loses at most one shot."""

    def __init__(self, folder: str | Path, label: str, meta: dict[str, Any] | None = None) -> None:
        if label not in (core.MOCK, core.MEASURED):
            raise core.KitError(f"a session is {core.MOCK} or {core.MEASURED}, not {label!r}")
        self.folder = Path(folder)
        self.label = label
        (self.folder / "iq").mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "shots.jsonl"
        self._lock = threading.Lock()
        self.rows: list[dict[str, Any]] = load(self.path) if self.path.exists() else []
        if any(r["label"] != label for r in self.rows):
            raise core.KitError(f"{self.folder} already holds {self.rows[0]['label']} shots: start a new folder")
        self.set_name, self.player = "other", ""
        self.clock_shift, self.clock = 0.0, "box"  # the box has no internet, so its own clock can be days out
        if self.rows:
            self.set_name, self.player = self.rows[-1]["set"], self.rows[-1]["player"]
        head = {"schema": "coachkit-session-v1", "report_only": core.REPORT_ONLY, "label": label, **(meta or {})}
        if not (self.folder / "session.json").exists():
            (self.folder / "session.json").write_text(json.dumps(head, indent=2) + "\n", encoding="utf-8")

    def choose(self, set_name: str, player: str) -> None:
        if set_name not in SETS:
            raise core.KitError(f"a set is one of {', '.join(SETS)}")
        player = " ".join(str(player).split())[:40]
        with self._lock:
            self.set_name, self.player = set_name, player

    def set_clock(self, phone_unix_s: float) -> None:
        """Take the time from the coach's phone. Shots already written keep the time they have."""
        if not 1.7e9 < phone_unix_s < 4.1e9:
            raise core.KitError("that is not a time in this century")
        with self._lock:
            self.clock_shift, self.clock = phone_unix_s - time.time(), "phone"

    def add(self, speed: float | None, sd: float | None, why: str, t_unix: float | None = None,
            iq: np.ndarray | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            k = len(self.rows) + 1
            row = {"schema": SHOT_SCHEMA, "report_only": core.REPORT_ONLY, "label": self.label, "shot": k,
                   "set": self.set_name, "player": self.player,
                   "t_unix_s": round((time.time() if t_unix is None else t_unix) + self.clock_shift, 4),
                   "clock": self.clock,
                   "speed_mps": None if speed is None else round(speed, 3),
                   "sd_mps": None if sd is None else round(sd, 3), "why": why, "mark": "", **(extra or {})}
            if iq is not None:
                pair = np.stack([iq.real, iq.imag]).astype(np.int16)
                np.save(self.folder / "iq" / f"{k:04d}.npy", pair)
                row["iq"] = f"iq/{k:04d}.npy"
            self._write(row)
            self.rows.append(row)
            return row

    def _write(self, line: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def mark(self, shot: int, value: str) -> None:
        """The coach's call on one ball: "in", "out" (the net counts as out) or "" to take it back."""
        if value not in MARKS:
            raise core.KitError("a ball is marked in, out or not at all")
        with self._lock:
            if not 1 <= shot <= len(self.rows):
                raise core.KitError(f"there is no hit {shot}")
            self._write({"schema": MARK_SCHEMA, "shot": shot, "mark": value})
            self.rows[shot - 1]["mark"] = value

    def snapshot(self) -> dict[str, Any]:
        """What the coach's phone shows."""
        with self._lock:
            rows = list(self.rows)
            set_name, player = self.set_name, self.player
        sets = {}
        for name in SETS:
            here = [r for r in rows if r["set"] == name and r["player"] == player]
            got = [r["speed_mps"] for r in here if r["speed_mps"] is not None]
            marked = [r["mark"] for r in here if r.get("mark")]
            sets[name] = {"hits": len(here), "read": len(got), "marked": len(marked), "in": marked.count("in"),
                          "median_mph": round(float(np.median(got)) / core.MPH, 1) if got else None}
        return {"label": self.label, "set": set_name, "player": player, "sets": sets,
                "recent": [{"shot": r["shot"], "set": r["set"], "why": r["why"], "mark": r.get("mark", ""),
                            "mph": None if r["speed_mps"] is None else round(r["speed_mps"] / core.MPH, 1)}
                           for r in rows[-12:]][::-1]}

    def csv_text(self) -> str:
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        with self._lock:
            rows = list(self.rows)
        for r in rows:
            v = r["speed_mps"]
            name = r["player"]
            if name[:1] in "=+-@\t":  # a spreadsheet would run it as a formula
                name = "'" + name if name else name
            w.writerow([r["shot"], r["set"], name, r["t_unix_s"], None if v is None else round(v / core.MPH, 1),
                        v, r["sd_mps"], v is not None, r["why"], r.get("mark", ""), r["label"]])
        return out.getvalue()


def load(path: str | Path) -> list[dict[str, Any]]:
    """The shots in a shots.jsonl. A half-written last line (the power went) is dropped; any other bad line stops."""
    path = Path(path)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise core.KitError(f"cannot read {path}: {exc.strerror}") from exc
    rows = []
    for k, ln in enumerate(lines):
        if not ln.strip():
            continue
        try:
            row = json.loads(ln)
        except json.JSONDecodeError as exc:
            if k == len(lines) - 1:
                break
            raise core.KitError(f"{path} line {k + 1} is not a shot: the file has been changed by hand") from exc
        if row.get("schema") == MARK_SCHEMA and 1 <= row["shot"] <= len(rows):
            rows[row["shot"] - 1]["mark"] = row["mark"]
            continue
        if row.get("schema") != SHOT_SCHEMA:
            raise core.KitError(f"{path} line {k + 1} has schema {row.get('schema')!r}, not {SHOT_SCHEMA}")
        rows.append(row)
    return rows
