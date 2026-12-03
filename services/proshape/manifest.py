"""The curated clip list (clips.json). Tens of hand-picked clips, never a crawl.

clips.json is a list of objects, one per clip, every value a string ("" for empty). It is JSON
rather than CSV because the repo never commits CSV files. load() also reads a CSV with the same
columns, for a list you keep on your own computer.

Fields:
  id        short slug, used for file names
  url       public page of the clip (https), or empty when `file` is given
  file      optional local path to a clip you already have (relative to the repo root)
  player    who is hitting, as the source names them
  hand      the racket hand of the player(s): R or L; R+L for a match between a right-hander
            and a left-hander (players.py tells who hits by shirt colour, and the label
            page asks you once which colour is the left-hander); auto when nobody knows
            (one hand for the whole clip by a vote over its swings; a match is then taken
            as two right-handers and says so). Never decided swing by swing.
  start_s   optional start of the useful part, in clip seconds
  end_s     optional end
  slowdown  how many times slower than real time the clip plays, or auto
  view      behind, side, front, above or unknown (shown next to the comparison)
  people    1 if one player is in frame, 2 for match footage
  group     men, women or unknown: the tour the player plays on, so the player can be
            compared with men's or women's pros. Match clips are always same-tour
            pairs, so the tag holds whichever player gets tracked. Never guess it
            from a name: leave unknown unless the source says.
  shots     which shots the clip holds, so the template only uses straight drives:
              straight-drive  every forehand in it is a straight drive (e.g. a drill),
                              as the source says
              mixed           match play: each shot is labelled by where the next ball
                              was hit (rally.py); needs the court corners (court.py)
              unknown         not known: swings are measured but kept out of the template
  credit    how to credit the source on screen
  notes     anything else, e.g. "unchecked: title says forehand drive slow motion"
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

MANIFEST_PATH = Path(__file__).with_name("clips.json")
VIEWS = {"behind", "side", "front", "above", "unknown"}
GROUPS = {"men", "women", "unknown"}
SHOTS = {"straight-drive", "mixed", "unknown"}
HANDS = {"R", "L", "R+L", "auto"}
_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{1,40}$")


@dataclass(frozen=True)
class Clip:
    id: str
    url: str
    file: str
    player: str
    hand: str
    start_s: float | None
    end_s: float | None
    slowdown: float | None   # None means auto
    view: str
    people: int
    group: str
    shots: str
    credit: str
    notes: str


def _num(value: str, name: str, row_id: str) -> float | None:
    value = (value or "").strip()
    if not value or value.lower() == "auto":
        return None
    try:
        x = float(value)
    except ValueError as exc:
        raise ValueError(f"{row_id}: {name} must be a number or empty, got {value!r}") from exc
    if x < 0:
        raise ValueError(f"{row_id}: {name} must not be negative")
    return x


def parse_row(row: dict) -> Clip:
    cid = (row.get("id") or "").strip()
    if not _SLUG.match(cid):
        raise ValueError(f"Bad clip id {cid!r}: use lower-case letters, digits, - or _")
    url = (row.get("url") or "").strip()
    file = (row.get("file") or "").strip()
    if not url and not file:
        raise ValueError(f"{cid}: give a url or a local file")
    if url and not url.startswith("https://"):
        raise ValueError(f"{cid}: url must start with https://")
    hand = (row.get("hand") or "auto").strip()
    if hand not in HANDS:
        raise ValueError(f"{cid}: hand must be R, L, R+L or auto")
    start, end = _num(row.get("start_s"), "start_s", cid), _num(row.get("end_s"), "end_s", cid)
    if start is not None and end is not None and end <= start:
        raise ValueError(f"{cid}: end_s must be after start_s")
    slowdown = _num(row.get("slowdown"), "slowdown", cid)
    if slowdown is not None and slowdown == 0:
        raise ValueError(f"{cid}: slowdown must be positive or auto")
    view = (row.get("view") or "unknown").strip()
    if view not in VIEWS:
        raise ValueError(f"{cid}: view must be one of {sorted(VIEWS)}")
    people = int((row.get("people") or "1").strip())
    if people not in (1, 2):
        raise ValueError(f"{cid}: people must be 1 or 2")
    group = (row.get("group") or "unknown").strip()
    if group not in GROUPS:
        raise ValueError(f"{cid}: group must be one of {sorted(GROUPS)}")
    shots = (row.get("shots") or "unknown").strip()
    if shots not in SHOTS:
        raise ValueError(f"{cid}: shots must be one of {sorted(SHOTS)}")
    if shots == "mixed" and people != 2:
        raise ValueError(f"{cid}: shots=mixed is for match play, so people must be 2")
    if hand == "R+L" and people != 2:
        raise ValueError(f"{cid}: hand R+L is for two players, so people must be 2")
    return Clip(cid, url, file, (row.get("player") or "").strip(), hand, start, end, slowdown,
                view, people, group, shots, (row.get("credit") or "").strip(), (row.get("notes") or "").strip())


def _rows(path: Path) -> list[dict]:
    """The list's rows as dicts of strings: clips.json, or a CSV with the same columns."""
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise ValueError(f"{path.name} must be a list of clip objects")
    return [{str(k): "" if v is None else str(v) for k, v in r.items()} for r in data]


def load(path: str | Path = MANIFEST_PATH) -> list[Clip]:
    rows = [r for r in _rows(Path(path)) if any((v or "").strip() for v in r.values())]
    clips = [parse_row(r) for r in rows]
    seen = set()
    for c in clips:
        if c.id in seen:
            raise ValueError(f"Duplicate clip id {c.id}")
        seen.add(c.id)
    return clips
