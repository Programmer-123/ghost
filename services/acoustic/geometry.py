"""Where the phone, the player and the target were: read from a session's session.yaml.

session.yaml uses tape-measure language (distance from the front wall, from the side
wall on the forehand side, height). Inside the code everything is converted to the
court coordinates of services/physics/ball.py:

    x across: 0 = left wall -> 6.40 = right wall
    y up:     0 = floor
    z back:   0 = front wall -> 9.75 = back wall

For a right-hander the forehand side wall is the right wall (x = 6.40), so
x = 6.40 - (distance from the forehand side wall). For a left-hander it is the left wall.

Example session.yaml (all distances in metres):

    session: 2026-12-03-pilot
    hand: right
    temperature_c: 12          # optional; sound speed is 343 m/s without it
    tape_unc_m: 0.10           # how far off a tape measurement may be
    phone:
      from_front_wall_m: 9.50
      from_forehand_wall_m: 3.20
      height_m: 1.30
    hitting_spot:
      from_front_wall_m: 5.00
      from_forehand_wall_m: 1.00
      contact_height_m: 0.60   # optional; 0.60 when missing
    target:                    # on the front wall: service line, 0.8 m from the side wall
      from_forehand_wall_m: 0.80
      height_m: 1.78
    cross:                     # optional taped cross for the wall-mapping check
      from_forehand_wall_m: 1.50
      height_m: 1.00
    feed: tap                  # how the ball reached me: tap, drop or none (audit C1)
    feeds:                     # optional: a different feed for one block or clip
      B03: none                # a block name, or a clip's file name with or without its extension
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from physics.ball import COURT_LENGTH_M, COURT_WIDTH_M

SERVICE_LINE_M = 1.78  # front-wall service line height (WSF); not in ball.py
DEFAULT_SOUND_SPEED = 343.0
DEFAULT_CONTACT_HEIGHT_M = 0.60
DEFAULT_TAPE_UNC_M = 0.10
DEFAULT_TARGET = {"from_forehand_wall_m": 0.80, "height_m": SERVICE_LINE_M}
# Without a measured wall point from video, the ball's wall point is only known to be
# somewhere near the target. Half a metre either way covers a typical drive.
UNKNOWN_WALL_POINT_UNC_M = 0.50


def sound_speed(temperature_c: float | None) -> float:
    """Speed of sound in dry air, m/s. 343 m/s (about 20 C) when the temperature is unknown."""
    if temperature_c is None:
        return DEFAULT_SOUND_SPEED
    return 331.3 * math.sqrt(1.0 + temperature_c / 273.15)


@dataclass(frozen=True)
class Geometry:
    hand: str  # "right" or "left"
    phone: np.ndarray  # court xyz, m
    contact: np.ndarray  # court xyz of the usual contact point, m
    target: np.ndarray  # court xyz on the front wall (z = 0), m
    cross: np.ndarray | None = None
    temperature_c: float | None = None
    tape_unc_m: float = DEFAULT_TAPE_UNC_M
    session: str = ""
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def c(self) -> float:
        return sound_speed(self.temperature_c)

    def x_from_forehand(self, from_forehand_wall_m: float) -> float:
        return COURT_WIDTH_M - from_forehand_wall_m if self.hand == "right" else from_forehand_wall_m

    def wall_point(self, from_forehand_wall_m: float, height_m: float) -> np.ndarray:
        return np.array([self.x_from_forehand(from_forehand_wall_m), height_m, 0.0])

    def forehand_x(self, court_x: float) -> float:
        """Court x back to 'distance from the forehand side wall' (the hit table's wall_x_m)."""
        return COURT_WIDTH_M - court_x if self.hand == "right" else court_x

    def distances(self, wall_point: np.ndarray | None = None, contact: np.ndarray | None = None) -> dict:
        """d1 ball path (contact to wall), d2 sound racket to phone, d3 sound wall to phone."""
        w = self.target if wall_point is None else np.asarray(wall_point, float)
        k = self.contact if contact is None else np.asarray(contact, float)
        return {
            "d1_m": float(np.linalg.norm(w - k)),
            "d2_m": float(np.linalg.norm(k - self.phone)),
            "d3_m": float(np.linalg.norm(w - self.phone)),
        }


def _need(d: dict, key: str, where: str) -> float:
    if key not in d or d[key] is None:
        raise ValueError(f"session.yaml: {where}.{key} is missing")
    v = float(d[key])
    if not math.isfinite(v):
        raise ValueError(f"session.yaml: {where}.{key} must be a number")
    return v


def geometry_from_dict(d: dict) -> Geometry:
    hand = str(d.get("hand", "right")).lower()
    if hand not in ("right", "left"):
        raise ValueError("session.yaml: hand must be right or left")

    def x_of(from_fh: float) -> float:
        return COURT_WIDTH_M - from_fh if hand == "right" else from_fh

    ph = d.get("phone") or {}
    hs = d.get("hitting_spot") or {}
    tg = d.get("target") or DEFAULT_TARGET
    phone = np.array([
        x_of(_need(ph, "from_forehand_wall_m", "phone")),
        _need(ph, "height_m", "phone"),
        _need(ph, "from_front_wall_m", "phone"),
    ])
    contact = np.array([
        x_of(_need(hs, "from_forehand_wall_m", "hitting_spot")),
        float(hs.get("contact_height_m") or DEFAULT_CONTACT_HEIGHT_M),
        _need(hs, "from_front_wall_m", "hitting_spot"),
    ])
    target = np.array([x_of(_need(tg, "from_forehand_wall_m", "target")), _need(tg, "height_m", "target"), 0.0])
    cross = None
    if d.get("cross"):
        cr = d["cross"]
        cross = np.array([x_of(_need(cr, "from_forehand_wall_m", "cross")), _need(cr, "height_m", "cross"), 0.0])
    for name, p in (("phone", phone), ("hitting_spot", contact)):
        if not (0 <= p[0] <= COURT_WIDTH_M and 0 <= p[2] <= COURT_LENGTH_M + 1.0 and 0 <= p[1] <= 4.0):
            raise ValueError(f"session.yaml: {name} is outside the court: {p.round(2).tolist()} (court x, y, z)")
    feed_type(d)  # a bad feed: or feeds: entry fails here, when session.yaml is read
    for k, v in (d.get("feeds") or {}).items():
        _feed_value(v, f"feeds.{k}")
    temp = d.get("temperature_c")
    return Geometry(
        hand=hand,
        phone=phone,
        contact=contact,
        target=target,
        cross=cross,
        temperature_c=None if temp is None else float(temp),
        tape_unc_m=float(d.get("tape_unc_m") or DEFAULT_TAPE_UNC_M),
        session=str(d.get("session", "")),
        raw=d,
    )


FEED_TYPES = ("tap", "drop", "none")  # the same list as acoustic.events.FEED_TYPES


def _feed_value(v, where: str) -> str:
    f = str(v).strip().lower()
    if f not in FEED_TYPES:
        raise ValueError(f"session.yaml: {where} must be tap, drop or none, not {v!r}")
    return f


def feed_type(session: Geometry | dict | None, clip: str | Path | None = None) -> str | None:
    """How the ball reached the player in one recording: tap, drop or none. None when session.yaml doesn't say.

    feed: gives one for the whole session; feeds: can name another for one block or clip.
    """
    raw = session.raw if isinstance(session, Geometry) else (session or {})
    per = raw.get("feeds") or {}
    if not isinstance(per, dict):
        raise ValueError("session.yaml: feeds must map a block or clip name to tap, drop or none")
    if clip is not None:
        stem = Path(str(clip)).stem.lower()
        for k, v in per.items():  # the clip's file name, with or without its extension, any case
            if Path(str(k)).stem.lower() == stem:
                return _feed_value(v, f"feeds.{k}")
        for k, v in per.items():  # a block name inside the clip's name (GhostCapture writes GC_<time>_<block>.mov)
            if stem.endswith("_" + str(k).lower()):
                return _feed_value(v, f"feeds.{k}")
    if raw.get("feed") is None:
        return None
    return _feed_value(raw["feed"], "feed")


def load_geometry(path: str | Path) -> Geometry:
    import yaml  # PyYAML; listed in services/requirements.txt

    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    if not isinstance(d, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return geometry_from_dict(d)


# The geometry assumed for old recordings that have no session.yaml (the 14 Nov
# hackathon audio). It follows the worked example in the plan: phone at the back wall,
# centre, 1.3 m high; a right-hander hitting 5.0 m from the front wall, 1.0 m from the
# right wall. Anything computed with it is labelled ASSUMED GEOMETRY.
ASSUMED = geometry_from_dict({
    "session": "assumed",
    "hand": "right",
    "tape_unc_m": 0.5,
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
    "target": DEFAULT_TARGET,
})
