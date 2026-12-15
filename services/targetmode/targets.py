"""Per-block target zones from session.yaml: read, checked and said in plain words. Owner: aryan.

The optional `targets:` map gives a block its own target box on the front wall (module doc of targetmode). The
keys are block names as the hit table's `block` column holds them (session.yaml's `blocks:` maps clips to them).
Each entry needs `from_forehand_wall_m` and `height_m`, and may give `half_width_m` and `half_height_m`. A block
without an entry uses the session's `target:`; with no `target:` either, it has no target and is not judged
(shotq would fall back to its ASSUMED default, which nobody aimed at).

The default box is shotq's zone: 0.40 m either side of the target across the wall (shotq.rule WALL_X_TOL_M) and
0.50 m above and below it (HEIGHT_TOL_M), cut off 0.15 m above the tin (TIN_CLEAR_M). They are copied here, not
imported, because nothing outside shotq may import it; tests/test_targets.py reads shotq/rule.py's text to check
they still match. Without `targets:` nothing changes anywhere: `plan(...).has_targets` is False.

Shot types (added 15 Dec 2026). An entry may instead name a shot (shots.py) and give its target as a front-wall box,
a floor landing zone (the first bounce, in court metres), or both:

    targets:
      cross:
        shot: cross-court drive
        wall: {from_forehand_wall_m: 3.6, height_m: 1.9, half_width_m: 0.5, half_height_m: 0.5}
        floor: {from_forehand_wall_m: 5.6, from_front_wall_m: 7.2, half_width_m: 0.8, half_length_m: 1.0}
      drop:
        shot: drop
        floor: preset          # the shot's preset zone (shots.py, ASSUMED); `wall: preset` works the same way

An entry with any of shot:, wall: or floor: is a shot entry, and then `plan(...).has_shots` is True; every block
of the session then has a ShotTarget (`shot_for`): its own, or its old-style box as a front-wall box with no shot
named, or the session's target as one. The old entries (the box's keys at the top of the entry) load exactly as
before, and a session with no shot entry gives exactly the old plan. The floor zone's half sizes default to
FLOOR_HALF_M. The optional top-level `camera_spot:` (coverage.py) is read by coverage.py, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from targetmode.shots import SHOTS, SIDE_WALL_WORDS, shot_id

WALL_WIDTH_M = 6.40  # front wall, side wall to side wall (physics.ball COURT_WIDTH_M)
OUT_LINE_M = 4.57  # front-wall out line (physics.ball FRONT_OUT_M)
TIN_M = 0.48  # top of the tin (physics.ball TIN_M)
SERVICE_LINE_M = 1.78  # front-wall service line (acoustic.geometry SERVICE_LINE_M)
# shotq's zone (shotq/rule.py), copied: the default box
HALF_WIDTH_M = 0.40
HALF_HEIGHT_M = 0.50
TIN_CLEAR_M = 0.15
MAX_HALF_WIDTH_M = WALL_WIDTH_M / 2
MAX_HALF_HEIGHT_M = 2.0
KEYS = ("from_forehand_wall_m", "height_m", "half_width_m", "half_height_m")
FROM_TARGETS, FROM_SESSION = "targets", "session"
COURT_LENGTH_M = 9.75  # front wall to back wall (physics.ball COURT_LENGTH_M)
FLOOR_KEYS = ("from_forehand_wall_m", "from_front_wall_m", "half_width_m", "half_length_m")
FLOOR_HALF_M = (0.50, 0.75)  # a floor zone's default half width and half length: 1.0 m across, 1.5 m long (ASSUMED)
SHOT_KEYS = ("shot", "wall", "floor")
PRESET = "preset"
WALL, FLOOR = "wall", "floor"
PART_WORDS = {WALL: "front-wall box", FLOOR: "floor zone"}


class TargetError(ValueError):
    """A `target:` or `targets:` entry that is not a box on the front wall."""


@dataclass(frozen=True)
class BlockTarget:
    """One block's target box: its centre from the forehand side wall and above the floor, and its half sizes."""
    block: str
    x_m: float
    y_m: float
    half_width_m: float = HALF_WIDTH_M
    half_height_m: float = HALF_HEIGHT_M
    source: str = FROM_TARGETS  # targets (its own entry) or session (the session's target)

    @property
    def standard_box(self) -> bool:
        """The box is shotq's own zone (so shotq's verdicts stand as they are)."""
        return math.isclose(self.half_width_m, HALF_WIDTH_M) and math.isclose(self.half_height_m, HALF_HEIGHT_M)

    @property
    def bottom_m(self) -> float:
        """The box's lowest edge: never below 0.15 m above the tin (shotq's tin clearance)."""
        return max(self.y_m - self.half_height_m, TIN_M + TIN_CLEAR_M)

    @property
    def top_m(self) -> float:
        return self.y_m + self.half_height_m

    def as_yaml(self) -> dict[str, float]:
        """The entry as session.yaml's targets: holds it (shotq's session target keys plus the box)."""
        return {"from_forehand_wall_m": self.x_m, "height_m": self.y_m, "half_width_m": self.half_width_m,
                "half_height_m": self.half_height_m}

    def words(self) -> str:
        """The target in plain words, every number as written in session.yaml."""
        box = (f"{_m(self.half_width_m)} either side and {_m(self.half_height_m)} above and below"
               + ("" if self.standard_box else " (not shotq's standard box)"))
        cut = " (cut off 0.15 m above the tin)" if self.y_m - self.half_height_m < self.bottom_m else ""
        return (f"{_m(self.x_m)} from the forehand side wall, {_m(self.y_m)} high ({_service(self.y_m)}); "
                f"the zone reaches {box}{cut}")


@dataclass(frozen=True)
class FloorZone:
    """A floor landing zone for the first bounce: its centre from the forehand side wall and from the front wall,
    and its half sizes, metres. It is cut off at the walls (a bounce is always on the floor)."""
    x_m: float
    z_m: float
    half_width_m: float = FLOOR_HALF_M[0]
    half_length_m: float = FLOOR_HALF_M[1]

    @property
    def x_lo(self) -> float:
        return max(self.x_m - self.half_width_m, 0.0)

    @property
    def x_hi(self) -> float:
        return min(self.x_m + self.half_width_m, WALL_WIDTH_M)

    @property
    def z_lo(self) -> float:
        return max(self.z_m - self.half_length_m, 0.0)

    @property
    def z_hi(self) -> float:
        return min(self.z_m + self.half_length_m, COURT_LENGTH_M)

    def as_yaml(self) -> dict[str, float]:
        return {"from_forehand_wall_m": self.x_m, "from_front_wall_m": self.z_m, "half_width_m": self.half_width_m,
                "half_length_m": self.half_length_m}

    def words(self) -> str:
        return (f"{_m(self.x_lo)} to {_m(self.x_hi)} from the forehand side wall and {_m(self.z_lo)} to "
                f"{_m(self.z_hi)} from the front wall (centre {_m(self.x_m)} across, {_m(self.z_m)} along)")


@dataclass(frozen=True)
class ShotTarget:
    """One block's shot and its target: a front-wall box, a floor zone, or both (module doc)."""
    block: str
    shot: str | None  # a shots.SHOTS id, or None when the entry names no shot
    wall: BlockTarget | None = None
    floor: FloorZone | None = None
    source: str = FROM_TARGETS
    presets: tuple[str, ...] = ()  # the parts given as `preset` (the shot's own, shots.py)

    @property
    def parts(self) -> list[str]:
        return [k for k, v in ((WALL, self.wall), (FLOOR, self.floor)) if v is not None]

    @property
    def shot_words(self) -> str:
        return SHOTS[self.shot].words if self.shot else "shot not named"

    @property
    def side_wall(self) -> bool:
        return bool(self.shot and SHOTS[self.shot].side_wall)

    def words(self) -> str:
        bits = []
        pre = f" (the {self.shot_words}'s preset)"
        if self.wall is not None:
            bits.append(f"front-wall box {self.wall.words()}" + (pre if WALL in self.presets else ""))
        if self.floor is not None:
            bits.append(f"floor zone for the first bounce {self.floor.words()}" + (pre if FLOOR in self.presets
                                                                                    else ""))
        both = "; ".join(bits) if bits else "no target"
        side = f"; {SIDE_WALL_WORDS}" if self.side_wall else ""
        need = "; in the zone needs both parts in" if len(bits) == 2 else ""
        return f"{both}{need}{side}"

    def as_yaml(self) -> dict[str, Any]:
        out: dict[str, Any] = {"shot": self.shot_words if self.shot else None}
        if self.wall is not None:
            out["wall"] = self.wall.as_yaml()
        if self.floor is not None:
            out["floor"] = self.floor.as_yaml()
        return out


@dataclass
class Plan:
    """Every block's target. `targets` holds only the blocks named under targets:."""
    has_targets: bool
    session_target: BlockTarget | None
    targets: dict[str, BlockTarget] = field(default_factory=dict)
    blocks: list[str] = field(default_factory=list)  # from session.yaml's blocks: (clip to block), in order
    unknown: list[str] = field(default_factory=list)  # targets: names no block in blocks:
    shot_targets: dict[str, ShotTarget] = field(default_factory=dict)  # every targets: entry, when has_shots

    @property
    def has_shots(self) -> bool:
        """True when any targets: entry is a shot entry (then every entry is in shot_targets)."""
        return bool(self.shot_targets)

    def for_block(self, block: str) -> BlockTarget | None:
        """The block's target: its own, else the session's, else None (no target set). For a shot entry this is its
        front-wall box (None for a floor zone alone)."""
        if block in self.shot_targets and block not in self.targets:
            return self.shot_targets[block].wall
        if block in self.targets:
            return self.targets[block]
        if self.session_target is None:
            return None
        t = self.session_target
        return BlockTarget(block, t.x_m, t.y_m, t.half_width_m, t.half_height_m, FROM_SESSION)

    def shot_for(self, block: str) -> ShotTarget | None:
        """The block's shot and target when the session has shot entries: its own, else its old-style box as a
        front-wall box (no shot named), else the session's target as one, else None."""
        if block in self.shot_targets:
            return self.shot_targets[block]
        t = self.for_block(block)
        return None if t is None else ShotTarget(block, None, t, None, t.source)


def _m(v: float) -> str:
    return f"{v:.2f} m"


def _service(y: float) -> str:
    d = y - SERVICE_LINE_M
    if abs(d) < 0.005:
        return "on the service line"
    return f"{_m(abs(d))} {'above' if d > 0 else 'below'} the service line"


def _num(v: Any, where: str, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise TargetError(f"{where}: {key} must be a number in metres (got {v!r})")
    return float(v)


def parse_entry(block: str, entry: Any, where: str, source: str = FROM_TARGETS) -> BlockTarget:
    """One target box, checked: on the front wall (shotq's own bounds for a target), reaching above the tin, and
    a box that makes sense."""
    if not isinstance(entry, dict):
        raise TargetError(f"{where}: expected from_forehand_wall_m and height_m under it (got {entry!r})")
    extra = sorted(str(k) for k in entry if k not in KEYS)
    if extra:
        raise TargetError(f"{where}: unknown key(s) {extra}; a target has only {', '.join(KEYS)}")
    for k in KEYS[:2]:
        if k not in entry:
            raise TargetError(f"{where}: {k} is missing")
    x = _num(entry["from_forehand_wall_m"], where, "from_forehand_wall_m")
    y = _num(entry["height_m"], where, "height_m")
    if not 0.0 <= x <= WALL_WIDTH_M:
        raise TargetError(f"{where}: from_forehand_wall_m {x} is off the front wall (0 to {WALL_WIDTH_M})")
    if not 0.0 < y <= OUT_LINE_M:
        raise TargetError(f"{where}: height_m {y} must be above 0 and at most {OUT_LINE_M} (the out line)")
    if y + _num(entry.get("half_height_m", HALF_HEIGHT_M), where, "half_height_m") <= TIN_M + TIN_CLEAR_M:
        raise TargetError(f"{where}: the box is all below {TIN_M + TIN_CLEAR_M:.2f} m (0.15 m above the tin), so no "
                          "drive could ever be in it")
    hw = _num(entry.get("half_width_m", HALF_WIDTH_M), where, "half_width_m")
    hh = _num(entry.get("half_height_m", HALF_HEIGHT_M), where, "half_height_m")
    if not 0.0 < hw <= MAX_HALF_WIDTH_M:
        raise TargetError(f"{where}: half_width_m {hw} must be above 0 and at most {MAX_HALF_WIDTH_M}")
    if not 0.0 < hh <= MAX_HALF_HEIGHT_M:
        raise TargetError(f"{where}: half_height_m {hh} must be above 0 and at most {MAX_HALF_HEIGHT_M}")
    return BlockTarget(block, x, y, hw, hh, source)


def plan(session_raw: dict[str, Any]) -> Plan:
    """Every block's target from session.yaml's target: and targets: (module doc). TargetError when either is not
    a box on the front wall."""
    if not isinstance(session_raw, dict):
        raise TargetError("session.yaml: expected a mapping at the top")
    tg = session_raw.get("target")
    st = None if tg is None else parse_entry("", tg, "session.yaml target", FROM_SESSION)
    blocks_map = session_raw.get("blocks")
    blocks = list(dict.fromkeys(str(v) for v in blocks_map.values())) if isinstance(blocks_map, dict) else []
    raw = session_raw.get("targets")
    if raw is None:
        return Plan(False, st, {}, blocks)
    if not isinstance(raw, dict) or not raw:
        raise TargetError("session.yaml targets: expected a map of block name to a target (or leave it out)")
    targets: dict[str, BlockTarget] = {}
    shot_targets: dict[str, ShotTarget] = {}
    for k, v in raw.items():
        where = f"session.yaml targets: {k}"
        if isinstance(v, dict) and any(key in v for key in SHOT_KEYS):
            shot_targets[str(k)] = parse_shot_entry(str(k), v, where)
        else:
            targets[str(k)] = parse_entry(str(k), v, where)
    if shot_targets:  # every entry gets a shot target: the old ones as a front-wall box with no shot named
        for k, t in targets.items():
            shot_targets[k] = ShotTarget(k, None, t, None, FROM_TARGETS)
    names = list(dict.fromkeys(str(k) for k in raw))
    unknown = [b for b in names if blocks and b not in blocks]
    shot_targets = {k: shot_targets[k] for k in names if k in shot_targets}
    return Plan(True, st, targets, blocks, unknown, shot_targets)


def parse_floor(entry: Any, where: str) -> FloorZone:
    """One floor zone, checked: its centre on the floor, its half sizes positive and no bigger than the court."""
    if not isinstance(entry, dict):
        raise TargetError(f"{where}: expected from_forehand_wall_m and from_front_wall_m under it (got {entry!r})")
    extra = sorted(str(k) for k in entry if k not in FLOOR_KEYS)
    if extra:
        raise TargetError(f"{where}: unknown key(s) {extra}; a floor zone has only {', '.join(FLOOR_KEYS)}")
    for k in FLOOR_KEYS[:2]:
        if k not in entry:
            raise TargetError(f"{where}: {k} is missing")
    x = _num(entry["from_forehand_wall_m"], where, "from_forehand_wall_m")
    z = _num(entry["from_front_wall_m"], where, "from_front_wall_m")
    hw = _num(entry.get("half_width_m", FLOOR_HALF_M[0]), where, "half_width_m")
    hl = _num(entry.get("half_length_m", FLOOR_HALF_M[1]), where, "half_length_m")
    if not 0.0 <= x <= WALL_WIDTH_M:
        raise TargetError(f"{where}: from_forehand_wall_m {x} is off the floor (0 to {WALL_WIDTH_M})")
    if not 0.0 <= z <= COURT_LENGTH_M:
        raise TargetError(f"{where}: from_front_wall_m {z} is off the floor (0 to {COURT_LENGTH_M})")
    if not 0.0 < hw <= WALL_WIDTH_M / 2:
        raise TargetError(f"{where}: half_width_m {hw} must be above 0 and at most {WALL_WIDTH_M / 2}")
    if not 0.0 < hl <= COURT_LENGTH_M / 2:
        raise TargetError(f"{where}: half_length_m {hl} must be above 0 and at most {COURT_LENGTH_M / 2}")
    return FloorZone(x, z, hw, hl)


def parse_shot_entry(block: str, entry: dict[str, Any], where: str) -> ShotTarget:
    """A shot entry (module doc): the shot by name, and its front-wall box and/or floor zone ("preset" takes the
    shot's own, ASSUMED)."""
    extra = sorted(str(k) for k in entry if k not in SHOT_KEYS)
    if extra:
        flat = [k for k in extra if k in KEYS]
        raise TargetError(f"{where}: unknown key(s) {extra}; a shot entry has only {', '.join(SHOT_KEYS)}"
                          + (" (put the front-wall box's keys under wall:)" if flat else ""))
    sid = None
    if entry.get("shot") is not None:
        sid = shot_id(entry["shot"])
        if sid is None:
            raise TargetError(f"{where}: shot {entry['shot']!r} is not one Ghost knows; use one of "
                              + ", ".join(s.words for s in SHOTS.values()))
    wall = floor = None
    presets = []
    for part in (WALL, FLOOR):
        v = entry.get(part)
        if v is None:
            continue
        if v == PRESET:
            presets.append(part)
            if sid is None:
                raise TargetError(f"{where}: {part}: preset needs a shot: (the preset is the shot's own)")
            pre = getattr(SHOTS[sid], part)
            if pre is None:
                raise TargetError(f"{where}: the {SHOTS[sid].words} has no {PART_WORDS[part]} preset")
            v = (dict(zip(KEYS, pre)) if part == WALL else dict(zip(FLOOR_KEYS, pre)))
        if part == WALL:
            wall = parse_entry(block, v, f"{where} wall")
        else:
            floor = parse_floor(v, f"{where} floor")
    if wall is None and floor is None:
        raise TargetError(f"{where}: give wall: (a front-wall box), floor: (a floor landing zone) or both; "
                          "`preset` takes the shot's own")
    return ShotTarget(block, sid, wall, floor, FROM_TARGETS, tuple(presets))


def shot_lines(p: Plan) -> list[str]:
    """Each block's shot and target in plain words, for python -m targetmode check (a session with shot entries)."""
    lines = []
    names = list(dict.fromkeys(p.blocks + list(p.shot_targets)))
    for b in names:
        st = p.shot_for(b)
        typo = " (not a block in session.yaml's blocks:, a typo?)" if b in p.unknown else ""
        if st is None:
            lines.append(f"Block {b}{typo}: no target of its own and no session target, so it is not judged.")
            continue
        own = "" if st.source != FROM_SESSION else "no target of its own, uses the session's as a "
        lines.append(f"Block {b}{typo}: {st.shot_words}; {own}{st.words()}.")
    lines.append("Every target number above is ASSUMED: set in session.yaml or taken from a shot's preset, not "
                 "measured.")
    return lines


def check_lines(p: Plan) -> list[str]:
    """Each block's target in plain words, for python -m targetmode check."""
    if p.has_shots:
        return shot_lines(p)
    if not p.has_targets:
        head = "No targets: in session.yaml, so every block uses the session's target"
        lines = [head + (f": {p.session_target.words()}." if p.session_target else
                         ". There is no target: either, so shotq would use its ASSUMED default (the service line, "
                         "0.80 m from the side wall).")]
        return lines
    lines = []
    names = list(dict.fromkeys(p.blocks + list(p.targets)))
    for b in names:
        t = p.for_block(b)
        if b in p.unknown:
            lines.append(f"Block {b}: not a block in session.yaml's blocks: (a typo?). Its target: {t.words()}."
                         if t else f"Block {b}: not in blocks:")
        elif t is None:
            lines.append(f"Block {b}: no target of its own and no session target, so it is not judged.")
        elif t.source == FROM_SESSION:
            lines.append(f"Block {b}: no target of its own, uses the session's: {t.words()}.")
        else:
            lines.append(f"Block {b}: {t.words()}.")
    return lines


__all__ = ["BlockTarget", "FLOOR", "FloorZone", "HALF_HEIGHT_M", "HALF_WIDTH_M", "PART_WORDS", "Plan", "ShotTarget",
           "TargetError", "WALL", "check_lines", "parse_entry", "parse_floor", "parse_shot_entry", "plan",
           "shot_lines"]
