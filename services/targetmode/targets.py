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
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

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


@dataclass
class Plan:
    """Every block's target. `targets` holds only the blocks named under targets:."""
    has_targets: bool
    session_target: BlockTarget | None
    targets: dict[str, BlockTarget] = field(default_factory=dict)
    blocks: list[str] = field(default_factory=list)  # from session.yaml's blocks: (clip to block), in order
    unknown: list[str] = field(default_factory=list)  # targets: names no block in blocks:

    def for_block(self, block: str) -> BlockTarget | None:
        """The block's target: its own, else the session's, else None (no target set)."""
        if block in self.targets:
            return self.targets[block]
        if self.session_target is None:
            return None
        t = self.session_target
        return BlockTarget(block, t.x_m, t.y_m, t.half_width_m, t.half_height_m, FROM_SESSION)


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
    targets = {str(k): parse_entry(str(k), v, f"session.yaml targets: {k}") for k, v in raw.items()}
    unknown = [b for b in targets if blocks and b not in blocks]
    return Plan(True, st, targets, blocks, unknown)


def check_lines(p: Plan) -> list[str]:
    """Each block's target in plain words, for python -m targetmode check."""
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


__all__ = ["BlockTarget", "HALF_HEIGHT_M", "HALF_WIDTH_M", "Plan", "TargetError", "check_lines", "parse_entry",
           "plan"]
