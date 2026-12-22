"""Per-block bowling targets from session.yaml: read, checked and said in plain words. Owner: aryan.

session.yaml holds a `bowling:` map (the web page /ghost/target/bowling writes it):

    bowling:
      bowler_arm: right        # right or left
      bowling_side: over       # over or round the wicket
      batter: right            # right- or left-hand batter: sets which side is off
      targets:
        good-length:
          length_from_m: 6.0   # from the batter's stumps
          length_to_m: 8.0
          line_from_m: 0.10    # from the middle-stump line: + off side, - leg side
          line_to_m: 0.40
        yorkers:
          length: yorker       # a preset name instead of the two numbers
          line: middle
          batter: left         # optional: this block was bowled to a left-hand batter

Each block's zone is a length band (length_from_m to length_to_m) and a line zone (line_from_m to line_to_m, signed
to the off side of that block's batter). The keys are the block names the label page tags each delivery with.

The presets are ASSUMED (written down before any session, from common coaching words for a seam bowler, not fitted
to data): lengths yorker 0.40 to 2.00 m, full 2.50 to 4.50 m, good length 6.00 to 8.00 m, short 9.00 to 11.00 m;
lines off-stump channel 0.10 to 0.40 m (just inside off stump to about a foot outside it), middle (the stumps)
-0.11 to 0.11 m, leg stump -0.20 to 0.00 m. Every target number is the player's setting: ASSUMED, never MEASURED.
The web page's presets (app/ghost/target/bowling/bowl.ts) must say the same; tests/test_targets.py checks them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from bowltarget import pitch as pt

LENGTHS: dict[str, tuple[float, float]] = {"yorker": (0.4, 2.0), "full": (2.5, 4.5), "good": (6.0, 8.0),
                                           "short": (9.0, 11.0)}
LINES: dict[str, tuple[float, float]] = {"off": (0.10, 0.40), "middle": (-0.11, 0.11), "leg": (-0.20, 0.0)}
LENGTH_WORDS = {"yorker": "yorker", "full": "full", "good": "good length", "short": "short"}
LINE_WORDS = {"off": "off-stump channel", "middle": "middle (at the stumps)", "leg": "leg stump"}
MAX_LENGTH_M = pt.BOWLER_POPPING_Y_M
MAX_LINE_M = pt.PITCH_HALF_WIDTH_M
KEYS = ("length", "length_from_m", "length_to_m", "line", "line_from_m", "line_to_m", "batter")
TOP_KEYS = ("bowler_arm", "bowling_side", "batter", "targets")


class TargetError(ValueError):
    """A `bowling:` entry that is not a zone on the pitch, said with what to fix."""


@dataclass(frozen=True)
class BlockTarget:
    """One block's zone: a length band from the batter's stumps and a line zone to the batter's off side."""
    block: str
    length_from_m: float
    length_to_m: float
    line_from_m: float  # + off side of this block's batter
    line_to_m: float
    batter: str = "right"

    @property
    def length_name(self) -> str:
        return next((k for k, v in LENGTHS.items() if _same(v, (self.length_from_m, self.length_to_m))), "")

    @property
    def line_name(self) -> str:
        return next((k for k, v in LINES.items() if _same(v, (self.line_from_m, self.line_to_m))), "")

    @property
    def area_m2(self) -> float:
        return (self.length_to_m - self.length_from_m) * (self.line_to_m - self.line_from_m)

    def x_range(self) -> tuple[float, float]:
        """The line zone as pitch x (from the bowler's left to right)."""
        a, b = pt.x_from_off(self.line_from_m, self.batter), pt.x_from_off(self.line_to_m, self.batter)
        return (min(a, b), max(a, b))

    def as_yaml(self) -> dict[str, Any]:
        return {"length_from_m": self.length_from_m, "length_to_m": self.length_to_m,
                "line_from_m": self.line_from_m, "line_to_m": self.line_to_m, "batter": self.batter}

    def length_words(self) -> str:
        name = LENGTH_WORDS.get(self.length_name, "your own length")
        return f"{name}, {_m(self.length_from_m)} to {_m(self.length_to_m)} from the batter's stumps"

    def line_words(self) -> str:
        name = LINE_WORDS.get(self.line_name, "your own line")
        return f"{name}, from {side_words(self.line_from_m)} to {side_words(self.line_to_m)}"

    def words(self) -> str:
        return f"{self.length_words()}; {self.line_words()} (to a {self.batter}-hand batter)"


def _same(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return math.isclose(a[0], b[0], abs_tol=1e-9) and math.isclose(a[1], b[1], abs_tol=1e-9)


def _m(v: float) -> str:
    return f"{v:.2f} m"


def side_words(v: float) -> str:
    """A line edge in words: '0.40 m off side', '0.20 m leg side' or 'the middle-stump line'."""
    if abs(v) < 0.005:
        return "the middle-stump line"
    return f"{_m(abs(v))} {'off' if v > 0 else 'leg'} side"


@dataclass
class Plan:
    """The session's bowler, batter and every block's zone, in the order session.yaml lists them."""
    bowler_arm: str
    bowling_side: str
    batter: str
    targets: dict[str, BlockTarget] = field(default_factory=dict)

    def for_block(self, block: str) -> BlockTarget | None:
        return self.targets.get(block)

    def bowler_words(self, batter: str | None = None) -> str:
        return pt.bowler_words(self.bowler_arm, self.bowling_side, batter or self.batter)


def _num(v: Any, where: str, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise TargetError(f"{where}: {key} must be a number in metres (got {v!r})")
    return float(v)


def _band(entry: dict[str, Any], where: str, what: str, presets: dict[str, tuple[float, float]],
          lo_max: tuple[float, float]) -> tuple[float, float]:
    name, a, b = entry.get(what), entry.get(f"{what}_from_m"), entry.get(f"{what}_to_m")
    if name is not None:
        if a is not None or b is not None:
            raise TargetError(f"{where}: give {what}: (a preset) or {what}_from_m and {what}_to_m, not both")
        key = str(name).strip().lower().replace(" length", "").replace("-stump channel", "").replace(" stump", "")
        if key not in presets:
            raise TargetError(f"{where}: {what}: {name!r} is not a preset; use one of {', '.join(presets)}")
        return presets[key]
    if a is None or b is None:
        raise TargetError(f"{where}: {what}_from_m and {what}_to_m are both needed (or {what}: a preset such as "
                          f"{next(iter(presets))})")
    lo, hi = _num(a, where, f"{what}_from_m"), _num(b, where, f"{what}_to_m")
    if not lo < hi:
        raise TargetError(f"{where}: {what}_from_m {lo} must be less than {what}_to_m {hi}")
    if lo < lo_max[0] or hi > lo_max[1]:
        raise TargetError(f"{where}: the {what} zone {lo} to {hi} must lie within {lo_max[0]} to {lo_max[1]} m")
    return lo, hi


def parse_entry(block: str, entry: Any, where: str, batter: str | None) -> BlockTarget:
    """One block's zone, checked: on the pitch, a band that makes sense, and a batter to say which side is off."""
    if not isinstance(entry, dict):
        raise TargetError(f"{where}: expected a length and a line under it (got {entry!r})")
    extra = sorted(str(k) for k in entry if k not in KEYS)
    if extra:
        raise TargetError(f"{where}: unknown key(s) {extra}; a target has only {', '.join(KEYS)}")
    lf, lt = _band(entry, where, "length", LENGTHS, (0.0, MAX_LENGTH_M))
    nf, nt = _band(entry, where, "line", LINES, (-MAX_LINE_M, MAX_LINE_M))
    b = entry.get("batter", batter)
    if b not in pt.BATTERS:
        raise TargetError(f"{where}: say batter: right or left (here or under bowling:) so the off side is known")
    return BlockTarget(block, lf, lt, nf, nt, str(b))


def plan(session_raw: dict[str, Any]) -> Plan:
    """The `bowling:` map of session.yaml, checked (module doc). TargetError when anything is not right."""
    if not isinstance(session_raw, dict):
        raise TargetError("session.yaml: expected a mapping at the top")
    raw = session_raw.get("bowling")
    if not isinstance(raw, dict):
        raise TargetError("session.yaml has no bowling: map; make one on /ghost/target/bowling and paste it in")
    extra = sorted(str(k) for k in raw if k not in TOP_KEYS)
    if extra:
        raise TargetError(f"session.yaml bowling: unknown key(s) {extra}; it has only {', '.join(TOP_KEYS)}")
    arm, side, batter = raw.get("bowler_arm"), raw.get("bowling_side"), raw.get("batter")
    if arm not in pt.ARMS:
        raise TargetError("session.yaml bowling: bowler_arm must be right or left")
    if side not in pt.SIDES:
        raise TargetError("session.yaml bowling: bowling_side must be over or round (the wicket)")
    if batter is not None and batter not in pt.BATTERS:
        raise TargetError("session.yaml bowling: batter must be right or left")
    tg = raw.get("targets")
    if not isinstance(tg, dict) or not tg:
        raise TargetError("session.yaml bowling: targets: expected a map of block name to a target")
    targets = {str(k): parse_entry(str(k), v, f"bowling: targets: {k}", batter) for k, v in tg.items()}
    for k in targets:
        if not k.strip() or len(k) > 24 or any(c in k for c in "\n\r\t\"\\/"):
            raise TargetError(f"bowling: targets: block name {k!r} must be 1 to 24 plain characters")
    first = next(iter(targets.values())).batter
    return Plan(str(arm), str(side), str(batter or first), targets)


def check_lines(p: Plan) -> list[str]:
    """The bowler and each block's zone in plain words, for python -m bowltarget check."""
    lines = [p.bowler_words() + "."]
    for b, t in p.targets.items():
        flip = f" ({p.bowler_words(t.batter)})" if t.batter != p.batter else ""
        lines.append(f"Block {b}: {t.words()}.{flip}")
    lines.append("Every number here is your setting: ASSUMED, not measured.")
    return lines


__all__ = ["BlockTarget", "LENGTHS", "LINES", "Plan", "TargetError", "check_lines", "parse_entry", "plan",
           "side_words"]
