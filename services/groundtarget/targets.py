"""Per-block groundstroke targets from session.yaml: read, checked and said in plain words. Owner: aryan.

session.yaml holds a `groundstrokes:` map (the web page /ghost/target/groundstrokes writes it):

    groundstrokes:
      hand: right                # the hand you hold the racket in: sets which way cross-court is
      rallytrack: run-day.json   # optional: rallytrack's JSON for this session (or give --rallytrack)
      blocks:
        fh-cross:
          stroke: forehand       # forehand or backhand: what you hit in this block
          aim: cross             # cross (cross-court) or line (down the line)
          length: deep           # deep (past the service line), back (the last 3 m) or short (a short angle)
          clips: [fh-cross]      # optional: this block's clips by file name; the default is the block's name
        bh-line:
          stroke: backhand
          aim: line
          length: deep
          depth_from_m: 8.0      # optional, both or neither: your own depth band instead of the length's
          depth_to_m: 11.885
        middle-deep:
          stroke: forehand
          side_from_m: -1.0      # your own rectangle instead of aim and length: all four numbers
          side_to_m: 1.0
          depth_from_m: 9.0
          depth_to_m: 11.885

Numbers are in the hitter's frame (court.py): side from the centre line, + to your right as you face the net, and
depth beyond the net (service line 6.40, baseline 11.885). A zone is cut off at the singles lines (lines are in), so
a shot in the zone is always in.

Cross-court for a right-hander's forehand is to their left, and to their right for the backhand; a left-hander's
mirror that. Down the line is the other side. The presets are ASSUMED (written down before any session, from
common coaching words, not fitted to anyone's data): deep 6.40 to 11.885 m beyond the net, back 8.885 to 11.885 m
(the last 3 m), short 1.50 to 5.00 m; deep and back run from 0.50 m off the centre line to the sideline on the aimed
side, short from 2.00 m. The web page's presets (app/ghost/target/groundstrokes/ground.ts) must say the same;
tests/test_targets.py checks them.

Sizing (ASSUMED from docs/frontier/RALLYTRACK.md): one landing SD is about 2 to 6 cm in the near half and 6 to 23 cm
in the far half. A shot is in only when it is 2 SDs inside both edges, so a zone less than 4 x 0.23 = 0.92 m along
an axis may never call a far-half shot in: `check` warns. A zone under MIN_SIZE_M along either axis is refused.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from groundtarget import court as ct

STROKES = ("forehand", "backhand")
AIMS = ("cross", "line")
LENGTHS: dict[str, tuple[float, float]] = {"deep": (ct.SERVICE_FROM_NET_M, ct.HALF_DEPTH_M),
                                           "back": (ct.HALF_DEPTH_M - 3.0, ct.HALF_DEPTH_M),
                                           "short": (1.50, 5.00)}
SIDE_FROM_M = {"deep": 0.50, "back": 0.50, "short": 2.00}  # from the centre line on the aimed side, to the sideline
AIM_WORDS = {"cross": "cross-court", "line": "down the line"}
LENGTH_WORDS = {"deep": "deep (past the service line)", "back": "deep (the last 3 m)", "short": "short angle"}
MIN_SIZE_M = 0.30
FAR_SD_MAX_M = 0.23  # rallytrack's far half, one SD at its widest (RALLYTRACK.md, MOCK)
CLOSE_K = 2.0
WARN_SIZE_M = 2 * CLOSE_K * FAR_SD_MAX_M  # 0.92
KEYS = ("stroke", "aim", "length", "side_from_m", "side_to_m", "depth_from_m", "depth_to_m", "clips")
TOP_KEYS = ("hand", "rallytrack", "blocks")
NAME_BAD = "\n\r\t\"\\/:"


class TargetError(ValueError):
    """A `groundstrokes:` entry that is not a zone in the half court, said with what to fix."""


def cross_sign(stroke: str, hand: str) -> float:
    """-1 when cross-court is to the hitter's left (a right-hander's forehand, a left-hander's backhand), else +1."""
    if stroke not in STROKES or hand not in ct.HANDS:
        raise TargetError(f"stroke {stroke!r} with hand {hand!r}: use forehand or backhand, right or left")
    return -1.0 if (stroke == "forehand") == (hand == "right") else 1.0


def preset_zone(stroke: str, hand: str, aim: str, length: str) -> tuple[float, float, float, float]:
    """(side_from_m, side_to_m, depth_from_m, depth_to_m) of a preset (module doc)."""
    if aim not in AIMS:
        raise TargetError(f"aim {aim!r}: use cross (cross-court) or line (down the line)")
    if length not in LENGTHS:
        raise TargetError(f"length {length!r}: use deep, back or short")
    s = cross_sign(stroke, hand) * (1.0 if aim == "cross" else -1.0)
    a, b = s * SIDE_FROM_M[length], s * ct.BOX_WIDTH_M
    d0, d1 = LENGTHS[length]
    return min(a, b), max(a, b), d0, d1


def _m(v: float) -> str:
    return f"{v:.2f} m"


def side_words(v: float) -> str:
    """A side edge in words: 'the centre line', 'the left sideline', '0.50 m left of the centre line'."""
    if abs(v) < 0.005:
        return "the centre line"
    way = "right" if v > 0 else "left"
    if abs(v) >= ct.BOX_WIDTH_M - 0.005:
        return f"the {way} sideline"
    return f"{_m(abs(v))} {way} of the centre line"


def depth_words(v: float) -> str:
    """A depth edge in words: 'the net', 'the service line', 'the baseline', '9.00 m beyond the net'."""
    if abs(v) < 0.005:
        return "the net"
    if abs(v - ct.SERVICE_FROM_NET_M) < 0.005:
        return "the service line"
    if abs(v - ct.HALF_DEPTH_M) < 0.005:
        return "the baseline"
    return f"{_m(v)} beyond the net"


@dataclass(frozen=True)
class Zone:
    """One block's zone in the hitter's frame, and what the player said they would hit."""
    block: str
    stroke: str
    side_from_m: float
    side_to_m: float
    depth_from_m: float
    depth_to_m: float
    aim: str = ""
    length: str = ""
    clips: tuple[str, ...] = ()

    @property
    def side_lo(self) -> float:
        return max(self.side_from_m, ct.SIDE_MIN_M)

    @property
    def side_hi(self) -> float:
        return min(self.side_to_m, ct.SIDE_MAX_M)

    @property
    def depth_lo(self) -> float:
        return max(self.depth_from_m, 0.0)

    @property
    def depth_hi(self) -> float:
        return min(self.depth_to_m, ct.HALF_DEPTH_M)

    @property
    def width_m(self) -> float:
        return self.side_hi - self.side_lo

    @property
    def deep_m(self) -> float:
        return self.depth_hi - self.depth_lo

    @property
    def area_m2(self) -> float:
        return self.width_m * self.deep_m

    @property
    def middle(self) -> tuple[float, float]:
        return (self.side_lo + self.side_hi) / 2.0, (self.depth_lo + self.depth_hi) / 2.0

    def kind_words(self) -> str:
        """'forehand cross-court, deep (past the service line)' or 'backhand, your own zone'."""
        if self.aim and self.length:
            band = "" if (self.depth_from_m, self.depth_to_m) == LENGTHS[self.length] else ", your own depth band"
            return f"{self.stroke} {AIM_WORDS[self.aim]}, {LENGTH_WORDS[self.length]}{band}"
        return f"{self.stroke}, your own zone"

    def place_words(self) -> str:
        return (f"from {side_words(self.side_lo)} to {side_words(self.side_hi)}, and from "
                f"{depth_words(self.depth_lo)} to {depth_words(self.depth_hi)}")

    def words(self) -> str:
        return f"{self.kind_words()}: {self.place_words()}"

    def as_yaml(self) -> dict[str, Any]:
        return {"stroke": self.stroke, "aim": self.aim, "length": self.length, "side_from_m": self.side_from_m,
                "side_to_m": self.side_to_m, "depth_from_m": self.depth_from_m, "depth_to_m": self.depth_to_m,
                "clips": list(self.clips)}


def _num(v: Any, where: str, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise TargetError(f"{where}: {key} must be a number in metres (got {v!r})")
    return float(v)


def _clips(v: Any, block: str, where: str) -> tuple[str, ...]:
    if v is None:
        return (block,)
    items = [v] if isinstance(v, str) else v
    if not isinstance(items, list) or not items or not all(isinstance(c, str) and c.strip() for c in items):
        raise TargetError(f"{where}: clips: give the clip names (file names without the extension), as a list")
    return tuple(c.strip() for c in items)


def parse_entry(block: str, entry: Any, where: str, hand: str) -> Zone:
    """One block's zone, checked (module doc)."""
    if not isinstance(entry, dict):
        raise TargetError(f"{where}: expected stroke and a target under it (got {entry!r})")
    extra = sorted(str(k) for k in entry if k not in KEYS)
    if extra:
        raise TargetError(f"{where}: unknown key(s) {extra}; a block has only {', '.join(KEYS)}")
    stroke = str(entry.get("stroke", "")).strip().lower()
    if stroke not in STROKES:
        raise TargetError(f"{where}: stroke must be forehand or backhand (got {entry.get('stroke')!r})")
    rect = [k for k in ("side_from_m", "side_to_m") if k in entry]
    band = [k for k in ("depth_from_m", "depth_to_m") if k in entry]
    if len(band) == 1:
        raise TargetError(f"{where}: give both depth_from_m and depth_to_m, or neither")
    aim, length = entry.get("aim"), entry.get("length")
    if rect:
        if len(rect) == 1 or len(band) != 2:
            raise TargetError(f"{where}: your own rectangle needs all four: side_from_m, side_to_m, depth_from_m "
                              "and depth_to_m")
        if aim is not None or length is not None:
            raise TargetError(f"{where}: give aim and length, or your own rectangle, not both")
        s0, s1 = _num(entry["side_from_m"], where, "side_from_m"), _num(entry["side_to_m"], where, "side_to_m")
        aim_s = length_s = ""
    else:
        if aim is None or length is None:
            raise TargetError(f"{where}: give aim (cross or line) and length (deep, back or short), or your own "
                              "rectangle (side_from_m, side_to_m, depth_from_m, depth_to_m)")
        aim_s, length_s = str(aim).strip().lower(), str(length).strip().lower()
        s0, s1, _, _ = preset_zone(stroke, hand, aim_s, length_s)
    if band:
        d0, d1 = _num(entry["depth_from_m"], where, "depth_from_m"), _num(entry["depth_to_m"], where, "depth_to_m")
    else:
        d0, d1 = LENGTHS[length_s]
    if not s0 < s1:
        raise TargetError(f"{where}: side_from_m {s0} must be less than side_to_m {s1} (+ is to your right)")
    if not d0 < d1:
        raise TargetError(f"{where}: depth_from_m {d0} must be less than depth_to_m {d1}")
    if s1 <= ct.SIDE_MIN_M or s0 >= ct.SIDE_MAX_M or d1 <= 0.0 or d0 >= ct.HALF_DEPTH_M:
        raise TargetError(f"{where}: the zone is outside the singles court beyond the net (side -4.115 to 4.115, "
                          "depth 0 to 11.885)")
    z = Zone(block, stroke, s0, s1, d0, d1, aim_s, length_s, _clips(entry.get("clips"), block, where))
    if z.width_m < MIN_SIZE_M - 1e-9 or z.deep_m < MIN_SIZE_M - 1e-9:
        raise TargetError(f"{where}: the zone inside the lines is {z.width_m:.2f} m wide and {z.deep_m:.2f} m deep; "
                          f"each must be at least {MIN_SIZE_M:.2f} m")
    return z


@dataclass
class Plan:
    """The player's hand, rallytrack's file if named, and every block's zone in session.yaml's order."""
    hand: str
    rallytrack: str | None = None
    zones: dict[str, Zone] = field(default_factory=dict)

    def block_of_clip(self) -> dict[str, str]:
        return {c: b for b, z in self.zones.items() for c in z.clips}


def plan(session_raw: Any) -> Plan:
    """The `groundstrokes:` map of session.yaml, checked (module doc). TargetError when anything is not right."""
    if not isinstance(session_raw, dict):
        raise TargetError("session.yaml: expected a mapping at the top")
    raw = session_raw.get("groundstrokes")
    if not isinstance(raw, dict):
        raise TargetError("session.yaml has no groundstrokes: map; make one on /ghost/target/groundstrokes and paste "
                          "it in")
    extra = sorted(str(k) for k in raw if k not in TOP_KEYS)
    if extra:
        raise TargetError(f"session.yaml groundstrokes: unknown key(s) {extra}; it has only {', '.join(TOP_KEYS)}")
    hand = str(raw.get("hand", "")).strip().lower()
    if hand not in ct.HANDS:
        raise TargetError("session.yaml groundstrokes: hand must be right or left (the hand you hold the racket in)")
    rt = raw.get("rallytrack")
    if rt is not None and (not isinstance(rt, str) or not rt.strip()):
        raise TargetError("session.yaml groundstrokes: rallytrack: give the path of rallytrack's JSON file")
    bl = raw.get("blocks")
    if not isinstance(bl, dict) or not bl:
        raise TargetError("session.yaml groundstrokes: blocks: expected a map of block name to a target")
    zones: dict[str, Zone] = {}
    for k, v in bl.items():
        name = str(k)
        if not name.strip() or len(name) > 24 or any(c in name for c in NAME_BAD):
            raise TargetError(f"groundstrokes: blocks: block name {name!r} must be 1 to 24 plain characters")
        zones[name] = parse_entry(name, v, f"groundstrokes: blocks: {name}", hand)
    seen: dict[str, str] = {}
    for b, z in zones.items():
        for c in z.clips:
            if c in seen:
                raise TargetError(f"groundstrokes: clip {c!r} is in block {seen[c]} and block {b}; a clip belongs to "
                                  "one block")
            seen[c] = b
    return Plan(hand, rt.strip() if isinstance(rt, str) else None, zones)


def warnings(z: Zone) -> list[str]:
    """What may make a zone hard to judge (module doc: sizing)."""
    out = []
    for what, size in (("wide", z.width_m), ("deep", z.deep_m)):
        if size < WARN_SIZE_M - 1e-9:
            out.append(f"only {size:.2f} m {what}: a shot is in only 2 SDs inside both edges, and a far-half landing's "
                       f"SD can reach {FAR_SD_MAX_M:.2f} m, so below {WARN_SIZE_M:.2f} m few far-half shots can be "
                       "called in")
    cut = []
    if z.side_from_m < ct.SIDE_MIN_M - 1e-9 or z.side_to_m > ct.SIDE_MAX_M + 1e-9:
        cut.append("a sideline")
    if z.depth_to_m > ct.HALF_DEPTH_M + 1e-9:
        cut.append("the baseline")
    if z.depth_from_m < -1e-9:
        cut.append("the net")
    if cut:
        out.append(f"cut off at {' and '.join(cut)} (lines are in)")
    return out


def check_lines(p: Plan) -> list[str]:
    """The player's hand and each block's zone in plain words, for python -m groundtarget check."""
    lines = [f"{p.hand.capitalize()}-handed: cross-court with the forehand is to your "
             f"{'left' if cross_sign('forehand', p.hand) < 0 else 'right'}."]
    for b, z in p.zones.items():
        clips = ", ".join(z.clips)
        lines.append(f"Block {b} (clips: {clips}): {z.words()}.")
        lines += [f"  Note: {w}." for w in warnings(z)]
    if p.rallytrack:
        lines.append(f"Ball data: {p.rallytrack} (rallytrack's JSON).")
    lines.append("Every number here is your setting: ASSUMED, not measured.")
    return lines


__all__ = ["AIMS", "AIM_WORDS", "LENGTHS", "LENGTH_WORDS", "MIN_SIZE_M", "Plan", "SIDE_FROM_M", "STROKES",
           "TargetError", "WARN_SIZE_M", "Zone", "check_lines", "cross_sign", "depth_words", "parse_entry", "plan",
           "preset_zone", "side_words", "warnings"]
