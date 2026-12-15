"""Can the camera see each block's target? The camera spot, and placement's pinhole model run as a command.
Owner: aryan.

A target part the camera cannot see is never scored: a front-wall point above the picture or a bounce below it is
never found, so a count over the rest would lean (the misses or the hits that went there would be missing). For the
session's camera spot this module asks placement (python -m placement cover, in its own process: no other package
may load placement, tests/test_isolation.py there) which points of each part are in view, at least placement's
MARGIN_PX inside every edge of the frame, as every one of placement's own requirements counts them. A part is in
view only when all its points are: a 3 x 3 grid over the front-wall box as drawn (cut off 0.15 m above the tin and
at the out line), or over the floor zone. It is scored only when it is in view and placement says the map it needs
can be solved from there (the front wall map for a box, the floor map for a zone). Every verdict is PREDICTED: a
geometric model of a planned spot, from ASSUMED lens and spot numbers.

The camera spot is session.yaml's optional top-level `camera_spot:`, either a named spot or the spot's numbers:

    camera_spot: centre-back-wall
    camera_spot: {lens: 0.5x, from_forehand_wall_m: 3.2, from_front_wall_m: 9.6, height_m: 2.3, yaw_deg: 0,
                  pitch_deg: -35, frame: 3840x2160}

The two named spots (SPOTS, every number ASSUMED, for a right-hander; a left-hander's is mirrored, yaw too):

- centre-back-wall: a tripod at the centre of the back wall, iPhone 0.5x at 4K 60 fps, 3.20 m from either side
  wall, 9.60 m from the front wall, 2.30 m high, square to the front wall, tilted 35 deg down. The spot aryan
  offered on 15 Dec; placement's check found it 2.2 to 2.5 m high and tilted 35 to 40 deg down. The tilt is the
  shallow end of that range on purpose: each degree further down loses the top of the front wall (placement: seen
  to 2.50 m at 35 deg, 2.00 m at 38 deg, 1.66 m at 40 deg, 2.30 m high), while the floor is seen to 8.2 to 8.8 m
  either way. From there both halves of the floor are in view; the back strip and the back corners never are.
- backhand-corner: the old on-court spot (tests of placement: test_oncourt.py CHOSEN), iPhone 0.5x at 4K, 1.20 m
  from the backhand side wall, 8.50 m from the front wall, 2.20 m high, turned 38 deg towards the forehand side and
  tilted 36 deg down. It sees the forehand half of the floor, to about 8 m.

A custom spot's yaw is as placement takes it: degrees right of square to the front wall as you face it.
Ghost maps no side wall, so a boast's side-wall hit is never in this check (shots.py).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from targetmode.targets import (FLOOR, OUT_LINE_M, PART_WORDS, TIN_CLEAR_M, TIN_M, WALL, WALL_WIDTH_M, BlockTarget,
                                FloorZone, ShotTarget, TargetError)

SERVICES = Path(__file__).resolve().parents[1]
TIMEOUT_S = 120
GRID = 3  # points per side of a part's grid
LABEL = "PREDICTED"
SPOT_KEYS = ("lens", "from_forehand_wall_m", "from_front_wall_m", "behind_glass_m", "height_m", "yaw_deg",
             "pitch_deg", "frame", "hfov_deg", "name")
MAP_WORDS = {WALL: "the front wall map", FLOOR: "the floor map"}


@dataclass(frozen=True)
class Spot:
    """A camera spot: placement's inputs, and its name in words."""
    id: str
    words: str
    lens: str
    from_forehand_wall_m: float
    height_m: float
    yaw_deg: float
    pitch_deg: float
    from_front_wall_m: float | None = None
    behind_glass_m: float | None = None
    width: int = 3840
    height: int = 2160
    hfov_deg: float | None = None
    detail: str = ""

    def request(self, hand: str) -> dict[str, Any]:
        """placement cover's record for this spot (a named spot's yaw mirrored for a left-hander)."""
        yaw = -self.yaw_deg if hand == "left" and self.id in SPOTS else self.yaw_deg
        out: dict[str, Any] = {"lens": self.lens, "from_forehand_wall_m": self.from_forehand_wall_m,
                               "height_m": self.height_m, "yaw_deg": yaw, "pitch_deg": self.pitch_deg,
                               "width": self.width, "height": self.height, "hand": hand}
        for k in ("from_front_wall_m", "behind_glass_m", "hfov_deg"):
            if getattr(self, k) is not None:
                out[k] = getattr(self, k)
        return out


SPOTS: dict[str, Spot] = {s.id: s for s in (
    Spot("centre-back-wall", "the centre back-wall spot", "0.5x", 3.2, 2.3, 0.0, -35.0, from_front_wall_m=9.6,
         detail="iPhone 0.5x at 4K, 3.20 m from either side wall, 9.60 m from the front wall, 2.30 m high, square "
                "to the front wall, tilted 35 deg down"),
    Spot("backhand-corner", "the old backhand-corner spot", "0.5x", 5.2, 2.2, 38.0, -36.0, from_front_wall_m=8.5,
         detail="iPhone 0.5x at 4K, 1.20 m from the backhand side wall, 8.50 m from the front wall, 2.20 m high, "
                "turned 38 deg towards the forehand side, tilted 36 deg down"),
)}


def parse_spot(raw: Any) -> Spot | None:
    """session.yaml's camera_spot: (module doc), checked; None when it is not there."""
    if raw is None:
        return None
    if isinstance(raw, str):
        key = raw.strip().lower().replace("_", "-").replace(" ", "-")
        if key not in SPOTS:
            raise TargetError(f"session.yaml camera_spot: {raw!r} is not a named spot; use {', '.join(SPOTS)} or "
                              "give the spot's numbers")
        return SPOTS[key]
    if not isinstance(raw, dict):
        raise TargetError(f"session.yaml camera_spot: expected a spot's name or its numbers (got {raw!r})")
    extra = sorted(str(k) for k in raw if k not in SPOT_KEYS)
    if extra:
        raise TargetError(f"session.yaml camera_spot: unknown key(s) {extra}; a spot has {', '.join(SPOT_KEYS)}")
    for k in ("from_forehand_wall_m", "height_m"):
        if k not in raw:
            raise TargetError(f"session.yaml camera_spot: {k} is missing")
    if ("from_front_wall_m" in raw) == ("behind_glass_m" in raw):
        raise TargetError("session.yaml camera_spot: give from_front_wall_m or behind_glass_m (one of them)")

    def num(k: str, default: float | None = None) -> float | None:
        v = raw.get(k, default)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise TargetError(f"session.yaml camera_spot: {k} must be a number (got {v!r})")
        return float(v)

    frame = str(raw.get("frame", "3840x2160")).lower()
    try:
        w, h = (int(v) for v in frame.split("x"))
    except ValueError as exc:
        raise TargetError(f"session.yaml camera_spot: frame is WIDTHxHEIGHT, such as 3840x2160 (got {frame!r})") \
            from exc
    name = str(raw.get("name") or "the camera spot in session.yaml")
    return Spot("session", name, str(raw.get("lens", "0.5x")), num("from_forehand_wall_m") or 0.0,
                num("height_m") or 0.0, num("yaw_deg", 0.0) or 0.0, num("pitch_deg", 0.0) or 0.0,
                num("from_front_wall_m"), num("behind_glass_m"), w, h, num("hfov_deg"), "as session.yaml gives it")


def _line(lo: float, hi: float) -> list[float]:
    return [lo + (hi - lo) * i / (GRID - 1) for i in range(GRID)]


def wall_points(box: BlockTarget) -> list[list[float]]:
    """The box as drawn (cut off above the tin's clearance and at the out line): [across, up, 0], bottom row
    first, from the forehand side across."""
    lo, hi = max(box.bottom_m, TIN_M + TIN_CLEAR_M), min(box.top_m, OUT_LINE_M)
    xs = _line(max(box.x_m - box.half_width_m, 0.0), min(box.x_m + box.half_width_m, WALL_WIDTH_M))
    return [[round(x, 4), round(y, 4), 0.0] for y in _line(lo, hi) for x in xs]


def floor_points(zone: FloorZone) -> list[list[float]]:
    """The zone: [across, 0, along], the row nearest the front wall first, from the forehand side across."""
    return [[round(x, 4), 0.0, round(z, 4)] for z in _line(zone.z_lo, zone.z_hi)
            for x in _line(zone.x_lo, zone.x_hi)]


@dataclass
class PartCover:
    """One part of one block's target, seen from one spot."""
    block: str
    part: str
    n_in: int
    n: int
    map_ok: bool
    scored: bool
    hidden: str = ""  # which edge is out of view, in words
    in_view: list[bool] = field(default_factory=list)

    def why(self, spot: Spot) -> str:
        """Why the part is not scored, in words (empty when it is scored). No numbers: they are in the counts."""
        if self.scored:
            return ""
        if self.n_in < self.n:
            what = "front-wall point" if self.part == WALL else "first bounce"
            if self.hidden in ("all of it", "most of it"):
                head = f"{'all' if self.hidden == 'all of it' else 'most'} of the {PART_WORDS[self.part]}"
            else:
                head = f"part of the {PART_WORDS[self.part]}" + (f" ({self.hidden})" if self.hidden else "")
            return f"{head} is out of view at {spot.words}, so a {what} there would never be found and the count " \
                   "would lean"
        return f"{MAP_WORDS[self.part]} can't be solved from {spot.words}"


@dataclass
class Coverage:
    """Every block's parts from one spot, and placement's own checks for it; or why it could not be checked."""
    spot: Spot | None
    hand: str = "right"
    parts: dict[tuple[str, str], PartCover] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    why: str = ""  # when nothing was checked

    @property
    def checked(self) -> bool:
        return self.spot is not None and not self.why

    def get(self, block: str, part: str) -> PartCover | None:
        return self.parts.get((block, part))

    def not_scored(self, block: str, parts: list[str]) -> dict[str, str]:
        """part to why, for the block's parts that are not scored from this spot."""
        if not self.checked or self.spot is None:
            return {}
        out = {}
        for part in parts:
            pc = self.get(block, part)
            if pc is not None and not pc.scored:
                out[part] = pc.why(self.spot)
        return out

    def record(self) -> dict[str, Any]:
        return {"label": LABEL, "spot": None if self.spot is None else asdict(self.spot), "hand": self.hand,
                "why": self.why, "checks": self.checks,
                "parts": [asdict(p) for p in self.parts.values()]}


def _hidden(part: str, in_view: list[bool]) -> str:
    """Which edge of the grid is out of view, in words (rows: bottom or front first; columns: forehand side
    first)."""
    if not any(in_view):
        return "all of it"
    if sum(in_view) * 2 < len(in_view):
        return "most of it"
    rows = [in_view[i * GRID:(i + 1) * GRID] for i in range(GRID)]
    cols = [in_view[i::GRID] for i in range(GRID)]
    words = []
    near, far = ("bottom", "top") if part == WALL else ("end nearest the front wall", "deep end")
    if not all(rows[-1]):
        words.append(f"its {far}")
    if not all(rows[0]):
        words.append(f"its {near}")
    if not all(cols[0]) and all(rows[0]) and all(rows[-1]):
        words.append("its forehand side")
    if not all(cols[-1]) and all(rows[0]) and all(rows[-1]):
        words.append("its backhand side")
    return " and ".join(words)


def _placement(request: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """python -m placement cover in its own process: (its JSON, "") or (None, why)."""
    try:
        done = subprocess.run([sys.executable, "-m", "placement", "cover", "--points", "-"], cwd=SERVICES,
                              input=json.dumps(request), capture_output=True, text=True, timeout=TIMEOUT_S,
                              check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"could not run placement ({exc})"
    if done.returncode != 0:
        last = [ln for ln in done.stderr.splitlines() if ln.strip()]
        return None, f"placement stopped (exit {done.returncode}): {last[-1] if last else 'no message'}"
    try:
        data = json.loads(done.stdout)
    except ValueError:
        return None, "placement's answer was not JSON"
    return data, ""


def check(targets: dict[str, ShotTarget], spots: list[Spot], hand: str = "right") -> list[Coverage]:
    """Each block's parts from each spot, by one run of placement (module doc)."""
    hand = "left" if str(hand).lower() == "left" else "right"
    points: dict[str, list[list[float]]] = {}
    for b, st in targets.items():
        if st.wall is not None:
            points[f"{b}\t{WALL}"] = wall_points(st.wall)
        if st.floor is not None:
            points[f"{b}\t{FLOOR}"] = floor_points(st.floor)
    if not spots:
        return []
    if not points:
        return [Coverage(s, hand, why="no block has a target to check") for s in spots]
    data, why = _placement({"placements": {s.id: s.request(hand) for s in spots}, "points": points})
    if data is None:
        return [Coverage(s, hand, why=why) for s in spots]
    out = []
    for s in spots:
        rec = (data.get("placements") or {}).get(s.id) or {}
        checks = rec.get("checks") or {}
        cov = Coverage(s, hand, checks=checks)
        for key, view in (rec.get("sets") or {}).items():
            b, part = key.split("\t")
            iv = [bool(v) for v in view.get("in_view") or []]
            map_ok = bool(checks.get("wall_map" if part == WALL else "floor_map"))
            n_in, n = int(view.get("n_in_view", 0)), int(view.get("n_points", 0))
            cov.parts[(b, part)] = PartCover(b, part, n_in, n, map_ok, map_ok and n > 0 and n_in == n,
                                             _hidden(part, iv) if n_in < n else "", iv)
        out.append(cov)
    return out


def verdict_line(cov: Coverage, st: ShotTarget, part: str) -> str:
    """One part's verdict in words, as python -m targetmode check prints it."""
    pc = cov.get(st.block, part)
    if cov.spot is None or pc is None:
        return f"{st.shot_words} {PART_WORDS[part]}: not checked ({cov.why or 'no camera spot'})"
    head = (f"{st.shot_words} {PART_WORDS[part]}: {pc.n_in} of {pc.n} points in view at {cov.spot.words} "
            f"({LABEL})")
    return head + (", so it is scored" if pc.scored else f"; not scored: {pc.why(cov.spot)}")


__all__ = ["Coverage", "GRID", "LABEL", "PartCover", "SPOTS", "Spot", "check", "floor_points", "parse_spot",
           "verdict_line", "wall_points"]
