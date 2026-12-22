"""The coach's taped floor box: the plan's box in metres, and box.yaml (its 4 corners clicked on a still). Owner: aryan.

The plan's box is the coach page's (app/coach/plan.ts BOXES and floorFor, as PR #195 left them), copied here as
numbers in one place (SHOT_BOX below) and checked against the app's text by tests/test_boxcount.py (bounce never
imports the web app, and nothing in the app imports bounce). A straight drive's standard box is 0 to 1.0 m from the
forehand side wall and 7.14 to 8.64 m from the front wall: its near edge is the far edge of the service box's back
line, a painted line. Small and big boxes are 0.7 and 1.4 times as wide and as long, and grow away from the side wall
and from that line (big: 1.4 m wide, 7.14 to 9.24 m). /ghost/target and services/targetmode keep their older boxes
(6.2 to 8.2 m); this count uses the coach page's.

box.yaml says which box, on which still, and where its 4 corners are in that still's pixels (pixel centres, the top
left pixel's centre is (0, 0), x right and y down as the video plays). A corner is the OUTER corner of the tape: the
tape is part of the box, so a ball on the tape is in. The box's near side is taped just behind the service box's
back line, touching it, so wall_near and open_near sit on that painted line's back edge. The two corners on the
forehand side wall's floor edge (the nick) are wall_near and wall_far (near or far from the front wall); the two out
on the floor are open_near and open_far. side_wall_edge_px (optional, recommended) are a few clicks anywhere along
the forehand side wall's floor edge, used as the floor map's check (boxmap.py). near_line_px (optional, recommended)
are a few clicks along the back edge of the service box's back line, anywhere from the side wall to the service
box's inner line (most use past open_near): the map's second check. Provenance: clicked_by (a person's name) and
source ("hand-clicked ..."). A file whose source or clicked_by names a machine (bounce.floor.MACHINE_WORDS) can never
make a MEASURED count; one that says mock is MOCK.

    box_version: 1
    shot: straight-drive          # the only shot supported so far
    size: standard                # small, standard or big (the coach page's sizes)
    hand: right                   # the player's hand: the forehand side wall is the right wall for a right-hander
    clip: IMG_0420.MOV            # the clip the still is from (a frame of the session's own clip)
    frame: 120
    image_size: [1920, 1080]
    lens: 1x                      # 1x or 0.5x (field of view ASSUMED, boxmap.LENS_HFOV), or hfov_deg: 69.5
    feed: drop                    # how each ball reached the player: tap, drop or none (acoustic's words)
    corners_px:
      wall_near: [1203.5, 640.0]
      wall_far: [1650.0, 868.5]
      open_far: [1371.0, 973.0]
      open_near: [1012.0, 701.5]
    side_wall_edge_px: [[1290.0, 684.5], [1500.0, 790.0]]
    near_line_px: [[980.0, 712.0], [760.0, 768.5]]
    phone: {from_front_wall_m: 9.5, from_forehand_wall_m: 3.2, height_m: 1.9}   # optional, by tape measure
    clicked_by: "aryan"
    source: "hand-clicked on the bounce box page"
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from bounce import court
from bounce.floor import machine_made

# The coach page's boxes, copied in this one place (tests/test_boxcount.py reads the app's files and checks them).
# PR #195 (merged 22 Dec 2026, after BOXCOUNT_BARS.md was registered and before any bar run) moved them:
# app/coach/plan.ts BOXES "straight-drive": { deep: true, far: false, wide: 1, long: 1.5 }, and floorFor puts a deep
# box's near edge on app/ghost/target/target.ts FLOOR.box_end_m 7.14 (the service box's back line, far edge).
# app/coach/plan.ts SIZES { small: 0.7, standard: 1, big: 1.4 }; the wall target stays app/ghost/target/shots.ts
# SHOTS straight-drive wall [0.8, 1.78, ...] (a guide only; the count never uses it as a call).
SHOT_BOX = {"straight-drive": {"deep": True, "far": False, "wide": 1.0, "long": 1.5}}
BOX_END_M = 7.14  # target.ts FLOOR.box_end_m: the service box's back line ends this far from the front wall
LINE_END_FH_M = court.BOX_INNER_X + court.LINE_M / 2  # that line runs from the side wall to here (1.65 m)
SHOT_WALL = {"straight-drive": (0.8, 1.78)}
SIZES = {"small": 0.7, "standard": 1.0, "big": 1.4}
CORNERS = ("wall_near", "wall_far", "open_far", "open_near")  # in order round the box
HITTING_SPOT = {"from_front_wall_m": 8.0, "from_forehand_wall_m": 1.4, "contact_height_m": 0.6}  # ASSUMED
FEEDS = ("tap", "drop", "none")
VERSION = 1


class BoxError(ValueError):
    """A box file or a box that bounce cannot use, with the reason in plain words."""


def _round2(x: float) -> float:
    return math.floor(x * 100.0 + 0.5) / 100.0  # JavaScript's Math.round(x * 100) / 100 for x >= 0


@dataclass(frozen=True)
class PlanBox:
    """The coach page's floor box, from the forehand side wall (lo_m to hi_m) and the front wall (near_m to far_m)."""

    shot: str
    size: str
    hand: str
    lo_m: float
    hi_m: float
    near_m: float
    far_m: float

    @property
    def on_wall(self) -> bool:
        """The box's outer side is the forehand side wall itself: no ball lands beyond it."""
        return self.lo_m <= 0.0

    def x_court(self, from_forehand_m: float) -> float:
        return court.W - from_forehand_m if self.hand == "right" else from_forehand_m

    def from_forehand(self, x_court: float) -> float:
        return court.W - x_court if self.hand == "right" else x_court

    def corners_fh(self) -> dict[str, tuple[float, float]]:
        """Each corner as (from the forehand wall, from the front wall), metres."""
        return {"wall_near": (self.lo_m, self.near_m), "wall_far": (self.lo_m, self.far_m),
                "open_far": (self.hi_m, self.far_m), "open_near": (self.hi_m, self.near_m)}

    def corners_court(self) -> dict[str, np.ndarray]:
        """Each corner as a court floor point (x from the left wall, 0, z from the front wall)."""
        return {k: np.array([self.x_court(a), 0.0, b]) for k, (a, b) in self.corners_fh().items()}

    def wall_line_court(self) -> tuple[np.ndarray, np.ndarray]:
        """The forehand side wall's floor edge, front wall to back wall, as two court floor points."""
        x = self.x_court(0.0)
        return np.array([x, 0.0, 0.0]), np.array([x, 0.0, court.L])

    @property
    def near_on_line(self) -> bool:
        """The box's near edge is the back edge of the service box's back line (a painted line)."""
        return abs(self.near_m - BOX_END_M) < 1e-9

    def near_line_court(self) -> tuple[np.ndarray, np.ndarray]:
        """The painted line's back edge, side wall to the service box's inner line, as two court floor points."""
        return (np.array([self.x_court(0.0), 0.0, BOX_END_M]), np.array([self.x_court(LINE_END_FH_M), 0.0, BOX_END_M]))

    def wall_target_court(self) -> np.ndarray:
        fh, h = SHOT_WALL[self.shot]
        return np.array([self.x_court(fh), h, 0.0])

    def words(self) -> str:
        return (f"{self.size} {self.shot.replace('-', ' ')} box: {self.lo_m:g} to {self.hi_m:g} m from the forehand "
                f"side wall, {self.near_m:g} to {self.far_m:g} m from the front wall")


def plan_box(shot: str = "straight-drive", size: str = "standard", hand: str = "right") -> PlanBox:
    """The coach page's box for a shot and size (plan.ts floorFor, then target.ts onFloor and drawnFloor)."""
    if shot not in SHOT_BOX:
        raise BoxError(f"shot {shot!r}: only the straight drive is supported so far ({', '.join(SHOT_BOX)})")
    if size not in SIZES:
        raise BoxError(f"size {size!r}: give one of {', '.join(SIZES)}")
    if hand not in ("right", "left"):
        raise BoxError(f"hand {hand!r}: give right or left")
    b, k = SHOT_BOX[shot], SIZES[size]
    w, ln = b["wide"] * k / 2.0, b["long"] * k / 2.0
    x_m = court.W - w if b["far"] else w
    z_m = (BOX_END_M if b["deep"] else 0.0) + ln
    x_m, z_m = _round2(min(max(x_m, 0.0), court.W)), _round2(min(max(z_m, 0.0), court.L))
    hw, hl = _round2(min(max(w, 0.05), court.W / 2)), _round2(min(max(ln, 0.05), court.L / 2))
    return PlanBox(shot, size, hand, round(max(0.0, x_m - hw), 6), round(min(court.W, x_m + hw), 6),
                   round(max(0.0, z_m - hl), 6), round(min(court.L, z_m + hl), 6))


@dataclass
class BoxFile:
    plan: PlanBox
    corners_px: dict[str, np.ndarray]
    image_size: tuple[int, int]
    edge_px: list[np.ndarray] = field(default_factory=list)
    lens: str | None = None
    hfov_deg: float | None = None
    feed: str | None = None
    phone: dict[str, float] | None = None
    hitting_spot: dict[str, float] = field(default_factory=lambda: dict(HITTING_SPOT))
    clip: str = ""
    frame: int | None = None
    provenance: dict[str, str] = field(default_factory=dict)
    mock: bool = False
    path: Path | None = None
    near_line_px: list[np.ndarray] = field(default_factory=list)

    def corner_array(self) -> np.ndarray:
        return np.array([self.corners_px[k] for k in CORNERS], float)

    def machine(self) -> str:
        return machine_made(self.provenance)

    def label(self, forced_mock: bool = False) -> str:
        """MOCK for a mock box (mock: true, --mock, or its source or clicked_by says mock or synthetic); MEASURED
        only for a person's hand clicks (source says hand-clicked, no machine word in source or clicked_by);
        otherwise PREDICTED."""
        words = f"{self.provenance.get('source', '')} {self.provenance.get('clicked_by', '')}".lower()
        if forced_mock or self.mock or "mock" in words or "synthetic" in words:
            return "MOCK"
        if "hand-clicked" in self.provenance.get("source", "").lower() and not self.machine() \
                and self.provenance.get("clicked_by", "").strip():
            return "MEASURED"
        return "PREDICTED"

    def why_label(self, label: str) -> str:
        if label == "MOCK":
            return "a MOCK box (synthetic world, or the box file says mock)"
        if label == "MEASURED":
            return f"the box corners were hand-clicked by {self.provenance.get('clicked_by')}"
        return (self.machine() or "box.yaml does not say the corners were hand-clicked by a named person") + \
            ": PREDICTED"


def _pixel(val: Any, where: str) -> np.ndarray:
    try:
        p = np.asarray(val, float).reshape(2)
    except (TypeError, ValueError) as exc:
        raise BoxError(f"box.yaml {where}: expected [u, v] pixels, got {val!r}") from exc
    if not np.all(np.isfinite(p)):
        raise BoxError(f"box.yaml {where}: pixels must be finite numbers")
    return p


def _num(d: dict[str, Any], key: str, where: str) -> float:
    try:
        v = float(d[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise BoxError(f"box.yaml {where}.{key}: a number is needed") from exc
    if not math.isfinite(v):
        raise BoxError(f"box.yaml {where}.{key}: a finite number is needed")
    return v


def parse_box(data: dict[str, Any], path: Path | None = None) -> BoxFile:
    """A box file's contents (module doc), checked. Every refusal says what to fix."""
    if not isinstance(data, dict):
        raise BoxError("box.yaml: expected a mapping at the top level")
    if int(data.get("box_version", VERSION)) != VERSION:
        raise BoxError(f"box.yaml box_version {data.get('box_version')!r}: this code reads version {VERSION}")
    plan = plan_box(str(data.get("shot", "straight-drive")), str(data.get("size", "standard")),
                    str(data.get("hand", "right")).lower())
    if not plan.on_wall:
        raise BoxError("this box is not against a side wall: only a straight drive's wall box is supported")
    size = data.get("image_size")
    try:
        w, h = (int(v) for v in size)  # type: ignore[union-attr]
    except (TypeError, ValueError) as exc:
        raise BoxError("box.yaml image_size: give [width, height] of the still in pixels") from exc
    if w < 64 or h < 64:
        raise BoxError(f"box.yaml image_size {size}: too small for a video frame")
    raw = data.get("corners_px")
    if not isinstance(raw, dict):
        raise BoxError(f"box.yaml corners_px: give the 4 corners {', '.join(CORNERS)} as [u, v] pixels")
    unknown = sorted(set(map(str, raw)) - set(CORNERS))
    if unknown:
        raise BoxError(f"box.yaml corners_px: unknown corner {unknown[0]!r}; the corners are {', '.join(CORNERS)}")
    missing = [k for k in CORNERS if k not in raw or raw[k] is None]
    if missing:
        raise BoxError(f"box.yaml corners_px: {', '.join(missing)} not clicked: all 4 corners are needed "
                       "(a corner out of frame means the phone must be moved)")
    corners = {k: _pixel(raw[k], f"corners_px.{k}") for k in CORNERS}
    edge = [_pixel(q, "side_wall_edge_px") for q in (data.get("side_wall_edge_px") or [])]
    near_line = [_pixel(q, "near_line_px") for q in (data.get("near_line_px") or [])]
    if near_line and not plan.near_on_line:
        raise BoxError("box.yaml near_line_px: this box's near edge is not on the service box's back line")
    lens = data.get("lens")
    hfov = data.get("hfov_deg")
    if hfov is not None:
        hfov = float(hfov)
        if not 20.0 <= hfov <= 130.0:
            raise BoxError(f"box.yaml hfov_deg {hfov}: a phone lens is 20 to 130 deg across")
    feed = data.get("feed")
    if feed is not None and str(feed).lower() not in FEEDS:
        raise BoxError(f"box.yaml feed {feed!r}: give tap, drop or none")
    phone = None
    if data.get("phone"):
        ph = data["phone"]
        if not isinstance(ph, dict):
            raise BoxError("box.yaml phone: give from_front_wall_m, from_forehand_wall_m and height_m")
        phone = {k: _num(ph, k, "phone") for k in ("from_front_wall_m", "from_forehand_wall_m", "height_m")}
    spot = dict(HITTING_SPOT)
    if data.get("hitting_spot"):
        hs = data["hitting_spot"]
        if not isinstance(hs, dict):
            raise BoxError("box.yaml hitting_spot: give from_front_wall_m and from_forehand_wall_m")
        spot.update({k: _num(hs, k, "hitting_spot") for k in hs if k in HITTING_SPOT})
    prov = {k: str(data[k]) for k in ("source", "clicked_by", "note", "date") if data.get(k) is not None}
    frame = data.get("frame")
    return BoxFile(plan, corners, (w, h), edge, None if lens is None else str(lens), hfov,
                   None if feed is None else str(feed).lower(), phone, spot, str(data.get("clip", "")),
                   None if frame is None else int(frame), prov, bool(data.get("mock", False)), path, near_line)


def read_box(path: str | Path) -> BoxFile:
    from bounce.io import read_yaml

    p = Path(path).expanduser()
    try:
        data = read_yaml(p)
    except ValueError as exc:
        raise BoxError(str(exc)) from exc
    return parse_box(data, p)


def _q(s: str) -> str:
    return json.dumps(str(s))  # a JSON string is a YAML double-quoted scalar


def _uv(q: Any) -> str:
    u, v = (float(x) for x in q)
    if not (math.isfinite(u) and math.isfinite(v)):
        raise BoxError("a click is not a finite number")
    return f"[{u:.2f}, {v:.2f}]"


def box_text(box: BoxFile, note: str = "") -> str:
    """box.yaml's text for a box (the click page and the MOCK world write it so)."""
    p = box.plan
    out = [f"# box.yaml (bounce box count). {note}".rstrip(), f"box_version: {VERSION}", f"shot: {p.shot}",
           f"size: {p.size}", f"hand: {p.hand}", f"clip: {_q(box.clip)}"]
    if box.frame is not None:
        out.append(f"frame: {int(box.frame)}")
    out.append(f"image_size: [{int(box.image_size[0])}, {int(box.image_size[1])}]")
    if box.lens is not None:
        out.append(f"lens: {_q(box.lens)}")
    if box.hfov_deg is not None:
        out.append(f"hfov_deg: {float(box.hfov_deg):.3f}")
    if box.feed is not None:
        out.append(f"feed: {box.feed}")
    out.append("corners_px:")
    out += [f"  {k}: {_uv(box.corners_px[k])}" for k in CORNERS]
    out.append(f"side_wall_edge_px: [{', '.join(_uv(q) for q in box.edge_px)}]")
    out.append(f"near_line_px: [{', '.join(_uv(q) for q in box.near_line_px)}]")
    if box.phone:
        out.append("phone: {" + ", ".join(f"{k}: {float(v):.3f}" for k, v in box.phone.items()) + "}")
    out.append("hitting_spot: {" + ", ".join(f"{k}: {float(v):.3f}" for k, v in box.hitting_spot.items()) + "}")
    if box.mock:
        out.append("mock: true")
    for k in ("clicked_by", "source", "date", "note"):
        if k in box.provenance:
            out.append(f"{k}: {_q(box.provenance[k])}")
    return "\n".join(out) + "\n"
