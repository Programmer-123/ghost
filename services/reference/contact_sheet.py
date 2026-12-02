"""Contact sheets: your five phase frames above the reference's, for Claude to look at (Prompt 14, item 7).

    sheet = build_sheet(Side("you", ...), Side("reference", ...))   # BGR image + what is where
    sheet_id = save_sheet(sheet, sheets_dir)                          # <sheet_id>.png and <sheet_id>.json
    picture, info = zoom(sheets_dir, sheet_id, "you:contact", [0.2, 0.1, 0.8, 0.6])

One picture per comparison. Top row: the player's hit at five phase times, the orange skeleton drawn on.
Bottom row: the reference's hit at the same phase times, the violet skeleton drawn on. Each panel is cropped
around its player. The only words on the picture are the phase names, plus MOCK when either side is made up.
No numbers: Claude looks, the code measures (reference/difference.py).

The five phases, in phase time (reference/normalise.py): backswing (-1, halfway back from the top at the
forward swing's rate), top (0), forward (1), contact (2) and finish (3). Each panel is the frame whose phase
time is nearest; when the swing starts after (or ends before) that phase time, the first (or last) frame stands
in and the sheet's info says "held".

Where a panel's picture comes from:
- video: when the swing file's frame has "clipFrame" (its frame number in the phone clip) and "px" (33
  MediaPipe joints as [x, y] pixels in that frame, null for a missing joint), and the clip is on disk, the
  panel is that video frame, cropped around the player, with the skeleton drawn from px. These two per-frame
  fields are optional additions to the swings/ contract (reference/normalise.py); the pipeline has the pixel
  landmarks (pipeline/pose.py "img") and writes them when it writes the swing files.
- skeleton: otherwise the panel is the skeleton alone, drawn from its 3D joints as the phone sees them (the
  court's x to the right, y up, from behind), on a plain background, at one scale for both rows.

A left-hander's panels are mirrored left to right, so both rows swing like right-handers; the sheet's info says
so. Long edge at most MAX_LONG_EDGE_PX. Sheets are git-ignored (data/processed/...): they can hold video frames.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.vision_check import DRAW_BONES
from reference.mirror import SWAP
from reference.normalise import NormalSwing

PHASES: tuple[tuple[str, float], ...] = (("backswing", -1.0), ("top", 0.0), ("forward", 1.0), ("contact", 2.0),
                                         ("finish", 3.0))
PHASE_NAMES: tuple[str, ...] = tuple(p for p, _ in PHASES)
ROWS = ("you", "reference")
PANELS: tuple[str, ...] = tuple(f"{row}:{phase}" for row in ROWS for phase in PHASE_NAMES)
MAX_LONG_EDGE_PX = 2400
PANEL_W, PANEL_H = 440, 600
HEADER_PX = 44
GAP_PX = 6
PX_PER_M = 0.42 * PANEL_H  # skeleton panels: one scale for both rows, so the bodies compare
HIP_AT = (0.5, 0.55)  # where the mid-hip sits in a skeleton panel, as fractions of its width and height
CROP_PAD = 1.35  # a video panel's crop is this much taller than the player's skeleton
ZOOM_MAX = 2.0
ZOOM_LONG_EDGE_PX = 1200
ZOOM_MIN_BOX = 0.1  # a zoom box is at least a tenth of the panel each way
JPEG_QUALITY = 90
SHEET_ID = re.compile(r"^[0-9a-f]{16}$")

# BGR. Orange is what the player did, violet the reference (the product's colour rule).
COLOURS = {"you": (61, 138, 255), "reference": (242, 134, 156)}
BACKGROUND = (38, 38, 38)
HEADER_BG = (24, 24, 24)
WHITE = (240, 240, 240)
MOCK_TAG = (0, 200, 255)
# The body (as the tracking check draws it) plus both hands, so the wrist's bend shows.
BONES: tuple[tuple[int, int], ...] = (*DRAW_BONES, (16, 18), (16, 20), (18, 20), (15, 17), (15, 19), (17, 19))
JOINTS: tuple[int, ...] = (0, 11, 12, 13, 14, 15, 16, 18, 20, 23, 24, 25, 26, 27, 28)


class ContactSheetError(ValueError):
    """The sheet can't be made or read (no frames, a bad sheet id or panel)."""


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ContactSheetError("contact sheets need OpenCV: pip install -r requirements.txt") from exc
    return cv2


@dataclass
class Side:
    """One row of the sheet: a hit, its swing as on file (the player's real hand) and normalised."""

    row: str  # "you" or "reference"
    hit_id: str
    swing: dict
    norm: NormalSwing
    clip_path: Path | None = None  # the phone clip, when it is on disk
    mock: bool = False


@dataclass
class Sheet:
    image: np.ndarray  # BGR
    info: dict[str, Any] = field(default_factory=dict)


# ---- which frame shows each phase ----------------------------------------------------------------------

def phase_frames(norm: NormalSwing) -> dict[str, dict[str, Any]]:
    """For each of the five phases: the frame whose phase time is nearest, and whether the swing reaches it."""
    ph = np.asarray(norm.phase, dtype=float)
    ok = np.isfinite(ph)
    if not ok.any():
        raise ContactSheetError(f"swing {norm.hit_id!r} has no phase times")
    idx = np.flatnonzero(ok)
    out = {}
    for name, target in PHASES:
        i = int(idx[np.argmin(np.abs(ph[idx] - target))])
        out[name] = {"frame": i, "phase_time": float(ph[i]), "t_ms": float(norm.t_ms[i]),
                     "held": bool(target < ph[idx].min() or target > ph[idx].max())}
    return out


# ---- panels ------------------------------------------------------------------------------------------

def _points(px: Any) -> list[tuple[float, float] | None] | None:
    """33 [x, y] pixel points from a frame's "px", or None when it isn't that."""
    if not isinstance(px, list) or len(px) < 33:
        return None
    out: list[tuple[float, float] | None] = []
    for p in px[:33]:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            out.append(None)
            continue
        out.append((x, y) if math.isfinite(x) and math.isfinite(y) and (x, y) != (0.0, 0.0) else None)
    return out if sum(p is not None for p in out) >= 8 else None


def _draw(img: np.ndarray, pts: list[tuple[float, float] | None], colour: tuple[int, int, int], width: int = 3) -> None:
    cv2 = _cv2()

    def at(j: int) -> tuple[int, int] | None:
        p = pts[j] if j < len(pts) else None
        return None if p is None else (int(round(p[0])), int(round(p[1])))

    for a, b in BONES:
        pa, pb = at(a), at(b)
        if pa and pb:
            cv2.line(img, pa, pb, colour, width, cv2.LINE_AA)
    for j in JOINTS:
        p = at(j)
        if p:
            cv2.circle(img, p, width + 2, colour, -1, cv2.LINE_AA)


def read_frame(clip_path: Path, frame: int) -> np.ndarray:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(clip_path))
    try:
        if not cap.isOpened():
            raise ContactSheetError(f"can't open {clip_path.name}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok or img is None:
        raise ContactSheetError(f"can't read frame {frame} of {clip_path.name}")
    return img


def video_panel(img: np.ndarray, pts: list[tuple[float, float] | None], colour: tuple[int, int, int],
                mirror: bool) -> np.ndarray:
    """The frame cropped around the player (panel shape), the skeleton drawn on, mirrored for a left-hander."""
    cv2 = _cv2()
    xy = np.array([p for p in pts if p is not None], dtype=float)
    (x0, y0), (x1, y1) = xy.min(axis=0), xy.max(axis=0)
    h = max(y1 - y0, 1.0) * CROP_PAD
    w = h * PANEL_W / PANEL_H
    if (x1 - x0) * 1.15 > w:  # a wide pose (arm out): widen the crop instead of cutting the arm off
        w = (x1 - x0) * 1.15
        h = w * PANEL_H / PANEL_W
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = int(round(cx - w / 2)), int(round(cy - h / 2))
    W, H = int(round(w)), int(round(h))
    crop = np.full((H, W, 3), BACKGROUND, np.uint8)  # outside the frame stays plain
    sx0, sy0 = max(left, 0), max(top, 0)
    sx1, sy1 = min(left + W, img.shape[1]), min(top + H, img.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = img[sy0:sy1, sx0:sx1]
    k = PANEL_W / W
    panel = cv2.resize(crop, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    moved = [None if p is None else ((p[0] - left) * k, (p[1] - top) * k) for p in pts]
    if mirror:
        panel = np.ascontiguousarray(panel[:, ::-1])
        moved = [None if p is None else (PANEL_W - 1 - p[0], p[1]) for p in moved]
        # A mirrored picture swaps the body's sides: swap the joints too, so 16 stays the racket hand.
        moved = [moved[SWAP[j]] for j in range(33)]
    _draw(panel, moved, colour)
    return panel


def skeleton_panel(P: np.ndarray, colour: tuple[int, int, int]) -> np.ndarray:
    """The skeleton alone, from its 3D joints (court axes, hip-centred, right-hand space), as the phone sees it."""
    panel = np.full((PANEL_H, PANEL_W, 3), BACKGROUND, np.uint8)
    cx, cy = HIP_AT[0] * PANEL_W, HIP_AT[1] * PANEL_H
    pts: list[tuple[float, float] | None] = []
    for j in range(33):
        x, y = float(P[j, 0]), float(P[j, 1])
        pts.append((cx + x * PX_PER_M, cy - y * PX_PER_M) if math.isfinite(x) and math.isfinite(y) else None)
    _cv2().line(panel, (0, int(cy + 0.98 * PX_PER_M)), (PANEL_W, int(cy + 0.98 * PX_PER_M)), (70, 70, 70), 1)
    _draw(panel, pts, colour)
    return panel


def _panel(side: Side, frame: int) -> tuple[np.ndarray, str, str | None]:
    """(panel, "video" or "skeleton", why it isn't video)."""
    frames = side.swing.get("frames") or []
    f = frames[frame] if 0 <= frame < len(frames) else {}
    pts = _points(f.get("px")) if isinstance(f, dict) else None
    clip_frame = f.get("clipFrame") if isinstance(f, dict) else None
    why = None
    if pts is None or isinstance(clip_frame, bool) or not isinstance(clip_frame, int):
        why = "the swing file has no pixel landmarks (px, clipFrame) for its frames"
    elif side.clip_path is None or not side.clip_path.is_file():
        why = "the phone clip is not on this computer"
    else:
        try:
            img = read_frame(side.clip_path, clip_frame)
        except ContactSheetError as exc:
            why = str(exc)
        else:
            return video_panel(img, pts, COLOURS[side.row], side.norm.mirrored), "video", None
    return skeleton_panel(side.norm.P[frame], COLOURS[side.row]), "skeleton", why


# ---- the sheet -----------------------------------------------------------------------------------------

def _header(width: int, mock: bool) -> np.ndarray:
    cv2 = _cv2()
    head = np.full((HEADER_PX, width, 3), HEADER_BG, np.uint8)
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
    for col, name in enumerate(PHASE_NAMES):
        (tw, th), _ = cv2.getTextSize(name, font, scale, thick)
        x = GAP_PX + col * (PANEL_W + GAP_PX) + (PANEL_W - tw) // 2
        cv2.putText(head, name, (x, (HEADER_PX + th) // 2), font, scale, WHITE, thick, cv2.LINE_AA)
    if mock:
        (tw, th), _ = cv2.getTextSize("MOCK", font, 0.7, 2)
        cv2.putText(head, "MOCK", (width - tw - 10, (HEADER_PX + th) // 2), font, 0.7, MOCK_TAG, 2, cv2.LINE_AA)
    return head


def build_sheet(you: Side, reference: Side) -> Sheet:
    """The two rows, five panels each, with the phase names above (see the module docstring)."""
    if (you.row, reference.row) != ROWS:
        raise ContactSheetError("the top row is you and the bottom row is the reference")
    width = 5 * PANEL_W + 6 * GAP_PX
    height = HEADER_PX + 2 * PANEL_H + 3 * GAP_PX
    mock = you.mock or reference.mock
    sheet = np.zeros((height, width, 3), np.uint8)
    sheet[:HEADER_PX] = _header(width, mock)
    panels: dict[str, dict[str, Any]] = {}
    rows: dict[str, dict[str, Any]] = {}
    for r, side in enumerate((you, reference)):
        frames = phase_frames(side.norm)
        sources, whys = set(), set()
        y = HEADER_PX + GAP_PX + r * (PANEL_H + GAP_PX)
        for c, name in enumerate(PHASE_NAMES):
            x = GAP_PX + c * (PANEL_W + GAP_PX)
            img, source, why = _panel(side, frames[name]["frame"])
            sheet[y:y + PANEL_H, x:x + PANEL_W] = img
            sources.add(source)
            if why:
                whys.add(why)
            panels[f"{side.row}:{name}"] = {**frames[name], "box": [x, y, x + PANEL_W, y + PANEL_H], "source": source}
        rows[side.row] = {
            "hit_id": side.hit_id, "colour": "orange" if side.row == "you" else "violet",
            "source": sources.pop() if len(sources) == 1 else "mixed", "why_not_video": sorted(whys),
            "mirrored": side.norm.mirrored, "hand": side.norm.hand, "contact_from": side.norm.contact_from,
            "held": [n for n in PHASE_NAMES if panels[f"{side.row}:{n}"]["held"]],
            "label": "MOCK" if side.mock else "MEASURED",
        }
    if max(width, height) > MAX_LONG_EDGE_PX:  # pragma: no cover - the layout is fixed well inside it
        raise ContactSheetError("the sheet's layout is larger than its long-edge limit")
    info = {
        "kind": "contact sheet", "label": "MOCK" if mock else "MEASURED", "phases": list(PHASE_NAMES),
        "phase_times": {n: t for n, t in PHASES}, "size_px": [width, height], "panel_px": [PANEL_W, PANEL_H],
        "rows": rows, "panels": panels,
        "text_on_picture": "the phase names" + (" and MOCK" if mock else "") + " only; no numbers",
    }
    return Sheet(sheet, info)


def png(img: np.ndarray) -> bytes:
    ok, buf = _cv2().imencode(".png", img)
    if not ok:  # pragma: no cover - encoding a uint8 image does not fail
        raise ContactSheetError("could not encode the picture")
    return buf.tobytes()


def jpeg(img: np.ndarray) -> bytes:
    """The picture as JPEG, the form it is sent to Claude in (small; the saved file stays PNG)."""
    cv2 = _cv2()
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:  # pragma: no cover
        raise ContactSheetError("could not encode the picture")
    return buf.tobytes()


def save_sheet(sheet: Sheet, sheets_dir: Path, extra: dict[str, Any] | None = None) -> str:
    """Write <sheet_id>.png and <sheet_id>.json (what is where, for zoom); returns the sheet id."""
    data = png(sheet.image)
    sheet_id = hashlib.sha256(data).hexdigest()[:16]
    sheets_dir.mkdir(parents=True, exist_ok=True)
    (sheets_dir / f"{sheet_id}.png").write_bytes(data)
    info = {"sheet_id": sheet_id, **sheet.info, **(extra or {}),
            "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (sheets_dir / f"{sheet_id}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8")
    sheet.info = info
    return sheet_id


def sheet_path(sheets_dir: Path, sheet_id: str, suffix: str = ".png") -> Path:
    if not isinstance(sheet_id, str) or not SHEET_ID.match(sheet_id):
        raise ContactSheetError(f"{sheet_id!r} is not a sheet id (16 hex characters, from get_contact_sheet)")
    return sheets_dir / f"{sheet_id}{suffix}"


def load_sheet(sheets_dir: Path, sheet_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    path, meta = sheet_path(sheets_dir, sheet_id), sheet_path(sheets_dir, sheet_id, ".json")
    if not path.is_file() or not meta.is_file():
        raise ContactSheetError(f"no contact sheet {sheet_id} on file; make one with get_contact_sheet")
    img = _cv2().imread(str(path))
    if img is None:
        raise ContactSheetError(f"contact sheet {sheet_id} can't be read")
    return img, json.loads(meta.read_text(encoding="utf-8"))


def zoom(sheets_dir: Path, sheet_id: str, panel: str, box: list[float] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """One panel of a saved sheet, or a box inside it (fractions of the panel: [left, top, right, bottom]),
    enlarged up to ZOOM_MAX times (never past ZOOM_LONG_EDGE_PX on its long edge)."""
    if panel not in PANELS:
        raise ContactSheetError(f"panel must be one of {list(PANELS)}, not {panel!r}")
    img, info = load_sheet(sheets_dir, sheet_id)
    px0, py0, px1, py1 = info["panels"][panel]["box"]
    b = [0.0, 0.0, 1.0, 1.0] if box is None else box
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        raise ContactSheetError("box must be four fractions of the panel: [left, top, right, bottom]")
    try:
        l, t, r, btm = (float(v) for v in b)
    except (TypeError, ValueError):
        raise ContactSheetError("box must be four numbers between 0 and 1") from None
    if not (0.0 <= l < r <= 1.0 and 0.0 <= t < btm <= 1.0):
        raise ContactSheetError("box must be [left, top, right, bottom], each between 0 and 1, left < right, top < bottom")
    if r - l < ZOOM_MIN_BOX or btm - t < ZOOM_MIN_BOX:
        raise ContactSheetError(f"the box must be at least {ZOOM_MIN_BOX} of the panel each way")
    w, h = px1 - px0, py1 - py0
    x0, x1 = px0 + int(round(l * w)), px0 + int(round(r * w))
    y0, y1 = py0 + int(round(t * h)), py0 + int(round(btm * h))
    crop = img[y0:y1, x0:x1]
    scale = max(1.0, min(ZOOM_MAX, ZOOM_LONG_EDGE_PX / max(crop.shape[:2])))
    cv2 = _cv2()
    out = cv2.resize(crop, (int(round(crop.shape[1] * scale)), int(round(crop.shape[0] * scale))),
                     interpolation=cv2.INTER_CUBIC)
    return out, {"sheet_id": sheet_id, "panel": panel, "box": [l, t, r, btm], "scale": round(scale, 3),
                 "label": info.get("label")}


__all__ = ["COLOURS", "ContactSheetError", "PANELS", "PHASES", "PHASE_NAMES", "ROWS", "Sheet", "Side", "build_sheet",
           "jpeg", "load_sheet", "phase_frames", "png", "save_sheet", "sheet_path", "skeleton_panel", "video_panel",
           "zoom"]
