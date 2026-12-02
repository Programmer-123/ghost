"""Claude checks the tracking by eye (showcase add-on 3, claim C6). Owner: aryan.

Claude looks at the tracking. It never measures from the picture: every number still comes from
the measuring code, and the check only answers three yes-or-no questions about one hit.

    1. Is the skeleton on the body?
    2. Is the hitting arm tracked (shoulder, elbow, wrist and racket line on the real arm)?
    3. Is the ball mark on the ball?

One image per hit: the contact frame and the wall frame side by side, with the skeleton (orange,
what the player did), the racket line, the ball mark and the mapped wall point drawn on, at most
MAX_WIDTH_PX wide. A "no" marks the hit unclean for that turn, but only once the check has been
scored and shown to catch at least half of the bad hits (see Scoring); until then it advises only.

Overlay files (the contract with the measuring step, which writes them from its AUTOMATIC values,
before any hand fix, so the score below means something):

    data/processed/sessions/<session>/overlays/<hit_id>.json
    {
      "hit_id": "...", "clip": "IMG_0001.MOV", "auto": true,
      "contact": {"frame": 3120, "image": "<hit_id>-contact.jpg",   # optional; else read from the clip
                  "skeleton_px": [[x, y] | null, ... 33 MediaPipe joints],
                  "racket_px": [[x, y] throat, [x, y] tip] | null,
                  "ball_px": [x, y] | null},
      "wall":    {"frame": 3150, "image": "...",                     # optional; else read from the clip
                  "ball_px": [x, y] | null,
                  "wall_point_px": [x, y] | null}                     # the mapped wall point in this frame
    }

Pixel coordinates are in the source frame. An image path is relative to the overlay file; with no
image the frame is read from data/raw/sessions/<session>/phone/<clip>. The MOCK table has no
overlays, so mock_overlay() draws a made-up stick figure for each hit, labelled MOCK, with the
tracking drawn off the body on the hits whose automatic values the fixture marks as wrong.

Scoring (results.json "vision_qa"): every hit fixed by hand in the click-fix page (any src_* flag
"hand") is a hit whose automatic values were wrong. The score counts how many of those the check
flags (any "no"), and how many good hits (every src_* flag "auto") it flags by mistake. Hits with a
"failed" flag are left out of both counts: nothing was there to check. Run from services/:

    python -m coach.vision_check score 2026-12-05-sat           # asks Claude about every hit, writes vision_qa
    python -m coach.vision_check score --mock --no-write        # the MOCK table, prints only
    python -m coach.vision_check render 2026-12-05-sat <hit_id> --out check.jpg

If it catches fewer than half, the tool stays but never excludes a hit, and results.json says so.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT, HitTable, HitTableError, load_table

MAX_WIDTH_PX = 1200
PANEL_HEIGHT_PX = 640  # each frame is scaled to this height before the two are put side by side
JPEG_QUALITY = 85
RESULTS = REPO_ROOT / "docs" / "showcase" / "results.json"
CATCH_BAR = 0.5  # the check may exclude hits only when it catches at least half of the hand-fixed ones
MODEL = "claude-opus-5-5"
VISION_ENV = "GHOST_VISION_QA"  # "1": offer the check on the MOCK table too (made-up overlays)

# BGR colours. Orange is what the player did (the product's colour rule); the ghost's cyan is not used.
ORANGE = (61, 138, 255)
WHITE = (245, 245, 245)
YELLOW = (0, 225, 255)
MAGENTA = (220, 60, 230)
DARK = (28, 28, 28)

QUESTIONS = {
    "skeleton_on_body": "Is the orange skeleton on the player's body in both frames (joints on the real joints, "
                        "not beside the player, on another person or on the wall)?",
    "hitting_arm_tracked": "Is the hitting arm tracked in the contact frame: shoulder, elbow and wrist on the real "
                           "arm, and the white racket line along the real racket?",
    "ball_mark_on_ball": "Is the yellow ball mark on the ball in both frames (not on the racket, a shadow, a wall "
                         "mark or empty court), with the magenta cross where the ball meets the front wall?",
}
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {**{k: {"type": "boolean"} for k in QUESTIONS}, "note": {"type": "string"}},
    "required": [*QUESTIONS, "note"],
    "additionalProperties": False,
}

# MediaPipe joints joined by a line in the drawing (face left out: it only clutters the picture).
DRAW_BONES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (27, 29), (28, 30),
]
DRAW_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


class VisionCheckError(ValueError):
    """The check can't run for this hit (no overlay, unreadable frame)."""


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise VisionCheckError("the tracking check needs OpenCV: pip install -r requirements.txt") from exc
    return cv2


# ---- overlays ---------------------------------------------------------------------------------

@dataclass
class Overlay:
    hit_id: str
    contact_image: np.ndarray  # BGR
    wall_image: np.ndarray  # BGR
    contact_frame: int | None
    wall_frame: int | None
    skeleton_px: list[list[float] | None]  # contact frame, 33 joints
    racket_px: list[list[float]] | None  # contact frame, [throat, tip]
    ball_contact_px: list[float] | None
    ball_wall_px: list[float] | None
    wall_point_px: list[float] | None
    wall_skeleton_px: list[list[float] | None] | None = None
    mock: bool = False


def overlay_dir(session: str, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    return sessions_dir / session / "overlays"


def has_overlays(table: HitTable, sessions_dir: Path = PROCESSED_SESSIONS) -> bool:
    """True when the measuring step has written overlay files for this (real) session."""
    d = overlay_dir(table.session, sessions_dir)
    return (not table.mock) and d.is_dir() and any(d.glob("*.json"))


def _point(p: Any) -> list[float] | None:
    if not isinstance(p, (list, tuple)) or len(p) < 2:
        return None
    try:
        x, y = float(p[0]), float(p[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)) or (x == 0.0 and y == 0.0):
        return None
    return [x, y]


def _read_frame(clip_path: Path, frame: int) -> np.ndarray:
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(clip_path))
    try:
        if not cap.isOpened():
            raise VisionCheckError(f"can't open {clip_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, img = cap.read()
    finally:
        cap.release()
    if not ok or img is None:
        raise VisionCheckError(f"can't read frame {frame} of {clip_path.name}")
    return img


def _image(part: dict[str, Any], base: Path, clip_path: Path | None) -> np.ndarray:
    name = part.get("image")
    if isinstance(name, str) and name:
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise VisionCheckError(f"overlay image {name!r} is outside {base}")
        img = _cv2().imread(str(path))
        if img is None:
            raise VisionCheckError(f"can't read overlay image {path}")
        return img
    if clip_path is None or not isinstance(part.get("frame"), int):
        raise VisionCheckError("the overlay has neither an image nor a clip frame")
    return _read_frame(clip_path, part["frame"])


def load_overlay(table: HitTable, hit_id: str, sessions_dir: Path = PROCESSED_SESSIONS,
                 raw_dir: Path = RAW_SESSIONS) -> Overlay:
    """The overlay for one hit: the file the measuring step wrote, or a made-up one for the MOCK table."""
    row = table.row(hit_id)
    if table.mock:
        return mock_overlay(row)
    path = overlay_dir(table.session, sessions_dir) / f"{row['hit_id']}.json"
    if not path.is_file():
        raise VisionCheckError(f"no tracking overlay for hit {row['hit_id']} yet (the measuring step writes "
                               f"{path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path})")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VisionCheckError(f"{path.name} is not readable JSON: {exc}") from None
    contact, wall = data.get("contact") or {}, data.get("wall") or {}
    clip = data.get("clip") or row.get("clip")
    clip_path = (raw_dir / table.session / "phone" / str(clip)) if clip else None
    if clip_path is not None and not clip_path.is_file():
        clip_path = None
    skel = contact.get("skeleton_px") or []
    racket = contact.get("racket_px")
    racket_pts = [_point(p) for p in racket] if isinstance(racket, list) and len(racket) == 2 else None
    wall_skel = wall.get("skeleton_px")
    return Overlay(
        hit_id=str(row["hit_id"]),
        contact_image=_image(contact, path.parent, clip_path),
        wall_image=_image(wall, path.parent, clip_path),
        contact_frame=contact.get("frame") if isinstance(contact.get("frame"), int) else None,
        wall_frame=wall.get("frame") if isinstance(wall.get("frame"), int) else None,
        skeleton_px=[_point(p) for p in skel][:33],
        racket_px=None if racket_pts is None or None in racket_pts else racket_pts,  # type: ignore[arg-type]
        ball_contact_px=_point(contact.get("ball_px")),
        ball_wall_px=_point(wall.get("ball_px")),
        wall_point_px=_point(wall.get("wall_point_px")),
        wall_skeleton_px=[_point(p) for p in wall_skel][:33] if isinstance(wall_skel, list) else None,
    )


# ---- the MOCK overlay ---------------------------------------------------------------------------

def _stick_figure(shift_x: float = 0.0) -> list[list[float] | None]:
    """33 joints of a made-up player in a forehand contact pose, 720 x 960 pixels."""
    pts: list[list[float] | None] = [None] * 33
    base = {0: (360, 220), 11: (320, 300), 12: (400, 300), 13: (290, 400), 14: (470, 360), 15: (300, 480),
            16: (540, 420), 23: (335, 520), 24: (395, 520), 25: (320, 650), 26: (430, 640), 27: (300, 780),
            28: (460, 770), 29: (290, 800), 30: (470, 790), 31: (330, 800), 32: (500, 790)}
    for j, (x, y) in base.items():
        pts[j] = [x + shift_x, float(y)]
    return pts


def _mock_wrong(row: dict[str, Any]) -> bool:
    """The fixture's hits whose automatic values were wrong: any src_* flag other than auto."""
    return any(row.get(k) not in (None, "auto") for k in ("src_contact", "src_wall_time", "src_wall_point"))


def mock_overlay(row: dict[str, Any]) -> Overlay:
    """A made-up overlay for one MOCK hit: a grey stick-figure 'player' with the tracking drawn on. On the
    hits the fixture marks as fixed by hand or failed, the tracking is drawn off the body and off the ball."""
    cv2 = _cv2()
    h, w = 960, 720
    wrong = _mock_wrong(row)
    body = _stick_figure()
    contact = np.full((h, w, 3), 70, np.uint8)
    wall = np.full((h, w, 3), 70, np.uint8)
    cv2.rectangle(wall, (60, 120), (660, 760), (110, 110, 110), -1)  # the front wall
    for img in (contact, wall):
        for a, b in DRAW_BONES:
            if body[a] and body[b]:
                cv2.line(img, tuple(map(int, body[a])), tuple(map(int, body[b])), (150, 150, 150), 14)
        cv2.circle(img, (360, 220), 26, (150, 150, 150), -1)
    cv2.line(contact, (540, 420), (650, 340), (150, 150, 150), 6)  # the real racket
    cv2.circle(contact, (665, 330), 9, (200, 200, 200), -1)  # the real ball
    cv2.circle(wall, (210, 420), 9, (200, 200, 200), -1)
    off = 180.0 if wrong else 0.0
    return Overlay(
        hit_id=str(row["hit_id"]), contact_image=contact, wall_image=wall,
        contact_frame=row.get("contact_frame"), wall_frame=(row.get("contact_frame") or 0) + 30,
        skeleton_px=_stick_figure(off), racket_px=[[540 + off, 420], [650 + off, 340]],
        ball_contact_px=[665 - (300 if wrong else 0), 330], ball_wall_px=[210 + (250 if wrong else 0), 420],
        wall_point_px=[210 + (250 if wrong else 0), 420], wall_skeleton_px=_stick_figure(off), mock=True,
    )


# ---- drawing --------------------------------------------------------------------------------------

def _draw_skeleton(img: np.ndarray, pts: list[list[float] | None] | None, scale: float) -> None:
    cv2 = _cv2()
    if not pts:
        return
    def at(j: int) -> tuple[int, int] | None:
        p = pts[j] if j < len(pts) else None
        return None if p is None else (int(round(p[0] * scale)), int(round(p[1] * scale)))
    for a, b in DRAW_BONES:
        pa, pb = at(a), at(b)
        if pa and pb:
            cv2.line(img, pa, pb, ORANGE, 3, cv2.LINE_AA)
    for j in DRAW_JOINTS:
        p = at(j)
        if p:
            cv2.circle(img, p, 5, ORANGE, -1, cv2.LINE_AA)


def _cross(img: np.ndarray, p: list[float], scale: float, colour: tuple[int, int, int]) -> None:
    cv2 = _cv2()
    x, y = int(round(p[0] * scale)), int(round(p[1] * scale))
    cv2.line(img, (x - 12, y - 12), (x + 12, y + 12), colour, 3, cv2.LINE_AA)
    cv2.line(img, (x - 12, y + 12), (x + 12, y - 12), colour, 3, cv2.LINE_AA)


def _panel(img: np.ndarray) -> tuple[np.ndarray, float]:
    cv2 = _cv2()
    scale = PANEL_HEIGHT_PX / img.shape[0]
    out = cv2.resize(img, (max(1, int(round(img.shape[1] * scale))), PANEL_HEIGHT_PX), interpolation=cv2.INTER_AREA)
    return out, scale


def _label(img: np.ndarray, text: str) -> None:
    cv2 = _cv2()
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), DARK, -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)


def render(ov: Overlay) -> np.ndarray:
    """The check image: contact frame | wall frame, tracking drawn on, at most MAX_WIDTH_PX wide (BGR).
    It shows no block name and no hit number, so a blind trial's picture can't name the condition."""
    cv2 = _cv2()
    left, s1 = _panel(ov.contact_image)
    right, s2 = _panel(ov.wall_image)
    _draw_skeleton(left, ov.skeleton_px, s1)
    if ov.racket_px:
        a, b = ov.racket_px
        cv2.line(left, (int(a[0] * s1), int(a[1] * s1)), (int(b[0] * s1), int(b[1] * s1)), WHITE, 3, cv2.LINE_AA)
    if ov.ball_contact_px:
        cv2.circle(left, (int(ov.ball_contact_px[0] * s1), int(ov.ball_contact_px[1] * s1)), 11, YELLOW, 3,
                   cv2.LINE_AA)
    _draw_skeleton(right, ov.wall_skeleton_px, s2)
    if ov.ball_wall_px:
        cv2.circle(right, (int(ov.ball_wall_px[0] * s2), int(ov.ball_wall_px[1] * s2)), 11, YELLOW, 3, cv2.LINE_AA)
    if ov.wall_point_px:
        _cross(right, ov.wall_point_px, s2, MAGENTA)
    tag = " MOCK" if ov.mock else ""
    _label(left, f"CONTACT frame {ov.contact_frame if ov.contact_frame is not None else '?'}{tag}")
    _label(right, f"WALL frame {ov.wall_frame if ov.wall_frame is not None else '?'}{tag}")
    gap = np.full((PANEL_HEIGHT_PX, 8, 3), 0, np.uint8)
    out = np.concatenate([left, gap, right], axis=1)
    if out.shape[1] > MAX_WIDTH_PX:
        k = MAX_WIDTH_PX / out.shape[1]
        out = cv2.resize(out, (MAX_WIDTH_PX, max(1, int(round(out.shape[0] * k)))), interpolation=cv2.INTER_AREA)
    return out


def jpeg(img: np.ndarray) -> bytes:
    ok, buf = _cv2().imencode(".jpg", img, [int(_cv2().IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise VisionCheckError("could not encode the check image")
    return buf.tobytes()


def image_block(data: bytes) -> dict[str, Any]:
    """The image as an API content block."""
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(data).decode("ascii")}}


# ---- verdicts and the mode ------------------------------------------------------------------------

@dataclass(frozen=True)
class Verdict:
    hit_id: str
    skeleton_on_body: bool
    hitting_arm_tracked: bool
    ball_mark_on_ball: bool
    note: str = ""
    image_sha256: str = ""

    @property
    def clean(self) -> bool:
        return self.skeleton_on_body and self.hitting_arm_tracked and self.ball_mark_on_ball

    @property
    def failed(self) -> list[str]:
        return [k for k in QUESTIONS if not getattr(self, k)]


def verdict_from(hit_id: str, answers: dict[str, Any], image_sha256: str = "") -> Verdict:
    """A verdict from the three answers; anything but a real true/false is refused."""
    vals = {}
    for k in QUESTIONS:
        v = answers.get(k)
        if not isinstance(v, bool):
            raise VisionCheckError(f"{k} must be true or false, not {v!r}")
        vals[k] = v
    note = " ".join(str(answers.get("note") or "").split())[:200]
    return Verdict(hit_id=str(hit_id), note=note, image_sha256=image_sha256, **vals)


def read_vision_qa(results_path: Path = RESULTS) -> dict[str, Any] | None:
    try:
        entry = json.loads(results_path.read_text(encoding="utf-8")).get("vision_qa")
    except (FileNotFoundError, json.JSONDecodeError, AttributeError):
        return None
    return entry if isinstance(entry, dict) else None


def mode_from(entry: dict[str, Any] | None) -> str:
    """'exclude' only when a real score shows the check catches at least CATCH_BAR of the hand-fixed hits;
    otherwise 'advise' (it reports, and leaves every hit in)."""
    if not entry or entry.get("label") != "MEASURED":
        return "advise"
    caught, of = entry.get("caught"), entry.get("of")
    if not isinstance(caught, int) or not isinstance(of, int) or of <= 0:
        return "advise"
    return "exclude" if caught / of >= CATCH_BAR else "advise"


def vision_mode(results_path: Path = RESULTS) -> str:
    return mode_from(read_vision_qa(results_path))


# ---- asking Claude (the scoring run; the coach agent asks through its own tools) -------------------

PROMPT = (
    "This picture shows the automatic tracking of one squash forehand drive: the contact frame on the left and "
    "the frame where the ball reaches the front wall on the right. Orange lines and dots are the tracked "
    "skeleton, the white line is the tracked racket, the yellow circle is the tracked ball, and the magenta "
    "cross is where the code put the ball on the front wall. Do not measure anything from the picture. Answer "
    "only whether the tracking is on the right things:\n"
    + "\n".join(f"- {k}: {q}" for k, q in QUESTIONS.items())
    + "\nAnswer false when you can't tell. In note, say in a few words what is wrong, or 'ok'."
)


def ask_claude(client: Any, data: bytes, hit_id: str) -> Verdict:
    """One verdict from Claude for one check image, as JSON in the fixed schema (structured output)."""
    resp = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": [image_block(data), {"type": "text", "text": PROMPT}]}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
    )
    if getattr(resp, "stop_reason", None) == "refusal":
        raise VisionCheckError(f"Claude declined to check hit {hit_id}")
    text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
    if text is None:
        raise VisionCheckError(f"no answer for hit {hit_id}")
    return verdict_from(hit_id, json.loads(text), hashlib.sha256(data).hexdigest())


# ---- scoring ------------------------------------------------------------------------------------------

def hand_fixed(row: dict[str, Any]) -> bool:
    return any(row.get(k) == "hand" for k in ("src_contact", "src_wall_time", "src_wall_point"))


def all_auto(row: dict[str, Any]) -> bool:
    return all(row.get(k) == "auto" for k in ("src_contact", "src_wall_time", "src_wall_point"))


def score(rows: list[dict[str, Any]], verdicts: dict[str, Verdict], *, label: str,
          session: str) -> dict[str, Any]:
    """The vision_qa entry: hand-fixed hits the check flagged, and good hits it flagged by mistake."""
    bad = [r for r in rows if hand_fixed(r) and str(r["hit_id"]) in verdicts]
    good = [r for r in rows if all_auto(r) and str(r["hit_id"]) in verdicts]
    caught = sum(1 for r in bad if not verdicts[str(r["hit_id"])].clean)
    false_flags = sum(1 for r in good if not verdicts[str(r["hit_id"])].clean)
    entry: dict[str, Any] = {
        "claim": "C6 (tracking check by eye)", "label": label, "session": session, "model": MODEL,
        "caught": caught, "of": len(bad), "false_flags": false_flags, "of_good": len(good),
        "checked": len(verdicts),
        "rule": "a hand-fixed hit (any src_* flag 'hand') is one the automatic tracking got wrong; the check catches "
                "it when it answers 'no' to any question. Good hits have every src_* flag 'auto'. Hits with a "
                "'failed' flag are in neither count.",
        "bar": f"the check may exclude hits only if it catches at least {CATCH_BAR:.0%} of the hand-fixed hits",
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if not bad:
        entry["mode"] = "advise"
        entry["result"] = "no hand-fixed hits yet, so the check can't be scored: it advises only"
    else:
        entry["mode"] = mode_from(entry) if label == "MEASURED" else "advise"
        entry["result"] = (f"caught {caught} of {len(bad)} hand-fixed hits; flagged {false_flags} of {len(good)} good "
                           f"hits by mistake")
        if caught / len(bad) < CATCH_BAR:
            entry["limits"] = ("the check caught fewer than half of the hand-fixed hits, so it advises only and "
                               "never excludes a hit")
    return entry


def write_results(entry: dict[str, Any], path: Path = RESULTS) -> None:
    """Set results["vision_qa"], keeping every other entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results["vision_qa"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def cache_path(table: HitTable, sessions_dir: Path = PROCESSED_SESSIONS) -> Path:
    if table.mock:
        return REPO_ROOT / "data" / "processed" / "mock" / "vision_checks.jsonl"
    return sessions_dir / table.session / "vision_checks.jsonl"


def _cached(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and d.get("image_sha256"):
                out[str(d["image_sha256"])] = d
    return out


def check_all(table: HitTable, client: Any, sessions_dir: Path = PROCESSED_SESSIONS,
              log: Any = print) -> dict[str, Verdict]:
    """Ask Claude about every hit with an overlay. Answers are cached by image hash, so a re-run is free."""
    path = cache_path(table, sessions_dir)
    cache = _cached(path)
    out: dict[str, Verdict] = {}
    for row in table.rows:
        hid = str(row["hit_id"])
        try:
            data = jpeg(render(load_overlay(table, hid, sessions_dir)))
        except VisionCheckError as exc:
            log(f"  {hid}: skipped ({exc})")
            continue
        sha = hashlib.sha256(data).hexdigest()
        if sha in cache:
            out[hid] = verdict_from(hid, cache[sha], sha)
            continue
        v = ask_claude(client, data, hid)
        out[hid] = v
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**asdict(v), "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
                    + "\n")
        log(f"  {hid}: {'ok' if v.clean else 'flagged: ' + ', '.join(v.failed)}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claude checks the tracking by eye (add-on 3).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score", help="check every hit and write vision_qa to results.json")
    sc.add_argument("session", nargs="?", help="session folder under data/processed/sessions")
    sc.add_argument("--mock", action="store_true", help="the MOCK table (made-up overlays); never writes results")
    sc.add_argument("--no-write", action="store_true", help="print only")
    sc.add_argument("--results", type=Path, default=RESULTS)
    rd = sub.add_parser("render", help="write one hit's check image")
    rd.add_argument("session", help="session folder, or 'mock'")
    rd.add_argument("hit_id")
    rd.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.cmd == "render":
        from coach.hits import load_mock
        table = load_mock() if args.session == "mock" else load_table(args.session)
        img = render(load_overlay(table, args.hit_id))
        args.out.write_bytes(jpeg(img))
        print(f"wrote {args.out} ({img.shape[1]} x {img.shape[0]} px)")
        return 0

    from coach.hits import load_mock
    if args.mock:
        table = load_mock()
    elif args.session:
        table = load_table(args.session)
    else:
        print("give a session folder, or --mock")
        return 2
    if not table.mock and not has_overlays(table):
        print(f"no overlays for {table.session} yet: the measuring step writes them to "
              f"{overlay_dir(table.session)}. Nothing was written.")
        return 2
    from coach.env import load_env
    load_env()  # .env.local at the repo root; the key is never printed
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        print("ANTHROPIC_API_KEY is not set: add it to .env.local at the repo root. Nothing was written.")
        return 2
    import anthropic
    verdicts = check_all(table, anthropic.Anthropic())
    entry = score(table.rows, verdicts, label="MOCK" if table.mock else "MEASURED", session=table.session)
    print(entry["result"])
    if entry.get("limits"):
        print(entry["limits"])
    if table.mock or args.no_write:
        print("results.json not touched.")
    else:
        write_results(entry, args.results)
        print(f"wrote vision_qa to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CATCH_BAR", "MAX_WIDTH_PX", "Overlay", "QUESTIONS", "VERDICT_SCHEMA", "Verdict", "VisionCheckError",
    "ask_claude", "has_overlays", "image_block", "jpeg", "load_overlay", "mock_overlay", "mode_from", "render",
    "score", "verdict_from", "vision_mode", "write_results",
]
