"""See what the pipeline decided, on the real footage, before trusting it.

    python -m proshape.review farag-momen-2021            # reel of 40 swings + sheet of kept swings
    python -m proshape.review farag-momen-2021 --n 80 --from-s 300
    python -m proshape.review farag-momen-2021 --out review-strokes   # a separate folder, to compare

Writes, for one processed match clip, into data/processed/pro_shape/review/ (or --out)
(git-ignored, on this computer only):
- <id>_reel.mp4: each swing from 1 s before contact to 0.6 s after, in time order
  so you can follow the rally. Both players' skeletons (P1 violet, P2 white), a
  label at each hit (player, L for a left-hander, forehand or backhand with how
  sure the stroke classifier is, or STROKE ? when it is not sure enough to say,
  the shot the rule says was played, KEPT or why not), and a court map with where
  the hitter stood and where the next ball was hit. Frames that are not the main
  camera say so.
- <id>_kept.png: every swing that went into the template, at contact, with its label.

These files contain frames of the source video. Look at them here and delete them
afterwards: never post, share or commit them.

What to check (CHECKLIST, also printed when it runs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from proshape.court import COURT_L, COURT_W, MID_X, SHORT_Y, Court, floor_position
from proshape.joints import BONES

CHECKLIST = [
    "P1 and P2 stay on the same person through each rally (a swap now and then is fine; constant swaps are not).",
    "A HIT label appears every time a player hits the ball, and never when nobody hits.",
    "FOREHAND or BACKHAND at each hit matches what you see (STROKE ? is allowed: the classifier was not sure).",
    "The shot named at each hit matches what you see: straight drive, crosscourt, drop, boast or lob.",
    "KEPT appears only on forehand straight drives hit from behind the short line.",
    "The court map dots sit where the players' feet are.",
    "Replays, close-ups and crowd shots say NOT MAIN CAMERA and get no labels.",
    "In the kept sheet, every picture is a forehand at contact, not a backhand, a lob or a wrong person.",
]
VIOLET, WHITE = (242, 134, 156), (235, 235, 235)        # BGR
GREEN, RED, GREY, AMBER = (90, 200, 90), (80, 80, 230), (150, 150, 150), (60, 180, 240)
PRE_S, POST_S = 1.0, 0.6
LABEL_S = 0.35            # how long a hit label stays up after contact
OUT_W = 1280


def _why(s: dict) -> str:
    if s.get("accepted"):
        return "KEPT"
    reasons = s.get("reasons") or []
    return "not kept: " + (reasons[-1] if reasons else "rejected")


def stroke_text(s: dict) -> str:
    """FOREHAND 94%, or STROKE ? when the classifier is not sure (strokes.call)."""
    shot = s.get("shot") or "unknown"
    p = s.get("p_forehand")
    if shot not in ("forehand", "backhand"):
        return "STROKE ?" if p is None else f"STROKE ? ({p:.0%} forehand)"
    return shot.upper() if p is None else f"{shot.upper()} {max(p, 1 - p):.0%}"


def hit_text(s: dict) -> str:
    who = f"P{int(s.get('slot', 0)) + 1}" + (" L" if s.get("hand") == "L" else "")
    shot = stroke_text(s)
    played = (s.get("outcome") or {}).get("label", "unknown")
    if played == "unknown":
        played = "shot unknown (" + (s.get("outcome") or {}).get("why", "") + ")"
    return f"{who} HIT  {shot}  {played}  {_why(s)}"


def _minimap(frame: np.ndarray, positions: list[tuple[float, float] | None], hit=None, nxt=None) -> None:
    import cv2

    h = int(frame.shape[0] * 0.32)
    scale = h / COURT_L
    w = int(COURT_W * scale)
    x0, y0 = frame.shape[1] - w - 16, 16
    over = frame.copy()
    cv2.rectangle(over, (x0, y0), (x0 + w, y0 + h), (40, 40, 40), -1)
    frame[:] = cv2.addWeighted(over, 0.6, frame, 0.4, 0)
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), GREY, 1)
    ys = int(y0 + SHORT_Y * scale)
    cv2.line(frame, (x0, ys), (x0 + w, ys), GREY, 1)
    cv2.line(frame, (int(x0 + MID_X * scale), ys), (int(x0 + MID_X * scale), y0 + h), GREY, 1)
    to_px = lambda p: (int(x0 + p[0] * scale), int(y0 + p[1] * scale))   # noqa: E731
    for p, col in zip(positions, (VIOLET, WHITE)):
        if p is not None:
            cv2.circle(frame, to_px(p), 5, col, -1)
    if hit is not None and nxt is not None:
        cv2.arrowedLine(frame, to_px(hit), to_px(nxt), AMBER, 2, tipLength=0.15)


def _skeleton(frame: np.ndarray, pts: np.ndarray, colour, label: str) -> None:
    import cv2

    for a, b in BONES:
        pa, pb = pts[a, :2], pts[b, :2]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            cv2.line(frame, tuple(int(v) for v in pa), tuple(int(v) for v in pb), colour, 2)
    head = pts[0, :2]
    if np.isfinite(head).all():
        cv2.putText(frame, label, (int(head[0]) - 12, int(head[1]) - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)


def _banner(frame: np.ndarray, text: str, colour, row: int = 0) -> None:
    import cv2

    y = frame.shape[0] - 24 - 34 * row
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    cv2.rectangle(frame, (12, y - th - 10), (24 + tw, y + 8), (20, 20, 20), -1)
    cv2.putText(frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, 2)


def reel(video: Path, raw2: dict, swings: list[dict], court: Court, out: Path, n: int = 40,
         from_s: float = 0.0) -> int:
    """Write the review reel. Returns how many swings it shows."""
    import cv2

    chosen = [s for s in sorted(swings, key=lambda s: s["t_clip"]) if s["t_clip"] >= from_s][:n]
    if not chosen:
        return 0
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f = min(1.0, OUT_W / w)
    size = (int(w * f), int(h * f))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    t_raw = np.asarray(raw2["t"])
    main = np.asarray(raw2.get("main", np.ones(len(t_raw), bool)))
    # Join overlapping windows so the rally plays continuously.
    spans: list[list[float]] = []
    for s in chosen:
        a, b = max(0.0, s["t_clip"] - PRE_S), s["t_clip"] + POST_S
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    try:
        for a, b in spans:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * fps))
            for i in range(int(a * fps), int(b * fps)):
                ok, frame = cap.read()
                if not ok:
                    break
                t = i / fps
                k = int(np.clip(np.searchsorted(t_raw, t - 1e-6), 0, len(t_raw) - 1))
                if not main[k]:
                    _banner(frame, "NOT MAIN CAMERA: skipped, no labels", GREY)
                else:
                    pos = []
                    for slot, col in ((0, VIOLET), (1, WHITE)):
                        _skeleton(frame, raw2["img"][k, slot], col, f"P{slot + 1}")
                        pos.append(floor_position(court, raw2["img"][k, slot]))
                    live = [s for s in swings if 0 <= t - s["t_clip"] <= LABEL_S]
                    hit = nxt = None
                    for row, s in enumerate(live[:2]):
                        col = GREEN if s.get("accepted") else (AMBER if s.get("ok") else RED)
                        _banner(frame, hit_text(s), col, row)
                        if s.get("floor") and (s.get("outcome") or {}).get("next"):
                            hit, nxt = s["floor"], s["outcome"]["next"]
                    _minimap(frame, pos, hit, nxt)
                cv2.rectangle(frame, (8, 8), (560, 40), (20, 20, 20), -1)
                cv2.putText(frame, "PRO SHAPE review - on this computer only, do not share", (16, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1)
                writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if f < 1 else frame)
    finally:
        cap.release()
        writer.release()
    return len(chosen)


def kept_sheet(video: Path, raw2: dict, swings: list[dict], out: Path, max_tiles: int = 48) -> int:
    """Contact frames of the swings that went into the template, cropped on the hitter."""
    import cv2

    from proshape.pose2 import box_of, crop_square

    kept = [s for s in swings if s.get("accepted")][:max_tiles]
    if not kept:
        return 0
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    tile, tiles = 256, []
    try:
        for s in kept:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s["t_clip"] * fps)))
            ok, frame = cap.read()
            if not ok:
                continue
            pts = raw2["img"][s["peak_frame"], int(s.get("slot", 0))]
            _skeleton(frame, pts, VIOLET, "")
            box = box_of(pts)
            if box is None:
                continue
            x0, y0, x1, y1 = crop_square(box, frame.shape[1], frame.shape[0])
            t_img = cv2.resize(frame[y0:y1, x0:x1], (tile, tile))
            cv2.putText(t_img, f"{s['id']}  {s['t_clip']:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
            tiles.append(t_img)
    finally:
        cap.release()
    if not tiles:
        return 0
    cols = 8
    rows = int(np.ceil(len(tiles) / cols))
    sheet = np.zeros((rows * tile, cols * tile, 3), np.uint8)
    for k, t_img in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = t_img
    cv2.imwrite(str(out), sheet)
    return len(tiles)


def main() -> None:
    from proshape import court as court_mod
    from proshape.extract import OUT_DIR, RAW_DIR, court_path
    from proshape.fetch import CLIP_DIR, local_file
    from proshape.manifest import MANIFEST_PATH, load as load_manifest
    from proshape.skeleton import load_raw

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", help="a match clip id that python -m proshape.run has processed")
    ap.add_argument("--n", type=int, default=40, help="how many swings the reel shows")
    ap.add_argument("--from-s", type=float, default=0.0, help="start the reel at this clip time")
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--out", default="review", help="folder inside data/processed/pro_shape for the reel and sheet")
    a = ap.parse_args()
    clips = {c.id: c for c in load_manifest(a.manifest)}
    clip = clips.get(a.id)
    video = local_file(clip, CLIP_DIR) if clip else None
    if video is None:
        raise SystemExit(f"{a.id}: clip not on disk (it is needed to review; fetch it again if purged)")
    summaries = {s["clip"]: s for s in json.loads((OUT_DIR / "swings.json").read_text())}
    if a.id not in summaries or not summaries[a.id].get("swings"):
        raise SystemExit(f"{a.id}: no swings yet; run python -m proshape.run first")
    raw2 = load_raw(RAW_DIR / f"{a.id}.npz")
    if np.asarray(raw2["world"]).ndim != 4:
        raise SystemExit(f"{a.id}: not match footage (shots=mixed); the reel is for match clips")
    court = court_mod.load(court_path(a.id))
    swings = summaries[a.id]["swings"]
    out_dir = OUT_DIR / Path(a.out).name
    out_dir.mkdir(parents=True, exist_ok=True)
    n = reel(video, raw2, swings, court, out_dir / f"{a.id}_reel.mp4", a.n, a.from_s)
    k = kept_sheet(video, raw2, swings, out_dir / f"{a.id}_kept.png")
    print(f"Reel: {n} swings -> {out_dir / (a.id + '_reel.mp4')}")
    print(f"Kept sheet: {k} swings -> {out_dir / (a.id + '_kept.png')}")
    print("\nWhat to check:")
    for i, line in enumerate(CHECKLIST, 1):
        print(f"  {i}. {line}")
    print("\nThen label about 150 swings forehand or backhand on the label page: python -m proshape.labelpage")
    print("(python -m proshape.labelpage --score says how often the calls agree with you)")
    print("These files contain frames of the source video: delete them when you are done, never share them.")


if __name__ == "__main__":
    main()
