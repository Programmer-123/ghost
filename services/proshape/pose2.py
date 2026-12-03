"""Pose for both players in match footage, main camera only.

Same model and the same confidence settings as pipeline.pose.extract_raw (the
player's ruler). What differs is how the people are found:
- A crop per player. In a broadcast view the players are small, and the pose
  model looks at the whole frame shrunk to a small square, so it misses them (a
  smoke test with two people at broadcast size tracked each in only half the
  frames). Each player instead gets their own landmarker fed a square crop that
  follows them, so they fill its view.
- Finding players: when a slot is empty (start, after a cut, after losing a
  player) the frame is searched in overlapping tiles and new people are given
  to the empty slots, by shirt colour when the slot has seen its player before,
  otherwise left to right. Only people whose feet land on the court count
  (on_court_person): crowd, officials and camera operators stand behind the
  glass or beside the court, so they are never taken for a player.
- Keeping players: a slot whose person's feet leave the court is treated as
  lost, so a crop that drifts onto someone in the crowd is let go and the
  player is found again.
- Two crops locked onto the same person: the slot that jumped is emptied.
- Main camera only: at each cut the new shot is compared with the reference view
  saved when the court corners were clicked (court.py) and with a running copy of
  the main view (which follows slow changes in light or zoom). Close-ups, crowd
  shots, other angles and graphics are skipped without running pose.
- Cuts are marked, so no rally is ever stitched across one.

Output: like extract_raw, with a player axis: img and world (n, 2, 33, 3), vis
(n, 2, 33), plus main (n,) bool, cut (n,) bool and view (n,) similarity.
"""

from __future__ import annotations

import numpy as np

from pipeline.pose import DEFAULT_MODEL
from proshape.court import Court, floor_position, similarity, thumbnail

MAIN_VIEW_MIN = 0.5     # GUESS: similarity to the main view at the start of a shot, above this = main camera
CUT_DIFF = 25.0         # mean grey change between thumbnails (0-255) above this = a cut
REF_EMA = 0.02          # how fast the running main view follows slow changes
MIN_MAIN_S = 0.5        # shorter runs of main camera are dropped (wipes, flashes)
SLOTS = 2
CROP_PAD = 1.8          # crop side = this x the larger side of the player's box
MIN_CROP_PX = 192
MAX_CROP_PX = 512       # crops are shrunk to at most this before pose
LOST_S = 0.3            # a slot with nobody in its crop for this long is emptied
ACQUIRE_EVERY_S = 0.2   # how often to search for a missing player
SAME_PERSON_IOU = 0.5
COLOUR_EMA = 0.1
COLOUR_MATCH = 25.0     # Lab distance: closer than this to a slot's shirt colour = that slot's player


def _landmarker(model_path: str, num_poses: int = 1, video: bool = True):
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,   # the same three settings as pipeline.pose
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def torso_colour(frame_bgr: np.ndarray, img_pts: np.ndarray) -> np.ndarray:
    """Mean Lab colour of the box between shoulders and hips, shrunk by a fifth on each side."""
    import cv2

    pts = img_pts[[11, 12, 23, 24], :2]
    if not np.isfinite(pts).all():
        return np.full(3, np.nan)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    dx, dy = (x1 - x0) * 0.2, (y1 - y0) * 0.2
    h, w = frame_bgr.shape[:2]
    a, b = int(np.clip(x0 + dx, 0, w - 1)), int(np.clip(x1 - dx, 1, w))
    c, d = int(np.clip(y0 + dy, 0, h - 1)), int(np.clip(y1 - dy, 1, h))
    if b <= a or d <= c:
        return np.full(3, np.nan)
    lab = cv2.cvtColor(frame_bgr[c:d, a:b], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
    return lab.mean(axis=0)


def box_of(img_pts: np.ndarray, vis: np.ndarray | None = None, min_vis: float = 0.3):
    """(x0, y0, x1, y1) around the landmarks that are tracked (and visible enough)."""
    pts = img_pts[:, :2]
    ok = np.isfinite(pts).all(axis=1)
    if vis is not None and (ok & (vis >= min_vis)).sum() >= 5:
        ok &= vis >= min_vis
    if ok.sum() < 5:
        return None
    (x0, y0), (x1, y1) = pts[ok].min(axis=0), pts[ok].max(axis=0)
    return float(x0), float(y0), float(x1), float(y1)


def iou(a, b) -> float:
    if a is None or b is None:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def crop_square(box, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """Square crop around a player's box, padded, kept inside the frame."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(MIN_CROP_PX, CROP_PAD * max(box[2] - box[0], box[3] - box[1]))
    side = min(side, frame_w, frame_h)
    x0 = int(np.clip(cx - side / 2, 0, frame_w - side))
    y0 = int(np.clip(cy - side / 2, 0, frame_h - side))
    return x0, y0, int(x0 + side), int(y0 + side)


def tiles(frame_w: int, frame_h: int) -> list[tuple[int, int, int, int]]:
    """The whole frame plus three overlapping vertical strips, for finding small players."""
    third = frame_w / 3
    out = [(0, 0, frame_w, frame_h)]
    for k in range(3):
        a = int(max(0, k * third - third / 2))
        b = int(min(frame_w, (k + 1) * third + third / 2))
        out.append((a, 0, b, frame_h))
    return out


class ViewGate:
    """Is this frame the main camera? Decided once per shot (between cuts)."""

    def __init__(self, ref: np.ndarray):
        self.ref = ref.astype(np.float32)
        self.running = ref.astype(np.float32).copy()
        self.prev: np.ndarray | None = None
        self.main = False

    def step(self, thumb: np.ndarray) -> tuple[bool, bool, float]:
        """(main, cut, similarity) for this frame's thumbnail."""
        sim = max(similarity(thumb, self.ref), similarity(thumb, self.running))
        cut = self.prev is not None and float(np.mean(np.abs(thumb - self.prev))) > CUT_DIFF
        if self.prev is None or cut:
            self.main = sim >= MAIN_VIEW_MIN
        if self.main:
            self.running = (1 - REF_EMA) * self.running + REF_EMA * thumb
        self.prev = thumb
        return self.main, cut, sim


class Slots:
    """Two player slots: each one's box, shirt colour and how long it has been lost."""

    def __init__(self) -> None:
        self.box: list = [None] * SLOTS
        self.colour = np.full((SLOTS, 3), np.nan)
        self.last_x = np.full(SLOTS, np.nan)
        self.lost_since: list = [None] * SLOTS

    def empty(self) -> list[int]:
        return [s for s in range(SLOTS) if self.box[s] is None]

    def reset_boxes(self) -> None:
        self.box = [None] * SLOTS
        self.lost_since = [None] * SLOTS

    def seen(self, s: int, box, colour: np.ndarray) -> None:
        self.box[s], self.lost_since[s] = box, None
        self.last_x[s] = (box[0] + box[2]) / 2
        if np.isfinite(colour).all():
            self.colour[s] = (colour if not np.isfinite(self.colour[s]).all()
                              else (1 - COLOUR_EMA) * self.colour[s] + COLOUR_EMA * colour)

    def missed(self, s: int, t: float) -> None:
        if self.lost_since[s] is None:
            self.lost_since[s] = t
        elif t - self.lost_since[s] >= LOST_S:
            self.box[s], self.lost_since[s] = None, None

    def give(self, cands: list[dict]) -> list[tuple[int, dict]]:
        """Hand new people (dicts with box, colour) to empty slots. Shirt colour decides when a
        slot knows its player's colour; otherwise people go left to right."""
        free = self.empty()
        taken = [self.box[s] for s in range(SLOTS) if self.box[s] is not None]
        cands = [c for c in cands if all(iou(c["box"], b) < 0.3 for b in taken)]
        out: list[tuple[int, dict]] = []
        known = [s for s in free if np.isfinite(self.colour[s]).all()]
        for s in known:
            scored = [(float(np.linalg.norm(c["colour"] - self.colour[s])), k) for k, c in enumerate(cands)
                      if np.isfinite(c["colour"]).all()]
            if scored:
                d, k = min(scored)
                if d <= COLOUR_MATCH:
                    out.append((s, cands.pop(k)))
                    free.remove(s)
        cands.sort(key=lambda c: c["box"][0])
        for s, c in zip(sorted(free, key=lambda s: (np.nan_to_num(self.last_x[s], nan=s * 1e6))), cands):
            out.append((s, c))
        return out


def on_court_person(court: Court, det: dict) -> bool:
    """A person counts as a player only when their feet map onto the court (court.on_court's margin). A person
    whose feet can't be found never does."""
    return floor_position(court, det["img"]) is not None


def _detect(lm, frame_bgr, region, t_ms: int | None = None):
    """Run a landmarker on one region; landmarks come back in full-frame pixels."""
    import cv2
    import mediapipe as mp

    x0, y0, x1, y1 = region
    sub = frame_bgr[y0:y1, x0:x1]
    side = max(sub.shape[:2])
    if side > MAX_CROP_PX:
        f = MAX_CROP_PX / side
        sub = cv2.resize(sub, (max(1, int(sub.shape[1] * f)), max(1, int(sub.shape[0] * f))),
                         interpolation=cv2.INTER_AREA)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(sub, cv2.COLOR_BGR2RGB))
    res = lm.detect_for_video(image, t_ms) if t_ms is not None else lm.detect(image)
    out = []
    w, h = x1 - x0, y1 - y0
    for p, q in zip(res.pose_landmarks or [], res.pose_world_landmarks or []):
        pts = np.array([[x0 + l.x * w, y0 + l.y * h, l.z * w] for l in p])
        vis = np.array([l.visibility for l in p])
        out.append({"img": pts, "world": np.array([[l.x, l.y, l.z] for l in q]), "vis": vis,
                    "box": box_of(pts, vis)})
    return [d for d in out if d["box"] is not None]


def main_runs(main: np.ndarray, fps: float, min_s: float = MIN_MAIN_S) -> np.ndarray:
    """Drop runs of main-camera frames shorter than min_s."""
    from pipeline.kinematics import runs

    out = np.zeros_like(main, dtype=bool)
    for a, b in runs(np.asarray(main, dtype=bool)):
        if (b - a) / fps >= min_s:
            out[a:b] = True
    return out


def extract_two(video_path: str, court: Court, start_s: float = 0.0, end_s: float | None = None,
                model_path: str = DEFAULT_MODEL, max_width: int = 1280) -> dict:
    """max_width is accepted for the same call shape as extract_raw; crops are capped at
    MAX_CROP_PX instead."""
    import cv2

    if court.ref is None:
        raise ValueError("The court file has no reference view; click the corners again")
    cap = cv2.VideoCapture(str(video_path))
    t_list, img, world, vis, main, cut, view = [], [], [], [], [], [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not fps or fps <= 0 or n_total <= 0:
            raise ValueError(f"Cannot read video: {video_path}")
        f0 = int(start_s * fps)
        f1 = n_total if end_s is None else min(n_total, int(end_s * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        gate, slots = ViewGate(court.ref), Slots()
        finder = _landmarker(model_path, num_poses=2, video=False)
        trackers = [_landmarker(model_path) for _ in range(SLOTS)]
        last_search = -np.inf
        try:
            for i in range(f0, f1):
                ok, frame = cap.read()
                if not ok:
                    break
                ti, t_ms = i / fps, int(round(i * 1000 / fps))
                is_main, is_cut, sim = gate.step(thumbnail(frame))
                t_list.append(ti)
                view.append(sim)
                cut.append(is_cut)
                main.append(is_main)
                fi = np.full((SLOTS, 33, 3), np.nan)
                fw = np.full((SLOTS, 33, 3), np.nan)
                fv = np.zeros((SLOTS, 33))
                if is_cut or not is_main:
                    slots.reset_boxes()
                if is_main:
                    found: dict[int, dict] = {}
                    for s in range(SLOTS):
                        if slots.box[s] is None:
                            continue
                        dets = [d for d in _detect(trackers[s], frame, crop_square(slots.box[s], w, h), t_ms)
                                if on_court_person(court, d)]  # off the court: lost, found again below
                        if dets:
                            found[s] = dets[0]
                        else:
                            slots.missed(s, ti)
                    if len(found) == 2 and iou(found[0]["box"], found[1]["box"]) > SAME_PERSON_IOU:
                        # Both crops locked onto one person: empty the slot that moved further.
                        jump = [abs((found[s]["box"][0] + found[s]["box"][2]) / 2 - slots.last_x[s])
                                for s in range(SLOTS)]
                        drop = int(np.nanargmax(jump)) if np.isfinite(jump).any() else 1
                        found.pop(drop)
                        slots.box[drop] = None
                    for s, d in found.items():
                        slots.seen(s, d["box"], torso_colour(frame, d["img"]))
                    if slots.empty() and ti - last_search >= ACQUIRE_EVERY_S:
                        last_search = ti
                        cands = []
                        for region in tiles(w, h):
                            for d in _detect(finder, frame, region):
                                if not on_court_person(court, d):
                                    continue
                                if all(iou(d["box"], c["box"]) < 0.3 for c in cands):
                                    d["colour"] = torso_colour(frame, d["img"])
                                    cands.append(d)
                        for s, d in slots.give(cands):
                            slots.seen(s, d["box"], d["colour"])
                            found[s] = d
                    for s, d in found.items():
                        fi[s], fw[s], fv[s] = d["img"], d["world"], d["vis"]
                img.append(fi)
                world.append(fw)
                vis.append(fv)
        finally:
            finder.close()
            for lm in trackers:
                lm.close()
        if not t_list:
            raise ValueError("No video frames could be decoded in the extraction interval")
    finally:
        cap.release()
    main_arr = main_runs(np.asarray(main), fps)
    img_arr, world_arr, vis_arr = (np.asarray(x, dtype=float) for x in (img, world, vis))
    img_arr[~main_arr], world_arr[~main_arr], vis_arr[~main_arr] = np.nan, np.nan, 0.0
    return {"fps": fps, "size": (w, h), "t": np.asarray(t_list), "img": img_arr, "world": world_arr,
            "vis": vis_arr, "main": main_arr, "cut": np.asarray(cut, dtype=bool),
            "view": np.asarray(view, dtype=float)}


def slot_raw(raw2: dict, slot: int) -> dict:
    """One player's frames from a two-player raw, in the single-player format."""
    return {"fps": raw2["fps"], "size": raw2.get("size", (0, 0)), "t": raw2["t"],
            "img": raw2["img"][:, slot], "world": raw2["world"][:, slot], "vis": raw2["vis"][:, slot]}


def is_two(raw: dict) -> bool:
    return np.asarray(raw["world"]).ndim == 4
