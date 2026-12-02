"""Map a broadcast camera's view onto the squash court floor.

    python -m proshape.court farag-momen-2021      # click the court corners once per match

Match footage is filmed from one fixed camera behind the back wall. Clicking four
known floor points once per match gives a homography from image pixels to floor
metres. Two things use it:
- where each player stands when they hit (shot labels in rally.py)
- which frames are the main camera (the click frame is saved as a reference
  thumbnail; close-ups, crowd shots and other angles do not look like it)

Floor coordinates, seen from behind as the camera sees it: x across from the left
wall (0 to 6.4 m), y from the front wall (0 to 9.75 m). Singles court, World
Squash dimensions.
"""

from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COURT_W, COURT_L = 6.4, 9.75
SHORT_Y = 5.44                   # short line, from the front wall
BOX = 1.6                        # service box side
MID_X = COURT_W / 2

# Named floor points, in the order the click tool asks for them. The first four are
# needed; the rest improve the fit when they are in view.
POINTS = {
    "front-left": (0.0, 0.0),
    "front-right": (COURT_W, 0.0),
    "short-left": (0.0, SHORT_Y),
    "short-right": (COURT_W, SHORT_Y),
    "box-left-back": (BOX, SHORT_Y + BOX),
    "box-right-back": (COURT_W - BOX, SHORT_Y + BOX),
    "half-back": (MID_X, COURT_L),
}
REQUIRED = 4
THUMB = (192, 108)
FEET = (29, 30, 31, 32)          # heels and toes
ANKLES = (27, 28)
MARGIN_M = 0.5                   # a foot position this far outside the court is a bad fit


@dataclass
class Court:
    H: np.ndarray                # 3x3, image pixels -> floor metres
    points: dict                 # name -> [x_px, y_px]
    frame_s: float               # clip time of the clicked frame
    ref: np.ndarray | None = None   # grey reference thumbnail of the main camera

    def floor(self, xy_px: np.ndarray) -> np.ndarray:
        """Image pixels (..., 2) to floor metres (..., 2). NaN in, NaN out."""
        xy = np.asarray(xy_px, dtype=float)
        flat = xy.reshape(-1, 2)
        homo = np.c_[flat, np.ones(len(flat))] @ self.H.T
        with np.errstate(invalid="ignore", divide="ignore"):
            out = homo[:, :2] / homo[:, 2:3]
        return out.reshape(xy.shape)


def fit(points: dict[str, list[float]]) -> np.ndarray:
    """Homography from at least four named image points (least squares, no outlier removal:
    the points are clicked by a person)."""
    names = [n for n in points if n in POINTS]
    if len(names) < REQUIRED:
        raise ValueError(f"Need at least {REQUIRED} court points, got {len(names)}")
    src = np.array([points[n] for n in names], dtype=float)
    dst = np.array([POINTS[n] for n in names], dtype=float)
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.array(rows))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def foot_pixels(img: np.ndarray) -> np.ndarray:
    """Where a player touches the floor in the image: the mean of heels and toes, or of
    the ankles when the feet are not tracked. img: (..., 33, 3) pixels."""
    img = np.asarray(img, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # untracked feet are all NaN
        p = np.nanmean(img[..., FEET, :2], axis=-2)
        ank = np.nanmean(img[..., ANKLES, :2], axis=-2)
    return np.where(np.isfinite(p), p, ank)


def on_court(xy_m: np.ndarray) -> np.ndarray:
    x, y = np.asarray(xy_m)[..., 0], np.asarray(xy_m)[..., 1]
    return ((x > -MARGIN_M) & (x < COURT_W + MARGIN_M) & (y > -MARGIN_M) & (y < COURT_L + MARGIN_M))


def floor_position(court: Court, img_frame: np.ndarray) -> tuple[float, float] | None:
    """One player's floor position at one frame, or None when the feet are not tracked or
    land off the court (a bad fit or a tracking error)."""
    xy = court.floor(foot_pixels(img_frame))
    if not np.isfinite(xy).all() or not on_court(xy):
        return None
    return float(xy[0]), float(xy[1])


def thumbnail(frame_bgr: np.ndarray) -> np.ndarray:
    import cv2

    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
    return cv2.resize(grey, THUMB, interpolation=cv2.INTER_AREA).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two thumbnails: near 1 for the same camera view."""
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / den) if den > 0 else 0.0


def court_dir(repo_out: Path) -> Path:
    return repo_out / "court"


def save(court: Court, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"points": court.points, "frame_s": court.frame_s, "H": court.H.tolist(),
                                "floor_points": {n: POINTS[n] for n in court.points}}, indent=1))
    if court.ref is not None:
        np.save(path.with_suffix(".ref.npy"), court.ref)


def load(path: Path) -> Court:
    d = json.loads(Path(path).read_text())
    ref_path = Path(path).with_suffix(".ref.npy")
    ref = np.load(ref_path) if ref_path.exists() else None
    return Court(H=np.array(d["H"], dtype=float), points=d["points"], frame_s=float(d["frame_s"]), ref=ref)


def click(video: Path, start_s: float = 0.0) -> Court:
    """Show frames from the clip and collect court points with the mouse.

    Keys: n = next frame (+5 s), p = previous, u = undo last point, Enter = done (after
    at least four points; the rest are optional), q = quit without saving. Pick a frame
    from the main camera with the floor lines clearly visible."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    t = max(0.0, start_s)
    pts: dict[str, list[float]] = {}
    names = list(POINTS)
    win = "Court corners: click the point named at the top"
    clicked: list[tuple[int, int]] = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.append((x, y))

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    frame = None
    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Could not read a frame there; press p to go back")
            while True:
                show = frame.copy()
                for n, (x, y) in pts.items():
                    cv2.circle(show, (int(x), int(y)), 6, (61, 138, 255), 2)
                    cv2.putText(show, n, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, .6, (61, 138, 255), 2)
                nxt = next((n for n in names if n not in pts), None)
                need = "" if len(pts) >= REQUIRED else f" ({REQUIRED - len(pts)} more needed)"
                msg = (f"Click: {nxt}{need}" if nxt else "All points done: press Enter") + \
                      "   n/p frame, u undo, Enter done, q quit"
                cv2.putText(show, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
                cv2.imshow(win, show)
                key = cv2.waitKey(30) & 0xFF
                if clicked and nxt:
                    pts[nxt] = [float(clicked[-1][0]), float(clicked[-1][1])]
                    clicked.clear()
                if key == ord("q"):
                    raise KeyboardInterrupt("quit without saving")
                if key == ord("u") and pts:
                    pts.pop(list(pts)[-1])
                if key in (13, 10) and len(pts) >= REQUIRED:
                    return Court(H=fit(pts), points=pts, frame_s=t, ref=thumbnail(frame))
                if key in (ord("n"), ord("p")):
                    t = max(0.0, t + (5.0 if key == ord("n") else -5.0))
                    pts.clear()
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    from proshape.extract import OUT_DIR
    from proshape.fetch import CLIP_DIR, local_file
    from proshape.manifest import MANIFEST_PATH, load as load_manifest

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+", help="clip ids from clips.json")
    ap.add_argument("--manifest", default=str(MANIFEST_PATH))
    ap.add_argument("--at", type=float, default=60.0, help="start looking this many seconds in")
    a = ap.parse_args()
    clips = {c.id: c for c in load_manifest(a.manifest)}
    for cid in a.ids:
        clip = clips.get(cid)
        video = local_file(clip, CLIP_DIR) if clip else None
        if video is None:
            print(f"{cid}: no clip on disk (run python -m proshape.fetch --ids {cid})")
            continue
        court = click(video, a.at)
        out = court_dir(OUT_DIR) / f"{cid}.json"
        save(court, out)
        print(f"{cid}: saved {len(court.points)} court points to {out}")


if __name__ == "__main__":
    main()
