"""Bars B2 to B4 for pose on large frames (pipeline/pose.py, "Large frames"): the real pose model on MOCK 4K clips.

    python -m pipeline.check_crop                     # B2, B3 and B4
    python -m pipeline.check_crop --only b3 --keep    # one bar; keep the clips (in --work)

The frames are MOCK: a real photo of the player (docs/showcase/img/gallery/rig-cameras.jpg, its left panel, the
iPhone behind him) scaled to a 4K player height and pasted onto a person-free wall and floor texture cut from the
same panel, with a little camera noise. They are encoded as mp4v clips in a scratch folder (a temporary one, or
--work), never in the repo. Each clip is posed by measure.body.pose_clip twice: as the code is now (large frames
on a crop around the player) and with crop_large_frames=False (the whole frame shrunk to 1280 px, the code before
the crop). Found = landmarks on the frame; the ankle error is the distance from the ankle midpoint to the pasted
feet point, in player heights (the feet point is the photo's rough floor point under him, so even a perfect pose
reads about 0.15).

Not a test: pytest never collects it, and it needs the pose model (GHOST_POSE_MODEL or --model).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
PHOTO = REPO / "docs" / "showcase" / "img" / "gallery" / "rig-cameras.jpg"
W, H = 3840, 2160
PANEL = (slice(140, 824), slice(32, 944))  # the photo's left panel, the iPhone's view
PANEL_PLAYER_PX = 328.0  # his height in the panel, head to feet
PANEL_FEET = (378.0, 650.0)  # his rough feet point in the panel
WHERE = [(0.30, 0.78), (0.62, 0.72), (0.85, 0.62)]  # B2: feet points, as shares of the frame
HEIGHTS = [360, 420, 480, 510, 540, 600, 660]  # B2: player heights at 4K, px
B2_FRAMES, B3_FRAMES, B3_HEIGHT, B3_CONTACT = 5, 70, 510, 60
FPS = 60.0
ANKLE_MAX = 0.25  # player heights


class Mock:
    """MOCK 4K frames: the panel's player at a chosen height and feet point, on a person-free background."""

    def __init__(self, photo: Path = PHOTO):
        src = cv2.imread(str(photo))
        if src is None:
            raise SystemExit(f"can't read {photo}")
        self.panel = src[PANEL]
        wall = cv2.resize(self.panel[20:300, 40:420], (W, int(H * 0.62)), interpolation=cv2.INTER_LINEAR)
        floor = cv2.resize(self.panel[600:680, 40:360], (W, H - int(H * 0.62)), interpolation=cv2.INTER_LINEAR)
        self.background = np.vstack([wall, floor])
        self._scaled: dict[float, np.ndarray] = {}

    def frame(self, height_px: float, feet: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
        s = height_px / PANEL_PLAYER_PX
        if s not in self._scaled:
            self._scaled[s] = cv2.resize(self.panel, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        p = self._scaled[s]
        ox, oy = int(round(feet[0] - PANEL_FEET[0] * s)), int(round(feet[1] - PANEL_FEET[1] * s))
        out = self.background.copy()
        x0, y0, x1, y1 = max(0, ox), max(0, oy), min(W, ox + p.shape[1]), min(H, oy + p.shape[0])
        out[y0:y1, x0:x1] = p[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        noise = rng.normal(0.0, 3.0, out.shape)
        return np.clip(out + noise, 0, 255).astype(np.uint8)


def write_clip(path: Path, frames: list[np.ndarray]) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not out.isOpened():
        raise SystemExit("OpenCV can't write an mp4v clip here")
    for f in frames:
        out.write(f)
    out.release()


def ankle_error(img: np.ndarray, feet: tuple[float, float], height_px: float) -> float:
    ankle = (img[27, :2] + img[28, :2]) / 2
    return float(np.hypot(*(ankle - np.asarray(feet)))) / height_px if np.isfinite(ankle).all() else np.nan


def run(clip: Path, plan: np.ndarray, n: int, model: str, crop: bool):
    from measure.body import pose_clip

    t = np.arange(n) / FPS
    start = time.perf_counter()
    (pose,) = pose_clip(clip, [plan], t, model_path=model, crop_large_frames=crop)
    return pose, time.perf_counter() - start


def b2(mock: Mock, work: Path, model: str) -> dict[str, float]:
    print(f"B2 static grid: {len(WHERE)} places x {len(HEIGHTS)} heights, {B2_FRAMES} frames each; "
          f"a case counts when its last frame's ankle error <= {ANKLE_MAX} heights")
    rng = np.random.default_rng(1)
    counts = {"crop": 0, "before": 0}
    seconds = {"crop": 0.0, "before": 0.0}
    frames_found = {"crop": 0, "before": 0}
    inputs: dict[str, int] = {}
    for where in WHERE:
        for hp in HEIGHTS:
            feet = (where[0] * W, where[1] * H)
            clip = work / f"b2-{where[0]:.2f}-{hp}.mp4"
            write_clip(clip, [mock.frame(hp, feet, rng) for _ in range(B2_FRAMES)])
            cells = []
            for name, crop in (("crop", True), ("before", False)):
                pose, sec = run(clip, np.arange(B2_FRAMES), B2_FRAMES, model, crop)
                seconds[name] += sec
                errs = [ankle_error(px, feet, hp) for px in pose.img]
                frames_found[name] += int(np.isfinite(errs).sum())
                last = errs[-1]
                ok = bool(np.isfinite(last) and last <= ANKLE_MAX)
                counts[name] += ok
                cells.append(f"{name} {'miss' if not np.isfinite(last) else f'{last:.2f}'}{'' if ok else ' X'}")
                if crop and pose.note:
                    for f in pose.note["found_in"]:
                        inputs[f] = inputs.get(f, 0) + 1
            print(f"  feet at {where}, {hp} px tall ({hp / 3:.0f} px at 1280): " + ", ".join(cells), flush=True)
    n = len(WHERE) * len(HEIGHTS)
    print(f"B2 result: crop {counts['crop']}/{n} (bar >= 20), before {counts['before']}/{n}; frames found: crop "
          f"{frames_found['crop']}/{n * B2_FRAMES}, before {frames_found['before']}/{n * B2_FRAMES}; "
          f"the crop's searches found him in: {inputs}")
    return {name: seconds[name] / (n * B2_FRAMES) for name in seconds}


def b3(mock: Mock, work: Path, model: str) -> dict[str, float]:
    from measure.body import pose_plan

    hp = B3_HEIGHT
    rng = np.random.default_rng(2)
    k = np.arange(B3_FRAMES) / (B3_FRAMES - 1)
    feet = [(0.62 * W - hp / 2 + hp * a, 0.72 * H - 0.2 * hp * np.sin(np.pi * a)) for a in k]
    clip = work / "b3-moving.mp4"
    write_clip(clip, [mock.frame(hp, f, rng) for f in feet])
    t = np.arange(B3_FRAMES) / FPS
    plan = pose_plan(t, float(t[B3_CONTACT]))
    dense = int(plan[np.argmax(np.diff(plan) == 1)])
    print(f"B3 moving player: {hp} px tall, {hp} px sideways and up to {0.2 * hp:.0f} px up over {B3_FRAMES} frames "
          f"at {FPS:.0f} fps; measure.body's plan for contact at frame {B3_CONTACT}: {plan.size} frames, every 4th "
          f"from {plan[0]}, every frame from {dense} to {plan[-1]}")
    per = {}
    for name, crop in (("crop", True), ("before", False)):
        pose, sec = run(clip, plan, B3_FRAMES, model, crop)
        per[name] = sec / plan.size
        errs = np.array([ankle_error(px, feet[i], hp) for i, px in zip(pose.index, pose.img)])
        found = np.isfinite(errs)
        good = found & (errs <= ANKLE_MAX)
        line = (f"  {name}: found on {found.sum()}/{plan.size} planned frames ({100 * found.mean():.1f}%), ankle error "
                f"<= {ANKLE_MAX} on {good.sum()}/{max(1, found.sum())} found ({100 * good.sum() / max(1, found.sum()):.1f}%)"
                + (f", median {np.nanmedian(errs):.2f}" if found.any() else ""))
        if crop and pose.note:
            nt = pose.note
            line += (f"; searches {nt['searches']} ({', '.join(nt['found_in'])}), restarts: edge {nt['restarts_edge']}, "
                     f"lost {nt['restarts_lost']}; crops {nt['crops']}")
        print(line, flush=True)
    print("B3 bars: found on >= 95% of planned frames and ankle error <= 0.25 on >= 95% of found frames (crop)")
    return per


def main(argv: list[str] | None = None) -> int:
    from pipeline.pose import DEFAULT_MODEL

    ap = argparse.ArgumentParser(prog="python -m pipeline.check_crop", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="pose_landmarker_heavy.task (default GHOST_POSE_MODEL)")
    ap.add_argument("--only", choices=["b2", "b3"])
    ap.add_argument("--work", help="folder for the MOCK clips (default a temporary one, removed after)")
    ap.add_argument("--keep", action="store_true", help="keep the clips")
    a = ap.parse_args(argv)
    if not Path(a.model).is_file():
        print(f"no pose model at {a.model} (set GHOST_POSE_MODEL or --model)", file=sys.stderr)
        return 2
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="ghost-check-crop-"))
    if REPO in work.resolve().parents or work.resolve() == REPO:
        print("--work must be outside the repo: the clips are never committed", file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)
    mock = Mock()
    print("MOCK frames: a real photo of the player pasted onto a person-free background, 3840 x 2160")
    try:
        cost = {}
        if a.only in (None, "b2"):
            cost["B2"] = b2(mock, work, a.model)
        if a.only in (None, "b3"):
            cost["B3"] = b3(mock, work, a.model)
        for bar, per in cost.items():
            print(f"B4 cost on {bar}'s clips: {1000 * per['crop']:.0f} ms per posed 4K frame with the crop, "
                  f"{1000 * per['before']:.0f} ms before (wall time of pose_clip, decode and model loading included)")
    finally:
        if not a.keep and not a.work:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
