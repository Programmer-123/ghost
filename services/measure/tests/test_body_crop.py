"""measure.body.pose_clip on large frames (pipeline.pose.CropTrack), with fake pose models: no model file runs.

B1 (pipeline/pose.py module doc): up to pipeline.pose.LARGE_FRAME_WIDTH, pose_clip makes the same trackers, gives
them exactly the same inputs and returns exactly the same Poses as a frozen copy of the code from before the crop.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from measure import body
from measure.body import Detector, Pose, PoseError, _MediaPipeDetector, pose_clip, pose_plan
from pipeline.pose import LARGE_FRAME_WIDTH
from pipeline.tests.test_pose_crop import Eye, _box_clip, _patterned_clip, truth

cv2 = pytest.importorskip("cv2")


def _pose_clip_before(clip, plans, frame_times, *, model_path=None, max_width=1280, detector_fn=None):
    """measure.body.pose_clip as it was at 2536687, word for word."""
    import cv2

    from pipeline.pose import DEFAULT_MODEL

    model = model_path or DEFAULT_MODEL
    if detector_fn is None:
        if not Path(model).is_file():
            raise PoseError(f"no pose model at {model} (set GHOST_POSE_MODEL)")
        detector_fn = _MediaPipeDetector
    t = np.asarray(frame_times, float)
    cap = cv2.VideoCapture(str(clip))
    out = {k: {"i": [], "t": [], "w": [], "v": [], "p": []} for k in range(len(plans))}
    try:
        n_file = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if not cap.isOpened() or w <= 0 or h <= 0:
            raise PoseError(f"can't read the video of {Path(clip).name}")
        if n_file and abs(n_file - t.size) > 1:
            raise PoseError(f"{Path(clip).name} has {n_file} video frames but {t.size} frame times")
        wanted: dict[int, list[int]] = {}
        for k, plan in enumerate(plans):
            for i in plan:
                wanted.setdefault(int(i), []).append(k)
        last = {k: int(plan[-1]) for k, plan in enumerate(plans) if len(plan)}
        trackers: dict[int, Detector] = {}
        prev_ms: dict[int, int] = {}
        scale = min(1.0, max_width / w)
        t0 = float(t[0]) if t.size else 0.0
        top = max(wanted) if wanted else -1
        try:
            for i in range(top + 1):
                if not cap.grab():
                    break
                if i not in wanted:
                    continue
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                if scale < 1.0:
                    frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ti = float(t[i]) if i < t.size else math.nan
                for k in wanted[i]:
                    if k not in trackers:
                        trackers[k] = detector_fn(model)
                    ms = max(prev_ms.get(k, -1) + 1, int(round((ti - t0) * 1000)) if math.isfinite(ti) else 0)
                    prev_ms[k] = ms
                    world, vis, img = trackers[k].detect(rgb, ms)
                    o = out[k]
                    o["i"].append(i)
                    o["t"].append(ti)
                    o["w"].append(np.full((33, 3), np.nan) if world is None else np.asarray(world, float))
                    o["v"].append(np.asarray(vis, float))
                    if img is not None:
                        img = np.asarray(img, float) / scale  # back to the full frame's pixels
                    o["p"].append(np.full((33, 3), np.nan) if img is None else img)
                    if i >= last[k]:
                        trackers.pop(k).close()
        finally:
            for tr in trackers.values():
                tr.close()
    finally:
        cap.release()
    poses = []
    for k in range(len(plans)):
        o = out[k]
        n = len(o["i"])
        poses.append(Pose(np.asarray(o["i"], int), np.asarray(o["t"], float),
                          np.asarray(o["w"], float).reshape(n, 33, 3), np.asarray(o["v"], float).reshape(n, 33),
                          np.asarray(o["p"], float).reshape(n, 33, 3)))
    return poses


def recorder(log: list):
    """A detector_fn whose trackers write down every call (made, detect with ms, shape, dtype, contiguity and the
    pixels' hash, closed) and answer from the pixels alone, sometimes with nobody."""

    class Recorder:
        def __init__(self, model: str):
            self.id = sum(1 for e in log if e[0] == "make")
            log.append(("make", self.id, model))

        def detect(self, rgb: np.ndarray, ms: int):
            d = hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).hexdigest()
            log.append(("detect", self.id, ms, rgb.shape, rgb.dtype.str, rgb.flags.c_contiguous, d))
            if int(d[:2], 16) % 4 == 0:
                return None, np.zeros(33), None
            h, w = rgb.shape[:2]
            m = rgb.reshape(-1, 3).mean(axis=0)
            world = np.outer(np.linspace(-1, 1, 33), m) / 255
            vis = (np.arange(33) % 7 + 1) / 7 * (m[0] / 255)
            px = np.c_[np.linspace(0, w - 1, 33) + m[1] / 255, np.linspace(0, h - 1, 33), np.linspace(-5, 5, 33) * m[2]]
            return world, vis, px

        def close(self):
            log.append(("close", self.id))

    return Recorder


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1080, 1920)])
def test_b1_pose_clip_is_unchanged_up_to_1920_px(tmp_path, size):
    clip = tmp_path / "pattern.avi"
    _patterned_clip(clip, *size)
    t = np.arange(12) / 240.0
    branches = set()
    for plans, kw in (([np.array([2, 3, 4, 9]), np.array([4, 5, 6, 11]), np.array([0, 10])], {}),
                      ([np.array([1, 2, 3]), np.array([], int), np.array([3, 7])], {"max_width": 900})):
        runs = []
        for fn in (_pose_clip_before, pose_clip):
            log: list = []
            runs.append((log, fn(clip, plans, t, detector_fn=recorder(log), **kw)))
        (old_log, old), (new_log, new) = runs
        assert new_log == old_log and sum(e[0] == "detect" for e in old_log) == sum(len(p) for p in plans)
        assert len(new) == len(old) == len(plans)
        for a, b in zip(old, new):
            for key in ("index", "t", "world", "vis", "img"):
                x, y = getattr(a, key), getattr(b, key)
                assert x.dtype == y.dtype and x.shape == y.shape
                np.testing.assert_array_equal(y, x)  # exact, NaN where nobody was found
            assert b.note is None  # the whole frame, as always: nothing new in the skeleton file
            branches |= {bool(v) for v in np.isfinite(a.world).all(axis=(1, 2))}
    assert branches == {True, False}


def test_pose_clip_poses_large_frames_on_a_crop_and_says_so(tmp_path):
    n = 40
    boxes = [(2000 + 12 * k, 1200, 2160 + 12 * k, 1648) for k in range(n)]  # 448 px tall: missed when shrunk
    clip = tmp_path / "big.avi"
    _box_clip(clip, boxes)
    t = np.arange(n) / 60.0
    plans = [pose_plan(t, t[30]), np.array([5, 6, 7])]
    Eye.made = []
    poses = pose_clip(clip, plans, t, detector_fn=Eye)
    for plan, pose in zip(plans, poses):
        assert pose.index.tolist() == plan.tolist()
        assert pose.note["input"] == "crop" and pose.note["frame_px"] == [3840, 2160] and pose.note["searches"] == 1
        assert pose.note["found_in"] == ["tile"]
        for i, px in zip(pose.index, pose.img):
            assert np.abs(px[:, :2] - truth(boxes[i])).max() <= 3.0  # full-frame pixels; MJPG blurs the edge a pixel
        assert np.isfinite(pose.world).all()
    assert all(e.closed for e in Eye.made)
    trackers = [e for e in Eye.made if len(e.seen) > 1]  # the finder's eyes see one image each
    assert len(trackers) >= 2 and all(np.all(np.diff([m for m, _ in e.seen]) > 0) for e in trackers)
    assert all(s[0] == s[1] <= 1600 for e in trackers for _, s in e.seen)  # square crops at native resolution
    core = poses[0].take(np.isin(poses[0].index, plans[0][-5:]))
    assert core.note is poses[0].note  # take() keeps it, for add_body's skeleton

    Eye.made = []
    old = pose_clip(clip, plans, t, detector_fn=Eye, crop_large_frames=False)  # the old way: he is too small
    assert all(p.note is None and np.isnan(p.img).all() for p in old)
    assert len(Eye.made) == 2


def test_pose_clip_crop_starts_at_1921_px(tmp_path):
    for width, cropped in ((LARGE_FRAME_WIDTH, False), (LARGE_FRAME_WIDTH + 8, True)):
        clip = tmp_path / f"w{width}.avi"
        _box_clip(clip, [(600, 100, 760, 548)] * 3, w=width, h=1080)
        Eye.made = []
        (pose,) = pose_clip(clip, [np.array([0, 1, 2])], np.arange(3) / 60.0, detector_fn=Eye)
        assert (pose.note is not None) == cropped


def test_the_skeleton_file_says_when_a_hit_was_posed_on_a_crop():
    from measure.build import skeleton_record
    from measure.tests.test_body import FPS, _clock, pose_at

    t = _clock()
    tc = float(t[1000])
    pose, _ = pose_at(t, pose_plan(t, tc), tc)
    row = {"hit_id": "s-001", "t_contact_s": tc, "clip": "c.mov", "block": "A1", "player_id": "p1",
           "contact_frame": 1000, "src_contact": "auto"}
    sk = {"pose": pose, "t_hit_s": tc, "fps": FPS, "hand": "R", "sound_travel_s": 0.0, "scale": 1.0,
          "scale_source": "height"}
    assert "pose_input" not in skeleton_record("s", row, sk)["metadata"]  # the whole frame: the file as it was
    note = {"input": "crop", "frame_px": [3840, 2160], "searches": 1, "found_in": ["tile"], "restarts_lost": 0,
            "restarts_edge": 1, "crops": [[1290, 840, 1170, 1170], [1765, 840, 1170, 1170]]}
    sk["pose"] = Pose(pose.index, pose.t, pose.world, pose.vis, pose.img, note)
    assert skeleton_record("s", row, sk)["metadata"]["pose_input"] == note


def test_the_mediapipe_detector_is_pipeline_poses_landmarker(monkeypatch):
    """_MediaPipeDetector hands the image to pipeline.pose.LandmarkerDetector (VIDEO mode, or IMAGE for the finder)."""
    import pipeline.pose as pose_mod

    made = []

    class Fake:
        def __init__(self, model, video=True):
            made.append((model, video))

        def detect(self, rgb, ms):
            return None, np.zeros(33), ("seen", rgb.shape, ms)

        def close(self):
            made.append("closed")

    monkeypatch.setattr(pose_mod, "LandmarkerDetector", Fake)
    d = _MediaPipeDetector("m.task")
    assert d.detect(np.zeros((4, 6, 3), np.uint8), 7)[2] == ("seen", (4, 6, 3), 7)
    d.close()
    body._image_finder("m.task")
    assert made == [("m.task", True), "closed", ("m.task", False)]
