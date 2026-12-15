"""pipeline/pose.py on large frames: the crop around the player (CropTrack), extract_raw's two paths and the pose
cache's identity. Fake pose models only: no model file, no MediaPipe inference.

B1 (pipeline/pose.py module doc): up to LARGE_FRAME_WIDTH, extract_raw gives the fake landmarker exactly the inputs
it always did and returns exactly what it always did, against a frozen copy of the code from before the crop.
"""

from __future__ import annotations

import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from pipeline import pose as pose_mod
from pipeline.pose import (CROP_MIN_PX, LARGE_FRAME_WIDTH, CropTrack, FreshEach, crop_around, extract_raw,
                           landmark_box, tiles)

cv2 = pytest.importorskip("cv2")


# ---- a fake pose model that sees a white box -----------------------------------------------------------

U = np.array([(j % 3) / 2 for j in range(33)])  # each landmark's place across the box, 0..1
V = np.array([(j // 3) / 10 for j in range(33)])  # and down it (11 rows: the top and bottom rows are its edges)


class Eye:
    """Sees the player (the white pixels) when he is at least MIN_SEEN px tall in the image it is given: the pose
    detector's limit, made sharp. Landmarks are spread over his box, so their box is his box; visibility is lower
    when he touches the image's edge (cut off), as a real model's would be."""

    MIN_SEEN = 200
    made: list["Eye"] = []

    def __init__(self, model: str = "m"):
        self.seen: list[tuple[int, tuple[int, ...]]] = []
        self.closed = False
        Eye.made.append(self)

    def detect(self, rgb: np.ndarray, ms: int):
        self.seen.append((ms, rgb.shape))
        ys, xs = np.nonzero(rgb[..., 0] > 127)
        if ys.size == 0 or ys.max() + 1 - ys.min() < self.MIN_SEEN:
            return None, np.zeros(33), None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        h, w = rgb.shape[:2]
        cut = x0 == 0 or y0 == 0 or x1 == w or y1 == h
        px = np.c_[x0 + U * (x1 - x0), y0 + V * (y1 - y0), np.full(33, 0.01 * w)]
        world = np.c_[U, V, np.zeros(33)]
        return world, np.full(33, 0.6 if cut else 0.9), px

    def close(self):
        self.closed = True


def frame_with(box, w=3840, h=2160) -> np.ndarray:
    f = np.zeros((h, w, 3), np.uint8)
    if box is not None:
        x0, y0, x1, y1 = box
        f[y0:y1, x0:x1] = 255
    return f


def truth(box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return np.c_[x0 + U * (x1 - x0), y0 + V * (y1 - y0)]


def track() -> CropTrack:
    Eye.made = []
    return CropTrack(lambda: Eye(), FreshEach(lambda: Eye()), 1280)


# ---- the crop -----------------------------------------------------------------------------------------

def test_crop_size_and_place():
    assert crop_around((1000, 500, 1150, 950), 3840, 2160) == (490, 140, 1170)  # 2.6 x 450, centred on the box
    assert crop_around((1000, 500, 1100, 700), 3840, 2160)[2] == CROP_MIN_PX  # a small box: the floor
    assert crop_around((10, 100, 160, 550), 3840, 2160)[:2] == (0, 0)  # kept inside the frame
    assert crop_around((3700, 1800, 3830, 2150), 3840, 2160) == (3840 - 910, 2160 - 910, 910)
    assert crop_around((0, 0, 1500, 1500), 3840, 2160) == (0, 0, 2160)  # at most the frame's shorter side
    assert crop_around((0, 0, 300, 400), 2160, 3840)[2] == 1040  # portrait: a square that fits
    assert crop_around((900, 900, 1900, 1900), 2160, 3840) == (0, 320, 2160)


def test_tiles_cover_the_frame_overlapping_by_half():
    t = tiles(3840, 2160)
    assert {x for x, _, _ in t} == {0, 720, 1440, 2160, 2400} and {y for _, y, _ in t} == {0, 720}
    assert all(s == 1440 for _, _, s in t)
    assert tiles(2000, 1000) == [(0, 0, 1000), (500, 0, 1000), (1000, 0, 1000)]


def test_landmark_box_holds_every_landmark_of_a_pose_that_is_seen():
    px = np.c_[np.arange(33.0), np.arange(33.0) * 2, np.zeros(33)]
    vis = np.full(33, 0.1)
    vis[:5] = 0.9  # 5 seen well: him, faint legs and all
    assert landmark_box(px, vis) == (0.0, 0.0, 32.0, 64.0)
    px[32] = np.nan
    assert landmark_box(px, vis) == (0.0, 0.0, 31.0, 62.0)
    vis[4] = 0.4
    assert landmark_box(px, vis) is None and landmark_box(None, np.ones(33)) is None


# ---- CropTrack ------------------------------------------------------------------------------------------

def test_a_big_player_is_found_in_the_whole_frame_and_posed_on_a_shrunk_crop():
    box = (1500, 900, 1800, 1800)  # 900 px tall: 300 px in the whole frame shrunk to 1280, seen there
    tr = track()
    world, vis, px = tr.detect(frame_with(box), 0)
    assert tr.note["found_in"] == ["whole frame"] and tr.note["searches"] == 1
    assert tr.note["crops"] == [[570, 0, 2160, 1280]]  # 2.6 x 900 > the frame's height: 2160, fed at 1280
    assert np.abs(px[:, :2] - truth(box)).max() <= 2.5  # back in the full frame's pixels, to a fed pixel or so
    assert px[0, 2] == pytest.approx(0.01 * 1280 * 2160 / 1280)  # z scaled like x
    np.testing.assert_array_equal(world, np.c_[U, V, np.zeros(33)])  # world landmarks untouched


def test_a_small_player_is_found_in_a_tile_and_posed_at_native_resolution():
    box = (2000, 1200, 2150, 1650)  # 450 px tall: 150 px at 1280, missed there; whole in a 1440 tile
    tr = track()
    frame = frame_with(box)
    world, vis, px = tr.detect(frame, 0)
    assert tr.note["found_in"] == ["tile"]
    x0, y0, side = crop_around(tuple(map(float, box)), 3840, 2160)
    assert tr.note["crops"] == [[x0, y0, side, side]] and side == 1170  # native: no shrink
    np.testing.assert_allclose(px[:, :2], truth(box), rtol=0, atol=1e-9)  # no resize anywhere
    assert np.all(vis == 0.9)  # the whole player, not a cut-off one
    for ms in (17, 33):
        _, _, px = tr.detect(frame, ms)
        np.testing.assert_allclose(px[:, :2], truth(box), rtol=0, atol=1e-9)
    tracker = Eye.made[-1]
    assert [s for _, s in tracker.seen] == [(1170, 1170, 3)] * 3 and [m for m, _ in tracker.seen] == [0, 17, 33]
    assert tr.note["searches"] == 1 and tr.note["restarts_lost"] == tr.note["restarts_edge"] == 0
    tr.close()
    assert tracker.closed


def test_the_crop_follows_a_player_who_walks_towards_its_edge():
    tr = track()
    for k in range(40):
        box = (1800 + 25 * k, 1200, 1950 + 25 * k, 1650)  # 1000 px to the right over 40 frames
        world, _, px = tr.detect(frame_with(box), 17 * k)
        assert world is not None, k
        np.testing.assert_allclose(px[:, :2], truth(box), rtol=0, atol=1e-9)
    assert tr.note["restarts_edge"] >= 1 and tr.note["restarts_lost"] == 0 and tr.note["searches"] == 1
    assert len(Eye.made) == 1 + 10 + 1 + tr.note["restarts_edge"]  # the search's eyes, then one tracker per crop
    assert [c[:2] for c in tr.note["crops"]][:2] == [[1290, 840], [1290 + 19 * 25, 840]]  # re-centred on frame 19's box


def test_a_lost_player_is_searched_for_again_after_two_frames():
    tr = track()
    here, there = (1800, 1200, 1950, 1650), (400, 300, 550, 750)
    out = [tr.detect(frame_with(b), 17 * k)[0] is not None
           for k, b in enumerate([here, here, there, there, there, there])]
    assert out == [True, True, False, False, True, True]  # he left the crop: 2 frames lost, then found again
    assert tr.note["searches"] == 2 and tr.note["restarts_lost"] == 1 and tr.note["found_in"] == ["tile", "tile"]


def test_a_player_against_the_frame_edge_does_not_move_the_crop():
    tr = track()
    for k in range(5):
        box = (0, 1200, 150, 1650)
        assert tr.detect(frame_with(box), 17 * k)[0] is not None
    assert tr.note["crops"] == [[0, 1200 + 225 - 585, 1170, 1170]] and tr.note["restarts_edge"] == 0


def test_nobody_in_the_frame():
    tr = track()
    for k in range(3):
        world, vis, px = tr.detect(frame_with(None), 17 * k)
        assert world is None and px is None and not vis.any()
    assert tr.note["searches"] == 3 and tr.note["crops"] == [] and tr.note["found_in"] == []


# ---- extract_raw: B1 against the code from before the crop, and the crop path --------------------------

def _extract_raw_before(video_path, start_s=0.0, end_s=None, model_path=pose_mod.DEFAULT_MODEL, max_width=1280,
                        step=1):
    """pipeline.pose.extract_raw as it was at 2536687, word for word, except that it calls the module's _landmarker
    (so the test's fake stands in for both)."""
    if not np.isfinite(start_s) or start_s < 0 or max_width <= 0 or step < 1:
        raise ValueError("Invalid extraction start, max_width or step")
    if end_s is not None and (not np.isfinite(end_s) or end_s <= start_s):
        raise ValueError("Invalid extraction end")
    cap = cv2.VideoCapture(video_path)
    t, img, world, vis = [], [], [], []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if (not cap.isOpened() or not np.isfinite([fps, n_total, w, h]).all()
                or min(fps, n_total, w, h) <= 0):
            raise ValueError(f"Cannot read video: {video_path}")
        n_total, w, h = int(n_total), int(w), int(h)
        f0 = int(start_s * fps)
        f1 = n_total if end_s is None else min(n_total, int(end_s * fps))
        if f0 >= f1:
            raise ValueError("Extraction interval contains no video frames")
        import mediapipe as mp

        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        scale = min(1.0, max_width / w)
        with pose_mod._landmarker(model_path) as lm:
            for i in range(f0, f1):
                if (i - f0) % step:
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                if scale < 1.0:
                    frame = cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = lm.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps)
                )
                t.append(i / fps)
                if res.pose_landmarks:
                    p, q = res.pose_landmarks[0], res.pose_world_landmarks[0]
                    img.append([[l.x * w, l.y * h, l.z * w] for l in p])
                    world.append([[l.x, l.y, l.z] for l in q])
                    vis.append([l.visibility for l in p])
                else:
                    img.append(np.full((33, 3), np.nan))
                    world.append(np.full((33, 3), np.nan))
                    vis.append(np.zeros(33))
        if not t:
            raise ValueError("No video frames could be decoded in the extraction interval")
    finally:
        cap.release()

    return {
        "fps": fps,
        "size": (w, h),
        "t": np.asarray(t),
        "img": np.asarray(img, dtype=float),
        "world": np.asarray(world, dtype=float),
        "vis": np.asarray(vis, dtype=float),
    }


class _StubImage:
    """mediapipe.Image as these fakes use it: it holds the pixels and hands them back. The real one loads
    MediaPipe's native library (on Linux it needs libEGL), which a fake landmarker never needs."""

    def __init__(self, image_format=None, data=None):
        self.image_format, self._data = image_format, data

    def numpy_view(self) -> np.ndarray:
        return self._data


@pytest.fixture
def stub_mediapipe(monkeypatch):
    """extract_raw (and the frozen copy below) do `import mediapipe as mp` and build mp.Image: hand them a stub
    module, so these tests run where MediaPipe or its native libraries are missing. _landmarker is faked too."""
    mp = ModuleType("mediapipe")
    mp.Image = _StubImage
    mp.ImageFormat = SimpleNamespace(SRGB="SRGB")
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    return mp


def _digest(a: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


class RecordingMarker:
    """A fake pose landmarker that writes down every input (mode, its number, ms, shape, dtype, the pixels' hash) and
    answers from the pixels alone, sometimes with nobody."""

    def __init__(self, log: list, video: bool):
        self.log, self.video, self.id = log, video, sum(1 for e in log if e[0] == "make")
        log.append(("make", self.id, video))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _answer(self, image, ms):
        rgb = image.numpy_view()
        d = _digest(rgb)
        self.log.append(("detect", self.id, ms, rgb.shape, rgb.dtype.str, d))
        if int(d[:2], 16) % 4 == 0:
            return SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        m = rgb.reshape(-1, 3).mean(axis=0) / 255.0
        p = [SimpleNamespace(x=(j + m[0]) / 34, y=(j + m[1]) / 40, z=m[2] - 0.5, visibility=(j % 5 + m[0]) / 6)
             for j in range(33)]
        q = [SimpleNamespace(x=m[0] * j, y=m[1] - j, z=m[2] + j / 7) for j in range(33)]
        return SimpleNamespace(pose_landmarks=[p], pose_world_landmarks=[q])

    def detect_for_video(self, image, ms):
        assert self.video
        return self._answer(image, ms)

    def detect(self, image):
        assert not self.video
        return self._answer(image, None)

    def close(self):
        self.log.append(("close", self.id))


def _patterned_clip(path, w: int, h: int, n: int = 12, fps: float = 30.0) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not out.isOpened():
        pytest.skip("no MJPG writer")
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        f[..., 0] = (xx * 255 // max(1, w - 1) + 9 * i) % 256
        f[..., 1] = (yy * 255 // max(1, h - 1) + 5 * i) % 256
        f[..., 2] = ((xx // 64 + yy // 64 + i) % 2) * 200
        out.write(f)
    out.release()


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1080, 1920)])
def test_b1_extract_raw_is_unchanged_up_to_1920_px(tmp_path, monkeypatch, stub_mediapipe, size):
    clip = tmp_path / "pattern.avi"
    _patterned_clip(clip, *size)
    branches = set()
    for kw in ({}, {"step": 3}, {"start_s": 0.1, "end_s": 0.35}, {"start_s": 0.05, "step": 2, "max_width": 900}):
        logs = []
        for fn in (_extract_raw_before, extract_raw):
            log: list = []
            monkeypatch.setattr(pose_mod, "_landmarker", lambda model_path, video=True, log=log: RecordingMarker(log, video))
            raw = fn(str(clip), model_path="fake.task", **kw)
            logs.append((log, raw))
        (old_log, old), (new_log, new) = logs
        assert new_log == old_log and len(old_log) > 2  # the same landmarkers, inputs and closes
        assert set(new) == set(old) and "pose_input" not in new
        assert new["fps"] == old["fps"] and new["size"] == old["size"]
        for key in ("t", "img", "world", "vis"):
            assert new[key].dtype == old[key].dtype
            np.testing.assert_array_equal(new[key], old[key])  # exact, NaN where nobody was found
        branches |= {bool(b) for b in np.isfinite(old["img"]).all(axis=(1, 2))}
    assert branches == {True, False}  # frames with and without a pose both compared


def _eye_marker(log: list):
    """A fake landmarker (VIDEO and IMAGE mode) wrapped round Eye."""

    class Marker:
        def __init__(self, model_path, video=True):
            self.eye, self.video = Eye(), video
            log.append(("make", video))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

        def _answer(self, image):
            world, vis, px = self.eye.detect(image.numpy_view(), 0)
            if world is None:
                return SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
            h, w = image.numpy_view().shape[:2]
            p = [SimpleNamespace(x=a / w, y=b / h, z=c / w, visibility=v) for (a, b, c), v in zip(px, vis)]
            q = [SimpleNamespace(x=a, y=b, z=c) for a, b, c in world]
            return SimpleNamespace(pose_landmarks=[p], pose_world_landmarks=[q])

        def detect_for_video(self, image, ms):
            assert self.video
            return self._answer(image)

        def detect(self, image):
            assert not self.video
            return self._answer(image)

        def close(self):
            log.append(("close", self.video))

    return Marker


def _box_clip(path, boxes, w=3840, h=2160, fps=30.0) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not out.isOpened():
        pytest.skip("no MJPG writer")
    for box in boxes:
        out.write(frame_with(box, w, h))
    out.release()


def test_extract_raw_poses_a_large_frame_on_a_crop(tmp_path, monkeypatch, stub_mediapipe):
    boxes = [(2000 + 16 * k, 1200, 2160 + 16 * k, 1648) for k in range(6)]  # 448 px tall: missed when shrunk
    clip = tmp_path / "big.avi"
    _box_clip(clip, boxes)
    log: list = []
    monkeypatch.setattr(pose_mod, "_landmarker", _eye_marker(log))
    raw = extract_raw(str(clip), model_path="fake.task")
    note = raw["pose_input"]
    assert note["input"] == "crop" and note["found_in"] == ["tile"] and note["frame_px"] == [3840, 2160]
    assert np.isfinite(raw["img"]).all() and raw["size"] == (3840, 2160)
    for k, box in enumerate(boxes):
        assert np.abs(raw["img"][k, :, :2] - truth(box)).max() <= 3.0  # MJPG blurs the box's edge by a pixel or two
    assert log.count(("make", False)) == 1 and log.count(("close", False)) == 1  # one finder, closed
    assert log.count(("make", True)) == log.count(("close", True)) == 1 + note["restarts_edge"] + note["restarts_lost"]
    old = extract_raw(str(clip), model_path="fake.task", crop_large_frames=False)  # the old way misses him
    assert "pose_input" not in old and np.isnan(old["img"]).all()


# ---- the pose cache's identity ------------------------------------------------------------------------

def _identity(cache_dir) -> dict:
    with np.load(cache_dir / "raw_cache.npz", allow_pickle=False) as saved:
        return json.loads(saved["identity"].item())


@pytest.mark.parametrize("width,crop", [(64, False), (LARGE_FRAME_WIDTH, False), (LARGE_FRAME_WIDTH + 8, True)])
def test_cache_identity_names_the_crop_only_for_large_clips(tmp_path, width, crop):
    from pipeline.cache import extract_pair, file_digest

    clips = [tmp_path / "a.avi", tmp_path / "b.avi"]
    for c in clips:
        _box_clip(c, [None] * 2, w=width, h=16)
    model = tmp_path / "pose.task"
    model.write_bytes(b"model")
    raw = {"fps": 30., "size": (width, 16), "t": np.arange(3) / 30, "img": np.ones((3, 33, 3)),
           "world": np.ones((3, 33, 3)), "vis": np.ones((3, 33))}
    out = tmp_path / "cache"
    extract_pair(str(clips[0]), str(clips[1]), str(model), out, lambda clip, **kw: raw)
    ident = _identity(out)
    before = {"version": 1, "max_width": 1280, "clips": [file_digest(str(c)) for c in clips],
              "model": file_digest(str(model))}  # the identity before the crop
    assert ident == ({**before, "large_frame_crop": 1} if crop else before)
    if not crop:
        with np.load(out / "raw_cache.npz", allow_pickle=False) as saved:
            assert saved["identity"].item() == json.dumps(before, sort_keys=True)  # byte for byte: old caches hold
