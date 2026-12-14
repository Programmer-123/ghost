"""The write guard and the read guard, on scratch roots under tmp_path. Owner: aryan."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from synthview import io as sio
from synthview.encoder import standin_encode


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for sub in ("data/raw/sessions", "data/processed/sessions", "data/processed/trials/2026-12-09-trial1"):
        (root / sub).mkdir(parents=True)
    return root


def test_writes_inside_the_own_folder_and_outside_data(tmp_path):
    root = _root(tmp_path)
    own = sio.own_folder(root)
    p = sio.write_json_new(own / "a.json", {"x": 1}, root=root)
    assert p.read_text().startswith("{")
    q = sio.write_json_new(tmp_path / "elsewhere" / "b.json", {"x": 2}, root=root)
    assert q.is_file()
    with pytest.raises(sio.SynthviewInputError, match="already exists"):
        sio.write_json_new(own / "a.json", {"x": 3}, root=root)


@pytest.mark.parametrize("rel", ["data/raw/sessions/x.json", "data/processed/sessions/x.json",
                                 "data/processed/trials/x.json", "data/processed/Trials/x.json",
                                 "Data/Raw/x.json", "data/processed/Frontier/Synthview/x.json",
                                 "data/processed/frontier/SYNTHVIEW/x.json", "data/processed/frontier/x.json",
                                 "data/processed/frontier/synthview/results.json"])
def test_write_guard_refuses(tmp_path, rel):
    root = _root(tmp_path)
    with pytest.raises(sio.SynthviewInputError):
        sio.check_out_path(root / rel, root=root)
    assert not (root / "data" / "processed" / "Frontier").exists()


def test_write_guard_refuses_dotdot_and_links(tmp_path):
    root = _root(tmp_path)
    own = sio.own_folder(root)
    with pytest.raises(sio.SynthviewInputError, match=r"\.\."):
        sio.check_out_path(own / ".." / "x.json", root=root)
    own.mkdir(parents=True)
    (own / "h.json").symlink_to(root / "data/processed/trials/2026-12-09-trial1/h.json")  # dangling
    with pytest.raises(sio.SynthviewInputError):
        sio.write_json_new(own / "h.json", {}, root=root)
    assert not (root / "data/processed/trials/2026-12-09-trial1/h.json").exists()
    (own / "sub").symlink_to(root / "data" / "processed" / "sessions")
    with pytest.raises(sio.SynthviewInputError):
        sio.write_json_new(own / "sub" / "x.json", {}, root=root)
    outside = tmp_path / "out_link"
    outside.symlink_to(root / "data" / "processed" / "sessions")
    with pytest.raises(sio.SynthviewInputError):
        sio.write_json_new(outside / "y.json", {}, root=root)
    assert list((root / "data/processed/sessions").iterdir()) == []


@pytest.mark.parametrize("target", ["data/processed/sessions", "data/processed/trials/2026-12-09-trial1"])
def test_write_guard_refuses_a_symlinked_own_folder(tmp_path, target):
    root = _root(tmp_path)
    (root / "data/processed/frontier").mkdir(parents=True)
    sio.own_folder(root).symlink_to(root / target)
    with pytest.raises(sio.SynthviewInputError):
        sio.write_json_new(sio.own_folder(root) / "a.json", {}, root=root)
    assert not (root / target / "a.json").exists()


def test_features_round_trip_through_the_guards(tmp_path, small_clips):
    root = _root(tmp_path)
    fs = standin_encode(small_clips[0].frames[:4])
    folder = sio.own_folder(root) / "features" / "standin"
    sio.write_features(folder, "clip1", fs, root=root)
    back = sio.read_features(folder, "clip1", root)
    assert np.array_equal(back.features, fs.features) and back.meta == fs.meta
    with pytest.raises(sio.SynthviewInputError, match="read only from inside"):
        sio.read_features(folder, "clip1")  # the repo's own folder is not this one
    with pytest.raises(sio.SynthviewInputError):
        sio.write_features(folder, "clip1", fs, root=root)


def _session(root: Path, name: str = "2026-12-05-data1") -> Path:
    p = root / "data/processed/sessions" / name
    p.mkdir(parents=True)
    return p


@pytest.mark.parametrize("name", ["2026-12-09-trial1", "2026-12-09-Trial1", "2026-12-09-TRIAL", "../trials",
                                  "2026-12-05-data1/../x", "pilot", "2026-12-05-pilot", "", " 2026-12-05-data1"])
def test_bad_session_names_are_refused(tmp_path, name):
    root = _root(tmp_path)
    with pytest.raises(sio.SynthviewInputError):
        sio.session_folder(root / "data/processed/sessions", name)


def test_read_guard_refuses_links_into_trials(tmp_path):
    root = _root(tmp_path)
    base = root / "data/processed/sessions"
    trial = root / "data/processed/trials/2026-12-09-trial1"
    (trial / "hits.parquet").write_text("SECRET")
    (base / "2026-12-05-data1").symlink_to(trial)
    with pytest.raises(sio.SynthviewInputError):
        sio.session_folder(base, "2026-12-05-data1")
    good = _session(root, "2026-12-06-data2")
    (good / "hits.parquet").symlink_to(trial / "hits.parquet")
    with pytest.raises(sio.SynthviewInputError):
        sio.safe_file(sio.session_folder(base, "2026-12-06-data2"), "hits.parquet")
    with pytest.raises(sio.SynthviewInputError):
        sio.read_hits("2026-12-06-data2", base)
    assert sio.data_sessions(base) == []
    raw = root / "data/raw/sessions/2026-12-06-data2"
    raw.mkdir(parents=True)
    (raw / "phone").symlink_to(trial)
    (trial / "c.mov").write_text("x")
    with pytest.raises(sio.SynthviewInputError):
        sio.clip_path("2026-12-06-data2", "c.mov", root / "data/raw/sessions")
    (raw / "session.yaml").symlink_to(trial / "hits.parquet")
    with pytest.raises(sio.SynthviewInputError):
        sio.read_session_yaml("2026-12-06-data2", root / "data/raw/sessions")


def test_damaged_inputs_raise_input_errors(tmp_path):
    root = _root(tmp_path)
    s = _session(root)
    (s / "hits.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(sio.SynthviewInputError):
        sio.read_hits("2026-12-05-data1", root / "data/processed/sessions")
    raw = root / "data/raw/sessions/2026-12-05-data1"
    (raw / "phone").mkdir(parents=True)
    (raw / "session.yaml").write_text("player: [unclosed\n  - : :")
    with pytest.raises(sio.SynthviewInputError):
        sio.read_session_yaml("2026-12-05-data1", root / "data/raw/sessions")
    (raw / "phone" / "bad.mov").write_bytes(b"\x00" * 100)
    with pytest.raises(sio.SynthviewInputError):
        sio.read_window(sio.clip_path("2026-12-05-data1", "bad.mov", root / "data/raw/sessions"), 0, 4)


def test_window_place_is_fixed_and_inside_the_range():
    places = {sio.window_start(f"hit-{i}", 100, 8, 24)[1] for i in range(200)}
    assert places <= set(range(8, 24)) and len(places) > 10
    assert sio.window_start("hit-7", 100, 8, 24) == sio.window_start("hit-7", 100, 8, 24)
    start, place = sio.window_start("hit-7", 100, 8, 24)
    assert start + place == 100
    assert os.path.sep not in sio.check_session_name("2026-12-05-data1")


def test_clip_if_here_tells_missing_from_refused(tmp_path):
    root = _root(tmp_path)
    raw = root / "data/raw/sessions"
    assert sio.clip_if_here("2026-12-05-data1", "c.mov", raw) is None  # no raw folder here
    (raw / "2026-12-05-data1" / "phone").mkdir(parents=True)
    assert sio.clip_if_here("2026-12-05-data1", "c.mov", raw) is None  # no clip here
    (raw / "2026-12-05-data1" / "phone" / "c.mov").write_bytes(b"x")
    assert sio.clip_if_here("2026-12-05-data1", "c.mov", raw).name == "c.mov"
    trial = root / "data/processed/trials/2026-12-09-trial1"
    (trial / "t.mov").write_bytes(b"x")
    (raw / "2026-12-05-data1" / "phone" / "t.mov").symlink_to(trial / "t.mov")
    with pytest.raises(sio.SynthviewInputError):
        sio.clip_if_here("2026-12-05-data1", "t.mov", raw)
    (raw / "2026-12-06-data2").mkdir()
    (raw / "2026-12-06-data2" / "phone").symlink_to(trial)
    with pytest.raises(sio.SynthviewInputError):
        sio.clip_if_here("2026-12-06-data2", "t.mov", raw)
    with pytest.raises(sio.SynthviewInputError):
        sio.clip_if_here("2026-12-05-data1", "../t.mov", raw)


class _NoSeekCapture:
    """A cv2.VideoCapture stand-in for a 60-frame clip: set() raises, so any seek fails the test; grab() and
    read() count frames in order, and each frame's pixels hold its own index."""

    frames = 60

    def __init__(self, path: str) -> None:
        self.i, self.grabs, self.reads = 0, 0, 0

    def isOpened(self) -> bool:
        return True

    def get(self, prop: int) -> float:
        import cv2

        return float(self.frames) if prop == cv2.CAP_PROP_FRAME_COUNT else 0.0

    def set(self, prop: int, value: float) -> bool:
        raise AssertionError("the reader seeked")

    def grab(self) -> bool:
        if self.i >= self.frames:
            return False
        self.i += 1
        self.grabs += 1
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.i >= self.frames:
            return False, None
        frame = np.full((36, 64, 3), self.i, np.uint8)
        self.i += 1
        self.reads += 1
        return True, frame

    def release(self) -> None:
        pass


def test_windows_are_read_in_order_from_frame_0_and_never_seek(monkeypatch, tmp_path):
    import cv2

    made: list[_NoSeekCapture] = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda p: made.append(_NoSeekCapture(p)) or made[-1])
    got = dict(sio.read_windows(tmp_path / "c.mov", [30, 5, 33], 4, (64, 36)))
    assert sorted(got) == [5, 30, 33] and len(made) == 1  # one pass for the whole clip
    for start, frames in got.items():
        assert [int(f[0, 0, 0]) for f in frames] == list(range(start, start + 4))
    assert made[0].reads == 4 + 7 and made[0].grabs == 37 - 11  # frames 0..36: 11 inside a window, 26 grabbed
    assert [int(f[0, 0, 0]) for f in sio.read_window(tmp_path / "c.mov", 12, 3, (64, 36))] == [12, 13, 14]
    with pytest.raises(sio.SynthviewInputError, match="frame 60 could not be read"):
        dict(sio.read_windows(tmp_path / "c.mov", [58], 4, (64, 36)))


def test_a_clip_whose_frame_count_reads_0_is_refused(monkeypatch, tmp_path):
    import cv2

    class Empty(_NoSeekCapture):
        frames = 0

    monkeypatch.setattr(cv2, "VideoCapture", Empty)
    with pytest.raises(sio.SynthviewInputError, match="frame count reads 0"):
        sio.clip_frame_count(tmp_path / "c.mov")
    with pytest.raises(sio.SynthviewInputError, match="frame count reads 0"):
        dict(sio.read_windows(tmp_path / "c.mov", [0], 4))


@pytest.mark.parametrize("base", ["data/processed/trials", "data/processed/Trials", "link_to_trials"])
def test_a_trials_sessions_base_is_refused_before_it_is_listed(tmp_path, monkeypatch, base):
    root = _root(tmp_path)
    (root / "link_to_trials").symlink_to(root / "data/processed/trials", target_is_directory=True)
    listed: list[Path] = []
    real_iterdir = Path.iterdir
    monkeypatch.setattr(Path, "iterdir", lambda self: listed.append(self) or real_iterdir(self))
    for call in (lambda: sio.data_sessions(root / base), lambda: sio.session_folder(root / base, "2026-12-05-data1"),
                 lambda: sio.clip_if_here("2026-12-05-data1", "c.mov", root / base)):
        with pytest.raises(sio.SynthviewInputError, match="trials"):
            call()
    assert listed == []
