"""The label page: its HTML (static checks) and a local round trip on MOCK frames. Owner: aryan."""

from __future__ import annotations

import re

from serve import court as ct
from serve import labelpage as lp


def test_page_is_offline_and_handles_every_promised_key():
    assert lp.page_problems() == []
    assert "<script src" not in lp.PAGE and "@import" not in lp.PAGE
    assert lp.page_problems("<html></html>")  # the checker does find problems


def test_page_html_is_well_formed_enough():
    page = lp.PAGE
    assert page.startswith("<!doctype html>") and page.rstrip().endswith("</html>")
    for tag in ("script", "style", "main", "header", "table"):
        assert page.count(f"<{tag}") == page.count(f"</{tag}>"), tag
    ids = re.findall(r'id="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    for used in re.findall(r"getElementById\('([^']+)'\)", page):
        assert used in ids, used
    assert 'lang="en"' in page and "aria-live" in page


def test_round_trip_on_mock_frames(tmp_path):
    out = lp.self_check(tmp_path)
    assert all(out.values()), out
    assert (tmp_path / "labels" / "selfcheck.jsonl").exists()


def test_court_points_named_on_the_page_exist():
    assert list(ct.POINT_ORDER) == list(ct.POINTS)


def test_video_frames_from_a_real_file(tmp_path):
    import cv2
    import numpy as np

    from serve import io

    path = tmp_path / "tiny.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60.0, (64, 48))
    for i in range(6):
        w.write(np.full((48, 64, 3), i * 40, np.uint8))
    w.release()
    frames = io.VideoFrames(path)
    try:
        assert frames.info["size"] == [64, 48] and frames.info["n_frames"] == 6
        assert abs(int(frames.frame(3).mean()) - 120) < 10 and abs(int(frames.frame(1).mean()) - 40) < 10
        lab = lp.Labeller(frames, tmp_path / "labels" / "t.jsonl", {**frames.info, "session": "t", "label": "MOCK"})
        assert lab.frame_jpeg(2)[:2] == b"\xff\xd8"
    finally:
        frames.close()
