"""wall_point's memory changes (15 Dec 2026, 4K readiness) change no number.

candidates() now takes the background median on the uint8 frames and turns one frame at a time into float32, and
read_windows() lets go of each window's list before handing the window on. Both only save memory: a uint8 window must
give exactly the candidates and the stats the float32 window gives (which is what the code did before), at the 240,
120 and 60 fps settings.
"""

from __future__ import annotations

import numpy as np
import pytest

from measure import wall_point
from measure.wall_point import candidates, rates


def _window(n: int, h: int, w: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A grey wall with noise, a slow brightness drift per row and a dark ball moving across: uint8 frames."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    frames = np.empty((n, h, w), np.uint8)
    for k in range(n):
        img = 180.0 + 6.0 * np.sin(yy / 17.0 + k / 5.0) + rng.normal(0.0, 2.5, (h, w))
        cx, cy = 20.0 + k * (w - 40.0) / max(n - 1, 1), h / 2.0 + 10.0 * np.sin(k / 3.0)
        img[(xx - cx) ** 2 + (yy - cy) ** 2 <= 3.5 ** 2] -= 70.0
        frames[k] = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    mask = np.ones((h, w), bool)
    mask[:, :4] = False
    times = np.arange(n) / 240.0
    return frames, times, mask


@pytest.mark.parametrize("fps", [None, 120.0, 60.0])
@pytest.mark.parametrize("n", [21, 22])  # an odd and an even number of background frames
def test_a_uint8_window_gives_exactly_the_float32_window_s_candidates(fps, n):
    frames, times, mask = _window(n, 90, 160, seed=n)
    rt = rates(fps)
    got_u8 = candidates(frames, times, mask, 7.0, (5, 9), rt)
    got_f32 = candidates(frames.astype(np.float32), times, mask, 7.0, (5, 9), rt)
    assert got_u8 == got_f32
    assert sum(len(c) for c in got_u8[0]) > 0  # the ball was found, so the comparison means something


def test_stacked_keeps_frame_numbers_and_frames_and_an_empty_window_has_none():
    a, b = np.full((2, 3), 7, np.uint8), np.full((2, 3), 9, np.uint8)
    idx, fr = wall_point._stacked([(4, a), (5, b)])
    assert idx.tolist() == [4, 5] and fr.shape == (2, 2, 3) and fr.dtype == np.uint8
    assert fr[0].tolist() == a.tolist() and fr[1].tolist() == b.tolist()
    idx, fr = wall_point._stacked([])
    assert idx.size == 0 and fr.shape == (0, 1, 1)
