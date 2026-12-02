"""Video check: does each clap's sound line up with the frame where the hands meet?

For each clap the phone heard, the hands met at (audio onset - sound delay) on the audio
clock. On the video, each hand's palm is the middle of its wrist, index and little finger
landmarks (MediaPipe 15/19/17 left, 16/20/18 right, in pixels), and the gap between the
palms is followed through the clap, within +-0.25 s of the expected moment. The hands
close fast and then stop against each other, so the meeting is where the closing line
reaches the floor: a straight line is fitted to the gap while it falls from 80% to 20% of
the way down, the floor is the median of the three smallest gaps, and the meeting time is
where the line crosses the floor. That gives a time finer than one frame, and it does not
depend on how long the hands stay together.

Video frame times are put onto the audio clock with the two streams' start times from the
container (video start - audio start), so a clip whose sound starts a little after its
picture is not mistaken for a sync error.

The difference is reported in frames (one frame is 4.17 ms at 240 fps), per clap and as a
median. Positive means the sound, after removing its travel time, comes after the picture.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PALM = {"left": (15, 17, 19), "right": (16, 18, 20)}
SEARCH_S = 0.25
MIN_CLOSE_PX = 20.0  # the palms must close by at least this much for a clap to count


def palm_gap(img: np.ndarray) -> np.ndarray:
    """Distance between the two palms in each frame (pixels; NaN when a hand is unseen)."""
    left = np.nanmean(img[:, PALM["left"], :2], axis=1)
    right = np.nanmean(img[:, PALM["right"], :2], axis=1)
    return np.linalg.norm(left - right, axis=1)


def meet_time(t: np.ndarray, gap: np.ndarray, expected: float, search_s: float = SEARCH_S) -> float | None:
    """Where the closing gap's straight line reaches the floor, near `expected`; None if no clear clap."""
    m = (np.abs(t - expected) <= search_s) & np.isfinite(gap)
    if m.sum() < 8:
        return None
    tt, g = t[m], gap[m]
    i_min = int(np.argmin(g))
    floor = float(np.median(np.sort(g)[:3]))
    top = float(g[: i_min + 1].max())
    if top - floor < MIN_CLOSE_PX:
        return None
    hi, lo = floor + 0.8 * (top - floor), floor + 0.2 * (top - floor)
    above = np.flatnonzero(g[: i_min + 1] >= hi)
    k = int(above[-1]) if above.size else 0
    seg = np.arange(k, i_min + 1)
    seg = seg[(g[seg] <= hi) & (g[seg] >= lo)]
    if seg.size < 2:
        return None
    b, a = np.polyfit(tt[seg], g[seg], 1)
    if b >= 0:
        return None
    return float((floor - a) / b)


def clap_check(clap_onsets_s: list[float], sound_delay_s: float, pose_t: np.ndarray, img: np.ndarray, fps: float,
               video_minus_audio_s: float = 0.0) -> dict[str, Any]:
    """Compare each clap's sound with the frame where the hands meet."""
    t_audio = np.asarray(pose_t, float) + video_minus_audio_s
    gap = palm_gap(np.asarray(img, float))
    rows = []
    for onset in clap_onsets_s:
        happened = onset - sound_delay_s
        meet = meet_time(t_audio, gap, happened)
        rows.append({"onset_s": round(onset, 5), "hands_meet_s": None if meet is None else round(meet, 5),
                     "frames": None if meet is None else round((happened - meet) * fps, 2)})
    frames = [r["frames"] for r in rows if r["frames"] is not None]
    med = None if not frames else float(np.median(frames))
    return {
        "claps": len(rows),
        "seen": len(frames),
        "median_frames": None if med is None else round(med, 2),
        "median_ms": None if med is None else round(1000 * med / fps, 2),
        "max_abs_frames": None if not frames else round(float(np.max(np.abs(frames))), 2),
        "fps": round(fps, 3),
        "video_minus_audio_ms": round(1000 * video_minus_audio_s, 3),
        "sound_delay_ms": round(1000 * sound_delay_s, 2),
        "per_clap": rows,
    }
