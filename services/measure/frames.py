"""Each frame's time on the phone's audio clock, so a sound's time names a frame. Owner: aryan.

    frame_clock(clip, sidecar, info)    FrameClock: frame times, the real frame rate, and where they came from

With a GhostCapture sidecar the frame times are the phone's own time stamps (measure.hit_files.
frame_times_on_audio_clock), and the frame rate is measured from them. Without one they are the
container's time stamps from ffprobe, less the audio stream's start. A frame's time never comes from
its number divided by the frame rate: one dropped frame would shift every later contact (audit H3).
A .wav has no frames.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from capture.sidecar import measured_fps
from measure.hit_files import HitFileError, frame_times_on_audio_clock


class FrameError(ValueError):
    """Frame times that can't be read or don't make sense."""


@dataclass
class FrameClock:
    t: np.ndarray  # each frame's time on the phone's audio clock, seconds, increasing
    fps: float  # the real capture rate, from the gaps between frames (dropped frames left out)
    source: str  # where the times came from

    def index_of(self, t_s: float | None) -> int | None:
        """The frame nearest t_s, or None when t_s is more than half a frame outside the clip."""
        if t_s is None or not np.isfinite(t_s) or self.t.size == 0:
            return None
        half = 0.5 / self.fps
        if t_s < self.t[0] - half or t_s > self.t[-1] + half:
            return None
        i = int(np.searchsorted(self.t, t_s))
        if i == 0:
            return 0
        if i >= self.t.size:
            return int(self.t.size - 1)
        return i if (self.t[i] - t_s) < (t_s - self.t[i - 1]) else i - 1


def _container_times(clip: Path) -> np.ndarray:
    """Video frame time stamps (container timeline, seconds) from ffprobe, in presentation order."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
             "-of", "csv=p=0", str(clip)],
            capture_output=True, text=True, timeout=300, check=True)
    except FileNotFoundError as exc:
        raise FrameError("ffprobe is not installed: frame times need it for a clip without a GhostCapture sidecar") from exc
    except (subprocess.SubprocessError, OSError) as exc:
        raise FrameError(f"ffprobe could not read the frame times of {clip.name}: {exc}") from exc
    vals = []
    for line in out.stdout.splitlines():
        line = line.strip().rstrip(",")
        if line and line != "N/A":
            try:
                vals.append(float(line))
            except ValueError:
                continue
    return np.sort(np.asarray(vals, float))


def frame_clock(clip: str | Path, sidecar: dict[str, Any] | None, info: dict[str, Any]) -> FrameClock | None:
    """The clip's frame clock, or None for sound only (a .wav).

    info: sync.run.media_info(clip), for the streams' start times.
    """
    clip = Path(clip)
    if clip.suffix.lower() == ".wav":
        return None
    if sidecar is not None:
        video_minus_audio = 0.0
        if "video_start_s" in info and "audio_start_s" in info:
            video_minus_audio = float(info["video_start_s"]) - float(info["audio_start_s"])
        try:
            t = frame_times_on_audio_clock(sidecar, video_minus_audio)
        except HitFileError as exc:
            raise FrameError(f"{clip.name}: {exc}") from exc
        source = "GhostCapture sidecar time stamps"
    else:
        t = _container_times(clip) - float(info.get("audio_start_s", 0.0))
        source = "container time stamps (no GhostCapture sidecar)"
    if t.size < 2:
        raise FrameError(f"{clip.name}: fewer than 2 frame times")
    if np.any(np.diff(t) <= 0):
        raise FrameError(f"{clip.name}: frame times are not increasing")
    return FrameClock(t=t, fps=float(measured_fps(t)), source=source)
