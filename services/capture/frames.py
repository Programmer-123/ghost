"""Each video frame's real presentation time, read from the file itself (audit H3).

    probe(video)                   container, video and sound stream facts from ffprobe
    frame_times_from_file(video)   seconds after the first frame, one per frame, sorted
    nearest_frame(times, t)        (index, error_s) of the frame closest to time t

Works on any clip (GhostCapture or the stock Camera app), because it reads the container's
per-frame timestamps with ffprobe instead of assuming frame n sits at n / fps. A dropped
frame shows up as a longer gap (sidecar.frame_gaps), and every later frame keeps its true
time. Reading packets needs no decoding, so a 4-minute 240 fps clip takes seconds.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np


def _ffprobe(ffprobe: str | None) -> str:
    exe = ffprobe or shutil.which("ffprobe")
    if exe is None:
        raise RuntimeError("ffprobe is not installed (brew install ffmpeg)")
    return exe


def _rate(text: str | None) -> float | None:
    try:
        r = Fraction(text) if text else None
    except (ValueError, ZeroDivisionError):
        return None
    return float(r) if r else None


def probe(video: str | Path, ffprobe: str | None = None) -> dict[str, Any]:
    """Container, first video stream and first decodable sound stream, in plain numbers."""
    out = subprocess.run(
        [_ffprobe(ffprobe), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    sound = [s for s in streams if s.get("codec_type") == "audio"]
    # The first sound track ffmpeg can decode: recent iPhone clips put Apple's spatial audio first.
    a = next((s for s in sound if s.get("codec_name") != "apple_apac"), sound[0] if sound else None)
    fmt = data.get("format", {})

    def num(x: Any, kind: type = float) -> Any:
        try:
            return kind(x)
        except (TypeError, ValueError):
            return None

    return {
        "container": fmt.get("format_name"),
        "duration_s": num(fmt.get("duration")),
        "video": None if v is None else {
            "codec": v.get("codec_name"), "width": num(v.get("width"), int), "height": num(v.get("height"), int),
            "avg_fps": _rate(v.get("avg_frame_rate")), "r_fps": _rate(v.get("r_frame_rate")),
            "frames": num(v.get("nb_frames"), int), "duration_s": num(v.get("duration")),
        },
        "audio": None if a is None else {
            "codec": a.get("codec_name"), "sample_rate_hz": num(a.get("sample_rate")),
            "channels": num(a.get("channels"), int), "bits": num(a.get("bits_per_sample"), int),
            "duration_s": num(a.get("duration")),
        },
    }


def frame_times_from_file(video: str | Path, ffprobe: str | None = None) -> np.ndarray:
    """Presentation times of the first video stream's frames, seconds after its first frame."""
    out = subprocess.run(
        [_ffprobe(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True,
    ).stdout
    vals = [float(x.split(",")[0]) for x in out.split() if x and x.split(",")[0] not in ("", "N/A")]
    if not vals:
        raise ValueError(f"{video}: no video frame times found")
    t = np.sort(np.asarray(vals, float))  # packets come in decode order; frames show in pts order
    return t - t[0]


def nearest_frame(times_s: np.ndarray, t: float) -> tuple[int, float]:
    """The frame whose time is closest to t (same clock as times_s), and how far off it is."""
    times = np.asarray(times_s, float)
    i = int(np.clip(np.searchsorted(times, t), 1, times.size - 1)) if times.size > 1 else 0
    if times.size > 1 and abs(times[i - 1] - t) <= abs(times[i] - t):
        i -= 1
    return i, float(times[i] - t)


__all__ = ["frame_times_from_file", "nearest_frame", "probe"]
