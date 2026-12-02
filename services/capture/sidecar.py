"""The JSON sidecar GhostCapture writes beside each clip (apps/GhostCapture/GhostCapture/Sidecar.swift).

    load_sidecar(path)            the sidecar as a dict
    sidecar_for(video)            the sidecar beside a clip (same name, .json), or None
    missing_fields(sidecar)       required fields that are absent (dotted paths)
    check(sidecar)                plain-English problems: wrong frame rate or sample rate,
                                  compressed sound, automatic gain, dropped frames, ...
    frame_times_s(sidecar)        each frame's time after the first frame, seconds
    utc_of_frame(sidecar, i)      wall-clock time of frame i, ms since 1970 (UTC)
    first_audio_utc_ms(sidecar)   wall-clock time of the first sound sample, ms since 1970 (UTC)

A clip's frame times come from the phone, never from frame number / fps (audit H3): one
dropped frame would otherwise shift every later frame by a whole frame period.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "ghostcapture-sidecar/1"

# Everything Prompt 5 asked the sidecar to hold, plus the frame times (audit H3).
REQUIRED = (
    "schema", "app", "app_version", "block", "video_file", "device_model", "ios_version",
    "video.width", "video.height", "video.fps", "video.codec", "video.lens", "video.orientation",
    "exposure.shutter_s", "exposure.shutter_label", "exposure.iso", "exposure.exposure_locked",
    "audio.sample_rate_hz", "audio.channels", "audio.format", "audio.session_mode",
    "clock.first_video_frame_utc_ms", "clock.first_audio_sample_utc_ms",
    "recording.duration_s", "recording.stopped_by",
    "frames.count", "frames.dropped_by_camera", "frames.dropped_by_writer", "frames.frame_times_us",
)

TARGET_FPS = 240.0
TARGET_RATE_HZ = 48_000.0
MEASUREMENT_MODE = "AVAudioSessionModeMeasurement"
DROP_GAP = 1.5  # a gap longer than 1.5 frame periods means at least one frame is missing


def load_sidecar(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a sidecar is a JSON object")
    return data


def sidecar_for(video: str | Path) -> Path | None:
    p = Path(video).with_suffix(".json")
    return p if p.is_file() else None


def _get(d: dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def missing_fields(sidecar: dict[str, Any]) -> list[str]:
    return [f for f in REQUIRED if _get(sidecar, f) is None]


def frame_times_s(sidecar: dict[str, Any]) -> np.ndarray:
    us = _get(sidecar, "frames.frame_times_us") or []
    return np.asarray(us, dtype=float) / 1e6


def frame_gaps(times_s: np.ndarray, fps: float | None = None) -> list[dict[str, float]]:
    """Gaps longer than DROP_GAP frame periods: where they start and how many frames are missing."""
    t = np.asarray(times_s, float)
    if t.size < 2:
        return []
    d = np.diff(t)
    period = 1.0 / fps if fps else float(np.median(d))
    out = []
    for i in np.flatnonzero(d > DROP_GAP * period):
        out.append({"after_s": round(float(t[i]), 6), "gap_ms": round(1000 * float(d[i]), 3),
                    "missing": int(round(float(d[i]) / period)) - 1})
    return out


def measured_fps(times_s: np.ndarray) -> float | None:
    """Frames per second from the gaps between frame times, leaving out dropped-frame gaps.

    The mean of the ordinary gaps, not the median: times written in whole microseconds
    alternate 4166 and 4167 us at 240 fps, and the median would say 239.98.
    """
    t = np.asarray(times_s, float)
    if t.size < 2:
        return None
    d = np.diff(t)
    ordinary = d[d < DROP_GAP * float(np.median(d))]
    return 1.0 / float(np.mean(ordinary if ordinary.size else d))


def utc_of_frame(sidecar: dict[str, Any], index: int) -> float:
    """Wall-clock time of frame `index` (0 = the first frame), ms since 1970 UTC."""
    t = frame_times_s(sidecar)
    return float(_get(sidecar, "clock.first_video_frame_utc_ms")) + 1000.0 * float(t[index])


def first_audio_utc_ms(sidecar: dict[str, Any]) -> float | None:
    """Wall-clock time of the first sound sample, ms since 1970 (UTC); None if the sidecar lacks it."""
    v = _get(sidecar, "clock.first_audio_sample_utc_ms")
    return float(v) if isinstance(v, (int, float)) else None


def audio_lead_ms(sidecar: dict[str, Any]) -> float | None:
    """How far the first sound sample comes after the first frame, ms (from the capture clock)."""
    v, a = _get(sidecar, "clock.first_video_frame_utc_ms"), _get(sidecar, "clock.first_audio_sample_utc_ms")
    return None if v is None or a is None else float(a) - float(v)


def check(sidecar: dict[str, Any]) -> list[str]:
    """Problems in plain words. An empty list means the clip is what Ghost needs."""
    problems = []
    missing = missing_fields(sidecar)
    if missing:
        problems.append(f"the sidecar is incomplete: missing {', '.join(missing)}")
    if sidecar.get("schema") not in (None, SCHEMA):
        problems.append(f"unknown sidecar schema {sidecar.get('schema')!r} (this code reads {SCHEMA})")
    fps = _get(sidecar, "video.fps")
    if fps is not None and float(fps) < TARGET_FPS - 1:
        problems.append(f"recorded at {float(fps):.0f} fps, not {TARGET_FPS:.0f}")
    note = _get(sidecar, "video.format_note")
    if note:
        problems.append(f"the phone said: {note}")
    rate = _get(sidecar, "audio.sample_rate_hz")
    if rate is not None and abs(float(rate) - TARGET_RATE_HZ) > 1:
        problems.append(f"sound at {float(rate):.0f} Hz, not {TARGET_RATE_HZ:.0f} Hz")
    fmt = _get(sidecar, "audio.format")
    if fmt is not None and not str(fmt).startswith("lpcm"):
        problems.append(f"sound is {fmt}, not uncompressed (lpcm)")
    mode = _get(sidecar, "audio.session_mode")
    if mode is not None and mode != MEASUREMENT_MODE:
        problems.append(f"sound mode is {mode}, so automatic gain may be on (wanted measurement mode)")
    if _get(sidecar, "clock.first_audio_sample_utc_ms") is None and "clock.first_audio_sample_utc_ms" not in missing:
        problems.append("no sound sample was written")
    times = frame_times_s(sidecar)
    count = _get(sidecar, "frames.count")
    if count is not None and int(count) != times.size:
        problems.append(f"frames.count says {count} but {times.size} frame times are listed")
    if times.size >= 2 and np.any(np.diff(times) <= 0):
        problems.append("frame times are not increasing")
    dropped = int(_get(sidecar, "frames.dropped_by_camera") or 0) + int(_get(sidecar, "frames.dropped_by_writer") or 0)
    gaps = frame_gaps(times, float(fps) if fps else None)
    gap_frames = sum(g["missing"] for g in gaps)
    if dropped or gap_frames:
        problems.append(f"{max(dropped, gap_frames)} dropped frames ({dropped} reported by the phone, "
                        f"{gap_frames} found as gaps in the frame times)")
    if _get(sidecar, "exposure.exposure_locked") is False:
        problems.append("exposure was not locked")
    shutter = _get(sidecar, "exposure.shutter_s")
    if shutter is not None and float(shutter) > 1 / 500 + 1e-6:
        problems.append(f"shutter was 1/{1 / float(shutter):.0f} s, slower than 1/500 s (the ball will blur)")
    return problems


def summary(sidecar: dict[str, Any]) -> dict[str, Any]:
    """The numbers a report shows for one clip."""
    times = frame_times_s(sidecar)
    fps = _get(sidecar, "video.fps")
    return {
        "block": sidecar.get("block"),
        "device_model": sidecar.get("device_model"),
        "ios_version": sidecar.get("ios_version"),
        "resolution": f"{_get(sidecar, 'video.width')}x{_get(sidecar, 'video.height')}",
        "fps_set": fps,
        "fps_measured": None if measured_fps(times) is None else round(measured_fps(times), 3),
        "codec": _get(sidecar, "video.codec"),
        "shutter": _get(sidecar, "exposure.shutter_label"),
        "iso": _get(sidecar, "exposure.iso"),
        "exposure_locked": _get(sidecar, "exposure.exposure_locked"),
        "sample_rate_hz": _get(sidecar, "audio.sample_rate_hz"),
        "audio_format": _get(sidecar, "audio.format"),
        "audio_mode": _get(sidecar, "audio.session_mode"),
        "frames": int(times.size),
        "dropped": int(_get(sidecar, "frames.dropped_by_camera") or 0) + int(_get(sidecar, "frames.dropped_by_writer") or 0),
        "gaps": frame_gaps(times, float(fps) if fps else None),
        "audio_starts_after_video_ms": audio_lead_ms(sidecar),
        "duration_s": _get(sidecar, "recording.duration_s"),
        "stopped_by": _get(sidecar, "recording.stopped_by"),
        "complete": not missing_fields(sidecar),
        "problems": check(sidecar),
    }


__all__ = [
    "REQUIRED", "SCHEMA", "audio_lead_ms", "check", "frame_gaps", "frame_times_s", "load_sidecar",
    "measured_fps", "missing_fields", "sidecar_for", "summary", "utc_of_frame",
]
