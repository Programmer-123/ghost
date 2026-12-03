"""Load the phone's sound at its original sample rate, and refuse slowed-down audio.

A .wav is read directly. A .mov / .mp4 / .m4a is decoded with ffmpeg at the sample
rate the file was recorded at (usually 48 kHz from an iPhone), mixed to mono. Recent
iPhone Camera clips put a spatial-audio track (apple_apac) first, which ffmpeg can't
decode, with an ordinary AAC track after it: the first track ffmpeg can decode is used.
An older ffmpeg (6.1 and before) gives the spatial track no codec name at all, only its
tag `apac`; a track with no codec name, or tagged apac, is skipped the same way.

A clip ffprobe or ffmpeg can't read (still copying, cut short, an iCloud placeholder) raises
ValueError naming the clip and ffmpeg's own words, so measure.build reports that one clip
instead of stopping the whole session.

Slowed-down audio is refused. When the Photos app or AirDrop exports a slow-motion
clip as a "render", the sound is stretched 4x or 8x in time. A racket hit then rises
4 to 8 times slower than it really did, and the stretched copy has almost nothing
above about 5 kHz (the hackathon files IMG_2115 and IMG_2116 are like that). Timing
from such a file would be wrong by the stretch factor, so it is never used silently.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VIDEO_SUFFIXES = {".mov", ".mp4", ".m4v", ".m4a", ".aac", ".caf"}

MIN_SAMPLE_RATE_HZ = 16000
UNDECODABLE_AUDIO = {"apple_apac"}  # Apple's spatial-audio track: ffmpeg has no decoder for it


class SlowedAudioError(ValueError):
    """The audio is a slowed-down render (or cannot be checked) and must not be used for timing."""


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray  # float64 mono, roughly -1..1
    rate: int  # samples per second
    source: str  # file path it came from
    original_rate: int  # rate stored in the file (equal to rate; kept for the JSON output)

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.rate


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        rate, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        x = np.frombuffer(raw, np.int16).astype(np.float64) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, np.int32).astype(np.float64) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16))
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float64) / float(1 << 23)
    else:
        raise ValueError(f"{path.name}: unsupported WAV sample width {width} bytes")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def audio_track(path: Path) -> tuple[int, int, str]:
    """(index among the sound tracks, sample rate, codec) of the first track ffmpeg can decode."""
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe is not installed. On a Mac: brew install ffmpeg")
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
             "stream=sample_rate,codec_name,codec_tag_string", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{path.name}: ffprobe can't read it ({_last_line(exc.stderr)}). "
                         "Is the file complete? A clip still copying looks like this") from exc
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise ValueError(f"{path.name} has no audio track")
    for i, st in enumerate(streams):
        if _decodable(st):
            return i, int(st["sample_rate"]), str(st.get("codec_name"))
    name = streams[0].get("codec_name") or streams[0].get("codec_tag_string") or "an unnamed codec"
    raise ValueError(f"{path.name}: its only sound is {name}, which ffmpeg can't decode")


def _decodable(stream: dict) -> bool:
    """False for Apple's spatial audio, whichever way this ffmpeg names it (apple_apac, or no name and tag apac)."""
    name = stream.get("codec_name")
    return bool(name) and name not in UNDECODABLE_AUDIO and stream.get("codec_tag_string") != "apac"


def _last_line(stderr: str | bytes | None) -> str:
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]
    return lines[-1] if lines else "no message"


def _read_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed. On a Mac: brew install ffmpeg")
    index, rate, _ = audio_track(path)
    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:a:{index}", "-ac", "1",
             "-ar", str(rate), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
            capture_output=True, check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"{path.name}: ffmpeg can't decode sound track {index} ({_last_line(exc.stderr)})") from exc
    return np.frombuffer(proc.stdout, np.float32).astype(np.float64), rate


def load_audio(path: str | Path, check_slowed: bool = True) -> Audio:
    """Mono audio at the file's own sample rate. Refuses slowed-down renders by default."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() == ".wav":
        x, rate = _read_wav(p)
    elif p.suffix.lower() in VIDEO_SUFFIXES:
        x, rate = _read_with_ffmpeg(p)
    else:
        raise ValueError(f"{p.name}: expected a .wav or a phone clip (.mov, .mp4, .m4a)")
    audio = Audio(samples=x, rate=rate, source=str(p), original_rate=rate)
    if check_slowed:
        assert_real_time(audio)
    return audio


def assert_real_time(audio: Audio) -> float:
    """Raise SlowedAudioError for slowed-down audio. Returns the impact high-vs-mid ratio in dB."""
    from acoustic.slowed import assert_real_time as _check

    return _check(audio)
