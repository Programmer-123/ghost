"""Made-up takes for the second-camera checks (MOCK): two devices that hear the same claps. Owner: aryan.

A take has a phone and a second device. The second device starts later, its clock runs a little fast or slow, its
own UTC clock is a little wrong, and the claps are a different distance from each device. Everything is known, so
a check can compare what secondcam.hometest finds with what was planted. Never shown as a recording.

    take(seed, ...)            the two sounds in memory, with the truth
    clips(take)                the two as hometest Clips, with made-up sidecars (nothing on disk)
    write(take, folder)        the two as .wav files with .json sidecars beside them (for tests of the file path)
"""

from __future__ import annotations

import json
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.signal import butter, sosfilt

from acoustic.audio import Audio
from acoustic.geometry import DEFAULT_SOUND_SPEED
from acoustic.synth import court_audio
from capture.sidecar import SCHEMA
from secondcam.hometest import Clip
from sync.synth import EPOCH_NS, clap_pose

T0 = EPOCH_NS / 1e9  # true time 0 of every take, as a UTC time
PHONE, PAD = "iPhone17,3", "iPad13,18"
STEM_A, STEM_B = "GC_20261203T180000Z_B01", "GC_20261203T180002Z_PAD01"


@dataclass
class Room:
    """What makes the second device's sound harder to time: echoes, a quieter and duller microphone, more noise."""

    echoes: list[tuple[float, float]] = field(default_factory=list)  # (seconds after the clap, level 0 to 1)
    level: float = 1.0
    lowpass_hz: float | None = None
    noise: float = 0.0


@dataclass
class Take:
    main: Audio
    second: Audio
    claps: np.ndarray  # true times of the claps, s after the phone started
    seconds: float
    start_b: float  # the second device started this long after the phone
    drift_ppm: float  # the second device's clock runs this much fast
    clock_error_b_s: float  # the second device's own UTC clock is wrong by this much
    da_m: float  # from the claps to the phone
    db_m: float  # from the claps to the second device
    t_ref: float = 0.0  # when the phone started, s after T0

    @property
    def d(self) -> float:
        return self.drift_ppm * 1e-6

    @property
    def offset_true_s(self) -> float:
        """second_s at phone second 0, once the sound's travel time is taken out."""
        return -(1.0 + self.d) * self.start_b

    @property
    def offset_heard_s(self) -> float:
        """The same with the travel time left in: what the sounds alone give."""
        return self.offset_true_s + (self.db_m - self.da_m) / DEFAULT_SOUND_SPEED

    def offset_at(self, phone_s: float, heard: bool = False) -> float:
        """True clock difference (second - phone) at a phone time."""
        return (self.offset_heard_s if heard else self.offset_true_s) + self.d * phone_s

    def meets(self) -> tuple[list[float], list[float]]:
        """When the hands met on each device's own clock (light takes no time)."""
        return list(self.claps), [(1.0 + self.d) * (c - self.start_b) for c in self.claps]


def clap_times(seconds: float, n: int = 3, gap_s: float = 0.45, rng: np.random.Generator | None = None,
               gap_jitter_s: float = 0.0) -> np.ndarray:
    """n claps near the start and n near the end. With rng, each gap is gap_s give or take gap_jitter_s."""
    def run(first: float) -> list[float]:
        gaps = np.full(n - 1, gap_s)
        if rng is not None and gap_jitter_s > 0:
            gaps = gaps + rng.uniform(-gap_jitter_s, gap_jitter_s, n - 1)
        return list(first + np.concatenate([[0.0], np.cumsum(gaps)]))

    return np.array(run(3.0) + run(seconds - 6.0))


def _through(audio: Audio, room: Room, seed: int) -> Audio:
    x = audio.samples.copy()
    for delay_s, level in room.echoes:
        k = int(round(delay_s * audio.rate))
        if 0 < k < x.size:
            x[k:] += level * audio.samples[:-k]
    if room.lowpass_hz:
        x = sosfilt(butter(4, room.lowpass_hz, btype="low", fs=audio.rate, output="sos"), x)
    x = room.level * x
    if room.noise > 0:
        x = x + np.random.default_rng(seed).normal(0.0, room.noise, x.size)
    return Audio(samples=x, rate=audio.rate, source=audio.source, original_rate=audio.original_rate)


def take(seed: int = 1, seconds: float = 16.0, claps: np.ndarray | list[float] | None = None, start_b: float = 1.7,
         drift_ppm: float = 12.0, clock_error_b_s: float = 0.040, da_m: float = 2.0, db_m: float = 3.0,
         late_b: dict[int, float] | None = None, heard_b: list[int] | None = None, room: Room | None = None,
         t_ref: float = 0.0) -> Take:
    """One made-up take. late_b delays chosen claps on the second device (an echo picked instead of the clap).

    heard_b keeps only those claps on the second device. room changes the second device's sound.
    """
    claps = clap_times(seconds) if claps is None else np.asarray(claps, float)
    d = drift_ppm * 1e-6
    in_a = [float(c + da_m / DEFAULT_SOUND_SPEED) for c in claps]
    in_b = [float((1 + d) * (c - start_b + db_m / DEFAULT_SOUND_SPEED) + (late_b or {}).get(k, 0.0))
            for k, c in enumerate(claps)]
    if heard_b is not None:
        in_b = [in_b[k] for k in heard_b]
    a = court_audio(in_a, [0.25] * len(in_a), duration_s=seconds, seed=seed)
    b = court_audio(in_b, [0.25] * len(in_b), duration_s=seconds - start_b, seed=seed + 100)
    if room is not None:
        b = _through(b, room, seed + 200)
    return Take(main=a, second=b, claps=claps, seconds=seconds, start_b=start_b, drift_ppm=drift_ppm,
                clock_error_b_s=clock_error_b_s, da_m=da_m, db_m=db_m, t_ref=t_ref)


def sidecar(device: str, video_file: str, first_audio_unix_s: float, seconds: float, fps: int = 240,
            block: str = "B01") -> dict[str, Any]:
    """A complete GhostCapture sidecar for a made-up clip, marked "mock": true."""
    n = int(seconds * fps)
    return {
        "schema": SCHEMA, "app": "GhostCapture", "app_version": "1.0", "block": block, "video_file": video_file,
        "device_model": device, "ios_version": "26.1", "mock": True,
        "video": {"width": 1920, "height": 1080, "fps": fps, "format_max_fps": fps, "codec": "hevc",
                  "lens": "back wide (builtInWideAngleCamera)", "orientation": "landscape_right",
                  "field_of_view_deg": 69.4},
        "exposure": {"shutter_s": 0.001, "shutter_label": "1/1000", "iso": 640, "exposure_locked": True,
                     "focus_locked": True, "white_balance_locked": True},
        "audio": {"sample_rate_hz": 48000, "channels": 1, "format": "lpcm_s16le",
                  "session_mode": "AVAudioSessionModeMeasurement"},
        "clock": {"first_video_frame_utc_ms": first_audio_unix_s * 1000.0,
                  "first_audio_sample_utc_ms": first_audio_unix_s * 1000.0},
        "recording": {"duration_s": seconds, "stopped_by": "button"},
        "frames": {"count": n, "dropped_by_camera": 0, "dropped_by_writer": 0, "dropped": [],
                   "frame_times_us": [round(i / fps * 1e6) for i in range(n)]},
    }


def _starts(k: Take) -> tuple[float, float]:
    """The UTC times the two sidecars carry: the phone's is right, the second device's is clock_error_b_s out."""
    return T0 + k.t_ref, T0 + k.t_ref + k.start_b + k.clock_error_b_s


def clips(k: Take, device_b: str = PAD, stem_a: str = STEM_A, stem_b: str = STEM_B,
          clock_times: bool = True) -> tuple[Clip, Clip]:
    """The take as two hometest Clips with the sound already in place. Nothing is read from or written to disk."""
    sa, sb = _starts(k)
    out = []
    for stem, device, audio, start, seconds in ((stem_a, PHONE, k.main, sa, k.seconds),
                                                (stem_b, device_b, k.second, sb, k.seconds - k.start_b)):
        clip = Clip(path=Path(f"{stem}.wav"), sidecar=sidecar(device, f"{stem}.wav", start, seconds), device=device,
                    start_unix_s=start if clock_times else None,
                    start_basis="made-up sidecar (MOCK)" if clock_times else "no clock time for the clip")
        clip._cache.update({"audio": audio, "audio_error": None, "info": {}})
        out.append(clip)
    return out[0], out[1]


def _wav(path: Path, audio: Audio) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.rate)
        w.writeframes((np.clip(audio.samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return path


def write(k: Take, folder: Path, stem_a: str = STEM_A, stem_b: str = STEM_B, device_b: str = PAD) -> tuple[Path, Path]:
    """The take as two .wav clips with their .json sidecars in folder. Returns (phone clip, second clip)."""
    folder.mkdir(parents=True, exist_ok=True)
    sa, sb = _starts(k)
    a, b = _wav(folder / f"{stem_a}.wav", k.main), _wav(folder / f"{stem_b}.wav", k.second)
    a.with_suffix(".json").write_text(json.dumps(sidecar(PHONE, a.name, sa, k.seconds)), encoding="utf-8")
    b.with_suffix(".json").write_text(
        json.dumps(sidecar(device_b, b.name, sb, k.seconds - k.start_b, block="PAD01")), encoding="utf-8")
    return a, b


def pose_fn(k: Take, names: tuple[str, str] = (f"{STEM_A}.wav", f"{STEM_B}.wav"), jitter_px: float = 0.2,
            second_late_s: float = 0.0, seed: int = 3) -> Callable[..., dict]:
    """A stand-in for the pose step: the hands meet when each clap is made, on each clip's own clock.

    jitter_px 0.2 times each meeting to about 0.13 ms; sync.synth.clap_pose's own default, 1.5 px, gives about
    1 ms a clap. second_late_s makes the second device stamp its frames that much late.
    """
    meets_a, meets_b = k.meets()
    poses = {names[0]: clap_pose(meets_a, k.seconds, seed=seed, jitter_px=jitter_px),
             names[1]: clap_pose(meets_b, k.seconds, seed=seed + 1, jitter_px=jitter_px)}

    def fn(path: str, start_s: float = 0.0, end_s: float | None = None) -> dict:
        name = Path(path).name
        p = poses[name]
        m = (p["t"] >= start_s) & (p["t"] < (end_s if end_s is not None else np.inf))
        late = second_late_s if name == names[1] else 0.0
        return {"fps": p["fps"], "t": p["t"][m] + late, "img": p["img"][m]}

    return fn
