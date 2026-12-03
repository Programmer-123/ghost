"""Exploratory: how far from the phone a sharp sound was made, timed by the watch's and the phone's microphones.

EXPLORATORY, NOT A CLAIM. Nothing in this module saves a file: not docs/showcase/results.json, not anything
else. (One thing is written and deleted at once: a temporary copy of a compressed sound file that sits inside a
.zip, see "Decoding" below.) The coach never reads it. scripts/mic_bench.py prints what it measures, and
docs/showcase/MIC_BENCH.md is the runbook.

The idea. A clap (later a racket impact) made at the wrist reaches the watch's microphone almost at once and
reaches the phone's microphone after travelling to it at about 343 m/s, so 34 cm for every millisecond. Once the
two clocks are tied, the gap between the two onsets says how far from the phone the sound was made.

The maths (exactly this). For clap i heard by both microphones,

    gap_i = t_phone_i - t_watch_i                 each onset on its own file's clock (acoustic/onsets.py)
    gap   = (d - w) / c + b + r * t               the model, t on the phone clip's clock

d is the phone-to-clap distance, w the watch-to-clap distance (the same at every mark, so it cancels), c the speed
of sound, b the unknown offset between the two clocks and r their relative drift. The claps at the tie distance
(default 1 m, the first and last groups of the bench) tie the clocks: a straight line through the two group means
(mean time, mean gap) gives b and r. With more than two tie groups it is the least-squares line through their
means, weighted by their standard errors; with only one, the line is a constant and drift is NOT corrected (the
report says so, and how far each 10 ppm of drift would move each mark). Then for every other group k

    d_k = d_tie + c * (mean gap_k - tie line at that group's mean time)

with c = 331.3 * sqrt(1 + T / 273.15) m/s (acoustic/geometry.py sound_speed), T from --temp-c (20 C when not
given). The standard error of d_k adds the group's own standard error and the tie line's uncertainty at that time.
The tie's own numbers (each tie group's standard error, the drift and its standard error) are reported too.

The pass rule, fixed before any data: with the 1 m claps as the clock tie, the mean of the claps at each of 2, 3
and 4 m lands within 10 cm of the tape (judged on the printed value, to 0.1 cm), AND the wrist motion has no gaps
while the microphone records. A gap is the repo's own definition (wrist/load.py find_gaps: no samples for more
than 0.1 s and more than 5 sample steps). Missing motion at either end of the microphone's span counts as a gap
too, by the same definition, and is listed separately so it can be told apart from a dropout.

The watch's sound against its motion. Every clap is also a knock in the wrist accelerometer (sync/watch.py). The
claps' watch-sound onsets, less the sound's travel from the hands to the watch (w / c, ASSUMED 0.10 m), are lined
up with the knocks by sync/clocks.py fit_clocks (offset and drift, outliers listed): this answers "can this
export's sound be lined up closely with its motion samples?". The fitted offset also maps the sound file's span
onto the motion clock, which is the span the gap check looks at. When that fit fails, the loudness CSV's span is
used if there is one, else the whole motion recording, and the report says which.

--hits mode, for a court recording made as "claps, N forehands, claps": the clap runs at each end (made at the
hitting spot, --distance-m from the phone) tie the clocks the same way, then for each racket sound (labelled by
acoustic/events.py label_events) heard by both microphones

    d = d_clap + c * (gap_hit - tie line) + (w_hit - w_clap)

with w_hit the watch-to-strings distance (ASSUMED 0.55 m) and w_clap the watch-to-hands distance (ASSUMED 0.10 m).
Each racket sound is paired with the nearest watch onset under the tie (within 15 ms, about 5 m); every racket
sound skipped is listed with the reason.

What is known about Sensor Logger's watch audio (looked up 3 Dec 2026).
CONFIRMED:
- Version 1.61 (13 Jul) introduced audio recording on the watch, in standalone (Watch Only) and combined
  Phone + Watch recording. It "logs audio file and dBFS, like the already existing Microphone sensor on the
  phone"; in combined mode the loudness is streamed live and the audio file is only transferred after the
  recording ends. Version 1.68 (7 Oct) fixed a bug where the watch's audio file could be corrupted, and added
  "high frequency wrist motion data". Source: the app's App Store version history,
  https://apps.apple.com/gb/app/sensor-logger/id1531582925 (and the /us/ page).
- The app lists "Audio (Microphone)" and "Loudness (Microphone)" as measurements, and exports "Zipped CSV, JSON,
  Excel, KML & SQLite". Source: the same App Store page.
- A phone recording's zipped CSV export holds Microphone.csv beside the CSVs and Microphone.mp4 (the audio, when
  recorded). Source: a third-party viewer for Sensor Logger exports,
  https://github.com/CaptureProjectAdmin/CaptureDataVisualizer (README). Not from the app's author, and for the
  phone, not the watch.
ASSUMED (nobody has seen a watch export with audio yet):
- The watch's audio file's name, container and sample rate. It is found by extension (m4a, wav, caf, mp4, aac,
  mp3) anywhere in the export folder or .zip, skipping names with "camera" or "video"; with several, a name with
  "watch" wins, then one with microphone/mic/audio/sound; a tie is refused, never guessed. --watch-audio PATH
  overrides it.
- The loudness CSV (Microphone.csv with a dBFS column, by analogy with the phone) is optional and only reported.
- Where the audio file's time zero sits on the motion clock. It is never assumed: the claps measure it.
- Nothing about the watch audio's clock is assumed for the distances: the tie measures offset and drift.

Decoding. The phone clip is read by acoustic/audio.py load_audio and must pass its real-time check. The watch's
sound is read by load_audio when it can (wav, m4a, mp4, aac, caf) without that check (the check is for slowed
phone renders, and refuses rates under 16 kHz); otherwise this module decodes it with ffmpeg at its own rate. A
.wav inside a .zip is decoded in memory. A compressed file inside a .zip goes to a temporary copy in the system's
temporary folder for ffmpeg (which must seek in an .m4a) and is deleted at once; --watch-audio with an unzipped
copy avoids even that. Rates under 8 kHz are refused (too coarse to time a clap); under 16 kHz the report says
the timing is coarser. The report prints the watch file's codec and bit rate (the bit rate ffprobe reads from the
file, which can differ from what the encoder was asked for), because compression matters. Measured on made-up
claps, six recordings each, the watch's copy encoded with ffmpeg's AAC encoder (the watch's own encoder was not
tested); "off" is the worst of the 2, 3 and 4 m marks, and the uncompressed copies were within 2.1 cm:
    128 kb/s at 44.1 kHz    all six within 4.1 cm
     64 kb/s at 44.1 kHz    all six more than 10 cm off (23 to 59 cm)
     32 kb/s at 44.1 kHz    five of six more than 10 cm off (8 to 18 cm)
     85 kb/s at 22.05 kHz   two of six far off (73 and 82 cm), the other four within 1.8 cm
     67 kb/s at 22.05 kHz   all six within 7.1 cm
     32 kb/s at 22.05 kHz   all six far off (62 to 137 cm)
The likely cause is the encoder's pre-echo (noise it spreads just before a sharp sound), which the onset detector
takes for the clap's start. So with a compressed watch file, a mark that is far off with a large per-clap spread
points there first, and the report adds a note under the watch's line and beside a FAIL.

Measured on made-up claps, not assumed: the onset detector times a quieter sound slightly later (about 0.03 ms
for 12 dB quieter), so a 4 m clap, quieter at the phone than a 1 m one, reads about 1 cm long.
"""

from __future__ import annotations

import io
import json
import math
import re
import shutil
import subprocess
import tempfile
import wave
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import theilslopes

from acoustic.audio import VIDEO_SUFFIXES, Audio, SlowedAudioError, assert_real_time, audio_track, load_audio
from acoustic.events import RACKET_MIN_SCORE_DB, label_events
from acoustic.geometry import sound_speed
from acoustic.onsets import onsets
from acoustic.slowed import MIN_IMPACTS, SLOWED_THRESHOLD_DB, impact_high_vs_mid_db
from sync.clocks import ClockFit, SyncFitError, coarse_offset, fit_clocks, pair_events
from sync.watch import watch_events
from wrist.load import GAP_MIN_S, GAP_SAMPLES, LoadError, Recording, load_recording
from wrist.watch_export import is_sensor_export, metadata, raw_streams, read_table, start_unix_s

HEADER = "EXPLORATORY, not a claim. Nothing is saved: not docs/showcase/results.json, not any file."
DEFAULT_TEMP_C = 20.0
DEFAULT_MARKS = (1.0, 2.0, 3.0, 4.0, 1.0)
DEFAULT_CLAPS = 5
DEFAULT_TIE_M = 1.0
PASS_TOL_CM = 10.0
W_HANDS_M = 0.10  # watch to clapping hands (ASSUMED)
W_STRINGS_M = 0.55  # watch to the racket's strings at contact (ASSUMED)

MIN_SCORE_DB = RACKET_MIN_SCORE_DB  # a "strong sharp onset" in acoustic/events.py
COARSE_TOL_S = 0.025  # first match of the two files' sounds (sync/clocks.py coarse_offset)
PAIR_TOL_S = 0.030  # pairing under that first offset
REPAIR_TOL_S = 0.020  # pairing again under a straight line through the first pairs
GROUP_GAP_S = 1.5  # a pause longer than this between claps starts a new group
OUTLIER_K = 4.0  # inside a group, a gap further than max(K x MAD, floor) from the median is left out (and listed)
OUTLIER_FLOOR_S = 0.001
HIT_TOL_S = 0.015  # --hits: a racket sound pairs with a watch onset this close to where the tie puts it
MIN_WATCH_RATE_HZ = 8000
FULL_WATCH_RATE_HZ = 16000
AUDIO_SUFFIXES = (".m4a", ".wav", ".caf", ".mp4", ".aac", ".mp3")
SOUND_WORDS = ("microphone", "mic", "audio", "sound", "loudness")
VIDEO_WORDS = ("camera", "video")
CLIP_SUFFIXES = (".mov", ".mp4", ".m4v", ".wav")
WATCH_FILE_WORDS = ("microphone", "watch", "audio")
HEIGHT_EXAMPLE_M = 0.30  # hands this much above or below the phone's microphone, for the assumption line
UNCOMPRESSED = ("pcm", "wav", "alac", "flac")  # codec names that keep every sample as it was recorded
TABLE_HEAD = ("mark", "measured", "error", "per-clap spread", "standard error (tie part)")
TABLE_WIDTHS = (7, 11, 10, 18, 28)


class MicBenchError(ValueError):
    """The bench could not be measured. The message says why in plain words; details go into --json."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details or {}


class NoBenchFiles(MicBenchError):
    """The bench folder does not hold the recordings."""


def _r(x: float | None, nd: int) -> float | None:
    if x is None or not math.isfinite(float(x)):
        return None
    return round(float(x), nd)


def _key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", Path(name).stem.lower())


# ---------------------------------------------------------------- reading the files (nothing is saved)


def _members(export: Path) -> list[str]:
    """Every file in an export folder or .zip (relative names), without macOS's AppleDouble copies."""
    if export.is_dir():
        names = [str(p.relative_to(export)) for p in sorted(export.rglob("*")) if p.is_file()]
    elif export.is_file() and export.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(export) as z:
                names = [n for n in z.namelist() if not n.endswith("/")]
        except zipfile.BadZipFile as exc:
            raise MicBenchError(f"{export.name}: not a readable .zip ({exc})") from exc
    else:
        raise MicBenchError(f"{export}: expected the watch's Sensor Logger export (a folder or a .zip)")
    return [n for n in names if not Path(n).name.startswith("._") and "__MACOSX" not in Path(n).parts]


def _pick(names: list[str], what: str, export: Path) -> str:
    """One name: a lone one, else the only one naming the watch, else the only one naming a sound. Never a guess."""
    if len(names) == 1:
        return names[0]

    def score(n: str) -> int:
        k = _key(n)
        return (2 if "watch" in k else 0) + (1 if any(s in k for s in SOUND_WORDS) else 0)

    best = max(score(n) for n in names)
    top = [n for n in names if score(n) == best]
    if len(top) == 1:
        return top[0]
    raise MicBenchError(f"{export.name} holds {len(names)} {what} ({', '.join(names)}) and nothing in their names says "
                        "which is the watch's. Pass --watch-audio with the right one.",
                        {"candidates": names})


def find_watch_audio(export: Path) -> str:
    """The watch's sound file inside the export, found by extension (see the module notes for the rule)."""
    names = [n for n in _members(export) if Path(n).suffix.lower() in AUDIO_SUFFIXES
             and not any(v in _key(n) for v in VIDEO_WORDS)]
    if not names:
        raise MicBenchError(f"No sound file ({', '.join(s[1:] for s in AUDIO_SUFFIXES)}) in {export.name}. Was "
                            "Microphone on in Sensor Logger on the watch? If the sound file is somewhere else, pass "
                            "--watch-audio PATH.")
    return _pick(names, "sound files", export)


def _wav_from_bytes(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data)) as w:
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
        v = b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int32) << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float64) / float(1 << 23)
    else:
        raise ValueError(f"unsupported WAV sample width {width} bytes")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, rate


def _ffmpeg_decode(path: Path) -> tuple[np.ndarray, int]:
    """Mono float samples at the file's own rate, decoded by ffmpeg (the first sound track it can decode)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed. On a Mac: brew install ffmpeg")
    index, rate, _ = audio_track(path)
    try:
        proc = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", f"0:a:{index}", "-ac", "1",
                               "-ar", str(rate), "-f", "f32le", "-acodec", "pcm_f32le", "-"],
                              capture_output=True, check=True, timeout=600)
    except subprocess.CalledProcessError as exc:
        last = (exc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise ValueError(f"ffmpeg can't decode it ({last[-1] if last else 'no message'})") from exc
    return np.frombuffer(proc.stdout, np.float32).astype(np.float64), rate


def codec_of(path: Path) -> str:
    """The sound's codec and bit rate as ffprobe reports them ("aac, 64 kb/s"); "" when ffprobe can't tell."""
    if shutil.which("ffprobe") is None:
        return ""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                              "stream=codec_name,bit_rate", "-of", "json", str(path)],
                             capture_output=True, text=True, timeout=60, check=True).stdout
        st = (json.loads(out).get("streams") or [{}])[0]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return ""
    name, rate = st.get("codec_name") or "unknown codec", str(st.get("bit_rate") or "")
    return f"{name}, {int(rate) // 1000} kb/s" if rate.isdigit() else name


def compression_note(codec: str) -> str | None:
    """What the report says when the watch's sound file is compressed; None when it is uncompressed or lossless,
    or the codec is not known (see the module notes on decoding for what was measured)."""
    name = (codec or "").split(",")[0].strip().lower()
    if not name or name.startswith("unknown") or name.startswith(UNCOMPRESSED):
        return None
    return (f"the watch's sound is compressed ({codec}). On made-up claps, AAC compression alone put a mark more than "
            "10 cm off in most recordings under 128 kb/s, and stayed within about 4 cm at 128 kb/s. So a mark that "
            "is far off with a large per-clap spread may be the compression, not the idea")


def _decode_path(path: Path) -> tuple[Audio, str]:
    errors: list[str] = []
    suffix = path.suffix.lower()
    if suffix == ".wav" or suffix in VIDEO_SUFFIXES:
        try:
            return load_audio(path, check_slowed=False), "read like the phone's sound"
        except (ValueError, RuntimeError, wave.Error, EOFError) as exc:
            errors.append(str(exc))
    try:
        x, rate = _ffmpeg_decode(path)
        return Audio(samples=x, rate=rate, source=str(path), original_rate=rate), "decoded with ffmpeg"
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        errors.append(str(exc))
    raise MicBenchError(f"{path.name}: the watch's sound can't be decoded ({'; '.join(errors)}). Sensor Logger 1.68 "
                        "fixed a bug that could corrupt the watch's audio file: update the app and record again.")


def _decode_zip_member(export: Path, name: str) -> tuple[Audio, str, str]:
    with zipfile.ZipFile(export) as z:
        data = z.read(name)
    label = f"{export.name}/{name}"
    if Path(name).suffix.lower() == ".wav":
        try:
            x, rate = _wav_from_bytes(data)
            return (Audio(samples=x, rate=rate, source=label, original_rate=rate), "read from the .zip in memory",
                    "wav (uncompressed)")
        except (wave.Error, EOFError, ValueError):
            pass  # a WAV the wave module can't read (32-bit float, say): ffmpeg below
    with tempfile.TemporaryDirectory(prefix="micbench-") as tmp:
        copy = Path(tmp) / Path(name).name
        copy.write_bytes(data)
        audio, how = _decode_path(copy)
        codec = codec_of(copy)
    return (Audio(samples=audio.samples, rate=audio.rate, source=label, original_rate=audio.rate),
            f"{how} from a temporary copy (deleted)", codec)


def load_watch_audio(export: Path | None, override: Path | None = None) -> tuple[Audio, dict[str, Any]]:
    """The watch's sound: --watch-audio when given, else the sound file found in the export."""
    if override is not None:
        path = Path(override)
        if not path.is_file():
            raise MicBenchError(f"--watch-audio {path}: no such file")
        audio, how = _decode_path(path)
        codec = codec_of(path)
        info: dict[str, Any] = {"file": str(path), "found_by": "--watch-audio"}
    elif export is None:
        raise MicBenchError("No watch export and no --watch-audio: nothing to read the watch's sound from")
    else:
        name = find_watch_audio(export)
        if export.is_dir():
            audio, how = _decode_path(export / name)
            codec = codec_of(export / name)
        else:
            audio, how, codec = _decode_zip_member(export, name)
        info = {"file": name, "found_by": f"by extension in {export.name}"}
    info["codec"] = codec or "unknown"
    info["compression_note"] = compression_note(info["codec"])
    if audio.samples.size == 0:
        raise MicBenchError(f"{info['file']}: the watch's sound file is empty")
    if audio.rate < MIN_WATCH_RATE_HZ:
        raise MicBenchError(f"{info['file']}: the watch's sound is sampled at {audio.rate} Hz, too coarse to time a "
                            f"clap's onset (need at least {MIN_WATCH_RATE_HZ} Hz)")
    info.update({"rate_hz": audio.rate, "duration_s": _r(audio.duration_s, 2), "decoded": how,
                 "coarse_timing": audio.rate < FULL_WATCH_RATE_HZ})
    return audio, info


def load_phone(clip: Path) -> tuple[Audio, dict[str, Any]]:
    """The phone's sound (acoustic/audio.py), refused when it is a slowed-down render."""
    try:
        audio = load_audio(clip, check_slowed=False)
    except FileNotFoundError as exc:
        raise MicBenchError(f"{clip}: no such file") from exc
    except (ValueError, RuntimeError, wave.Error, EOFError) as exc:
        raise MicBenchError(f"{clip.name}: the phone's sound can't be read ({exc})") from exc
    try:
        ratio_db, n_sharp = impact_high_vs_mid_db(audio)
        if n_sharp < MIN_IMPACTS:
            raise MicBenchError(f"Too few claps: {clip.name} has only {n_sharp} sharp sounds (at least {MIN_IMPACTS} "
                                "are needed, also to check that its sound is real time)")
        if not ratio_db >= SLOWED_THRESHOLD_DB:
            assert_real_time(audio)  # the repo's own refusal and message for a slowed-down render
    except SlowedAudioError as exc:
        raise MicBenchError(str(exc)) from exc
    return audio, {"file": str(clip), "rate_hz": audio.rate, "duration_s": _r(audio.duration_s, 2)}


def find_loudness(export: Path | None) -> dict[str, Any] | None:
    """The optional loudness CSV (like the phone's Microphone.csv with dBFS): what it holds and the span it covers."""
    if export is None:
        return None
    names = [n for n in _members(export) if n.lower().endswith(".csv") and any(s in _key(n) for s in SOUND_WORDS)]
    if not names:
        return None
    try:
        name = _pick(names, "loudness CSVs", export)
    except MicBenchError:
        return {"file": None, "note": f"several loudness CSVs ({', '.join(names)}); none used"}
    try:
        tb = read_table(export, Path(name).name)
    except (LoadError, ValueError, OSError) as exc:
        return {"file": name, "note": f"can't be read: {exc}"}
    t = np.asarray(tb.t, float)
    note = ""
    if not tb.relative:  # Unix time only: put it on the export's clock when its zero is known
        zero = start_unix_s(export)
        if zero is None:
            return {"file": tb.name, "columns": tb.header, "rows": int(t.size),
                    "note": "only Unix times, and the export's zero is unknown: its span is not used"}
        t = t - zero
        note = "Unix times put on the export's clock"
    level = [h for h in tb.header if "db" in h.lower() or "loud" in h.lower()]
    step = float(np.median(np.diff(t))) if t.size > 1 else float("nan")
    out: dict[str, Any] = {"file": tb.name, "columns": tb.header, "rows": int(t.size),
                           "rate_hz": _r(1.0 / step, 1) if step > 0 else None,
                           "span_s": [_r(t.min(), 3), _r(t.max(), 3)], "level_column": level[0] if level else None}
    if level:
        k = re.sub(r"[^a-z0-9]", "", level[0].lower())
        v = next((vals for key, vals in tb.cols.items() if re.sub(r"[^a-z0-9]", "", key) == k), None)
        if v is not None and v.size:
            out["level_range"] = [_r(float(np.nanmin(v)), 1), _r(float(np.nanmax(v)), 1)]
    if note:
        out["note"] = note
    return out


def load_motion(export: Path | None) -> tuple[Recording | None, np.ndarray | None, str]:
    """The wrist motion (wrist/load.py) and its raw sample times; (None, None, why) when there is none."""
    if export is None:
        return None, None, "no watch export given (only --watch-audio), so no wrist motion"
    try:
        rec = load_recording(export)
    except (LoadError, OSError, ValueError, zipfile.BadZipFile) as exc:
        return None, None, f"no wrist motion read from the export: {exc}"
    if rec.device != "watch":
        return None, None, "the export's motion is a phone's own sensors, not the wrist"
    try:
        _, streams = raw_streams(export, device="watch")
        raw_t = np.sort(np.asarray(streams[0].t, float))
    except (LoadError, OSError, ValueError) as exc:
        return rec, None, f"raw sample times not read ({exc}); the resampled grid is used"
    return rec, raw_t, ""


def export_is_mock(export: Path | None, rec: Recording | None = None) -> bool:
    if rec is not None and rec.mock:
        return True
    if export is None:
        return False
    try:
        meta = metadata(export)
    except (LoadError, OSError, ValueError, zipfile.BadZipFile):
        return False
    return any((k.lower() == "mock" and v.lower() in ("1", "true", "yes")) or "synthetic" in v.lower()
               for k, v in meta.items())


def find_bench(folder: Path) -> tuple[Path, Path]:
    """The phone clip and the watch export in the bench folder; refuses rather than guesses when either is unclear."""
    if not folder.is_dir():
        raise NoBenchFiles(f"No bench folder at {folder}.")
    clips = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES
                   and not any(w in _key(p.name) for w in WATCH_FILE_WORDS))
    exports = sorted(p for p in folder.iterdir() if is_sensor_export(p))
    missing = [what for what, found in (("the phone's clip", clips), ("the watch export", exports)) if not found]
    if missing:
        raise NoBenchFiles(f"No bench recording yet: {' and '.join(missing)} not found in {folder}.")
    for what, found in (("phone clips", clips), ("watch exports", exports)):
        if len(found) > 1:
            raise MicBenchError(f"{folder} holds {len(found)} {what} ({', '.join(p.name for p in found)}). Keep one, "
                                "or pass the clip and the export on the command line.")
    return clips[0], exports[0]


# ---------------------------------------------------------------- the maths (pure functions)


def strong_onsets(audio: Audio, min_score_db: float = MIN_SCORE_DB) -> np.ndarray:
    """Times (s, the file's own clock) of the sharp sounds acoustic/onsets.py finds with a strong step up."""
    return np.array(sorted(o.t for o in onsets(audio) if o.score_db >= min_score_db), float)


def match_sounds(phone_t: np.ndarray, watch_t: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pairs of the same sound on the two clocks: (phone times, watch times, how the first match went).

    The two files start at unknown times, so the offset is found by sliding one list against the other
    (sync/clocks.py coarse_offset, whole recording), then each phone sound is paired with the nearest watch sound
    within 30 ms, then again within 20 ms of a straight line through those first pairs.
    """
    p = np.sort(np.asarray(phone_t, float))
    w = np.sort(np.asarray(watch_t, float))
    try:
        coarse = coarse_offset(p, w, guess=0.0, window=None, tol=COARSE_TOL_S)
    except SyncFitError as exc:
        raise MicBenchError(f"Too few claps: {exc}") from exc
    pairs = pair_events(p, w, None, coarse["offset_s"], PAIR_TOL_S)
    if len(pairs) >= 4:
        x = p[[i for i, _, _ in pairs]]
        y = w[[j for _, j, _ in pairs]]
        slope, intercept, _, _ = theilslopes(y, x)
        line = ClockFit(offset_s=float(intercept), drift_ppm=(float(slope) - 1.0) * 1e6, drift_fitted=True,
                        x_mean=0.0, sxx=0.0, sigma_s=0.0, n=0)
        pairs = pair_events(p, w, line, 0.0, REPAIR_TOL_S)
    i = np.array([a for a, _, _ in pairs], int)
    j = np.array([b for _, b, _ in pairs], int)
    return p[i], w[j], {"watch_minus_phone_s": _r(coarse["offset_s"], 4), "lined_up": int(coarse["count"]),
                        "runner_up": int(coarse["runner_up_count"])}


def split_runs(t: np.ndarray, gap_s: float = GROUP_GAP_S) -> list[np.ndarray]:
    """Index arrays of runs in sorted times t: a pause longer than gap_s starts a new run."""
    t = np.asarray(t, float)
    if t.size == 0:
        return []
    return np.split(np.arange(t.size), np.flatnonzero(np.diff(t) > gap_s) + 1)


def keep_mask(gaps: np.ndarray) -> np.ndarray:
    """False for a gap further than max(4 x MAD, 1 ms) from its group's median (a stray sound, not a clap)."""
    gaps = np.asarray(gaps, float)
    if gaps.size < 3:
        return np.ones(gaps.size, bool)
    med = float(np.median(gaps))
    mad = 1.4826 * float(np.median(np.abs(gaps - med)))
    return np.abs(gaps - med) <= max(OUTLIER_K * mad, OUTLIER_FLOOR_S)


@dataclass
class Group:
    """One run of claps heard by both microphones."""

    phone_t: np.ndarray  # onsets on the phone clip's clock, s
    watch_t: np.ndarray  # the same claps' onsets on the watch sound's clock, s
    quant_s: float  # the two files' combined sample quantisation, s (floor for the spread)
    keep: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    mark_m: float | None = None
    tie: bool = False

    def __post_init__(self) -> None:
        if self.keep.size != self.phone_t.size:
            self.keep = keep_mask(self.gaps_all)

    @property
    def gaps_all(self) -> np.ndarray:
        return self.phone_t - self.watch_t

    @property
    def gaps(self) -> np.ndarray:
        return self.gaps_all[self.keep]

    @property
    def t(self) -> np.ndarray:
        return self.phone_t[self.keep]

    @property
    def n(self) -> int:
        return int(self.keep.sum())

    @property
    def t_mean(self) -> float:
        return float(self.t.mean())

    @property
    def gap_mean(self) -> float:
        return float(self.gaps.mean())

    @property
    def gap_sd(self) -> float:
        return float(self.gaps.std(ddof=1)) if self.n > 1 else 0.0

    @property
    def gap_se(self) -> float:
        return max(self.gap_sd, self.quant_s) / math.sqrt(max(1, self.n))

    def dropped(self) -> list[dict[str, float | None]]:
        med = float(np.median(self.gaps_all))
        return [{"phone_s": _r(t, 4), "off_by_ms": _r(1000 * (g - med), 3)}
                for t, g, k in zip(self.phone_t, self.gaps_all, self.keep) if not k]


@dataclass(frozen=True)
class Tie:
    """The tie line: gap = a + r * (t - t_ref) on the phone clip's clock, with its covariance."""

    t_ref: float
    a: float
    r: float
    cov: np.ndarray  # 2 x 2 covariance of (a, r)
    drift_corrected: bool
    n_groups: int
    scatter_s: float | None = None  # rms of the tie groups' means about the line (3 or more tie groups)

    def at(self, t: float | np.ndarray) -> float | np.ndarray:
        return self.a + self.r * (np.asarray(t, float) - self.t_ref)

    def var_at(self, t: float) -> float:
        x = np.array([1.0, t - self.t_ref])
        return float(x @ self.cov @ x)

    @property
    def drift_se(self) -> float:
        return float(math.sqrt(self.cov[1, 1])) if self.drift_corrected else float("nan")


def fit_tie(groups: list[Group]) -> Tie:
    """The straight line through the tie groups' means (weighted least squares); a constant for one group."""
    if not groups:
        raise MicBenchError("No tie group: no clap group at the tie distance")
    t = np.array([g.t_mean for g in groups])
    y = np.array([g.gap_mean for g in groups])
    se = np.array([g.gap_se for g in groups])
    if len(groups) == 1:
        return Tie(t_ref=float(t[0]), a=float(y[0]), r=0.0, cov=np.array([[se[0] ** 2, 0.0], [0.0, 0.0]]),
                   drift_corrected=False, n_groups=1)
    t_ref = float(t.mean())
    x = np.column_stack([np.ones_like(t), t - t_ref])
    wts = 1.0 / se**2
    cov = np.linalg.inv(x.T @ (wts[:, None] * x))
    a, r = cov @ x.T @ (wts * y)
    scatter = None
    if len(groups) > 2:
        scatter = float(np.sqrt(np.mean((y - (a + r * (t - t_ref))) ** 2)))
    return Tie(t_ref=t_ref, a=float(a), r=float(r), cov=cov, drift_corrected=True, n_groups=len(groups),
               scatter_s=scatter)


def distances(group: Group, tie: Tie, tie_m: float, c: float) -> np.ndarray:
    """d_i = d_tie + c * (gap_i - tie line at t_i) for each clap kept in the group (m)."""
    return tie_m + c * (group.gaps - tie.at(group.t))


def _groups_text(found: list[np.ndarray], p: np.ndarray, min_size: int) -> tuple[str, list[dict[str, Any]]]:
    rows = [{"claps": int(ix.size), "start_s": _r(p[ix[0]], 2), "counted": bool(ix.size >= min_size)} for ix in found]
    real = [r for r in rows if r["counted"]]
    stray = [r for r in rows if not r["counted"]]
    text = "; ".join(f"group {k + 1}: {r['claps']} claps from {r['start_s']:.2f} s" for k, r in enumerate(real))
    if stray:
        text += ("; not counted (fewer than " + str(min_size) + " claps): "
                 + ", ".join(f"{r['claps']} at {r['start_s']:.2f} s" for r in stray))
    return text or "none", rows


def _watch_clock_words(r: float) -> str:
    fast = -r * 1e6  # gap = t_phone - t_watch falls when the watch's clock gains
    return (f"the watch's sound clock {'gains' if fast >= 0 else 'loses'} {abs(fast):.1f} microseconds a second "
            "on the phone's")


def _motion_check(motion: Recording, raw_t: np.ndarray | None, span: tuple[float, float],
                  to_phone: Any = None) -> dict[str, Any]:
    """Gaps in the wrist motion inside the microphone's span (export clock), by wrist/load.py's own definition."""
    a, b = span
    t = raw_t if raw_t is not None and raw_t.size > 2 else motion.t
    step = float(np.median(np.diff(t)))
    limit = max(GAP_MIN_S, GAP_SAMPLES * step)

    def where(x: float) -> float | None:
        return None if to_phone is None else _r(to_phone(x), 2)

    gaps = [{"start_s": _r(g0, 3), "end_s": _r(g1, 3), "length_s": _r(g1 - g0, 3), "phone_s": where(g0)}
            for g0, g1 in motion.gaps if g0 < b and g1 > a]
    inside = t[(t >= a) & (t <= b)]
    edges = np.concatenate([[max(a, float(t.min()))], inside, [min(b, float(t.max()))]])
    largest = float(np.max(np.diff(edges))) if edges.size > 1 else float("nan")
    late = float(t.min()) - a
    early = b - float(t.max())
    ends = []
    if late > limit:
        ends.append({"where": "start", "length_s": _r(late, 3)})
    if early > limit:
        ends.append({"where": "end", "length_s": _r(early, 3)})
    return {"rate_hz": _r(1.0 / step, 1), "median_step_s": _r(step, 4), "gap_limit_s": _r(limit, 3),
            "gaps": gaps, "missing_ends": ends, "largest_step_s": _r(largest, 3),
            "ok": not gaps and not ends}


def sound_to_motion(groups: list[Group], motion: Recording, c: float, w_hands_m: float = W_HANDS_M) -> dict[str, Any]:
    """Line up the claps' watch-sound onsets with the wrist knocks (sync/clocks.py fit_clocks).

    Gives the offset, its spread across claps and its trend over the recording."""
    audio_t = np.concatenate([g.watch_t[g.keep] for g in groups]) - w_hands_m / c
    knocks = np.array([e.t for e in watch_events(motion)], float)
    if knocks.size < 3:
        return {"ok": False, "why": f"only {knocks.size} knocks in the wrist accelerometer"}
    try:
        res = fit_clocks(audio_t, knocks, window=None, fit_drift=audio_t.size >= 4)
    except SyncFitError as exc:
        return {"ok": False, "why": str(exc)}
    f = res["fit"]
    raw = f.watch_s - f.phone_s
    resid = f.residuals_s()
    by_group = []
    for g in groups:
        lo, hi = float(g.watch_t.min()) - 0.5, float(g.watch_t.max()) + 0.5
        sel = (f.phone_s + w_hands_m / c >= lo) & (f.phone_s + w_hands_m / c <= hi)
        by_group.append(_r(1000 * float(resid[sel].mean()), 2) if sel.any() else None)
    span = float(np.ptp(f.phone_s)) if f.n > 1 else 0.0
    return {
        "ok": True,
        "fit": f,
        "claps_matched": int(f.n),
        "claps_tried": int(audio_t.size),
        "knocks": int(knocks.size),
        "offset_at_sound_zero_s": _r(f.offset_s, 4),
        "offset_mid_s": _r(f.offset_mid_s, 4),
        "offset_mid_unc_ms": _r(1000 * f.offset_mid_unc_s, 2),
        "spread_ms": _r(1000 * float(raw.std(ddof=1)) if raw.size > 1 else 0.0, 2),
        "about_trend_rms_ms": _r(res["rms_ms"], 2),
        "worst_ms": _r(res["worst_ms"], 2),
        "drift_ppm": _r(f.drift_ppm, 1),
        "drift_unc_ppm": _r(f.drift_unc_ppm, 1),
        "drift_fitted": bool(f.drift_fitted),
        "change_over_claps_ms": _r(f.drift_ppm * 1e-6 * span * 1000, 2),
        "by_group_ms": by_group,
        "left_out": res["dropped"],
        "sample_step_ms": _r(1000.0 / motion.rate_hz, 1),
        "hands_to_watch_m": w_hands_m,
    }


def measure_bench(phone: Audio, watch: Audio, marks: list[float] | tuple[float, ...] = DEFAULT_MARKS, *,
                  claps: int = DEFAULT_CLAPS, tie_m: float = DEFAULT_TIE_M, temp_c: float | None = None,
                  group_gap_s: float = GROUP_GAP_S, w_hands_m: float = W_HANDS_M, motion: Recording | None = None,
                  motion_raw_t: np.ndarray | None = None, motion_note: str = "",
                  loudness: dict[str, Any] | None = None) -> dict[str, Any]:
    """The bench: distances at each mark, PASS or FAIL, the watch's sound against its motion, and motion gaps."""
    marks = [float(m) for m in marks]
    if not marks or any(m <= 0 for m in marks):
        raise MicBenchError("--marks must be distances in metres, larger than 0")
    is_tie = [math.isclose(m, tie_m, abs_tol=1e-9) for m in marks]
    if not any(is_tie):
        raise MicBenchError(f"--tie-m {tie_m:g} is not one of the marks ({', '.join(f'{m:g}' for m in marks)})")
    if all(is_tie):
        raise MicBenchError("Every mark is the tie distance: nothing to measure")
    temp = DEFAULT_TEMP_C if temp_c is None else float(temp_c)
    c = sound_speed(temp)
    P = strong_onsets(phone)
    W = strong_onsets(watch)
    if P.size < 3 or W.size < 3:
        raise MicBenchError(f"Too few claps: the phone heard {P.size} sharp sounds and the watch {W.size} "
                            "(at least 3 each are needed)", {"phone_sharp_sounds": int(P.size),
                                                              "watch_sharp_sounds": int(W.size)})
    p, w, coarse = match_sounds(P, W)
    if p.size < 3:
        raise MicBenchError(f"Too few claps matched: only {p.size} sounds line up between the two microphones",
                            {"matched": int(p.size)})
    min_size = max(2, math.ceil(claps / 2))
    found = split_runs(p, group_gap_s)
    listing, rows = _groups_text(found, p, min_size)
    real = [ix for ix in found if ix.size >= min_size]
    if len(real) != len(marks):
        raise MicBenchError(f"Found {len(real)} clap groups, but --marks {','.join(f'{m:g}' for m in marks)} expects "
                            f"{len(marks)}. Times are on the phone clip's clock. {listing}. Nothing was guessed: "
                            "check the claps and the marks, or set --marks to what was done.",
                            {"groups": rows, "expected": len(marks)})
    quant = math.sqrt((1.0 / phone.rate**2 + 1.0 / watch.rate**2) / 12.0)
    groups = [Group(phone_t=p[ix], watch_t=w[ix], quant_s=quant, mark_m=m, tie=t)
              for ix, m, t in zip(real, marks, is_tie)]
    short = [k + 1 for k, g in enumerate(groups) if g.n < 2]
    if short:
        raise MicBenchError(f"Too few claps matched in group(s) {', '.join(map(str, short))}: fewer than 2 left")
    tie_groups = [g for g in groups if g.tie]
    tie = fit_tie(tie_groups)
    rel_temp = 1.0 / (2.0 * (273.15 + temp))  # dc/c per degree C
    rows_out = []
    for k, g in enumerate(groups):
        d = distances(g, tie, tie_m, c)
        mean = float(d.mean())
        tie_part = c * math.sqrt(tie.var_at(g.t_mean))
        se = c * g.gap_se if g.tie else c * math.sqrt(g.gap_se**2 + tie.var_at(g.t_mean))
        row: dict[str, Any] = {
            "group": k + 1, "mark_m": g.mark_m, "tie": g.tie, "start_s": _r(g.phone_t[0], 2),
            "t_mean_s": _r(g.t_mean, 2), "claps_heard": int(g.phone_t.size), "claps_used": g.n,
            "claps_expected": claps, "dropped": g.dropped(),
            "gap_mean_s": _r(g.gap_mean, 6), "gap_sd_ms": _r(1000 * g.gap_sd, 3), "gap_se_ms": _r(1000 * g.gap_se, 3),
            "distance_m": _r(mean, 3),
            "error_cm": None if g.tie else _r(100 * (mean - g.mark_m), 1),
            "spread_cm": _r(100 * float(d.std(ddof=1)) if d.size > 1 else 0.0, 1),
            "se_cm": _r(100 * se, 1),
            "tie_part_cm": None if g.tie else _r(100 * tie_part, 1),
            "temp_cm_per_c": None if g.tie else _r(100 * abs(mean - tie_m) * rel_temp, 2),
        }
        if not tie.drift_corrected and not g.tie:
            row["cm_per_10ppm_drift"] = _r(100 * c * 10e-6 * abs(g.t_mean - tie.t_ref), 1)
        rows_out.append(row)
    measured = [r for r in rows_out if not r["tie"]]
    far = [r for r in measured if abs(r["error_cm"]) > PASS_TOL_CM]
    result: dict[str, Any] = {
        "mode": "bench",
        "exploratory": True,
        "note": HEADER,
        "speed_of_sound_mps": _r(c, 2),
        "temp_c": temp,
        "temp_given": temp_c is not None,
        "marks_m": marks,
        "tie_m": tie_m,
        "claps_expected": claps,
        "matching": {"phone_sharp_sounds": int(P.size), "watch_sharp_sounds": int(W.size), "matched": int(p.size),
                     **coarse, "groups": rows, "group_gap_s": group_gap_s, "min_group_claps": min_size},
        "tie": {"groups": [r["group"] for r in rows_out if r["tie"]],
                "means": [{"group": r["group"], "t_s": r["t_mean_s"], "gap_mean_s": r["gap_mean_s"],
                           "gap_se_ms": r["gap_se_ms"], "se_cm": r["se_cm"]} for r in rows_out if r["tie"]],
                "drift_corrected": tie.drift_corrected,
                "drift_ppm": _r(tie.r * 1e6, 1) if tie.drift_corrected else None,
                "drift_se_ppm": _r(tie.drift_se * 1e6, 1) if tie.drift_corrected else None,
                "watch_clock_fast_ppm": _r(-tie.r * 1e6, 1) if tie.drift_corrected else None,
                "scatter_cm": _r(100 * c * tie.scatter_s, 1) if tie.scatter_s is not None else None},
        "marks": rows_out,
    }
    # The watch's sound against its motion, and the motion's gaps while the microphone records.
    stm: dict[str, Any] | None = None
    motion_out: dict[str, Any] = {"ok": False, "why": motion_note or "no wrist motion"}
    if motion is not None:
        stm = sound_to_motion(groups, motion, c, w_hands_m)
        to_phone = None
        if stm.get("ok"):
            f: ClockFit = stm.pop("fit")
            span = (float(f.to_watch(0.0)), float(f.to_watch(watch.duration_s)))
            basis = "the watch sound's length, put on the motion clock by the sound-to-motion offset"

            def to_phone(x: float, f: ClockFit = f) -> float:  # motion clock -> watch sound -> phone clip
                s = float(f.to_phone(x)) + w_hands_m / c
                return s + float(tie.at(s))
        elif loudness and loudness.get("span_s"):
            span = (float(loudness["span_s"][0]), float(loudness["span_s"][1]))
            basis = f"the loudness CSV's span ({loudness['file']})"
        else:
            span = (float(motion.t[0]), float(motion.t[-1]))
            basis = "the whole motion recording (the microphone's span could not be placed on the motion clock)"
        motion_out = _motion_check(motion, motion_raw_t, span, to_phone)
        motion_out.update({"mic_span_s": [_r(span[0], 3), _r(span[1], 3)], "span_basis": basis})
        if motion_note:
            motion_out["note"] = motion_note
    result["sound_to_motion"] = stm or {"ok": False, "why": motion_note or "no wrist motion"}
    result["motion"] = motion_out
    result["loudness"] = loudness
    why = [f"{r['mark_m']:g} m is {abs(r['error_cm']):.1f} cm from the tape" for r in far]
    if not motion_out["ok"]:
        if motion is None:
            why.append(motion_out["why"])
        else:
            n_gaps, n_ends = len(motion_out["gaps"]), len(motion_out["missing_ends"])
            if n_gaps:
                why.append(f"the wrist motion has {n_gaps} gap{'s' if n_gaps > 1 else ''} while the microphone records")
            if n_ends:
                why.append("the wrist motion is missing at the " + " and ".join(e["where"] for e in
                                                                               motion_out["missing_ends"])
                           + " of the microphone's span")
    result["rule"] = {"tolerance_cm": PASS_TOL_CM, "distances_ok": not far, "motion_ok": bool(motion_out["ok"]),
                      "pass": not far and bool(motion_out["ok"]), "why": why}
    result["assumptions"] = _assumptions(result, c, temp, tie_m, w_hands_m)
    return result


def _assumptions(result: dict[str, Any], c: float, temp: float, tie_m: float, w_hands_m: float) -> list[str]:
    measured = [r for r in result["marks"] if not r["tie"]]
    far = max(measured, key=lambda r: abs(r["mark_m"] - tie_m))
    h = HEIGHT_EXAMPLE_M

    def height_err(m: float) -> float:
        return 100 * ((math.hypot(m, h) - math.hypot(tie_m, h)) - (m - tie_m))

    hs = ", ".join(f"{r['mark_m']:g} m {height_err(r['mark_m']):+.1f} cm" for r in measured)
    out = [
        f"Speed of sound {c:.1f} m/s at {temp:g} C "
        f"({'given' if result['temp_given'] else 'ASSUMED: --temp-c not given'})."
        f" Each 1 C off moves the {far['mark_m']:g} m mark by {far['temp_cm_per_c']:.2f} cm.",
        f"The tie claps were exactly {tie_m:g} m from the phone's microphone. Any error there moves every mark by "
        "the same amount.",
        "The watch-to-hands distance was the same at every clap (same hands, same watch), so it cancels.",
        "Where the tape starts against the phone's microphone cancels too: the same offset at every mark.",
        f"Hands at the height of the phone's microphone. {h:g} m higher or lower would read: {hs}.",
        "The two clocks drift in a straight line between the first and last tie groups."
        if result["tie"]["drift_corrected"] else
        "Drift is NOT corrected (only one tie group): each mark's line says how much 10 ppm of drift would move it.",
        f"The sound reaches the watch {1000 * w_hands_m / c:.2f} ms after the clap ({w_hands_m:g} m, ASSUMED); only "
        "the sound-to-motion offset uses it.",
        "A constant delay inside the watch's sound file (an encoder's start-up padding) cancels in the tie, but is "
        "part of the sound-to-motion offset.",
    ]
    return out


def measure_hits(phone: Audio, watch: Audio, distance_m: float, *, temp_c: float | None = None,
                 w_strings_m: float = W_STRINGS_M, w_hands_m: float = W_HANDS_M,
                 group_gap_s: float = GROUP_GAP_S) -> dict[str, Any]:
    """--hits: tie the clocks with the clap runs at each end, then each racket sound's phone-to-contact distance."""
    if distance_m is None or distance_m <= 0:
        raise MicBenchError("--hits needs --distance-m: the phone to the hitting spot where you clapped, in metres")
    temp = DEFAULT_TEMP_C if temp_c is None else float(temp_c)
    c = sound_speed(temp)
    found = onsets(phone)
    events = label_events(found, audio=phone)
    labels = {lab: sum(e.label == lab for e in events) for lab in sorted({e.label for e in events})}
    clap_set = {e.t for e in events if e.label == "clap"}
    rackets = np.array(sorted(e.t for e in events if e.label == "racket"), float)
    if not clap_set:
        raise MicBenchError("No clap runs in the phone's sound (acoustic/events.py calls 3 to 8 evenly spaced sharp "
                            "sounds, 0.2 to 0.8 s apart, a clap run). Clap at the start and the end.",
                            {"labels": labels})
    P = np.array(sorted(o.t for o in found if o.score_db >= MIN_SCORE_DB), float)
    W = strong_onsets(watch)
    if W.size < 3:
        raise MicBenchError(f"Too few sharp sounds in the watch's sound: {W.size}")
    p, w, coarse = match_sounds(P, W)
    is_clap = np.array([x in clap_set for x in p], bool)
    cp, cw = p[is_clap], w[is_clap]
    runs = [ix for ix in split_runs(cp, group_gap_s) if ix.size >= 2]
    if not runs:
        raise MicBenchError(f"Too few claps matched: {int(is_clap.sum())} claps heard by both microphones, none in a "
                            "run of 2 or more", {"labels": labels})
    quant = math.sqrt((1.0 / phone.rate**2 + 1.0 / watch.rate**2) / 12.0)
    groups = [Group(phone_t=cp[ix], watch_t=cw[ix], quant_s=quant, mark_m=distance_m, tie=True) for ix in runs]
    tie = fit_tie(groups)
    extra = (w_strings_m - w_hands_m) / c  # a hit's watch onset comes this much later than the tie line says
    line = ClockFit(offset_s=-tie.a + tie.r * tie.t_ref + extra, drift_ppm=-tie.r * 1e6, drift_fitted=True,
                    x_mean=0.0, sxx=0.0, sigma_s=0.0, n=0)
    Wall = np.sort(W)
    pairs = pair_events(rackets, Wall, line, 0.0, HIT_TOL_S)
    paired = {i: j for i, j, _ in pairs}
    hits, skipped = [], []
    for i, t in enumerate(rackets):
        if i not in paired:
            near = Wall[np.argmin(np.abs(Wall - float(line.to_watch(t))))] if Wall.size else None
            off = None if near is None else 1000 * (near - float(line.to_watch(t)))
            skipped.append({"phone_s": _r(t, 3), "why": f"no watch sound within {1000 * HIT_TOL_S:.0f} ms of where the "
                            "tie puts it" + ("" if off is None else f" (nearest {off:+.1f} ms)")})
            continue
        gap = t - Wall[paired[i]]
        d = distance_m + c * (gap - float(tie.at(t))) + (w_strings_m - w_hands_m)
        hits.append({"phone_s": _r(t, 3), "distance_m": _r(d, 3), "tie_cm": _r(100 * c * math.sqrt(tie.var_at(t)), 1)})
    if not hits:
        raise MicBenchError(f"No racket sound heard by both microphones ({rackets.size} racket sounds on the phone, "
                            f"all skipped)", {"skipped": skipped, "labels": labels})
    dist = np.array([h["distance_m"] for h in hits], float)
    t_mean = float(np.mean([h["phone_s"] for h in hits]))
    sd = float(dist.std(ddof=1)) if dist.size > 1 else 0.0
    return {
        "mode": "hits",
        "exploratory": True,
        "note": HEADER,
        "speed_of_sound_mps": _r(c, 2),
        "temp_c": temp,
        "temp_given": temp_c is not None,
        "distance_m": distance_m,
        "watch_to_strings_m": w_strings_m,
        "watch_to_hands_m": w_hands_m,
        "phone_labels": labels,
        "matching": {"phone_sharp_sounds": int(P.size), "watch_sharp_sounds": int(W.size), "matched": int(p.size),
                     **coarse},
        "tie": {"runs": [{"claps": g.n, "start_s": _r(g.phone_t[0], 2), "gap_mean_s": _r(g.gap_mean, 6),
                          "gap_se_ms": _r(1000 * g.gap_se, 3)} for g in groups],
                "drift_corrected": tie.drift_corrected,
                "drift_ppm": _r(tie.r * 1e6, 1) if tie.drift_corrected else None,
                "drift_se_ppm": _r(tie.drift_se * 1e6, 1) if tie.drift_corrected else None},
        "hits": hits,
        "skipped": skipped,
        "mean_m": _r(float(dist.mean()), 3),
        "spread_cm": _r(100 * sd, 1),
        "se_cm": _r(100 * sd / math.sqrt(dist.size), 1),
        "tie_cm": _r(100 * c * math.sqrt(tie.var_at(t_mean)), 1),
        "n_hits": int(dist.size),
    }


# ---------------------------------------------------------------- whole runs from files, and the printed report


def _inputs(clip: Path, phone_info: dict[str, Any], export: Path | None, watch_info: dict[str, Any],
            mock: bool) -> dict[str, Any]:
    return {"phone": {**phone_info, "file": Path(phone_info["file"]).name},
            "watch_export": None if export is None else export.name, "watch_sound": watch_info, "mock": mock}


def run_bench(clip: Path, export: Path | None, *, watch_audio: Path | None = None,
              marks: list[float] | tuple[float, ...] = DEFAULT_MARKS, claps: int = DEFAULT_CLAPS,
              tie_m: float = DEFAULT_TIE_M, temp_c: float | None = None, group_gap_s: float = GROUP_GAP_S,
              w_hands_m: float = W_HANDS_M) -> dict[str, Any]:
    """Read the clip and the watch export (nothing is saved) and measure the bench."""
    phone, phone_info = load_phone(Path(clip))
    watch, watch_info = load_watch_audio(export, watch_audio)
    motion, raw_t, note = load_motion(export)
    loud = find_loudness(export)
    result = measure_bench(phone, watch, marks, claps=claps, tie_m=tie_m, temp_c=temp_c, group_gap_s=group_gap_s,
                           w_hands_m=w_hands_m, motion=motion, motion_raw_t=raw_t, motion_note=note, loudness=loud)
    result["inputs"] = _inputs(Path(clip), phone_info, export, watch_info, export_is_mock(export, motion))
    return result


def run_hits(clip: Path, export: Path | None, *, distance_m: float, watch_audio: Path | None = None,
             temp_c: float | None = None, w_strings_m: float = W_STRINGS_M, w_hands_m: float = W_HANDS_M,
             group_gap_s: float = GROUP_GAP_S) -> dict[str, Any]:
    """Read the court clip and the watch export (nothing is saved) and measure each hit's distance."""
    phone, phone_info = load_phone(Path(clip))
    watch, watch_info = load_watch_audio(export, watch_audio)
    result = measure_hits(phone, watch, distance_m, temp_c=temp_c, w_strings_m=w_strings_m, w_hands_m=w_hands_m,
                          group_gap_s=group_gap_s)
    result["inputs"] = _inputs(Path(clip), phone_info, export, watch_info, export_is_mock(export))
    return result


def _source_lines(result: dict[str, Any]) -> list[str]:
    inp = result["inputs"]
    ph, ws = inp["phone"], inp["watch_sound"]
    lines = [f"MIC BENCH{', HITS' if result['mode'] == 'hits' else ''}: {HEADER}"]
    if inp["mock"]:
        lines.append("MOCK input: the watch export says it is made up.")
    lines.append(f"Phone: {ph['file']} ({ph['rate_hz']} Hz, {ph['duration_s']:.2f} s)")
    watch = (f"Watch: {inp['watch_export'] or 'no export'}; sound {ws['file']} ({ws['rate_hz']} Hz, "
             f"{ws['duration_s']:.2f} s, {ws['codec']}, {ws['decoded']})")
    if ws.get("coarse_timing"):
        watch += f"; under {FULL_WATCH_RATE_HZ} Hz, so its onsets are timed more coarsely"
    lines.append(watch)
    if ws.get("compression_note"):
        lines.append(f"  note: {ws['compression_note']}.")
    loud = result.get("loudness")
    if loud:
        if loud.get("span_s"):
            lines.append(f"Loudness: {loud['file']} ({loud['rows']} rows, {loud['rate_hz']} a second, column "
                         f"{loud['level_column'] or 'none with dB in its name'}"
                         + (f", {loud['level_range'][0]} to {loud['level_range'][1]}"
                            if loud.get("level_range") else "")
                         + "); optional, only reported")
        else:
            lines.append(f"Loudness: {loud.get('file')}: {loud.get('note')}")
    temp = "given" if result["temp_given"] else "ASSUMED: --temp-c not given"
    lines.append(f"Speed of sound {result['speed_of_sound_mps']:.2f} m/s at {result['temp_c']:g} C ({temp}).")
    return lines


def format_bench(result: dict[str, Any]) -> str:
    lines = _source_lines(result)
    m = result["matching"]
    marks = ", ".join(f"{x:g}" for x in result["marks_m"])
    lines.append(f"Claps heard by both microphones: {m['matched']} (phone {m['phone_sharp_sounds']} sharp sounds, "
                 f"watch {m['watch_sharp_sounds']}), in {len(result['marks'])} groups for marks {marks} m, "
                 f"{result['claps_expected']} claps expected at each.")
    ignored = [g for g in m["groups"] if not g["counted"]]
    if ignored:
        lines.append("  not counted as groups (too few claps): "
                     + ", ".join(f"{g['claps']} at {g['start_s']:.2f} s" for g in ignored))
    tie = result["tie"]
    lines += ["", f"Clock tie (the {result['tie_m']:g} m groups; gap = phone onset - watch onset, each on its own "
                  "clock):"]
    for t in tie["means"]:
        lines.append(f"  group {t['group']} at {t['t_s']:.2f} s: mean gap {t['gap_mean_s']:.6f} s, standard error "
                     f"{t['gap_se_ms']:.3f} ms ({t['se_cm']:.1f} cm)")
    if tie["drift_corrected"]:
        lines.append(f"  drift {tie['drift_ppm']:+.1f} ppm +- {tie['drift_se_ppm']:.1f}, corrected as a straight line "
                     f"({_watch_clock_words(tie['drift_ppm'] * 1e-6)})")
        if tie.get("scatter_cm") is not None:
            lines.append(f"  the tie groups sit {tie['scatter_cm']:.1f} cm (rms) from that line")
    else:
        lines.append("  only one tie group: drift is NOT corrected. Each mark below says how far 10 ppm of drift "
                     "would move it.")
    lines += ["", "Distance from the phone (mean of each mark's claps; the tie rows set the clock):",
              "  " + "".join(h.ljust(w) for h, w in zip(TABLE_HEAD, TABLE_WIDTHS)) + "claps"]
    for r in result["marks"]:
        claps = f"{r['claps_used']} of {r['claps_heard']} heard ({r['claps_expected']} expected)"
        if r["tie"]:
            cells = (f"{r['mark_m']:g} m", "tie", "-", f"{r['spread_cm']:.1f} cm", f"{r['se_cm']:.1f} cm")
        else:
            cells = (f"{r['mark_m']:g} m", f"{r['distance_m']:.3f} m", f"{r['error_cm']:+.1f} cm",
                     f"{r['spread_cm']:.1f} cm", f"{r['se_cm']:.1f} cm ({r['tie_part_cm']:.1f} cm)")
        if r.get("cm_per_10ppm_drift") is not None:
            claps += f"; 10 ppm of drift would move it {r['cm_per_10ppm_drift']:.1f} cm"
        lines.append("  " + "".join(c.ljust(w) for c, w in zip(cells, TABLE_WIDTHS)) + claps)
        for d in r["dropped"]:
            lines.append(f"      left out: a sound at {d['phone_s']:.3f} s, {d['off_by_ms']:+.3f} ms from the "
                         "group's median gap")
    stm = result["sound_to_motion"]
    lines += ["", "Watch sound against watch motion (each clap is also a knock in the wrist accelerometer):"]
    if stm.get("ok"):
        lines.append(f"  offset: motion clock = sound clock + {stm['offset_mid_s']:.4f} s at the middle of the claps "
                     f"(+- {stm['offset_mid_unc_ms']:.2f} ms), {stm['claps_matched']} of {stm['claps_tried']} claps "
                     f"matched to {stm['knocks']} knocks")
        lines.append(f"  spread across claps: {stm['spread_ms']:.2f} ms (standard deviation); "
                     f"{stm['about_trend_rms_ms']:.2f} ms rms about the trend; worst {stm['worst_ms']:.2f} ms")
        trend = (f"{stm['drift_ppm']:+.1f} ppm +- {stm['drift_unc_ppm']:.1f}" if stm["drift_fitted"]
                 else "not fitted (too few claps)")
        lines.append(f"  trend: {trend}, so {stm['change_over_claps_ms']:+.2f} ms from the first clap to the last")
        by = ", ".join(f"{r['mark_m']:g} m {v:+.2f} ms" for r, v in zip(result["marks"], stm["by_group_ms"])
                       if v is not None)
        lines.append(f"  by group, about the fit: {by}")
        lines.append(f"  so this export's sound lines up with its motion to about {stm['about_trend_rms_ms']:.2f} ms "
                     f"per clap (one motion sample is {stm['sample_step_ms']:.1f} ms)")
        if stm["left_out"]:
            lines.append(f"  {len(stm['left_out'])} clap(s) left out as too far from the line: "
                         + ", ".join(f"{x['residual_ms']:+.1f} ms" for x in stm["left_out"]))
    else:
        lines.append(f"  could not line them up: {stm.get('why')}")
    mo = result["motion"]
    lines += [""]
    if "mic_span_s" in mo:
        a, b = mo["mic_span_s"]
        lines.append(f"Wrist motion while the microphone records ({a:.2f} to {b:.2f} s on the export's clock, from "
                     f"{mo['span_basis']}):")
        if mo["ok"]:
            lines.append(f"  no gaps. {mo['rate_hz']:g} samples a second; largest step between samples "
                         f"{mo['largest_step_s']:.3f} s (a gap is longer than {mo['gap_limit_s']:.3f} s).")
        else:
            gaps = mo["gaps"]
            if gaps:
                big = max(gaps, key=lambda g: g["length_s"])
                lines.append(f"  {len(gaps)} gap{'s' if len(gaps) > 1 else ''} (longer than {mo['gap_limit_s']:.3f} s "
                             f"with no samples); the largest {big['length_s']:.3f} s:")
                for g in gaps:
                    where = f", about {g['phone_s']:.2f} s into the phone clip" if g["phone_s"] is not None else ""
                    lines.append(f"    {g['start_s']:.3f} to {g['end_s']:.3f} s ({g['length_s']:.3f} s){where}")
            for e in mo["missing_ends"]:
                lines.append(f"  no motion for the {e['length_s']:.3f} s at the {e['where']} of the microphone's span")
        if mo.get("note"):
            lines.append(f"  note: {mo['note']}")
    else:
        lines.append(f"Wrist motion: {mo.get('why')}")
    rule = result["rule"]
    others = ", ".join(f"{r['mark_m']:g}" for r in result["marks"] if not r["tie"])
    lines.append("")
    if rule["pass"]:
        lines.append(f"Result: PASS. Every measured mark ({others} m) is within {rule['tolerance_cm']:g} cm of the "
                     "tape, "
                     "and the wrist motion has no gaps while the microphone records.")
    else:
        lines.append(f"Result: FAIL. {'; '.join(rule['why'])}. The rule allows {rule['tolerance_cm']:g} cm at each of "
                     f"{others} m and no motion gaps. The idea waits.")
        if not rule["distances_ok"] and result["inputs"]["watch_sound"].get("compression_note"):
            lines.append("  Before giving the idea up: the watch's sound is compressed (the note under \"Watch\" "
                         "above), and that alone can put a mark this far off.")
    lines += ["", "Assumptions:"] + [f"  - {a}" for a in result["assumptions"]]
    return "\n".join(lines)


def format_hits(result: dict[str, Any]) -> str:
    lines = _source_lines(result)
    tie = result["tie"]
    runs = tie["runs"]
    lines.append(f"Clock tie: claps at the hitting spot, {result['distance_m']:g} m from the phone (--distance-m), "
                 f"{len(runs)} run(s): " + ", ".join(f"{r['claps']} claps from {r['start_s']:.2f} s" for r in runs))
    if tie["drift_corrected"]:
        lines.append(f"  drift {tie['drift_ppm']:+.1f} ppm +- {tie['drift_se_ppm']:.1f}, corrected as a straight line")
    else:
        lines.append("  only one clap run: drift is NOT corrected")
    lines.append(f"Watch to strings {result['watch_to_strings_m']:g} m (ASSUMED, --watch-to-strings-m); watch to "
                 f"clapping hands {result['watch_to_hands_m']:g} m (ASSUMED, --watch-to-hands-m). Every hit moves by "
                 "as much as either is off.")
    lines.append("Phone sounds by label: " + ", ".join(f"{k} {v}" for k, v in result["phone_labels"].items())
                 + ". Only racket sounds are measured.")
    lines += ["", "Phone to contact, each racket sound heard by both microphones:"]
    for k, h in enumerate(result["hits"], 1):
        lines.append(f"  hit {k} at {h['phone_s']:.3f} s: {h['distance_m']:.3f} m")
    for s in result["skipped"]:
        lines.append(f"  skipped: racket sound at {s['phone_s']:.3f} s: {s['why']}")
    lines.append(f"Mean {result['mean_m']:.3f} m from {result['n_hits']} hits; spread {result['spread_cm']:.1f} cm "
                 f"(standard deviation); standard error {result['se_cm']:.1f} cm; the tie adds "
                 f"{result['tie_cm']:.1f} cm.")
    return "\n".join(lines)


__all__ = ["DEFAULT_MARKS", "Group", "MicBenchError", "NoBenchFiles", "Tie", "compression_note", "distances",
           "find_bench", "find_loudness", "find_watch_audio", "fit_tie", "format_bench", "format_hits", "load_motion",
           "load_phone", "load_watch_audio", "match_sounds", "measure_bench", "measure_hits", "run_bench", "run_hits",
           "sound_to_motion", "split_runs", "strong_onsets"]
