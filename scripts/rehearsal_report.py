"""Rehearsal report: what did the home run-through show? (Plan Prompt 6)

From inside services/, with the Python environment active:

    python ../scripts/rehearsal_report.py --init    # write session.yaml for the folder, then check it
    python ../scripts/rehearsal_report.py           # the report

It reads data/raw/sessions/2026-12-02-home/ (or the folder given): session.yaml, the phone's
clips in phone/ (stock Camera Slo-mo files, and GhostCapture clips with their .json
sidecars) and the watch's Sensor Logger export in watch/ (a folder or a .zip). The watch
records the whole time, and every phone recording starts and ends with 3 claps:

  1  10 normal shadow drives at full speed
  2  5 with an open racket face, then 5 with a closed face
  3  5 with early contact, then 5 with late contact
  4  recording 1 again with GhostCapture

session.yaml's `recordings:` says which clip is which. --init guesses it (the stock clips in
time order are 1 to 3, a GhostCapture clip is 4) and writes the hand, the phone's height and
its distance behind you as guesses to check; until `confirmed: true` the report says so.
--init writes only into a folder named by the rule in services/measure/session_name.py (such as
2026-12-07-pilot-home); the report still reads an older folder, such as 2026-12-02-home.

It writes docs/showcase/rehearsal-report.md with one plot per answer in
docs/showcase/img/rehearsal-*.png, every number in
data/processed/sessions/<session>/rehearsal.json, and c3.sync_rms_ms_home in
docs/showcase/results.json (never from MOCK input, never by hand). Nothing in data/raw is changed.

How each answer is found:
  1 Files: frame times and sound from the file itself (capture.check), and the sidecar for a
    GhostCapture clip.
  2 Clock: the claps the phone heard matched to the knocks the watch felt, one straight line
    per recording (sync.run with events "claps"); the session's numbers pool every clap. The
    fallback lines up the watch's turning speed with the forearm's from the video over the
    swings only (between the clap runs) and says how far that lands from the claps.
  3 Watch range: each swing's turn rate against the largest value the watch logged.
  4 Open against closed: the forearm's roll at each swing's fastest moment, from the watch's
    attitude (0 = watch face up, signed about the forearm axis).
  5 Early against late: three measures fixed before looking: the watch's heading change from
    the top of the backswing to the fastest moment, the roll there, and (camera) how far the
    hitting wrist is ahead of the front ankle there.
  6 Arm from behind: pose (MediaPipe) on every 4th frame (--pose-every). A swing is tracked
    when shoulder, elbow and wrist are all seen in 90% of the frames from 0.5 s before its
    fastest moment to 0.3 s after, with no gap over 50 ms.
  7 Automatic gain: the background level (the quietest 10% of 10 ms frames) in the 300 ms
    before each run of claps and in the 300 ms from 150 ms after its last clap (leaving out
    the clap's own echo). The claps of one run are too close together to measure one by one.
  8 Speed: pose on one swing at the full frame rate, timed.

Swings come from the watch (turn rate over 360 deg/s), never from the video, so a swing the
camera loses still counts against the camera. --no-pose skips the camera answers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_report import CYAN, FLAT_TOL, GREY, ORANGE, flat_top, runs, swings  # noqa: E402

from acoustic.audio import Audio, SlowedAudioError, load_audio  # noqa: E402
from acoustic.slowed import MIN_IMPACTS, SLOWED_THRESHOLD_DB, impact_high_vs_mid_db  # noqa: E402
from capture.check import inspect as inspect_clip  # noqa: E402
from capture.frames import frame_times_from_file  # noqa: E402
from capture.sidecar import load_sidecar, sidecar_for  # noqa: E402
from sync.clocks import SyncFitError  # noqa: E402
from sync.fallback import FallbackError, forearm_speed_dps, motion_offset  # noqa: E402
from sync.run import media_info, phone_events, phone_start_unix_s, sync_files  # noqa: E402
from wrist.load import LoadError, Recording, load_recording  # noqa: E402
from wrist.metrics import axis_vector, body_rotations, gyro_convention  # noqa: E402
from wrist.watch_export import is_sensor_export  # noqa: E402

SESSION = ROOT / "data" / "raw" / "sessions" / "2026-12-02-home"
OUT = ROOT / "docs" / "showcase" / "rehearsal-report.md"
RESULTS = ROOT / "docs" / "showcase" / "results.json"
PROCESSED = ROOT / "data" / "processed" / "sessions"
CLIP_SUFFIXES = (".mov", ".mp4", ".m4v")
RECORDINGS = {
    1: "10 normal shadow drives at full speed",
    2: "5 with an open racket face, then 5 with a closed face",
    3: "5 with early contact, then 5 with late contact",
    4: "recording 1 again with GhostCapture",
}
GROUPS = {2: ("open", "closed"), 3: ("early", "late")}
DEFAULT_BEHIND_M = 3.5
DEFAULT_HEIGHT_M = 1.3
CLAP_RUN_GAP_S = 2.0
CLAP_GUARD_S = 0.3  # swings are looked for this far inside the first and last clap runs
TOP_WINDOW_S = (-0.8, -0.05)  # the top of the backswing: the slowest turn this long before the fastest moment
TRACK_WINDOW_S = (-0.5, 0.3)
TRACK_SHARE = 0.9
TRACK_MAX_GAP_S = 0.05
VIS_MIN = 0.5
ARM = {"right": (12, 14, 16), "left": (11, 13, 15)}  # MediaPipe shoulder, elbow, wrist
ANKLES = (27, 28)
BEFORE_S = (-0.30, -0.02)  # before the first clap of a run
AFTER_S = (0.15, 0.45)  # after the last clap of a run
FRAME_S = 0.010
QUIET_PCT = 10
CURVE_S = (-0.3, 1.5)
AGC_DOWN_DB = -3.0
AGC_FLAT_DB = 1.5
TARGET_MS = 3.0
FALLBACK_OK_MS = 10.0  # one watch sample
TRACK_TARGET = 0.8
SEPARATE_D = 2.0
VERTICAL_COS = math.cos(math.radians(30.0))  # a forearm within 30 deg of vertical has no useful roll
POSE_EVERY = 4
SPEED_WINDOW_S = (-0.6, 0.4)
CLAIM = "C3 Three sensors, one moment"
TARGET = "watch-to-phone timing error of 3 ms or less; prediction error shown with and without the watch"


class NothingToReport(RuntimeError):
    pass


# ---------- session ----------

def load_session(folder: Path) -> dict[str, Any]:
    """session.yaml with defaults filled in; `assumed` says which facts came from a default."""
    import yaml  # PyYAML; listed in services/requirements.txt

    path = folder / "session.yaml"
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{path}: expected a mapping at the top level")
    assumed = []
    hand = str(raw.get("hand") or "right").lower()
    if hand not in ("right", "left"):
        raise ValueError("session.yaml: hand must be right or left")
    if "hand" not in raw:
        assumed.append("hand (right)")
    phone = raw.get("phone") or {}
    behind, height = phone.get("behind_m"), phone.get("height_m")
    if behind is None:
        assumed.append(f"the phone's distance behind you ({DEFAULT_BEHIND_M} m)")
    if height is None:
        assumed.append(f"the phone's height ({DEFAULT_HEIGHT_M} m)")
    feed = str(raw.get("feed") or "none").lower()
    if feed != "none":
        raise ValueError("session.yaml: a home rehearsal has no ball, so feed must be none")
    axis = (raw.get("watch") or {}).get("forearm_axis")
    if axis is not None:
        axis_vector(str(axis))  # a bad value fails here
    recordings = {}
    for k, v in (raw.get("recordings") or {}).items():
        n = int(k)
        if n not in RECORDINGS:
            raise ValueError(f"session.yaml: recordings: {k} must be 1, 2, 3 or 4")
        recordings[n] = str(v)
    return {
        "session": str(raw.get("session") or folder.name),
        "hand": hand,
        "behind_m": float(DEFAULT_BEHIND_M if behind is None else behind),
        "height_m": float(DEFAULT_HEIGHT_M if height is None else height),
        "forearm_axis": None if axis is None else str(axis),
        "swings": int(raw.get("swings_per_recording") or 10),
        "recordings": recordings,
        "confirmed": bool(raw.get("confirmed")),
        "assumed": assumed,
        "exists": path.exists(),
    }


def find_inputs(folder: Path) -> tuple[list[Path], list[Path]]:
    """(phone clips, watch exports): phone/ and watch/ when they exist, else the folder itself."""
    phone = folder / "phone" if (folder / "phone").is_dir() else folder
    watch = folder / "watch" if (folder / "watch").is_dir() else folder
    clips = sorted(p for p in phone.iterdir() if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES) if phone.is_dir() else []
    exports: list[Path] = []
    if watch.is_dir():
        exports = [watch] if watch != folder and is_sensor_export(watch) else sorted(
            p for p in watch.iterdir() if is_sensor_export(p))
    return clips, exports


def _size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def is_ghostcapture(clip: Path) -> bool:
    return sidecar_for(clip) is not None or clip.name.upper().startswith("GC_")


def _start(clip: Path) -> float | None:
    try:
        s, _ = phone_start_unix_s(clip, media_info(clip))
    except Exception:  # noqa: BLE001 - ffprobe trouble only loses the time order
        return None
    return s


def assign_recordings(clips: list[Path], session: dict[str, Any]) -> tuple[dict[int, Path], str]:
    """Which clip is which recording: session.yaml's recordings:, else stock clips in time order, then GhostCapture."""
    if session["recordings"]:
        by_name = {c.name.lower(): c for c in clips}
        out = {}
        for n, name in sorted(session["recordings"].items()):
            clip = by_name.get(Path(name).name.lower())
            if clip is None:
                raise ValueError(f"session.yaml: recording {n} is {name}, which is not among the phone clips")
            out[n] = clip
        return out, "from session.yaml"
    stock = sorted((c for c in clips if not is_ghostcapture(c)), key=lambda c: (_start(c) or math.inf, c.name))
    out = {i + 1: c for i, c in enumerate(stock[:3])}
    gc = sorted(c for c in clips if is_ghostcapture(c))
    if gc:
        out[4] = gc[0]
    return out, "guessed: the stock Camera clips in time order are 1 to 3, the GhostCapture clip is 4"


TEMPLATE = """\
# Home rehearsal. Written by scripts/rehearsal_report.py --init: check each line marked CHECK,
# then set confirmed: true.
session: {session}
kind: rehearsal              # at home: no court and no ball
confirmed: false
hand: right                  # CHECK: your hitting hand
feed: none                   # shadow swings: no sound is ever a feed
phone:
  height_m: {height}             # CHECK: the lens's height above the floor, metres
  behind_m: {behind}             # CHECK: the phone to where you stood, along the floor, metres
# watch:
#   forearm_axis: x          # optional: the watch axis along your forearm; found from the swings when left out
swings_per_recording: 10
recordings:                  # CHECK: which clip is which ({how})
{recordings}
"""


def init_session(folder: Path) -> Path:
    """Write session.yaml with what can be worked out; never overwrites one."""
    path = folder / "session.yaml"
    if path.exists():
        raise FileExistsError(f"{path} already exists; edit it instead")
    from measure.session_name import SessionNameError, parse  # a new session is named by the rule

    try:
        parse(folder.resolve().name)
    except SessionNameError as exc:
        raise ValueError(f"{exc} (rename the folder, then run --init again)") from None
    clips, _ = find_inputs(folder)
    if not clips:
        raise NothingToReport(f"no clips in {folder / 'phone'}: copy the recordings there first")
    mapping, how = assign_recordings(clips, {"recordings": {}})
    lines = [f"  {n}: {c.name}{' ' * max(1, 28 - len(c.name))}# {RECORDINGS[n]}" for n, c in sorted(mapping.items())]
    extra = [c.name for c in clips if c not in mapping.values()]
    if extra:
        lines.append(f"  # not used: {', '.join(extra)}")
    path.write_text(TEMPLATE.format(session=folder.name, height=DEFAULT_HEIGHT_M, behind=DEFAULT_BEHIND_M,
                                    how=how.replace("guessed: ", "a guess: "), recordings="\n".join(lines)),
                    encoding="utf-8")
    return path


# ---------- 1. files ----------

def file_facts(clip: Path) -> dict[str, Any]:
    r = inspect_clip(clip)
    info = r["probe"]
    v, a = info.get("video") or {}, info.get("audio") or {}
    out: dict[str, Any] = {
        "file": clip.name, "app": "GhostCapture" if is_ghostcapture(clip) else "stock Camera",
        "fps": r["fps_measured"], "frames": r["frames_in_file"], "dropped": r["dropped_in_file"],
        "duration_s": info.get("duration_s"), "video_s": v.get("duration_s"), "audio_s": a.get("duration_s"),
        "audio_codec": a.get("codec"), "audio_rate_hz": a.get("sample_rate_hz"), "size": [v.get("width"), v.get("height")],
        "sidecar": r["sidecar"], "sidecar_missing": r["sidecar_missing"], "sidecar_problems": r["sidecar_problems"],
        "lines": {k: [bool(ok), why] for k, (ok, why) in r["lines"].items()},
    }
    stops = []
    if out["video_s"] and out["audio_s"] and abs(out["video_s"] - out["audio_s"]) > 0.1:
        stops.append(f"sound and picture differ in length by {abs(out['video_s'] - out['audio_s']):.2f} s")
    side_path = sidecar_for(clip)
    if side_path:
        side = load_sidecar(side_path)
        rec = side.get("recording") or {}
        out["stopped_by"] = rec.get("stopped_by")
        frames = side.get("frames") or {}
        out["sidecar_dropped"] = (frames.get("dropped_by_camera") or 0) + (frames.get("dropped_by_writer") or 0)
        if out["stopped_by"] not in (None, "button", "user"):
            stops.append(f"stopped by {out['stopped_by']}")
    out["stopped_early"] = stops
    try:
        times = frame_times_from_file(clip)
        out["frame_dt_ms"] = (1000 * np.diff(times)).tolist()
        out["frame_t_s"] = times[1:].tolist()
    except Exception:  # noqa: BLE001 - a sound-only file has no frames
        out["frame_dt_ms"], out["frame_t_s"] = [], []
    return out


# ---------- 2. clock ----------

def clap_runs(times: list[float]) -> list[list[float]]:
    out: list[list[float]] = []
    for t in sorted(times):
        if out and t - out[-1][-1] <= CLAP_RUN_GAP_S:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def claps_in(audio: Audio) -> list[float]:
    """Clap times on the clip's sound clock, as heard: the same claps the clock fit uses."""
    return sorted(float(t) for t in phone_events(audio, "claps", None)[2])


def is_slowed(audio: Audio) -> bool:
    """A slowed-down slow-motion render (its claps have nothing above 5 kHz): no timing from it."""
    try:
        ratio, count = impact_high_vs_mid_db(audio)
    except SlowedAudioError:  # a sample rate too low to tell
        return True
    return count >= MIN_IMPACTS and ratio < SLOWED_THRESHOLD_DB


def sync_recording(clip: Path, export: Path, rec: Recording, distance_m: float) -> dict[str, Any]:
    """The watch on this clip's clock from its claps (every sharp sound when no claps line up)."""
    errors = []
    for kind in ("claps", "any"):
        try:
            res = sync_files(clip, export, distance_m=distance_m, events=kind, recording=rec)
        except SyncFitError as exc:
            errors.append(f"matching {kind}: {exc}")
            continue
        except SlowedAudioError as exc:
            return {"error": f"the sound is slowed down: {exc}"}
        res["events_used"] = kind
        return res
    return {"error": "; ".join(errors)}


def to_watch(fit: dict[str, Any], phone_s: Any) -> np.ndarray:
    return fit["offset_s"] + (1.0 + fit["drift_ppm"] * 1e-6) * np.asarray(phone_s, float)


def to_phone(fit: dict[str, Any], watch_s: Any) -> np.ndarray:
    return (np.asarray(watch_s, float) - fit["offset_s"]) / (1.0 + fit["drift_ppm"] * 1e-6)


def pooled(residuals_ms: list[float]) -> dict[str, Any]:
    r = np.asarray(residuals_ms, float)
    if r.size == 0:
        return {"n": 0, "rms_ms": None, "worst_ms": None}
    return {"n": int(r.size), "rms_ms": float(np.sqrt(np.mean(r**2))), "worst_ms": float(np.abs(r).max())}


def motion_fallback(pose: dict[str, Any], rec: Recording, hand: str, guess: float, window: float | None) -> dict[str, Any]:
    """Watch minus phone time from motion alone: the watch's turning speed against the forearm's in the video."""
    t = pose["t_audio"]
    v = forearm_speed_dps(t, pose["world"], hand)
    ws = np.degrees(np.linalg.norm(rec.gyro, axis=1))
    frame_s = pose["step"] / float(pose["fps"])
    if window is None or window > 5.0:  # coarse pass on a 20 Hz grid, then the fine one (as sync.run does)
        span = window if window is not None else float(rec.t[-1] + t[-1])
        rough = motion_offset(t, v, rec.t, ws, guess=guess, window=span, frame_s=frame_s, grid_hz=20.0)
        guess, window = rough["offset_s"], 0.5
    mo = motion_offset(t, v, rec.t, ws, guess=guess, window=window, frame_s=frame_s)
    return {"offset_mid_s": float(mo["offset_s"]), "t_mid_s": float(np.nanmean(t)), "unc_ms": 1000 * float(mo["unc_s"]),
            "peak_r": mo.get("peak_r")}


# ---------- 3 to 5. watch ----------

def find_swings(rec: Recording, w0: float, w1: float, expected: int) -> tuple[list[dict[str, float]], int]:
    """The fast stretches between w0 and w1 (watch clock); the `expected` fastest when there are more."""
    m = (rec.t >= w0) & (rec.t <= w1)
    if m.sum() < 3:
        return [], 0
    speed = np.degrees(np.linalg.norm(rec.gyro[m], axis=1))
    found = swings(rec.t[m], speed)
    extra = max(0, len(found) - expected)
    if extra:
        found = sorted(sorted(found, key=lambda s: -s["peak_dps"])[:expected], key=lambda s: s["t_peak"])
    return found, extra


def range_check(rec: Recording, by_recording: dict[int, list[dict[str, float]]]) -> dict[str, Any]:
    """Does the turn rate sit at the watch's largest value in the swings, and in how many?"""
    gyro = np.degrees(rec.gyro)
    masks = {n: [(rec.t >= s["t0"] - 0.05) & (rec.t <= s["t1"] + 0.05) for s in ss] for n, ss in by_recording.items()}
    idx = [np.flatnonzero(m) for ms in masks.values() for m in ms]
    if not idx:
        return {"swings": 0}
    ft = flat_top(gyro[np.concatenate(idx)], "deg/s")
    k = "xyz".index(ft["axis"])
    top = float(ft["value"])
    reached = {n: [bool(ft["flat"] and np.any(np.abs(gyro[m, k]) >= top * (1 - FLAT_TOL))) for m in ms]
               for n, ms in masks.items()}
    return {"swings": len(idx), "flat": bool(ft["flat"]), "axis": ft["axis"], "top_dps": top, "reached": reached,
            "longest_run": ft["longest_run"], "peaks_dps": {n: [s["peak_dps"] for s in ss] for n, ss in by_recording.items()}}


def attitude(rec: Recording) -> tuple[Any, str]:
    """Watch-to-world rotations from the export's quaternions, checked against the turn rate (None when they fail)."""
    if rec.quat is None:
        return None, "the watch export has no attitude (quaternion) column"
    conv = gyro_convention(rec)
    if not conv["ok"]:
        return None, f"the watch's attitude doesn't match its turn rate (mismatch {conv['mismatch']:.2f})"
    return body_rotations(rec, conv["convention"]), f"attitude matches the turn rate (mismatch {conv['mismatch']:.2f})"


def pick_axis(rec: Recording, peaks_w: list[float], given: str | None) -> tuple[str, np.ndarray, str]:
    """The watch axis along the forearm: session.yaml's, else the one carrying the most acceleration at the fastest moments."""
    if given:
        return given, axis_vector(given), "from session.yaml"
    total = np.zeros(3)
    for p in peaks_w:
        m = (rec.t >= p - 0.15) & (rec.t <= p + 0.10)
        if m.any():
            total += np.abs(rec.acc[m]).mean(axis=0)
    if not total.any():
        return "x", axis_vector("x"), "assumed (no swings to judge from)"
    name = "xyz"[int(np.argmax(total))]
    share = total.max() / total.sum()
    return name, axis_vector(name), f"the axis with the most acceleration at the fastest moments ({100 * share:.0f}% of it)"


def _nearest(t: np.ndarray, x: float) -> int:
    i = int(np.clip(np.searchsorted(t, x), 1, t.size - 1))
    return i if abs(t[i] - x) < abs(t[i - 1] - x) else i - 1


def roll_deg(rots: Any, rec_t: np.ndarray, axis: np.ndarray, t: float) -> tuple[float, float]:
    """(roll, |cos| of the forearm's angle to vertical) at watch time t.

    Roll is the right-handed turn about the forearm axis from "watch face up": world up, seen
    in the watch's axes and projected across the forearm, measured from the face's normal.
    """
    up = rots[_nearest(rec_t, t)].inv().apply([0.0, 0.0, 1.0])
    n = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.5 else np.array([1.0, 0.0, 0.0])
    b = np.cross(n, axis)
    u = up - (up @ axis) * axis
    return float(np.degrees(np.arctan2(u @ b, u @ n))), float(abs(up @ axis))


def heading_change_deg(rots: Any, rec: Recording, axis: np.ndarray, t_peak: float) -> tuple[float, float]:
    """(heading change, top-of-backswing time): the forearm's turn about the vertical from the top of the
    backswing (the slowest moment 0.8 to 0.05 s before the fastest) to the fastest moment."""
    m = (rec.t >= t_peak + TOP_WINDOW_S[0]) & (rec.t <= t_peak + TOP_WINDOW_S[1])
    if not m.any():
        return math.nan, math.nan
    idx = np.flatnonzero(m)
    i_top = int(idx[np.argmin(np.linalg.norm(rec.gyro[idx], axis=1))])
    i_peak = _nearest(rec.t, t_peak)
    path = np.arange(i_top, i_peak + 1)
    d = rots[path].apply(axis)
    h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    return float(np.degrees(h[-1] - h[0])), float(rec.t[i_top])


def _unwrap_around(values: list[float]) -> list[float]:
    """Angles brought within 180 deg of their circular mean (so a group near +-180 doesn't split)."""
    a = np.radians(np.asarray(values, float))
    if a.size == 0:
        return []
    mean = np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a)))
    return list(np.degrees(mean + (a - mean + np.pi) % (2 * np.pi) - np.pi))


def separation(a: list[float], b: list[float]) -> dict[str, Any]:
    """Do two groups separate? Their gap against their pooled spread, and whether their ranges overlap."""
    x, y = np.asarray(a, float), np.asarray(b, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    out: dict[str, Any] = {"n": [int(x.size), int(y.size)]}
    if x.size < 2 or y.size < 2:
        return out | {"separate": None}
    sx, sy = float(x.std(ddof=1)), float(y.std(ddof=1))
    sp = math.sqrt(((x.size - 1) * sx**2 + (y.size - 1) * sy**2) / (x.size + y.size - 2))
    gap = abs(float(x.mean() - y.mean()))
    overlap = not (x.min() > y.max() or y.min() > x.max())
    d = gap / sp if sp > 0 else math.inf
    return out | {"mean": [float(x.mean()), float(y.mean())], "sd": [sx, sy], "gap": gap, "pooled_sd": sp, "d": d,
                  "overlap": bool(overlap), "separate": bool(not overlap and d >= SEPARATE_D)}


# ---------- 6. pose ----------

def run_pose(clip: Path, start_s: float, end_s: float, step: int, info: dict[str, Any]) -> dict[str, Any]:
    """Pose between two times on the clip's sound clock; t_audio puts each frame on that clock."""
    from pipeline.pose import extract_raw  # MediaPipe and OpenCV load only when the video is needed

    shift = (info.get("video_start_s", 0.0) - info.get("audio_start_s", 0.0)) if info else 0.0
    pose = extract_raw(str(clip), start_s=max(0.0, start_s - shift), end_s=end_s - shift, step=step)
    pose["t_audio"] = pose["t"] + shift
    pose["shift_s"] = shift
    pose["step"] = step
    return pose


def arm_seen(pose: dict[str, Any], hand: str) -> np.ndarray:
    idx = list(ARM[hand])
    return np.all(pose["vis"][:, idx] >= VIS_MIN, axis=1) & np.all(np.isfinite(pose["img"][:, idx, 0]), axis=1)


def arm_tracking(pose: dict[str, Any], peaks_phone: list[float], hand: str) -> list[dict[str, Any]]:
    """Per swing: the share of frames with shoulder, elbow and wrist all seen, and the longest stretch without."""
    t = pose["t_audio"]
    seen = arm_seen(pose, hand)
    dt = pose["step"] / float(pose["fps"])
    out = []
    for p in peaks_phone:
        m = (t >= p + TRACK_WINDOW_S[0]) & (t <= p + TRACK_WINDOW_S[1])
        if not m.any():
            out.append({"peak_s": float(p), "frames": 0, "share": None, "longest_gap_s": None, "tracked": None})
            continue
        k = seen[m]
        gap = max((length for _, length in runs(~k)), default=0) * dt
        share = float(k.mean())
        out.append({"peak_s": float(p), "frames": int(k.size), "share": share, "longest_gap_s": float(gap),
                    "tracked": bool(share >= TRACK_SHARE and gap <= TRACK_MAX_GAP_S + 1e-9)})
    return out


def hand_ahead_m(pose: dict[str, Any], t: float, hand: str) -> float:
    """Hitting wrist minus front ankle along the depth away from the camera (towards the front wall), metres."""
    i = _nearest(pose["t_audio"], t)
    wrist = ARM[hand][2]
    vis, world = pose["vis"][i], pose["world"][i]
    if vis[wrist] < VIS_MIN or not np.isfinite(world[wrist]).all():
        return math.nan
    ankles = [a for a in ANKLES if vis[a] >= VIS_MIN and np.isfinite(world[a]).all()]
    if not ankles:
        return math.nan
    front = max(ankles, key=lambda a: world[a][2])  # MediaPipe z grows away from the camera
    return float(world[wrist][2] - world[front][2])


# ---------- 7. automatic gain ----------

def frame_db(x: np.ndarray, rate: float, frame_s: float = FRAME_S) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, int(round(frame_s * rate)))
    k = x.size // n
    f = x[: k * n].reshape(k, n)
    return (np.arange(k) + 0.5) * n / rate, 20 * np.log10(np.sqrt(np.mean(f**2, axis=1)) + 1e-12)


def background_change(audio: Audio, claps: list[float]) -> dict[str, Any]:
    """Per run of claps: the background before its first clap and after its last, in dB of the file's level."""
    t, db = frame_db(audio.samples, audio.rate)
    rel = np.arange(CURVE_S[0], CURVE_S[1], FRAME_S)
    per, curves = [], []
    for run in clap_runs(claps):
        b = db[(t >= run[0] + BEFORE_S[0]) & (t <= run[0] + BEFORE_S[1])]
        a = db[(t >= run[-1] + AFTER_S[0]) & (t <= run[-1] + AFTER_S[1])]
        if b.size < 10 or a.size < 10:
            continue
        lb, la = float(np.percentile(b, QUIET_PCT)), float(np.percentile(a, QUIET_PCT))
        per.append({"first_clap_s": run[0], "last_clap_s": run[-1], "claps": len(run), "before_db": lb, "after_db": la,
                    "change_db": la - lb})
        curves.append(np.interp(run[-1] + rel, t, db) - lb)
    change = float(np.median([p["change_db"] for p in per])) if per else None
    return {"runs": per, "median_change_db": change, "curve_t": rel.tolist(),
            "curves_db": [c.tolist() for c in curves]}


# ---------- plots ----------

def plot_files(files: list[dict[str, Any]], path: Path) -> None:
    rows = [f for f in files if f["frame_dt_ms"]]
    fig, axes = plt.subplots(max(1, len(rows)), 1, figsize=(8, 1.6 * max(1, len(rows)) + 0.6), squeeze=False)
    for ax, f in zip(axes[:, 0], rows):
        dt = np.asarray(f["frame_dt_ms"])
        ax.plot(f["frame_t_s"], dt, ".", ms=1.5, color=ORANGE if f["app"] == "stock Camera" else CYAN)
        ax.set_ylabel("ms", fontsize=8)
        ax.set_title(f"{f['file']} ({f['app']}): {f['fps'] or 0:.1f} fps, {f['dropped']} dropped", fontsize=9)
        ax.set_ylim(0, max(10.0, float(np.percentile(dt, 99.9)) * 1.3))
    axes[-1, 0].set_xlabel("clip time, s")
    fig.suptitle("Time between frames (a dropped frame shows as a jump)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_clock(clock: dict[int, dict[str, Any]], fallback: dict[int, dict[str, Any]], path: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"width_ratios": [3, 2]})
    for n, res in sorted(clock.items()):
        r = [p["residual_ms"] for p in res.get("pairs", [])]
        a1.plot([n] * len(r), r, "o", color=ORANGE, alpha=0.8)
    a1.axhline(0, color=GREY, lw=0.8)
    for y in (-TARGET_MS, TARGET_MS):
        a1.axhline(y, color=GREY, lw=0.8, ls="--")
    a1.set_xticks(sorted(clock))
    a1.set_xlabel("recording")
    a1.set_ylabel("clap error after the fit, ms")
    a1.set_title("Claps: watch against phone", fontsize=10)
    ns = sorted(n for n, f in fallback.items() if f.get("minus_claps_ms") is not None)
    a2.bar([str(n) for n in ns], [fallback[n]["minus_claps_ms"] for n in ns], color=CYAN)
    a2.axhline(0, color=GREY, lw=0.8)
    for y in (-FALLBACK_OK_MS, FALLBACK_OK_MS):
        a2.axhline(y, color=GREY, lw=0.8, ls="--")
    a2.set_xlabel("recording")
    a2.set_ylabel("motion sync minus claps, ms")
    a2.set_title("Without claps (motion only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_rotation(rec: Recording, swing_list: list[dict[str, float]], rng: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    k = "xyz".index(rng["axis"])
    for s in swing_list:
        m = (rec.t >= s["t_peak"] - 0.4) & (rec.t <= s["t_peak"] + 0.3)
        ax.plot(1000 * (rec.t[m] - s["t_peak"]), np.abs(np.degrees(rec.gyro[m, k])), color=CYAN, alpha=0.7, lw=1)
    ax.axhline(rng["top_dps"], color=ORANGE, ls="--", lw=1, label=f"largest value logged: {rng['top_dps']:.0f} deg/s")
    ax.set_xlabel("ms from the fastest moment")
    ax.set_ylabel(f"|turn rate| about {rng['axis']}, deg/s")
    ax.set_title("Recording 1: full-speed shadow drives", fontsize=10)
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_groups(panels: list[tuple[str, str, list[float], list[float], dict[str, Any]]], names: tuple[str, str],
                title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), squeeze=False)
    for ax, (label, unit, a, b, sep) in zip(axes[0], panels):
        for i, (vals, colour) in enumerate(((a, ORANGE), (b, GREY))):
            v = [x for x in vals if np.isfinite(x)]
            ax.plot(np.full(len(v), i) + np.linspace(-0.08, 0.08, max(1, len(v)))[: len(v)], v, "o", color=colour)
        ax.set_xticks([0, 1], names)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(unit)
        verdict = "" if sep.get("separate") is None else (" (separate)" if sep["separate"] else " (not separate)")
        ax.set_title(label + verdict, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_gain(gain: dict[int, dict[str, Any]], apps: dict[int, str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for app, colour in (("stock Camera", ORANGE), ("GhostCapture", CYAN)):
        curves = [np.asarray(c) for n, g in gain.items() if apps[n] == app for c in g["curves_db"]]
        if not curves:
            continue
        t = np.asarray(next(g["curve_t"] for n, g in gain.items() if apps[n] == app))
        for c in curves:
            ax.plot(t, c, color=colour, alpha=0.25, lw=0.8)
        ax.plot(t, np.median(curves, axis=0), color=colour, lw=2, label=f"{app} (median of {len(curves)} clap runs)")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvspan(*AFTER_S, color=GREY, alpha=0.12)
    ax.set_xlabel("s after the last clap of a run")
    ax.set_ylabel("level against the background before, dB")
    ax.set_ylim(-20, 20)
    ax.set_title("Does the sound get turned down after a clap?", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_arm_frames(examples: list[dict[str, Any]], hand: str, path: Path) -> bool:
    """Three frames at swings' fastest moments with the hitting arm drawn: best, middle and worst tracked."""
    import cv2

    tiles = []
    for ex in examples:
        cap = cv2.VideoCapture(str(ex["clip"]))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 240.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round((ex["peak_s"] - ex["shift_s"]) * fps))))
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            continue
        scale = 480.0 / frame.shape[0]
        tile = cv2.resize(frame, (int(frame.shape[1] * scale), 480))
        # The joints seen at this frame, in orange (what the player did); a lost joint is simply not drawn.
        pts = [None if p is None else (int(p[0] * scale), int(p[1] * scale)) for p in ex["arm_px"]]
        for p, q in zip(pts, pts[1:]):
            if p is not None and q is not None:
                cv2.line(tile, p, q, (61, 138, 255), 3, cv2.LINE_AA)  # BGR for #FF8A3D
        for p in pts:
            if p is not None:
                cv2.circle(tile, p, 6, (61, 138, 255), -1, cv2.LINE_AA)
        share = "no frames" if ex["share"] is None else f"arm seen in {100 * ex['share']:.0f}% of frames"
        verdict = "tracked" if ex["tracked"] else "NOT tracked"
        text = f"rec {ex['recording']} swing {ex['swing']}: {share}, {verdict}"
        for colour, width in (((0, 0, 0), 4), ((255, 255, 255), 2)):  # outlined, readable on any background
            cv2.putText(tile, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, width, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return False
    h = min(t.shape[0] for t in tiles)
    cv2.imwrite(str(path), np.hstack([t[:h] for t in tiles]), [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return True


# ---------- report ----------

def yes_no(ok: bool | None) -> str:
    return "not measured" if ok is None else ("yes" if ok else "no")


def _f(x: float | None, nd: int = 1, unit: str = "") -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{nd}f}{unit}"


def _plain(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def analyse(folder: Path, pose: bool = True, pose_every: int = POSE_EVERY, img_dir: Path | None = None) -> dict[str, Any]:
    """Every number the report needs; plots go to img_dir when given."""
    started = time.perf_counter()
    session = load_session(folder)
    clips, exports = find_inputs(folder)
    if not clips:
        raise NothingToReport(f"no phone clips in {folder}")
    mapping, how = assign_recordings(clips, session)
    if not mapping:
        raise NothingToReport(f"no stock Camera or GhostCapture clip to use in {folder}")
    res: dict[str, Any] = {"session": session, "folder": str(folder), "mapping": {n: c.name for n, c in mapping.items()},
                           "mapping_how": how, "unused": [c.name for c in clips if c not in mapping.values()],
                           "notes": [], "mock": False}
    res["files"] = {n: file_facts(c) for n, c in sorted(mapping.items())}
    apps = {n: f["app"] for n, f in res["files"].items()}

    rec: Recording | None = None
    export = max(exports, key=_size) if exports else None
    if export is None:
        res["notes"].append("No watch export in watch/: the clock, watch range, open against closed and early against late "
                            "answers need it.")
    else:
        try:
            rec = load_recording(export)
            res["watch"] = {"export": export.name, "rate_hz": rec.rate_hz, "minutes": float(rec.t[-1] - rec.t[0]) / 60,
                            "device": rec.device, "mock": bool(rec.mock)}
            res["mock"] |= bool(rec.mock)
        except LoadError as exc:
            res["notes"].append(f"The watch export could not be read: {exc}")
        if len(exports) > 1:
            res["notes"].append(f"{len(exports)} watch exports; used the biggest, {export.name}.")

    # Sound: claps and the automatic-gain check need nothing else.
    audios, claps, gain = {}, {}, {}
    for n, clip in sorted(mapping.items()):
        try:
            audios[n] = load_audio(clip, check_slowed=False)
        except Exception as exc:  # noqa: BLE001 - a clip with no sound
            res["notes"].append(f"Recording {n}: no sound ({exc}).")
            continue
        res["mock"] |= "synthetic" in audios[n].source.lower() or "mock" in audios[n].source.lower()
        if is_slowed(audios[n]):
            res["notes"].append(f"Recording {n}: the sound is a slowed-down render (move the original file by cable "
                                "with Image Capture), so it gives no clock, claps or gain numbers.")
            del audios[n]
            continue
        claps[n] = claps_in(audios[n])
        gain[n] = background_change(audios[n], claps[n])
    res["claps"] = claps
    res["gain"] = gain

    # 2. Clock, per recording.
    clock: dict[int, dict[str, Any]] = {}
    if rec is not None and export is not None:
        for n, clip in sorted(mapping.items()):
            if n not in audios:
                continue
            s = sync_recording(clip, export, rec, session["behind_m"])
            clock[n] = s
            if "error" not in s:
                res["mock"] |= s["label"] != "MEASURED"
    res["clock"] = {n: {k: v for k, v in s.items() if k not in ("feeds",)} for n, s in clock.items()}
    fitted = {n: s for n, s in clock.items() if "error" not in s}
    res["clock_session"] = pooled([p["residual_ms"] for s in fitted.values() if s["events_used"] == "claps"
                                   for p in s["pairs"]])
    for n, s in fitted.items():
        if s["events_used"] != "claps":
            res["notes"].append(f"Recording {n}: its claps didn't line up with the watch, so its clock comes from every "
                                "sharp sound instead and is left out of the session's clap numbers.")

    # 3 to 5. Swings in the watch, per recording, between its clap runs.
    by_rec: dict[int, list[dict[str, float]]] = {}
    for n, s in fitted.items():
        runs_n = clap_runs(claps.get(n, []))
        if len(runs_n) >= 2:
            p0, p1 = runs_n[0][-1] + CLAP_GUARD_S, runs_n[-1][0] - CLAP_GUARD_S
        else:
            p0, p1 = 0.0, len(audios[n].samples) / audios[n].rate
            res["notes"].append(f"Recording {n}: claps at both ends not found, so swings were looked for over the whole clip.")
        w0, w1 = (float(x) for x in to_watch(s, [p0, p1]))
        found, extra = find_swings(rec, w0, w1, session["swings"])
        for sw in found:
            sw["phone_peak_s"] = float(to_phone(s, sw["t_peak"]))
        by_rec[n] = found
        if extra:
            res["notes"].append(f"Recording {n}: {len(found) + extra} fast stretches; kept the {len(found)} fastest.")
        if len(found) < session["swings"]:
            res["notes"].append(f"Recording {n}: {len(found)} swings found in the watch, not {session['swings']}.")
    res["swings"] = by_rec
    res["range"] = range_check(rec, by_rec) if rec is not None and by_rec else {"swings": 0}

    rots, att_note = (attitude(rec) if rec is not None else (None, "no watch"))
    res["attitude"] = att_note
    if rots is not None and by_rec:
        axis_name, axis, axis_basis = pick_axis(rec, [sw["t_peak"] for ss in by_rec.values() for sw in ss],
                                                session["forearm_axis"])
        res["forearm_axis"] = {"axis": axis_name, "basis": axis_basis}
        for ss in by_rec.values():
            for sw in ss:
                sw["roll_deg"], sw["vertical_cos"] = roll_deg(rots, rec.t, axis, sw["t_peak"])
                sw["heading_change_deg"], sw["t_top"] = heading_change_deg(rots, rec, axis, sw["t_peak"])
                if sw["vertical_cos"] > VERTICAL_COS:
                    sw["roll_deg"] = math.nan  # the forearm points up or down: roll means nothing there
        allr = _unwrap_around([sw["roll_deg"] for ss in by_rec.values() for sw in ss if np.isfinite(sw["roll_deg"])])
        it = iter(allr)
        for ss in by_rec.values():
            for sw in ss:
                if np.isfinite(sw["roll_deg"]):
                    sw["roll_deg"] = float(next(it))

    def halves(n: int, key: str) -> tuple[list[float], list[float]]:
        ss = by_rec.get(n, [])
        h = len(ss) // 2
        return [sw.get(key, math.nan) for sw in ss[:h]], [sw.get(key, math.nan) for sw in ss[h:]]

    res["open_closed"] = separation(*halves(2, "roll_deg")) if rots is not None and 2 in by_rec else {"separate": None}

    # 6. Pose: the camera's answers and the no-clap fallback.
    poses: dict[int, dict[str, Any]] = {}
    fallback: dict[int, dict[str, Any]] = {}
    tracking: dict[int, list[dict[str, Any]]] = {}
    if pose:
        for n, clip in sorted(mapping.items()):
            if not res["files"][n]["frame_dt_ms"]:
                continue
            info = media_info(clip)
            runs_n = clap_runs(claps.get(n, []))
            dur = res["files"][n]["duration_s"] or 0.0
            p0, p1 = (runs_n[0][-1] + CLAP_GUARD_S, runs_n[-1][0] - CLAP_GUARD_S) if len(runs_n) >= 2 else (0.0, dur)
            t0 = time.perf_counter()
            try:
                poses[n] = run_pose(clip, p0, p1, pose_every, info)
            except Exception as exc:  # noqa: BLE001 - MediaPipe, its model file or the video: the rest still reports
                res["notes"].append(f"Recording {n}: pose did not run ({type(exc).__name__}: {exc}).")
                continue
            poses[n]["seconds"] = time.perf_counter() - t0
            poses[n]["clip"] = clip
            if n in by_rec:
                tracking[n] = arm_tracking(poses[n], [sw["phone_peak_s"] for sw in by_rec[n]], session["hand"])
                for sw in by_rec[n]:
                    sw["hand_ahead_m"] = hand_ahead_m(poses[n], sw["phone_peak_s"], session["hand"])
            if n in fitted and rec is not None:
                s = fitted[n]
                try:
                    fb = motion_fallback(poses[n], rec, session["hand"], s["coarse"]["guess_s"], s["coarse"]["window_s"])
                    clap_at = s["offset_s"] + s["drift_ppm"] * 1e-6 * fb["t_mid_s"]
                    fb["minus_claps_ms"] = 1000 * (fb["offset_mid_s"] - clap_at)
                    fallback[n] = fb
                except FallbackError as exc:
                    fallback[n] = {"error": str(exc), "minus_claps_ms": None}
    res["tracking"] = tracking
    res["fallback"] = fallback
    res["pose"] = {n: {"frames": int(len(p["t"])), "seconds": p["seconds"], "every": pose_every,
                       "seen_share": float(arm_seen(p, session["hand"]).mean())} for n, p in poses.items()}

    res["early_late"] = {
        "heading": separation(*halves(3, "heading_change_deg")) if rots is not None and 3 in by_rec else {"separate": None},
        "roll": separation(*halves(3, "roll_deg")) if rots is not None and 3 in by_rec else {"separate": None},
        "camera": separation(*halves(3, "hand_ahead_m")) if 3 in tracking else {"separate": None},
    }

    # 8. Speed: one swing at the full frame rate.
    res["speed"] = None
    if pose and poses:
        n0 = next((n for n in sorted(poses) if by_rec.get(n)), None)
        if n0 is not None:
            info = media_info(mapping[n0])
            peak = by_rec[n0][0]["phone_peak_s"]
            t0 = time.perf_counter()
            try:
                one = run_pose(mapping[n0], peak + SPEED_WINDOW_S[0], peak + SPEED_WINDOW_S[1], 1, info)
                res["speed"] = {"seconds": time.perf_counter() - t0, "frames": int(len(one["t"])), "fps": float(one["fps"]),
                                "recording": n0, "window_s": list(SPEED_WINDOW_S)}
            except Exception as exc:  # noqa: BLE001
                res["notes"].append(f"Speed not measured ({type(exc).__name__}: {exc}).")
    res["run_seconds"] = time.perf_counter() - started

    if img_dir is not None:
        img_dir.mkdir(parents=True, exist_ok=True)
        res["plots"] = {}
        if any(f["frame_dt_ms"] for f in res["files"].values()):
            plot_files(list(res["files"].values()), img_dir / "rehearsal-files.png")
            res["plots"]["files"] = "rehearsal-files.png"
        if clock:
            plot_clock({n: s for n, s in fitted.items()}, fallback, img_dir / "rehearsal-clock.png")
            res["plots"]["clock"] = "rehearsal-clock.png"
        if res["range"].get("swings") and by_rec.get(1):
            plot_rotation(rec, by_rec[1], res["range"], img_dir / "rehearsal-rotation.png")
            res["plots"]["range"] = "rehearsal-rotation.png"
        if res["open_closed"].get("separate") is not None:
            a, b = halves(2, "roll_deg")
            plot_groups([("roll at the fastest moment", "deg", a, b, res["open_closed"])], GROUPS[2],
                        "Recording 2: open against closed face (watch)", img_dir / "rehearsal-open-closed.png")
            res["plots"]["open_closed"] = "rehearsal-open-closed.png"
        panels = []
        for key, label, unit in (("heading", "watch heading change", "deg"), ("roll", "watch roll", "deg"),
                                 ("camera", "wrist ahead of front ankle", "m")):
            if res["early_late"][key].get("separate") is not None:
                field = {"heading": "heading_change_deg", "roll": "roll_deg", "camera": "hand_ahead_m"}[key]
                panels.append((label, unit, *halves(3, field), res["early_late"][key]))
        if panels:
            plot_groups(panels, GROUPS[3], "Recording 3: early against late contact", img_dir / "rehearsal-early-late.png")
            res["plots"]["early_late"] = "rehearsal-early-late.png"
        examples = arm_examples(mapping, by_rec, tracking, poses, session["hand"])
        if examples and save_arm_frames(examples, session["hand"], img_dir / "rehearsal-arm.jpg"):
            res["plots"]["arm"] = "rehearsal-arm.jpg"
        if any(g["curves_db"] for g in gain.values()):
            plot_gain(gain, apps, img_dir / "rehearsal-gain.png")
            res["plots"]["gain"] = "rehearsal-gain.png"
    return res


def arm_examples(mapping: dict[int, Path], by_rec: dict[int, list[dict[str, float]]],
                 tracking: dict[int, list[dict[str, Any]]], poses: dict[int, dict[str, Any]], hand: str) -> list[dict[str, Any]]:
    """The best, middle and worst tracked swings, with the arm's pixels at their fastest moment."""
    rows = [(n, i, tr) for n, trs in tracking.items() for i, tr in enumerate(trs) if tr["share"] is not None]
    if not rows:
        return []
    rows.sort(key=lambda r: -r[2]["share"])
    picks = [rows[0], rows[len(rows) // 2], rows[-1]] if len(rows) >= 3 else rows
    out = []
    for n, i, tr in picks:
        p = poses[n]
        k = _nearest(p["t_audio"], tr["peak_s"])
        pts = []
        for j in ARM[hand]:
            x, y = p["img"][k, j, :2]
            pts.append((int(x), int(y)) if np.isfinite([x, y]).all() and p["vis"][k, j] >= VIS_MIN else None)
        out.append({"clip": mapping[n], "recording": n, "swing": i + 1, "peak_s": tr["peak_s"], "shift_s": p["shift_s"],
                    "share": tr["share"], "tracked": tr["tracked"], "arm_px": pts})
    return out


def yes_no_lines(res: dict[str, Any]) -> tuple[list[str], dict[str, bool | None]]:
    files, ok = res["files"], {}
    gc = [f for f in files.values() if f["app"] == "GhostCapture"]
    if gc:
        ok["app"] = all(all(v[0] for k, v in f["lines"].items() if k != "no dropped frames") for f in gc)
        why = "; ".join(f"{f['file']}: {f['fps'] or 0:.1f} fps, {f['audio_codec']} {_f(f['audio_rate_hz'], 0)} Hz, sidecar "
                        f"{'complete' if not f['sidecar_missing'] and f['sidecar'] else 'incomplete or missing'}, "
                        f"{f['dropped']} dropped frames" for f in gc)
    else:
        ok["app"], why = None, "no GhostCapture recording"
    cs = res["clock_session"]
    ok["clock"] = None if cs["rms_ms"] is None else cs["rms_ms"] <= TARGET_MS
    fb = [f["minus_claps_ms"] for f in res["fallback"].values() if f.get("minus_claps_ms") is not None]
    ok["fallback"] = None if not fb else all(abs(x) <= FALLBACK_OK_MS for x in fb)
    rng = res["range"]
    ok["flat"] = None if not rng.get("swings") else rng["flat"]
    ok["open_closed"] = res["open_closed"].get("separate")
    trs = [t for ts in res["tracking"].values() for t in ts if t["tracked"] is not None]
    n_tr = sum(t["tracked"] for t in trs)
    ok["arm"] = None if not trs else n_tr / len(trs) >= TRACK_TARGET
    stock = [r["change_db"] for n, g in res["gain"].items() if files[n]["app"] == "stock Camera" for r in g["runs"]]
    ok["agc"] = None if not stock else float(np.median(stock)) <= AGC_DOWN_DB
    reached1 = rng.get("reached", {}).get(1, [])
    lines = [
        f"- App files are 240 fps with 48 kHz sound and full sidecars: {yes_no(ok['app'])} ({why})",
        f"- Clock error on claps is 3 ms or less: {yes_no(ok['clock'])}"
        + ("" if cs["rms_ms"] is None else f" (rms {cs['rms_ms']:.2f} ms, worst {cs['worst_ms']:.2f} ms over {cs['n']} claps)"),
        f"- Sync without claps works as a fallback: {yes_no(ok['fallback'])}"
        + ("" if not fb else f" (lands {max(abs(x) for x in fb):.1f} ms from the claps at worst; within {FALLBACK_OK_MS:g} ms counts)"),
        f"- Rotation flat-tops: {yes_no(ok['flat'])}"
        + ("" if not rng.get("swings") else f" (largest value {rng['top_dps']:.0f} deg/s, reached in {sum(reached1)} of "
                                             f"{len(reached1)} full-speed swings)"),
        f"- Open and closed face separate in the watch: {yes_no(ok['open_closed'])}"
        + ("" if ok["open_closed"] is None else f" (gap {res['open_closed']['gap']:.1f} deg against a spread of "
                                                 f"{res['open_closed']['pooled_sd']:.1f} deg)"),
        f"- Arm tracked from behind in 8 of 10 swings or better: {yes_no(ok['arm'])}"
        + ("" if not trs else f" ({n_tr} of {len(trs)})"),
        f"- Stock Camera turns its volume down after a clap: {yes_no(ok['agc'])}"
        + ("" if not stock else f" (background {float(np.median(stock)):+.1f} dB after a run of claps, median of {len(stock)})"),
    ]
    return lines, ok


def suggestions(res: dict[str, Any], ok: dict[str, bool | None]) -> list[str]:
    """What the checks suggest changing on court, one line per check that asks for something."""
    out = []
    if ok["arm"] is False:
        out.append("The camera loses the hitting arm too often from straight behind: raise the tripod, crop the frame "
                   "to you, try spot B (the back corner on your hitting side) first, and lean on the watch for the forearm.")
    elif ok["arm"]:
        out.append("The arm is tracked from behind at this height: start at spot A (back wall centre) with the phone at "
                   f"{res['session']['height_m']:.2f} m.")
    if ok["clock"] is False:
        out.append("Clap harder, facing the phone, and check the watch strap is snug (a loose watch blurs the knock).")
    if ok["fallback"] is False:
        out.append("Never skip the claps: without them the clocks are off by more than one watch sample.")
    gc_flat = [g["median_change_db"] for n, g in res["gain"].items()
               if res["files"][n]["app"] == "GhostCapture" and g["median_change_db"] is not None]
    if ok["agc"] and gc_flat and all(abs(x) <= AGC_FLAT_DB for x in gc_flat):
        out.append("Record with GhostCapture: the stock Camera app turns its sound down after a loud clap, GhostCapture doesn't.")
    elif ok["agc"]:
        out.append("The stock Camera app turns its sound down after a loud clap: record with GhostCapture.")
    if ok["flat"]:
        out.append("The watch tops out in the fastest swings, so peak turn rate is a lower bound there; contact timing "
                   "doesn't depend on it.")
    if ok["open_closed"] is False:
        out.append("The watch did not tell open from closed in shadow swings: do the calibration pose (forearm level, palm "
                   "down, 2 s) at the start and end of every block, and lean on the camera for face angle.")
    if ok["app"] is False:
        out.append("A GhostCapture file failed a check (see 1): fix it before relying on the app on court.")
    return out


def write_report(folder: Path, out: Path, pose: bool = True, pose_every: int = POSE_EVERY,
                 json_out: Path | None = None) -> dict[str, Any]:
    img = out.parent / "img"
    res = analyse(folder, pose=pose, pose_every=pose_every, img_dir=img)
    lines, ok = yes_no_lines(res)
    res["lines"], res["ok"] = lines, ok
    s = res["session"]
    mock = res["mock"]
    when = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    md: list[str] = [f"# Rehearsal report{' (MOCK)' if mock else ''}: {s['session']}", ""]
    if mock:
        md += ["**MOCK: made-up input, not a recording. Nothing here is a result.**", ""]
    md += [f"Home run-through, shadow swings, no ball. Made by `scripts/rehearsal_report.py` on {when} from "
           f"`{Path(res['folder']).name}/`. Which clip is which: "
           + (f"guessed ({res['mapping_how'][len('guessed: '):]})" if res["mapping_how"].startswith("guessed: ")
              else res["mapping_how"]) + ".", ""]
    if not s["confirmed"]:
        md += ["session.yaml is not confirmed yet" + (f" (defaults used: {', '.join(s['assumed'])})" if s["assumed"] else "")
               + ": the hand, the phone's height and distance, and the recording order may be guesses.", ""]
    md += ["| Recording | What | Clip |", "|---|---|---|"]
    for n in sorted(RECORDINGS):
        md.append(f"| {n} | {RECORDINGS[n]} | {'`' + res['mapping'][n] + '`' if n in res['mapping'] else 'not recorded'} |")
    if res["unused"]:
        md += ["", f"Not used: {', '.join(res['unused'])}."]
    md.append("")
    plots = res.get("plots", {})

    def plot(key: str) -> None:
        if key in plots:
            md.extend([f"![{key}](img/{plots[key]})", ""])

    # 1
    md += ["## 1. Files", "", "| Recording | Clip | App | fps (frame times) | Frames dropped | Sound | Length | Sidecar |",
           "|---|---|---|---|---|---|---|---|"]
    for n, f in res["files"].items():
        side = "n/a (stock app)" if f["app"] != "GhostCapture" else (
            "missing" if not f["sidecar"] else ("complete" if not f["sidecar_missing"] else "missing " + ", ".join(f["sidecar_missing"])))
        md.append(f"| {n} | `{f['file']}` | {f['app']} | {_f(f['fps'], 1)} | {f['dropped']} | {f['audio_codec']} "
                  f"{_f(f['audio_rate_hz'], 0)} Hz | {_f(f['duration_s'], 1, ' s')} | {side} |")
    stops = [f"recording {n}: {', '.join(f['stopped_early'])}" for n, f in res["files"].items() if f["stopped_early"]]
    probs = [f"recording {n}: {p}" for n, f in res["files"].items() for p in f["sidecar_problems"]]
    dropped = sum(f["dropped"] for f in res["files"].values())
    md += ["", f"Dropped frames: {dropped} in all. Stopped early: {'; '.join(stops) if stops else 'none'}."
           + (f" Sidecar problems: {'; '.join(probs)}." if probs else ""), ""]
    plot("files")

    # 2
    md += ["## 2. Clock", ""]
    cs = res["clock_session"]
    if not res["clock"]:
        md += ["Not measured: " + ("no watch export." if "watch" not in res else "no recording had sound to match."), ""]
    else:
        md += ["| Recording | Claps matched | rms, ms | worst, ms | Drift | Start-time guess off by | Matched |",
               "|---|---|---|---|---|---|---|"]
        for n, c in sorted(res["clock"].items()):
            if "error" in c:
                md.append(f"| {n} | 0 | | | | | failed: {c['error']} |")
            else:
                off = c["offset_s"] - c["coarse"]["guess_s"]
                basis = c["coarse"]["guess_basis"]
                source = ("GhostCapture sidecar" if "GhostCapture sidecar" in basis else
                          "file creation time" if "creation time" in basis else "no start time")
                dropped = f" ({len(c['rejected'])} dropped)" if c.get("rejected") else ""
                md.append(f"| {n} | {c['n_impacts']}{dropped} | {c['rms_ms']:.2f} | {c['worst_ms']:.2f} | "
                          f"{c['drift_ppm']:.1f} ppm{'' if c['drift_fitted'] else ' (held)'} | {off:+.3f} s "
                          f"({source}) | {c['events_used']} |")
        if cs["rms_ms"] is not None:
            md += ["", f"Whole session (every clap, each recording on its own line): rms {cs['rms_ms']:.2f} ms, worst "
                       f"{cs['worst_ms']:.2f} ms over {cs['n']} claps, against the 3 ms target. Sound delay taken off: "
                       f"{s['behind_m']:.2f} m at 343 m/s ({1000 * s['behind_m'] / 343.0:.1f} ms)."]
        fbs = res["fallback"]
        if fbs:
            parts = [f"recording {n}: " + (f"{f['minus_claps_ms']:+.1f} ms (+-{f['unc_ms']:.1f})" if f.get("minus_claps_ms") is not None
                                          else f"failed ({f.get('error')})") for n, f in sorted(fbs.items())]
            md += ["", "Without the claps (the watch's turning speed lined up with the forearm's from the video, swings "
                       f"only, starting from the clip's own start time): {'; '.join(parts)} from the clap answer."]
            far = [str(n) for n in sorted(fbs) if res["clock"][n].get("coarse", {}).get("searched_whole_recording")]
            if far:
                md.append(f"Recording {', '.join(far)}: the start-time guess was more than 3 s off, so the claps were "
                          "found by searching the whole watch recording; the motion search only looks 3 s either side "
                          "of the guess, so its answer there says more about the guess than about the motion.")
        elif res["clock"]:
            md += ["", "The no-clap fallback needs pose: not run" + (" (--no-pose)." if not res["pose"] else ".")]
        md.append("")
    plot("clock")

    # 3
    md += ["## 3. Watch range", ""]
    rng = res["range"]
    if not rng.get("swings"):
        md += ["Not measured: no swings found in the watch.", ""]
    else:
        r1 = rng["reached"].get(1, [])
        peaks1 = rng["peaks_dps"].get(1, [])
        md += [(f"The turn rate flat-tops at {rng['top_dps']:.0f} deg/s on the {rng['axis']} axis "
                f"({rng['longest_run']} samples in a row at most): reached in {sum(r1)} of {len(r1)} full-speed swings "
                f"in recording 1, {sum(sum(v) for v in rng['reached'].values())} of {rng['swings']} in all.")
               if rng["flat"] else
               (f"No flat top: the largest turn rate logged is {rng['top_dps']:.0f} deg/s on the {rng['axis']} axis, "
                f"and no swing sits there for more than a sample."),
               "" if not peaks1 else f"Recording 1's fastest turns: {', '.join(f'{p:.0f}' for p in peaks1)} deg/s.", ""]
    plot("range")

    # 4
    md += ["## 4. Open against closed", ""]
    oc = res["open_closed"]
    if oc.get("separate") is None:
        md += ["Not measured: " + (res["attitude"] if res.get("attitude") and "matches" not in res["attitude"]
                                   else "recording 2's swings or the watch's attitude are missing."), ""]
    else:
        ax = res.get("forearm_axis", {})
        md += [f"Forearm roll at each swing's fastest moment, about watch axis {ax.get('axis')} ({ax.get('basis')}). "
               f"The watch's {res['attitude']}. Open: {oc['mean'][0]:.1f} deg (SD {oc['sd'][0]:.1f}, n {oc['n'][0]}); closed: "
               f"{oc['mean'][1]:.1f} deg (SD {oc['sd'][1]:.1f}, n {oc['n'][1]}). Gap {oc['gap']:.1f} deg against a pooled "
               f"spread of {oc['pooled_sd']:.1f} deg ({oc['d']:.1f} spreads); the ranges "
               f"{'overlap' if oc['overlap'] else 'do not overlap'}. "
               f"{'They separate.' if oc['separate'] else 'They do not separate (needs no overlap and a gap of 2 spreads).'}", ""]
    plot("open_closed")

    # 5
    md += ["## 5. Early against late", ""]
    el = res["early_late"]
    names = {"heading": "watch heading change from the top of the backswing", "roll": "watch roll at the fastest moment",
             "camera": "camera: hitting wrist ahead of the front ankle"}
    units = {"heading": "deg", "roll": "deg", "camera": "m"}
    measured = {k: v for k, v in el.items() if v.get("separate") is not None}
    if not measured:
        md += ["Not measured: recording 3's swings, the watch's attitude or pose are missing.", ""]
    else:
        for k, v in measured.items():
            nd = 2 if units[k] == "m" else 1
            md.append(f"- {names[k]}: early {v['mean'][0]:.{nd}f}, late {v['mean'][1]:.{nd}f} {units[k]}, gap "
                      f"{v['gap']:.{nd}f} against a spread of {v['pooled_sd']:.{nd}f}: "
                      f"{'separate' if v['separate'] else 'no'}")
        sep = [names[k] for k, v in measured.items() if v["separate"]]
        md += ["", ("Yes. What separates them: " + "; ".join(sep) + ".") if sep else "No: nothing measured here separates them.", ""]
    plot("early_late")

    # 6
    md += ["## 6. Body from behind", ""]
    trs = [(n, i, t) for n, ts in res["tracking"].items() for i, t in enumerate(ts) if t["tracked"] is not None]
    if not trs:
        md += ["Not measured: " + ("pose was skipped (--no-pose)." if not res["pose"] else "no swing had pose frames.")
               + "", ""]
    else:
        per = "; ".join(f"recording {n}: {sum(t['tracked'] for t in ts if t['tracked'] is not None)} of "
                        f"{sum(t['tracked'] is not None for t in ts)}" for n, ts in sorted(res["tracking"].items()))
        md += [f"Hitting arm (shoulder, elbow, wrist) tracked through the swing in {sum(t['tracked'] for _, _, t in trs)} of "
               f"{len(trs)} swings ({per}). Tracked means all three seen in {100 * TRACK_SHARE:.0f}% of the frames from "
               f"{-TRACK_WINDOW_S[0]:.1f} s before the fastest moment to {TRACK_WINDOW_S[1]:.1f} s after, no gap over "
               f"{1000 * TRACK_MAX_GAP_S:.0f} ms; pose on every {res['pose'][trs[0][0]]['every']}th frame.", ""]
    plot("arm")

    # 7
    md += ["## 7. Automatic gain", ""]
    rows = [(n, g) for n, g in sorted(res["gain"].items()) if g["runs"]]
    if not rows:
        md += ["Not measured: no runs of claps found in the sound.", ""]
    else:
        md += ["| Recording | App | Clap runs | Background after minus before, dB |", "|---|---|---|---|"]
        for n, g in rows:
            changes = ", ".join(f"{r['change_db']:+.1f}" for r in g["runs"])
            md.append(f"| {n} | {res['files'][n]['app']} | {len(g['runs'])} | {changes} (median {g['median_change_db']:+.1f}) |")
        md += ["", f"Background = the quietest {QUIET_PCT}% of 10 ms frames, in the 300 ms before a run's first clap and the "
                   f"300 ms from 150 ms after its last. Turned down: a median of {AGC_DOWN_DB:+.0f} dB or lower; flat: within "
                   f"{AGC_FLAT_DB:g} dB.", ""]
    plot("gain")

    # 8
    md += ["## 8. Speed", ""]
    sp = res["speed"]
    if sp is None:
        md += ["Not measured" + (" (--no-pose)." if not pose else "."), ""]
    else:
        md += [f"Pose on one swing at the full frame rate ({sp['frames']} frames, {sp['window_s'][0]:+.1f} to "
               f"{sp['window_s'][1]:+.1f} s around the fastest moment, recording {sp['recording']}): {sp['seconds']:.1f} s on "
               f"this Mac. The whole report took {res['run_seconds'] / 60:.1f} min.", ""]

    md += ["## Yes or no", "", *lines, ""]
    tips = suggestions(res, ok)
    md += ["## What to change on court tomorrow", "", " ".join(tips) if tips else "Nothing these checks ask for.", ""]
    if res["notes"]:
        md += ["## Notes", "", *[f"- {x}" for x in res["notes"]], ""]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md), encoding="utf-8")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in res.items() if k not in ("files",)} | {
            "files": {n: {k: v for k, v in f.items() if k not in ("frame_dt_ms", "frame_t_s")} for n, f in res["files"].items()}}
        json_out.write_text(json.dumps(slim, indent=1, default=_plain) + "\n", encoding="utf-8")
    return res


def c3_home_entry(previous: dict[str, Any] | None, res: dict[str, Any], report: Path) -> dict[str, Any]:
    """c3 with this script's home numbers, keeping every key other scripts own (the bench numbers, the result line)."""
    entry = dict(previous or {})
    cs = res["clock_session"]
    entry.setdefault("claim", CLAIM)
    entry.setdefault("target", TARGET)
    entry.update({
        "sync_rms_ms_home": None if cs["rms_ms"] is None else round(cs["rms_ms"], 3),
        "sync_worst_ms_home": None if cs["worst_ms"] is None else round(cs["worst_ms"], 3),
        "home_claps": cs["n"],
        "home_recordings": sum(c.get("events_used") == "claps" for c in res["clock"].values()),
        "home_session": res["session"]["session"],
        "home_report": str(report.relative_to(ROOT)) if report.is_relative_to(ROOT) else str(report),
        "home_scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "home_script": "scripts/rehearsal_report.py",
    })
    entry.setdefault("result", "bench: not measured yet; home rehearsal: rms "
                     + ("n/a" if cs["rms_ms"] is None else f"{cs['rms_ms']:.2f} ms over {cs['n']} claps"))
    return entry


def write_results(path: Path, entry: dict[str, Any]) -> None:
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results["c3"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Rehearsal report: what did the home run-through show?")
    ap.add_argument("folder", nargs="?", type=Path, default=SESSION)
    ap.add_argument("--init", action="store_true", help="write session.yaml for the folder (never overwrites)")
    ap.add_argument("--out", type=Path, default=OUT, help="the report's path, or a folder to put it in")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--json", type=Path, default=None,
                    help="where the numbers go (default data/processed/sessions/<folder name>/rehearsal.json)")
    ap.add_argument("--no-pose", action="store_true", help="skip the camera answers (no MediaPipe)")
    ap.add_argument("--pose-every", type=int, default=POSE_EVERY, help="pose on every Nth frame (default 4)")
    ap.add_argument("--no-write", action="store_true", help="write the report but not results.json")
    args = ap.parse_args(argv)
    if args.out.is_dir():
        args.out = args.out / OUT.name
    try:
        if args.init:
            path = init_session(args.folder)
            print(f"Wrote {path}. Check the lines marked CHECK, set confirmed: true, then run without --init.")
            return 0
        json_out = args.json or PROCESSED / args.folder.name / "rehearsal.json"
        res = write_report(args.folder, args.out, pose=not args.no_pose, pose_every=args.pose_every, json_out=json_out)
    except (NothingToReport, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"{exc}\nNothing was written." if not isinstance(exc, FileExistsError) else str(exc))
        return 1
    print("\n".join(res["lines"]))
    print(f"Wrote {args.out} and {json_out}")
    if args.no_write:
        return 0
    if res["mock"]:
        print("MOCK input: results.json not touched.")
        return 0
    if res["clock_session"]["rms_ms"] is None:
        print("No clap fit: results.json not touched.")
        return 0
    previous = None
    if args.results.exists():
        previous = json.loads(args.results.read_text(encoding="utf-8")).get("c3")
    write_results(args.results, c3_home_entry(previous, res, args.out))
    print(f"c3.sync_rms_ms_home in {args.results}: {res['clock_session']['rms_ms']:.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
