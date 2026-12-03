"""The home test for a second camera: tie its clock to the phone's by sound, and check the watch too. Owner: aryan.

    python -m secondcam.hometest <folder> [more folders, or two clips with the phone's first]
        [--main-distance-m 2.0 --second-distance-m 2.0] [--watch-distance-m 2.0]
        [--events auto|claps|any] [--video-check] [--all] [--main-device iPhone] [--json report.json]

What to record: start GhostCapture on the phone and on the second device. Clap three times where both can see
and hear you (wearing the watch, if its switch is on), wait a minute, clap three times again, and stop both.
Send each clip with its .json sidecar to the Mac (the Share button does that, and adds the phone's watch files)
and give this command the folder they landed in. It only reads the files. Nothing is written unless --json is
given.

What it does:
1. Finds the clips that have a GhostCapture sidecar and reads which device made each one, when its first sound
   sample was recorded (UTC), and its frame rate, shutter and dropped frames.
2. Pairs a phone clip with a second-device clip when the two recordings overlap in time. Block names are never
   the key: each device counts its own blocks. The newest pair is checked (--all checks every pair).
3. Finds the claps in both recordings (acoustic.onsets and acoustic.events), matches them (sync.clocks) and
   fits a straight line between the two sound clocks:  second seconds = offset + (1 + drift) x phone seconds.
   The spread of the matched claps around that line says how well the two clocks tie up. With no claps
   recognised it uses every sharp sound, and says so.
4. If the phone's clip has watch files beside it, runs the repo's own watch sync on it (sync.run.sync_files).
5. With --video-check, finds the frame where the hands meet at each clap in both videos (sync.clap_check) and
   compares the two cameras' pictures with the sound tie.

Sound reaches each device distance / 343 m/s after it is made. Give the two distances from your hands to each
device to take that out. Without them the offset still holds about 2.9 ms for every metre of difference between
the two distances, and the report says so. The spread is not affected, because every clap is made at one spot.

Each device's frames share one capture clock with its own sound. So once the two sound clocks are tied, every
frame of the second device has a time on the phone's sound clock, the clock the hit table already uses.

Labels: numbers from real recordings are MEASURED, numbers from made-up sound are MOCK. Report only: nothing
here feeds the hit table, the model or the trials.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from acoustic.audio import Audio, SlowedAudioError, assert_real_time, load_audio
from acoustic.events import RACKET_MIN_SCORE_DB, label_events
from acoustic.geometry import DEFAULT_SOUND_SPEED
from acoustic.onsets import onsets
from capture.sidecar import load_sidecar, sidecar_for
from capture.sidecar import summary as sidecar_summary
from sync.clap_check import meet_time, palm_gap
from sync.clocks import COARSE_WINDOW_S, SyncFitError, fit_clocks
from sync.run import media_info, phone_start_unix_s, sync_files
from sync.run import summary as sync_summary

CLIP_SUFFIXES = (".mov", ".mp4", ".m4v", ".wav")
EVENT_KINDS = ("auto", "claps", "any")
MIN_OVERLAP_S = 3.0  # two recordings are one take when they share at least this much time
START_SLOP_S = 5.0  # the devices' own clocks may disagree by this much before a pairing is missed
PASS_RMS_MS = 1.0  # the two cameras' sound clocks must tie to this (one frame at 240 a second is 4.17 ms)
WATCH_PASS_RMS_MS = 3.0  # claim C3's target for the watch against the phone
MIN_MATCHED = 3
MIN_KEPT_SHARE = 2.0 / 3.0  # a pass may not come from leaving most of the matched sounds out
KEEP_MAD_K = 5.0  # a matched sound further than this many robust standard deviations from the line is left out
KEEP_FLOOR_S = 0.0005  # ...but never one closer than 0.5 ms (two sound clocks at 48 kHz, not a 100 Hz watch)
CLOCKS_AGREE_S = 0.1  # a line-up this close to the devices' own clock times is the right one of two candidates
RUN_GAP_S = 2.0  # claps closer together than this are one run, posed in one go
POSE_PAD_S = 0.5
MS_PER_M = 1000.0 / DEFAULT_SOUND_SPEED


class HomeTestError(ValueError):
    """The clips given can't be used for the test. The message says what to do."""


@dataclass(eq=False)
class Clip:
    """One recording and the sidecar beside it. The sound is read only when it is asked for."""

    path: Path
    sidecar: dict[str, Any] | None
    device: str  # the sidecar's device_model (iPhone17,3, iPad13,18, ...), or "unknown"
    start_unix_s: float | None  # UTC time of the first sound sample
    start_basis: str
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        return self.path.name

    def info(self) -> dict[str, Any]:
        """Stream start times and length from the file itself ({} for a .wav)."""
        if "info" not in self._cache:
            self._cache["info"] = media_info(self.path)
        return self._cache["info"]

    def audio(self) -> Audio | None:
        """The clip's sound, read once. None when it can't be used: audio_error then says why."""
        if "audio" not in self._cache:
            audio, error = None, None
            try:
                audio = load_audio(self.path, check_slowed=False)
                assert_real_time(audio)
            except SlowedAudioError as exc:
                audio, error = None, f"{exc} Clap sharply, three times, and send the original file with Share."
            except (ValueError, OSError, RuntimeError) as exc:
                audio, error = None, str(exc)
            self._cache["audio"], self._cache["audio_error"] = audio, error
        return self._cache["audio"]

    @property
    def audio_error(self) -> str | None:
        self.audio()
        return self._cache["audio_error"]

    def sounds(self) -> dict[str, np.ndarray]:
        """Times on the clip's own sound clock (s): "claps", and "sharp" (every sound strong enough to be a hit)."""
        if "sounds" not in self._cache:
            audio = self.audio()
            if audio is None:
                raise HomeTestError(f"{self.name}: {self.audio_error}")
            found = onsets(audio)
            events = label_events(found, audio=audio)
            self._cache["sounds"] = {
                "claps": np.array(sorted(e.t for e in events if e.label == "clap"), dtype=float),
                "sharp": np.array(sorted(o.t for o in found if o.score_db >= RACKET_MIN_SCORE_DB), dtype=float),
            }
        return self._cache["sounds"]

    def duration_s(self) -> float | None:
        d = _get(self.sidecar, "recording.duration_s")
        if isinstance(d, (int, float)) and d > 0:
            return float(d)
        d = self.info().get("duration_s")
        if isinstance(d, (int, float)) and d > 0:
            return float(d)
        audio = self.audio()
        return audio.duration_s if audio is not None else None


def _get(d: dict[str, Any] | None, dotted: str) -> Any:
    cur: Any = d
    for key in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def read_clip(path: Path) -> Clip:
    sidecar = None
    found = sidecar_for(path)
    if found is not None:
        try:
            sidecar = load_sidecar(found)
        except (OSError, ValueError):
            sidecar = None
    clip = Clip(path=path, sidecar=sidecar, device=str((sidecar or {}).get("device_model") or "unknown"),
                start_unix_s=None, start_basis="")
    # With a sidecar the clock time comes from it and the file is not opened. Without one, ask the file.
    has_clock = isinstance(_get(sidecar, "clock.first_audio_sample_utc_ms"), (int, float))
    clip.start_unix_s, clip.start_basis = phone_start_unix_s(path, {} if has_clock else clip.info())
    return clip


def find_clips(paths: list[str | Path]) -> tuple[list[Clip], list[str]]:
    """(clips to use, names of clips skipped). In a folder only clips with a GhostCapture sidecar are used."""
    clips: dict[Path, Clip] = {}
    skipped: list[str] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            for f in sorted(p.iterdir()):
                if not f.is_file() or f.suffix.lower() not in CLIP_SUFFIXES or f.name.startswith("."):
                    continue
                side = sidecar_for(f)
                if side is None:
                    skipped.append(f.name)
                    continue
                clip = read_clip(f)
                if clip.sidecar is None or clip.device == "unknown":
                    skipped.append(f.name)  # the .json beside it is not a GhostCapture sidecar
                    continue
                clips.setdefault(f.resolve(), clip)
        elif p.is_file() and p.suffix.lower() in CLIP_SUFFIXES:
            clips.setdefault(p.resolve(), read_clip(p))
        else:
            raise HomeTestError(f"{p} is not a folder or a clip ({', '.join(CLIP_SUFFIXES)})")
    return list(clips.values()), skipped


def _overlap_s(a: Clip, b: Clip) -> float | None:
    """Seconds the two recordings share by their own UTC clocks, or None when a time is missing."""
    if a.start_unix_s is None or b.start_unix_s is None:
        return None
    da, db = a.duration_s(), b.duration_s()
    if da is None or db is None:
        return None
    return min(a.start_unix_s + da, b.start_unix_s + db) - max(a.start_unix_s, b.start_unix_s)


def pair_clips(clips: list[Clip], main_device: str = "iPhone") -> tuple[list[tuple[Clip, Clip]], list[Clip]]:
    """(pairs of (phone clip, second clip) oldest first, clips left over). Paired by overlap in time only."""
    if not clips:
        raise HomeTestError("no clips found. Each clip needs its .json sidecar beside it (Share sends both).")
    mains = [c for c in clips if c.device.lower().startswith(main_device.lower())]
    others = [c for c in clips if c not in mains]
    if not mains or not others:
        have = ", ".join(sorted({c.device for c in clips}))
        raise HomeTestError(
            f"every clip found comes from one side ({have}). The test needs a clip from the phone (a device whose "
            f"model starts {main_device!r}) and one from the second device, each with its .json sidecar. "
            "Send the missing one with the app's Share button, or name the two clips yourself, the phone's first.")
    pairs: list[tuple[Clip, Clip]] = []
    used: set[Path] = set()
    for a in sorted(mains, key=lambda c: (c.start_unix_s is None, c.start_unix_s or 0.0, c.name)):
        best: tuple[float, Clip] | None = None
        for b in others:
            if b.path in used:
                continue
            ov = _overlap_s(a, b)
            if ov is None or ov + START_SLOP_S < MIN_OVERLAP_S:
                continue
            if best is None or ov > best[0]:
                best = (ov, b)
        if best is not None:
            pairs.append((a, best[1]))
            used.add(best[1].path)
    paired = {a.path for a, _ in pairs} | used
    return pairs, [c for c in clips if c.path not in paired]


def refine(x: np.ndarray, y: np.ndarray, fit_drift: bool) -> dict[str, Any]:
    """The line y = offset + slope * x through matched sound times, leaving out the ones far from it.

    A matched sound further than KEEP_MAD_K robust standard deviations from the line (and never one within
    KEEP_FLOOR_S) is left out: one device picked an echo, or the two sounds were not the same sound. The first
    line is a robust one (Theil-Sen slope, median offset), the last is least squares on the sounds kept.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.ones(x.size, bool)
    slope, offset = 1.0, float(np.median(y - x)) if x.size else 0.0
    for robust in (True, False, False):
        xs, ys = x[keep], y[keep]
        if xs.size < 2:
            break
        if fit_drift and xs.size >= 3 and np.ptp(xs) > 0:
            if robust:
                from scipy.stats import theilslopes

                slope = float(theilslopes(ys, xs)[0])
                offset = float(np.median(ys - slope * xs))
            else:
                slope, offset = (float(v) for v in np.polyfit(xs, ys, 1))
        else:
            slope = 1.0
            offset = float(np.median(ys - xs) if robust else np.mean(ys - xs))
        res = y - (offset + slope * x)
        mad = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        keep = np.abs(res) <= max(KEEP_MAD_K * mad, KEEP_FLOOR_S)
    return {"offset_s": offset, "slope": slope, "keep": keep, "residual_s": y - (offset + slope * x)}


def _line_up_within(ta: np.ndarray, tb: np.ndarray, guess: float | None,
                    window: float | None) -> dict[str, Any] | str:
    """One search (window None: the whole recording) and the line through what it matched, or why it failed."""
    try:
        result = fit_clocks(ta, tb, guess=guess or 0.0, window=window)
    except SyncFitError as exc:
        return str(exc)
    fit = result["fit"]
    line = refine(fit.phone_s, fit.watch_s, fit.drift_fitted)
    keep = line["keep"]
    res_ms = 1000.0 * line["residual_s"]
    left_out = [{"main_s": round(float(a), 5), "second_s": round(float(b), 5), "residual_ms": round(float(r), 3)}
                for a, b, r in zip(fit.phone_s[~keep], fit.watch_s[~keep], res_ms[~keep])]
    left_out += [{"main_s": d["phone_s"], "second_s": d["watch_s"], "residual_ms": d["residual_ms"]}
                 for d in result["dropped"]]
    coarse = result["coarse"]
    agrees = guess is not None and abs(coarse["offset_s"] - guess) <= CLOCKS_AGREE_S
    kept = int(keep.sum())
    return {
        "x": fit.phone_s[keep], "y": fit.watch_s[keep], "offset_s": line["offset_s"], "slope": line["slope"],
        "drift_fitted": bool(fit.drift_fitted and kept >= 3), "kept": kept, "left_out": left_out,
        "rms_ms": float(np.sqrt(np.mean(res_ms[keep] ** 2))) if kept else float("nan"),
        "worst_ms": float(np.abs(res_ms[keep]).max()) if kept else float("nan"),
        "searched": "near the devices' own clock times" if window is not None else "the whole recording",
        "two_line_ups": bool(coarse["ambiguous"]), "sure": bool(not coarse["ambiguous"] or agrees),
    }


def line_up(ta: np.ndarray, tb: np.ndarray, guess: float | None) -> dict[str, Any] | str:
    """Match two lists of sound times and fit the line between their clocks. A string says why it could not.

    With the devices' own clock times known, two searches are run: near those times, and over the whole
    recording. The one that keeps more matched sounds wins, and the one near the clock times wins a draw. So a
    device whose own clock is seconds out cannot pull the answer to a line-up that fits only half the claps.
    """
    windows = (COARSE_WINDOW_S, None) if guess is not None else (None,)
    found = [_line_up_within(ta, tb, guess, w) for w in windows]
    good = [f for f in found if not isinstance(f, str)]
    if not good:
        return "; ".join(str(f) for f in found)
    return max(good, key=lambda f: f["kept"])  # max keeps the first of equals: the search near the clock times


def tie(main: Clip, second: Clip, main_distance_m: float | None = None, second_distance_m: float | None = None,
        events: str = "auto") -> dict[str, Any]:
    """Tie the second clip's sound clock to the phone clip's:  second_s = offset_s + (1 + drift) x phone_s."""
    if events not in EVENT_KINDS:
        raise ValueError(f"events must be one of {EVENT_KINDS}")
    out: dict[str, Any] = {"main": main.name, "second": second.name, "main_device": main.device,
                           "second_device": second.device, "ok": False, "passed": False}
    for clip in (main, second):
        if clip.audio() is None:
            out["why"] = f"{clip.name}: {clip.audio_error}"
            return out
    sa, sb = main.sounds(), second.sounds()
    out["heard"] = {"main": {k: int(v.size) for k, v in sa.items()}, "second": {k: int(v.size) for k, v in sb.items()}}
    both = main_distance_m is not None and second_distance_m is not None
    da = (main_distance_m / DEFAULT_SOUND_SPEED) if both else 0.0
    db = (second_distance_m / DEFAULT_SOUND_SPEED) if both else 0.0
    out["sound_travel_taken_out"] = bool(both)
    out["sound_travel"] = (
        f"taken out ({main_distance_m:.2f} m to the phone, {second_distance_m:.2f} m to the second device)"
        if both else
        f"not taken out. The offset still holds about {MS_PER_M:.1f} ms for every metre of difference\n"
        "    between the two distances from your hands. The spread is not affected.")
    guess = None
    if main.start_unix_s is not None and second.start_unix_s is not None:
        guess = main.start_unix_s - second.start_unix_s  # a sound at UTC T is at T - start on each clip's clock
    tries: list[tuple[str, np.ndarray, np.ndarray]] = []
    if events in ("auto", "claps") and min(sa["claps"].size, sb["claps"].size) >= MIN_MATCHED:
        tries.append(("the claps", sa["claps"], sb["claps"]))
    if events in ("auto", "any"):
        tries.append(("every sharp sound", sa["sharp"], sb["sharp"]))
    got, errors = None, []
    for used, ta, tb in tries:
        attempt = line_up(ta - da, tb - db, guess)
        if isinstance(attempt, str):
            errors.append(f"{used}: {attempt}")
        elif attempt["kept"] < MIN_MATCHED:
            errors.append(f"{used}: only {attempt['kept']} stay close to one line")
        else:
            got, out["used"] = attempt, used
            out["heard_used"] = {"main": int(ta.size), "second": int(tb.size)}
            break
    if got is None:
        if not tries:
            errors.append("fewer than 3 claps were recognised in one of the recordings (a run of claps is 3 to 8 "
                          "sharp sounds, evenly spaced 0.2 to 0.8 s apart)")
        out["why"] = ("too few sounds line up between the two recordings (" + "; ".join(errors) + "). Clap three "
                      "times, sharply and evenly, where both devices can hear, at the start and again at the end.")
        return out
    x, kept, n_out = got["x"], got["kept"], len(got["left_out"])
    mid = float(x.mean())
    sigma = float(np.sqrt(np.sum((got["y"] - (got["offset_s"] + got["slope"] * x)) ** 2)
                          / max(1, kept - (2 if got["drift_fitted"] else 1))))
    out.update({
        "ok": True,
        "model": "second_s = offset_s + (1 + drift_ppm / 1e6) * phone_s, each on its own clip's sound clock",
        "matched": kept,
        "left_out": got["left_out"],
        "offset_s": got["offset_s"],
        "offset_mid_s": got["offset_s"] + (got["slope"] - 1.0) * mid,
        "t_mid_s": mid,
        "offset_mid_unc_ms": 1000.0 * sigma / np.sqrt(kept),
        "drift_ppm": (got["slope"] - 1.0) * 1e6,
        "drift_fitted": got["drift_fitted"],
        "rms_ms": got["rms_ms"],
        "worst_ms": got["worst_ms"],
        "span_s": float(np.ptp(x)),
        "searched": got["searched"],
        "two_line_ups": got["two_line_ups"],
        "sure": got["sure"],
        "pairs": [{"main_s": round(float(a + da), 5), "second_s": round(float(b + db), 5)}
                  for a, b in zip(x, got["y"])],
    })
    if guess is not None:
        # What the two devices' own UTC clocks said against what the sound says, at the middle of the claps.
        out["own_clocks_off_ms"] = 1000.0 * (out["offset_mid_s"] - guess)
    out["passed"] = bool(kept >= MIN_MATCHED and out["rms_ms"] <= PASS_RMS_MS and got["sure"]
                         and kept >= MIN_KEPT_SHARE * (kept + n_out))
    return out


def _runs(times: list[float]) -> list[list[float]]:
    runs: list[list[float]] = []
    for t in sorted(times):
        if runs and t - runs[-1][-1] <= RUN_GAP_S:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _meets(clip: Clip, onsets_s: list[float], delay_s: float,
           pose_fn: Callable[..., dict]) -> tuple[list[float | None], float]:
    """For each clap sound, when the hands met in this clip's picture (on its sound clock), and the frame rate."""
    parts = [pose_fn(str(clip.path), start_s=max(0.0, r[0] - POSE_PAD_S), end_s=r[-1] + POSE_PAD_S)
             for r in _runs(onsets_s)]
    t = np.concatenate([np.asarray(p["t"], float) for p in parts])
    gap = palm_gap(np.concatenate([np.asarray(p["img"], float) for p in parts]))
    info = clip.info()
    t = t + (info.get("video_start_s", 0.0) - info.get("audio_start_s", 0.0))  # frames onto the sound clock
    return [meet_time(t, gap, o - delay_s) for o in onsets_s], float(parts[0]["fps"])


def _default_pose_fn() -> Callable[..., dict]:
    from pipeline.pose import extract_raw  # MediaPipe and OpenCV load only when the pictures are needed

    return extract_raw


def picture_check(main: Clip, second: Clip, t: dict[str, Any], main_distance_m: float | None = None,
                  second_distance_m: float | None = None, pose_fn: Callable[..., dict] | None = None) -> dict[str, Any]:
    """Compare the two cameras' pictures of each clap with the sound tie t (from tie())."""
    out: dict[str, Any] = {"ok": False, "claps": len(t.get("pairs", [])), "seen_by_both": 0}
    if not t.get("ok"):
        out["why"] = "there is no sound tie to compare the pictures with"
        return out
    both = main_distance_m is not None and second_distance_m is not None
    da = (main_distance_m / DEFAULT_SOUND_SPEED) if both else 0.0
    db = (second_distance_m / DEFAULT_SOUND_SPEED) if both else 0.0
    try:
        fn = pose_fn or _default_pose_fn()
        meets_a, fps = _meets(main, [p["main_s"] for p in t["pairs"]], da, fn)
        meets_b, _ = _meets(second, [p["second_s"] for p in t["pairs"]], db, fn)
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        out["why"] = f"the pictures could not be read ({exc})"
        return out
    slope = 1.0 + t["drift_ppm"] * 1e-6
    rows = []
    for ma, mb in zip(meets_a, meets_b):
        if ma is None or mb is None:
            continue
        by_pictures = mb - ma  # second clock minus phone clock at the moment the hands met
        by_sound = t["offset_s"] + (slope - 1.0) * ma
        rows.append(1000.0 * (by_pictures - by_sound))
    out["seen_by_both"] = len(rows)
    if not rows:
        out["why"] = "no clap was seen by both cameras (both hands have to be in both pictures)"
        return out
    med = float(np.median(rows))
    frame_ms = 1000.0 / fps
    # The usual error of a median of n values: 1.2533 * standard deviation / sqrt(n). None with fewer than 3 claps.
    unc = 1.2533 * float(np.std(rows, ddof=1)) / np.sqrt(len(rows)) if len(rows) >= 3 else None
    out.update({
        "ok": True,
        "pictures_minus_sound_ms": med,
        "pictures_minus_sound_frames": med / frame_ms,
        "uncertainty_ms": unc,
        "spread_ms": float(np.max(np.abs(np.asarray(rows) - med))),
        "frame_ms": frame_ms,
        "per_clap_ms": [round(r, 3) for r in rows],
        "sound_travel_taken_out": bool(both),
    })
    if both:
        out["agrees"] = bool(abs(med) <= frame_ms)
    else:
        # sound offset = true offset + (second distance - phone distance) / c, so pictures - sound gives the rest
        out["phone_further_by_m"] = med / 1000.0 * DEFAULT_SOUND_SPEED
        out["phone_further_unc_m"] = None if unc is None else unc / 1000.0 * DEFAULT_SOUND_SPEED
    return out


def watch_path(main: Clip) -> Path | None:
    """The watch's files for this phone clip: <clip>_watch (a folder) or <clip>_watch.zip beside it."""
    for name in (f"{main.path.stem}_watch", f"{main.path.stem}_watch.zip"):
        p = main.path.with_name(name)
        if p.exists():
            return p
    return None


def watch_tie(main: Clip, distance_m: float | None = None) -> dict[str, Any] | None:
    """The repo's own watch sync for the phone clip, or None when the clip has no watch files beside it."""
    watch = watch_path(main)
    if watch is None:
        return None
    out: dict[str, Any] = {"clip": main.name, "watch": watch.name, "ok": False, "passed": False}
    try:
        result = sync_files(main.path, watch, distance_m=distance_m, events="auto")
    except (ValueError, OSError, RuntimeError) as exc:  # SlowedAudioError and SyncFitError are ValueErrors
        out["why"] = str(exc)
        return out
    rms, n = result.get("rms_ms"), int(result.get("n_impacts") or 0)
    out.update({"ok": True, "label": result.get("label"), "rms_ms": rms, "worst_ms": result.get("worst_ms"),
                "matched": n, "offset_mid_s": result.get("offset_mid_s"), "drift_ppm": result.get("drift_ppm"),
                "drift_fitted": result.get("drift_fitted"), "summary": sync_summary(result)})
    out["passed"] = bool(rms is not None and rms <= WATCH_PASS_RMS_MS and n >= MIN_MATCHED)
    return out


def facts(clip: Clip) -> str:
    """One line on what the device recorded, from its sidecar."""
    if clip.sidecar is None:
        return f"{clip.name}: no .json sidecar beside it (clock time from {clip.start_basis})"
    try:
        s = sidecar_summary(clip.sidecar)
    except (KeyError, TypeError, ValueError):
        return f"{clip.name}: {clip.device}, sidecar could not be read in full"
    bits = [clip.device, str(s["resolution"])]
    fps = s["fps_measured"] if s["fps_measured"] is not None else s["fps_set"]
    if isinstance(fps, (int, float)):
        bits.append(f"{fps:.1f} frames a second")
    if s["shutter"]:
        bits.append(f"shutter {s['shutter']} s")
    bits.append(f"{s['dropped']} dropped frame{'' if s['dropped'] == 1 else 's'}")
    line = f"{clip.name}: " + ", ".join(bits)
    for problem in s["problems"]:
        line += f"\n      note: {problem}"
    return line


def label_of(clips: list[Clip], watches: list[dict[str, Any]]) -> str:
    """MOCK when any clip is made-up sound (its name or its sidecar says so) or the watch file is, else MEASURED."""
    for c in clips:
        if "mock" in c.name.lower() or "synthetic" in c.name.lower() or (c.sidecar or {}).get("mock") is True:
            return "MOCK"
    return "MOCK" if any(w.get("label") == "MOCK" for w in watches) else "MEASURED"


def run(paths: list[str | Path], main_distance_m: float | None = None, second_distance_m: float | None = None,
        watch_distance_m: float | None = None, main_device: str = "iPhone", events: str = "auto",
        video_check: bool = False, every_pair: bool = False,
        pose_fn: Callable[..., dict] | None = None) -> dict[str, Any]:
    """The whole test as one record. Raises HomeTestError when the clips can't be used at all."""
    named = [Path(p).expanduser() for p in paths]
    if len(named) == 2 and all(p.is_file() for p in named):  # two clips named: the phone's first
        clips, skipped = find_clips(paths)
        if len(clips) != 2:
            raise HomeTestError("give two different clips, the phone's first, or give a folder")
        pairs, left = [(clips[0], clips[1])], []
    else:
        clips, skipped = find_clips(paths)
        pairs, left = pair_clips(clips, main_device)
    older = [] if every_pair else pairs[:-1]
    checked = pairs if every_pair else pairs[-1:]
    ties = []
    for a, b in checked:
        t = tie(a, b, main_distance_m, second_distance_m, events)
        if video_check:
            t["pictures"] = picture_check(a, b, t, main_distance_m, second_distance_m, pose_fn)
        ties.append(t)
    watches = [w for w in (watch_tie(a, watch_distance_m) for a, _ in checked) if w is not None]
    used = [c for pair in checked for c in pair]
    return {
        "report_only": True,
        "label": label_of(used or clips, watches),
        "clips": [facts(c) for c in (used or clips)],
        "pairs": ties,
        "watch": watches,
        "older_takes": [f"{a.name} with {b.name}" for a, b in older],
        "unpaired": [c.name for c in left],
        "skipped_no_sidecar": skipped,
        "passed": bool(ties) and all(t["passed"] for t in ties) and all(w["passed"] for w in watches),
        "bars": {"cameras_rms_ms": PASS_RMS_MS, "watch_rms_ms": WATCH_PASS_RMS_MS, "min_matched": MIN_MATCHED,
                 "min_kept_share": round(MIN_KEPT_SHARE, 3)},
    }


def _tie_lines(t: dict[str, Any]) -> list[str]:
    lines = ["", f"Sound tie: {t['second']} ({t['second_device']}) against {t['main']} ({t['main_device']})"]
    if not t["ok"]:
        return lines + [f"  FAIL: {t['why']}"]
    n_out = len(t["left_out"])
    lines.append(f"  used {t['used']}: {t['heard_used']['main']} on the phone, {t['heard_used']['second']} on the "
                 f"second device, {t['matched']} matched"
                 + (f", {n_out} left out as too far from the line" if n_out else ""))
    lines.append(f"  the two clocks tie to {t['rms_ms']:.2f} ms (rms), worst {t['worst_ms']:.2f} ms, over "
                 f"{t['span_s']:.0f} s. One frame at 240 a second is 4.17 ms.")
    if t["drift_fitted"]:
        lines.append(f"  drift between the two clocks: {t['drift_ppm']:.1f} parts per million")
    else:
        lines.append("  drift between the two clocks: not measured. It needs 3 claps at each end, 60 s or more apart.")
    if "own_clocks_off_ms" in t:
        lines.append(f"  the devices' own clock times were {abs(t['own_clocks_off_ms']):.0f} ms away from what the "
                     "sound says. That is why the tie uses sound.")
    lines.append(f"  sound travel: {t['sound_travel']}")
    if t["passed"]:
        lines.append(f"  PASS: the second device's frames can be put on the phone's clock (bar: {PASS_RMS_MS:g} ms)")
    elif not t["sure"]:
        lines.append("  FAIL: two ways of lining the claps up fit nearly as well, and the devices' own clocks do not "
                     "settle it. Clap exactly three times at each end.")
    elif t["rms_ms"] > PASS_RMS_MS:
        lines.append(f"  FAIL: the spread is above {PASS_RMS_MS:g} ms. Clap sharply, in the open, where both devices "
                     "hear your hands directly.")
    else:
        lines.append(f"  FAIL: {n_out} of {t['matched'] + n_out} matched sounds had to be left out, which is too "
                     "many to trust the line. Record it again.")
    p = t.get("pictures")
    if p is not None:
        lines.append("  Picture check (where the hands meet in each video):")
        if not p["ok"]:
            lines.append(f"    not done: {p['why']}")
        else:
            unc = p["uncertainty_ms"]
            give = "" if unc is None else f", give or take {unc:.1f} ms"
            seen = f"    {p['seen_by_both']} of {p['claps']} claps seen by both cameras. "
            if p["sound_travel_taken_out"]:
                lines.append(seen + f"The pictures and the sound tie differ by {p['pictures_minus_sound_ms']:+.1f} ms "
                             f"({p['pictures_minus_sound_frames']:+.2f} of a frame){give}.")
                lines.append("    " + ("AGREES: within one frame." if p["agrees"] else
                                       "CHECK THIS: more than one frame apart. Measure both distances again, then "
                                       "tell Claude."))
            else:
                d, du = p["phone_further_by_m"], p["phone_further_unc_m"]
                lines.append(seen + f"The pictures put the second device's clock {p['pictures_minus_sound_ms']:+.1f} "
                             f"ms from the sound tie{give}.")
                lines.append(f"    Sound travel explains that if the {'phone' if d >= 0 else 'second device'} was "
                             f"about {abs(d):.1f} m" + ("" if du is None else f" (give or take {du:.1f} m)")
                             + " further from your hands than the other one. Give both distances to check.")
    return lines


def format_report(r: dict[str, Any]) -> str:
    lines = [f"Second camera home test ({r['label']}, report only)", "", "What each device recorded:"]
    lines += [f"  {c}" for c in r["clips"]]
    for t in r["pairs"]:
        lines += _tie_lines(t)
    for w in r["watch"]:
        lines += ["", f"Watch tie: {w['watch']} against {w['clip']}"]
        if not w["ok"]:
            lines.append(f"  FAIL: {w['why']}")
            continue
        lines += [f"  {line.strip()}" for line in w["summary"].splitlines()]
        lines.append(f"  {'PASS' if w['passed'] else 'FAIL'}: the bar is {WATCH_PASS_RMS_MS:g} ms (rms) with "
                     f"{MIN_MATCHED} or more matched knocks")
    if r["pairs"] and not r["watch"]:
        lines += ["", "Watch tie: not done. There are no watch files beside the phone's clip (<clip>_watch or "
                      "<clip>_watch.zip): the Watch switch was off, or the files have not arrived yet."]
    notes = []
    if not r["pairs"]:
        notes.append("no phone clip overlaps a second-device clip in time. Were both recording at once?")
    if r["older_takes"]:
        notes.append("older takes not checked (add --all): " + "; ".join(r["older_takes"]))
    if r["unpaired"]:
        notes.append("clips with no partner: " + ", ".join(r["unpaired"]))
    if r["skipped_no_sidecar"]:
        notes.append(f"{len(r['skipped_no_sidecar'])} other video file(s) in the folder have no GhostCapture "
                     "sidecar and were not opened")
    if notes:
        lines += [""] + [f"Note: {n}" for n in notes]
    devices = "all three devices" if r["watch"] else "both cameras"
    lines += ["", f"RESULT: {devices} on one clock: {'yes' if r['passed'] else 'not yet'}"]
    return "\n".join(lines)


def _plain(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="a folder holding both devices' clips, or two clips (the phone's first)")
    ap.add_argument("--main-distance-m", type=float, help="from your hands to the phone, metres")
    ap.add_argument("--second-distance-m", type=float, help="from your hands to the second device, metres")
    ap.add_argument("--watch-distance-m", type=float, help="from your hands to the phone, for the watch tie")
    ap.add_argument("--events", choices=EVENT_KINDS, default="auto",
                    help="which sounds tie the cameras: the claps, every sharp sound, or the claps when there are some")
    ap.add_argument("--video-check", action="store_true",
                    help="also compare the frames where the hands meet in the two videos (about a minute)")
    ap.add_argument("--all", action="store_true", help="check every pair of clips, not only the newest")
    ap.add_argument("--main-device", default="iPhone", help="how the phone's device model starts (default iPhone)")
    ap.add_argument("--json", help="also write the report here as JSON")
    args = ap.parse_args(argv)
    if (args.main_distance_m is None) != (args.second_distance_m is None):
        ap.error("give both --main-distance-m and --second-distance-m, or neither")
    watch_distance = args.watch_distance_m if args.watch_distance_m is not None else args.main_distance_m
    if args.video_check:
        print("Reading the pictures around each clap in both videos. This takes about a minute.", file=sys.stderr)
    try:
        report = run(args.paths, args.main_distance_m, args.second_distance_m, watch_distance, args.main_device,
                     args.events, args.video_check, args.all)
    except HomeTestError as exc:
        print(f"Could not run the test: {exc}", file=sys.stderr)
        return 2
    print(format_report(report))
    if args.json:
        out = Path(args.json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1, default=_plain) + "\n", encoding="utf-8")
        print(f"Wrote {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
