"""Put the watch on the phone's clock for one clip, and write sync.json.

    python -m sync.run <clip.mov or sound.wav> <watch export folder or .zip> \\
        [--distance-m 4.0 | --geometry session.yaml] [--events auto|impacts|claps|any] \\
        [--guess-s S] [--window-s 3] [--video-check] [--fallback] [--hand right] [--json sync.json]

The phone's audio clock is the master. Sounds the watch also felt (racket impacts, claps)
are matched to the watch's knocks, and a straight line (offset and drift) maps watch time
onto phone time. See sync/clocks.py for the fit and sync/watch.py for the knock timing.

- The sound's travel time is taken off each phone event: --distance-m (phone to where the
  knocks happen) or --geometry (the session's contact-to-phone distance). Without either,
  it is left in, and the offset then includes about 2.9 ms per metre; sync.json says so.
- The first guess for the offset comes from the clocks: the clip's start (the GhostCapture
  sidecar's clock.first_audio_sample_utc_ms, or the file's creation time) minus the watch
  export's start. The match searches +-3 s around it, and the whole recording when there
  is no guess or nothing lines up near it.
- --video-check compares each clap's sound with the frame where the hands meet (pose).
- --fallback: with no knocks to match, line up the watch's turning speed with the
  forearm's from the video instead (coarser; sync/fallback.py).

Slowed-down slow-motion audio is refused, as everywhere else. A MOCK watch export or
synthetic audio makes the whole output MOCK.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from acoustic.audio import Audio, SlowedAudioError, assert_real_time, load_audio
from acoustic.events import LABELS, RACKET_MIN_SCORE_DB, feed_log, label_events
from acoustic.geometry import DEFAULT_SOUND_SPEED, Geometry, feed_type, load_geometry
from acoustic.onsets import onsets
from acoustic.slowed import MIN_IMPACTS, impact_high_vs_mid_db
from capture.sidecar import first_audio_utc_ms
from sync.clap_check import clap_check
from sync.clocks import COARSE_WINDOW_S, SyncFitError, fit_clocks
from sync.fallback import FallbackError, forearm_speed_dps, motion_offset
from sync.interp import turn_dps_at
from sync.watch import export_start_unix_s, watch_events
from wrist.load import Recording, load_recording

EVENT_KINDS = ("auto", "impacts", "claps", "any")
CLAP_RUN_GAP_S = 2.0
FALLBACK_SPAN_S = 90.0
MODEL = "watch_s = offset_s + (1 + drift_ppm / 1e6) * phone_s, phone_s on the clip's audio clock"


def media_info(path: str | Path) -> dict[str, Any]:
    """Stream start times, the length and the creation time from ffprobe ({} for a .wav or when ffprobe is missing)."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        return {}
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                              "stream=codec_type,start_time,avg_frame_rate:format=duration:format_tags", "-of", "json",
                              str(path)],
                             capture_output=True, text=True, timeout=60, check=True)
        data = json.loads(out.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return {}
    info: dict[str, Any] = {}
    for s in data.get("streams", []):
        kind = s.get("codec_type")
        if kind in ("audio", "video") and f"{kind}_start_s" not in info:
            try:
                info[f"{kind}_start_s"] = float(s.get("start_time"))
            except (TypeError, ValueError):
                pass
    try:
        info["duration_s"] = float(data.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        pass
    tags = {k.lower(): v for k, v in (data.get("format", {}).get("tags") or {}).items()}
    for key in ("com.apple.quicktime.creationdate", "creation_time"):
        if key in tags:
            try:
                info["created_unix_s"] = datetime.fromisoformat(tags[key].replace("Z", "+00:00")).timestamp()
                info["created_basis"] = key
                break
            except ValueError:
                continue
    return info


def phone_start_unix_s(clip: Path, info: dict[str, Any]) -> tuple[float | None, str]:
    """Wall-clock time of the clip's first audio sample, and where it came from."""
    sidecar = clip.with_suffix(".json")
    if sidecar.exists():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            # GhostCapture writes it under "clock"; a flat key is read too.
            ms = first_audio_utc_ms(data) or data.get("first_audio_sample_utc_ms")
            if ms is not None:
                return float(ms) / 1000.0, f"GhostCapture sidecar {sidecar.name}"
        except (OSError, ValueError, AttributeError):
            pass
    if "created_unix_s" in info:
        return info["created_unix_s"], f"file creation time ({info['created_basis']}, to the second)"
    return None, "no clock time for the clip"


def sound_delay(geometry: Geometry | None, distance_m: float | None) -> tuple[float, float | None, str]:
    c = geometry.c if geometry is not None else DEFAULT_SOUND_SPEED
    if distance_m is not None:
        return distance_m / c, distance_m, f"distance given ({distance_m:.2f} m) at {c:.1f} m/s"
    if geometry is not None:
        d = geometry.distances()["d2_m"]
        return d / c, d, f"session geometry: contact to phone {d:.2f} m at {c:.1f} m/s"
    return 0.0, None, "no distance given: the offset includes the sound's travel time (about 2.9 ms per metre)"


def _label_counts(events: list) -> dict[str, int]:
    return {lab: sum(e.label == lab for e in events) for lab in LABELS}


def phone_events(audio: Audio, kind: str, geometry: Geometry | None,
                 found: list | None = None, feed: str | None = None) -> tuple[list[float], dict[str, Any], list[float]]:
    """Onset times (audio clock) of the sounds the watch should also have felt, plus label counts and clap times.

    impacts: racket hits only (drives, not feeds). claps: claps only. any: every strong
    onset. auto: racket hits, feeds and claps, since the watch can feel all three.
    feed: session.yaml's feed for this clip (tap, drop or none), passed to the labelling.
    """
    found = onsets(audio) if found is None else found
    events = label_events(found, audio=audio, geometry=geometry, feed=feed)
    claps = [e.t for e in events if e.label == "clap"]
    if kind == "impacts":
        chosen = [e.t for e in events if e.label == "racket"]
    elif kind == "claps":
        chosen = claps
    elif kind == "any":
        chosen = [o.t for o in found if o.score_db >= RACKET_MIN_SCORE_DB]
    else:
        chosen = [e.t for e in events if e.label in ("racket", "feed", "clap")]
    return sorted(chosen), {"onsets": len(found), **_label_counts(events)}, claps


def _clap_runs(times: list[float]) -> list[list[float]]:
    runs: list[list[float]] = []
    for t in sorted(times):
        if runs and t - runs[-1][-1] <= CLAP_RUN_GAP_S:
            runs[-1].append(t)
        else:
            runs.append([t])
    return runs


def _pose_over(pose_fn: Callable[..., dict], clip: Path, spans: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    parts = [pose_fn(str(clip), start_s=max(0.0, a), end_s=b) for a, b in spans]
    return {"fps": parts[0]["fps"], "t": np.concatenate([p["t"] for p in parts]),
            "img": np.concatenate([p["img"] for p in parts]), "world": np.concatenate([p["world"] for p in parts])}


def _default_pose_fn() -> Callable[..., dict]:
    from pipeline.pose import extract_raw  # MediaPipe and OpenCV load only when the video is needed

    return extract_raw


def _r(x: float | None, nd: int) -> float | None:
    return None if x is None else round(float(x), nd)


def sync_files(clip: str | Path, watch: str | Path, *, geometry: Geometry | None = None, distance_m: float | None = None,
               events: str = "auto", guess_s: float | None = None, window_s: float = COARSE_WINDOW_S,
               video_check: bool = False, fallback: bool = False, hand: str | None = None,
               drift_ppm: float = 0.0, pose_fn: Callable[..., dict] | None = None,
               recording: Recording | None = None) -> dict[str, Any]:
    clip, watch = Path(clip), Path(watch)
    if events not in EVENT_KINDS:
        raise ValueError(f"events must be one of {EVENT_KINDS}")
    audio = load_audio(clip, check_slowed=False)
    _, n_sharp = impact_high_vs_mid_db(audio)
    if n_sharp < MIN_IMPACTS:
        if not fallback:
            raise SyncFitError(f"only {n_sharp} sharp sounds in {clip.name}: nothing to match the watch's knocks to. "
                               "Try --fallback (motion from the video).")
        # Nothing sharp to check the sound with, and the motion fallback does not use the sound.
        # (A slowed-down video would not line up with the watch's turning either.)
        audio_check = f"not checked: only {n_sharp} sharp sounds"
    else:
        assert_real_time(audio)  # SlowedAudioError for a slowed-down render
        audio_check = "real time (sharp sounds keep their high frequencies)"
    info = media_info(clip)
    rec = recording if recording is not None else load_recording(watch)
    mock = bool(rec.mock) or "synthetic" in audio.source.lower() or "mock" in audio.source.lower()
    delay, dist, delay_basis = sound_delay(geometry, distance_m)
    found = onsets(audio)
    feed = feed_type(geometry, clip) if geometry is not None else None
    heard, counts, claps = phone_events(audio, events, geometry, found, feed)
    phone_t = [t - delay for t in heard]
    w_kinds = ("swing",) if events == "impacts" else ("swing", "still")
    wev = watch_events(rec, kinds=w_kinds)
    watch_t = [e.t for e in wev]

    p_start, p_basis = phone_start_unix_s(clip, info)
    w_start = export_start_unix_s(watch)
    if guess_s is not None:
        guess, guess_basis = guess_s, "given on the command line"
    elif p_start is not None and w_start is not None:
        guess, guess_basis = p_start - w_start, f"{p_basis} minus the watch export's start time"
    else:
        guess, guess_basis = 0.0, f"no guess ({p_basis}; watch start {'known' if w_start else 'unknown'})"
    window: float | None = window_s if (guess_s is not None or (p_start is not None and w_start is not None)) else None

    out: dict[str, Any] = {
        "label": "MOCK" if mock else "MEASURED",
        "model": MODEL,
        "sound_delay_ms": round(1000 * delay, 3),
        "sound_delay_basis": delay_basis,
        "distance_m": _r(dist, 3),
        "events": {"kind": events, "phone_labels": counts, "n_phone_events": len(phone_t),
                   "n_watch_events": len(watch_t),
                   "watch_kinds": {k: sum(e.kind == k for e in wev) for k in ("swing", "still")}},
        "coarse": {"guess_s": round(guess, 4), "guess_basis": guess_basis, "window_s": window},
        "video_check": None,
        "fallback": None,
        "source": {"clip": str(clip), "watch": str(watch), "audio_rate_hz": audio.rate, "watch_rate_hz": round(rec.rate_hz, 2),
                   "watch_mock": bool(rec.mock), "audio_check": audio_check, "video_minus_audio_ms": None},
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if "audio_start_s" in info and "video_start_s" in info:
        out["source"]["video_minus_audio_ms"] = round(1000 * (info["video_start_s"] - info["audio_start_s"]), 3)

    fit_result = None
    errors = []
    for w in ([window, None] if window is not None else [None]):
        try:
            res = fit_clocks(phone_t, watch_t, guess=guess, window=w, drift_ppm=drift_ppm)
        except SyncFitError as exc:
            errors.append(str(exc))
            continue
        if res["coarse"]["ambiguous"] and w is not None:
            errors.append(f"ambiguous match within {w} s of the guess")
            continue
        fit_result = res
        out["coarse"]["searched_whole_recording"] = w is None
        break

    if fit_result is not None:
        f = fit_result["fit"]
        out.update({
            "method": f"{events} knocks matched to sounds",
            "offset_s": round(f.offset_s, 6),
            "offset_unc_ms": round(1000 * f.offset_unc_s, 3),
            "offset_mid_s": round(f.offset_mid_s, 6),
            "t_mid_s": round(f.x_mean, 3),
            "offset_mid_unc_ms": round(1000 * f.offset_mid_unc_s, 3),
            "drift_ppm": round(f.drift_ppm, 2),
            "drift_fitted": f.drift_fitted,
            "drift_unc_ppm": _r(f.drift_unc_ppm, 2),
            "rms_ms": round(fit_result["rms_ms"], 3),
            "worst_ms": round(fit_result["worst_ms"], 3),
            "n_impacts": f.n,
            "span_s": round(float(np.ptp(f.phone_s)), 2),
            "pairs": fit_result["pairs"],
            "rejected": fit_result["dropped"],
        })
        out["coarse"].update({k: fit_result["coarse"][k] for k in ("count", "runner_up_count", "ambiguous")})
        out["coarse"]["offset_s"] = round(fit_result["coarse"]["offset_s"], 4)
        if not f.drift_fitted:
            out["drift_note"] = (f"held at {drift_ppm:g} ppm (+-{f.drift_prior_unc_ppm:g} ppm in the uncertainty): "
                                 "fewer than 8 matched events (and not 3 near each end) or under 60 s between "
                                 "the first and last")
        # With the clocks lined up, the watch's turning speed tells feeds from drives. Logged, not used for the fit.
        relabelled = label_events(found, audio=audio, geometry=geometry, watch_turn_dps=turn_dps_at(f, rec), feed=feed)
        out["events"]["phone_labels_with_watch"] = _label_counts(relabelled)
        out["feeds"] = feed_log(relabelled)
    elif fallback:
        out.update(_fallback(clip, rec, guess, window, hand or (geometry.hand if geometry else "right"), drift_ppm,
                             pose_fn or _default_pose_fn(), info, errors))
    else:
        raise SyncFitError("; ".join(errors) + ". Try --fallback (motion from the video) or check the recordings.")

    if video_check:
        out["video_check"] = _video_check(clip, claps or heard, delay, pose_fn or _default_pose_fn(), info)
    return out


def _fallback(clip: Path, rec: Recording, guess: float, window: float | None, hand: str, drift_ppm: float,
              pose_fn: Callable[..., dict], info: dict[str, Any], errors: list[str]) -> dict[str, Any]:
    pose = _pose_over(pose_fn, clip, [(0.0, FALLBACK_SPAN_S)])
    shift = (info.get("video_start_s", 0.0) - info.get("audio_start_s", 0.0)) if info else 0.0
    t = pose["t"] + shift
    v = forearm_speed_dps(t, pose["world"], hand)
    wt = rec.t
    ws = np.degrees(np.linalg.norm(rec.gyro, axis=1))
    frame_s = 1.0 / float(pose["fps"])
    try:
        if window is None or window > 5.0:  # coarse pass on a 20 Hz grid, then the fine one
            span = window if window is not None else float(rec.t[-1] + t[-1])
            rough = motion_offset(t, v, wt, ws, guess=guess, window=span, frame_s=frame_s, grid_hz=20.0)
            guess, window = rough["offset_s"], 0.5
        mo = motion_offset(t, v, wt, ws, guess=guess, window=window, frame_s=frame_s)
    except FallbackError as exc:
        raise SyncFitError("; ".join(errors + [str(exc)])) from exc
    mid = float(np.nanmean(t))
    return {
        "method": "motion (coarser): watch turning speed lined up with the forearm's from the video",
        "offset_s": round(mo["offset_s"] - drift_ppm * 1e-6 * mid, 6),
        "offset_unc_ms": round(1000 * mo["unc_s"], 3),
        "offset_mid_s": round(mo["offset_s"], 6),
        "t_mid_s": round(mid, 3),
        "offset_mid_unc_ms": round(1000 * mo["unc_s"], 3),
        "drift_ppm": drift_ppm,
        "drift_fitted": False,
        "drift_unc_ppm": None,
        "drift_note": "the motion fallback does not fit drift",
        "rms_ms": None,
        "worst_ms": None,
        "n_impacts": 0,
        "pairs": [],
        "rejected": [],
        "fallback": {k: mo[k] for k in ("peak_r", "parts", "part_lags_s", "unc_basis")} | {
            "why": "; ".join(errors), "hand": hand, "pose_span_s": [0.0, FALLBACK_SPAN_S]},
    }


def _video_check(clip: Path, clap_onsets: list[float], delay: float, pose_fn: Callable[..., dict],
                 info: dict[str, Any]) -> dict[str, Any]:
    if not clap_onsets:
        return {"claps": 0, "note": "no claps heard, so there is nothing to check against the video"}
    runs = _clap_runs(clap_onsets)
    pose = _pose_over(pose_fn, clip, [(r[0] - 0.5, r[-1] + 0.5) for r in runs])
    shift = (info.get("video_start_s", 0.0) - info.get("audio_start_s", 0.0)) if info else 0.0
    return clap_check(clap_onsets, delay, pose["t"], pose["img"], float(pose["fps"]), video_minus_audio_s=shift)


def _plain(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serializable")


def write_sync_json(path: str | Path, result: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, default=_plain) + "\n", encoding="utf-8")
    return path


def summary(result: dict[str, Any]) -> str:
    lines = [f"{result['label']}: {result['method']}"]
    if result.get("rms_ms") is not None:
        lines.append(f"  {result['n_impacts']} matched over {result['span_s']} s: rms {result['rms_ms']:.2f} ms, "
                     f"worst {result['worst_ms']:.2f} ms")
    lines.append(f"  offset {result['offset_mid_s']:.4f} s at phone {result['t_mid_s']:.1f} s "
                 f"(+-{result['offset_mid_unc_ms']:.2f} ms); drift {result['drift_ppm']:.1f} ppm"
                 f"{'' if result['drift_fitted'] else ' (held, not fitted)'}")
    lines.append(f"  sound delay {result['sound_delay_ms']:.2f} ms: {result['sound_delay_basis']}")
    if result.get("rejected"):
        lines.append(f"  {len(result['rejected'])} matched pairs left out as too far from the line (listed in the JSON)")
    vc = result.get("video_check")
    if vc and vc.get("median_frames") is not None:
        lines.append(f"  video check: {vc['seen']} of {vc['claps']} claps, sound minus picture "
                     f"{vc['median_frames']:+.2f} frames ({vc['median_ms']:+.2f} ms) median")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("clip", help="the phone's clip (.mov) or its sound (.wav)")
    ap.add_argument("watch", help="the watch's Sensor Logger export (folder or .zip)")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--distance-m", type=float, help="phone to where the knocks happen, metres")
    where.add_argument("--geometry", help="session.yaml (uses the contact-to-phone distance)")
    ap.add_argument("--events", choices=EVENT_KINDS, default="auto")
    ap.add_argument("--guess-s", type=float, help="first guess for watch minus phone time, s")
    ap.add_argument("--window-s", type=float, default=COARSE_WINDOW_S)
    ap.add_argument("--video-check", action="store_true", help="compare clap sounds with the frames where the hands meet")
    ap.add_argument("--fallback", action="store_true", help="with no knocks, line up motion from the video instead")
    ap.add_argument("--hand", choices=("right", "left"))
    ap.add_argument("--json", help="write sync.json here")
    args = ap.parse_args(argv)
    geometry = load_geometry(args.geometry) if args.geometry else None
    try:
        result = sync_files(args.clip, args.watch, geometry=geometry, distance_m=args.distance_m, events=args.events,
                            guess_s=args.guess_s, window_s=args.window_s, video_check=args.video_check,
                            fallback=args.fallback, hand=args.hand)
    except (SlowedAudioError, SyncFitError) as exc:
        print(f"Could not sync: {exc}", file=sys.stderr)
        return 1
    print(summary(result))
    if args.json:
        print(f"Wrote {write_sync_json(args.json, result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
