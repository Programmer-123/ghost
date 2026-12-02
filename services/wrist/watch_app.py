"""Recordings from the GhostCapture watch app (apps/GhostCapture/GhostCaptureWatch).

The watch app writes one folder per block, and the phone saves it next to the clip:

    GC_<stamp>_<block>_watch/WristMotion.csv   Sensor Logger's watch layout, so wrist.load,
                                               wrist.watch_export and sync.run read it unchanged
    GC_<stamp>_<block>_watch/watch.json        its sidecar (schema ghostcapture-watch/1)

GC_<stamp>_<block> is the clip's own name (GC_<stamp>_<block>.mov) when the phone's record
button started the watch. A recording started on the watch itself is GCW_<stamp>_watch and
pairs with a clip by time only. The phone's Share button sends the folder as a .zip; this
module and the loaders read either.

Clock pings. At the start and the end of each recording the watch pings the phone over
WatchConnectivity and keeps four times per ping: it sent the ping at t1 (watch uptime), the
phone received it at t2 and replied at t3 (the phone's capture clock, the one the clip
sidecar's clock.first_video_pts_s and first_audio_pts_s are on), and the reply was back at t4
(watch uptime). One ping gives

    offset = phone clock - watch uptime = ((t2 - t1) + (t3 - t4)) / 2

and that is off by at most half the ping's round trip, (t4 - t1) - (t3 - t2). The minimum-
delay rule keeps the ping with the shortest round trip in each burst. Bluetooth round trips
are tens of milliseconds, so this is a first guess and a cross-check only: the claps stay
the fine sync (sync.run), with the 3 ms target (C3).

The phone keeps its own copy of the pings, <clip base>.watchclock.json beside the clip (the
clip sidecar's watch.clock_file), with the chosen offset and its +- half round trip bound. It
has the same "clock" keys as watch.json, so everything here reads either.

    python -m wrist.watch_app <watch folder or .zip> [--clip <clip .mov or its .json>]

prints the recording's numbers and, with --clip, the first guess to hand sync.run as
--guess-s, in sync.run's model: watch_s = offset_s + (1 + drift_ppm / 1e6) * phone_s.

    python -m wrist.watch_app compare --folder ../data/raw/bench-watch --distance-m 1.5

is the bench test of whether the pings could replace the claps. For each bench recording it
gives the pings' offset and drift next to the clap fit's (sync.run, claps only), and handshake
minus claps in ms at each clap. The clap fit carries the watch's knock lag and the pings do
not, so the rule takes that lag as a constant: the usual gap is the median of handshake minus
claps over every clap of every recording, and the pings replace the claps only if every clap
of every recording is within 3 ms (C3) of it, over at least 5 recordings. To check one
recording, give <clip .json or .mov> <watch folder or .zip> instead of --folder.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

SCHEMA = "ghostcapture-watch/1"
PHONE_CLOCK_SCHEMA = "ghostcapture-watchclock/1"
PHONE_CLOCK_SUFFIX = ".watchclock.json"
C3_TARGET_MS = 3.0  # claim C3: watch-to-phone timing error of 3 ms or less
BENCH_RECORDINGS = 5  # the bench test (apps/GhostCapture/README.md): 5 clips, 3 claps at each end of each
SIDECAR_NAME = "watch.json"
MOTION_NAME = "WristMotion.csv"
MAX_DELAY_S = 0.5  # a ping slower than this is a stall, not a measurement
DRIFT_BOUND_PPM = 50.0  # report a drift only when the pings can pin it this well

# The sidecar keys this module reads. test_watch_app.py checks each one against WatchSidecar.swift.
SIDECAR_KEYS = (
    "schema", "recording_id", "block", "started_by", "stopped_by", "device_model", "watchos_version",
    "session_type", "motion", "file", "requested_rate_hz", "achieved_rate_hz", "sample_count", "duration_s",
    "gap_count", "longest_gap_s", "clock", "uptime_at_zero_s", "uptime_to_unix_s", "exchanges", "burst",
    "watch_send_s", "phone_receive_s", "phone_reply_s", "watch_receive_s",
)
# The keys of the phone's <clip base>.watchclock.json and of the clip sidecar's "watch" this module
# reads. test_watch_app.py checks each one against Sidecar.swift.
PHONE_CLOCK_KEYS = (
    "schema", "recording_id", "block", "clock", "uptime_at_zero_s", "uptime_to_unix_s", "exchanges", "chosen",
    "offset_s", "bound_s", "offset_burst", "round_trip_s", "burst", "watch_send_s", "phone_receive_s",
    "phone_reply_s", "watch_receive_s", "watch", "clock_file", "motion_folder", "start_sent",
)


class WatchAppError(ValueError):
    """Not a GhostCapture watch recording, or not enough in it to answer."""


@dataclass(frozen=True)
class Ping:
    """One WatchConnectivity ping: t1 and t4 on the watch's uptime, t2 and t3 on the phone's capture clock."""

    burst: str
    t1: float
    t2: float
    t3: float
    t4: float

    @property
    def offset_s(self) -> float:
        """Phone clock minus watch uptime, assuming the two legs took equally long."""
        return ((self.t2 - self.t1) + (self.t3 - self.t4)) / 2.0

    @property
    def delay_s(self) -> float:
        """The round trip without the phone's own reply time."""
        return (self.t4 - self.t1) - (self.t3 - self.t2)

    @property
    def watch_s(self) -> float:
        """When it happened, on the watch's uptime."""
        return (self.t1 + self.t4) / 2.0


@dataclass(frozen=True)
class ClockFit:
    """Phone capture clock minus watch uptime, from the pings."""

    offset_s: float  # at ref_watch_s
    drift_ppm: float  # growth of the offset per watch second, in parts per million (0 when not measurable)
    ref_watch_s: float
    unc_s: float  # the most the offset can be off: half the shortest round trip used, plus any burst disagreement
    drift_bound_ppm: float | None  # the most the drift can be off; None with one burst
    pings_used: int
    pings_total: int
    bursts: tuple[str, ...]
    note: str

    def offset_at(self, watch_s: float) -> float:
        return self.offset_s + self.drift_ppm * 1e-6 * (watch_s - self.ref_watch_s)


def _members(path: Path) -> tuple[zipfile.ZipFile | None, dict[str, str]]:
    """The export's files by name (watch.json, WristMotion.csv), from a folder or a .zip."""
    if path.is_dir():
        return None, {p.name: str(p) for p in path.rglob("*") if p.is_file()}
    if path.is_file() and path.suffix.lower() == ".zip":
        z = zipfile.ZipFile(path)
        return z, {Path(n).name: n for n in z.namelist() if not n.endswith("/")}
    raise WatchAppError(f"{path}: expected a watch app folder or its .zip")


def load_sidecar(path: str | Path) -> dict[str, Any]:
    """watch.json from a watch app folder, its .zip, or the file itself; refuses anything else."""
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".json":
        text = path.read_text(encoding="utf-8")
        where = str(path)
    else:
        z, files = _members(path)
        if SIDECAR_NAME not in files:
            raise WatchAppError(f"{path}: no {SIDECAR_NAME}, so not a GhostCapture watch recording")
        text = z.read(files[SIDECAR_NAME]).decode("utf-8") if z else Path(files[SIDECAR_NAME]).read_text(encoding="utf-8")
        where = f"{path} ({SIDECAR_NAME})"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise WatchAppError(f"{where}: not JSON ({e})") from e
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise WatchAppError(f"{where}: schema is {data.get('schema') if isinstance(data, dict) else None!r}, "
                            f"expected {SCHEMA!r}")
    return data


def is_watch_app_export(path: str | Path) -> bool:
    """A folder or .zip holding the watch app's watch.json."""
    try:
        load_sidecar(path)
    except (WatchAppError, OSError, zipfile.BadZipFile):
        return False
    return Path(path).suffix.lower() != ".json"


def pings(sidecar: dict[str, Any]) -> list[Ping]:
    """The sidecar's clock pings, in the order they were sent."""
    out = []
    for e in (sidecar.get("clock") or {}).get("exchanges") or []:
        try:
            out.append(Ping(str(e["burst"]), float(e["watch_send_s"]), float(e["phone_receive_s"]),
                            float(e["phone_reply_s"]), float(e["watch_receive_s"])))
        except (KeyError, TypeError, ValueError) as err:
            raise WatchAppError(f"a clock exchange is incomplete: {e!r}") from err
    return sorted(out, key=lambda p: p.t1)


def fit_pings(all_pings: list[Ping], max_delay_s: float = MAX_DELAY_S,
              drift_bound_ppm: float = DRIFT_BOUND_PPM) -> ClockFit:
    """Offset (and drift, when the pings can pin it) from the shortest round trip in each burst."""
    good = [p for p in all_pings if 0.0 < p.delay_s <= max_delay_s and p.t3 >= p.t2]
    if not good:
        raise WatchAppError(f"no usable clock pings ({len(all_pings)} in the file)")
    best: dict[str, Ping] = {}
    for p in good:
        if p.burst not in best or p.delay_s < best[p.burst].delay_s:
            best[p.burst] = p
    chosen = sorted(best.values(), key=lambda p: p.watch_s)
    first, last = chosen[0], chosen[-1]
    names = tuple(p.burst for p in chosen)
    if len(chosen) == 1 or last.watch_s - first.watch_s <= 0:
        return ClockFit(first.offset_s, 0.0, first.watch_s, first.delay_s / 2, None, 1, len(all_pings), names,
                        f"one burst ({first.burst}): offset only, no drift")
    span = last.watch_s - first.watch_s
    h1, h2 = first.delay_s / 2, last.delay_s / 2
    bound = (h1 + h2) / span * 1e6
    if bound <= drift_bound_ppm:
        drift = (last.offset_s - first.offset_s) / span * 1e6
        return ClockFit(first.offset_s, drift, first.watch_s, max(h1, h2), bound, 2, len(all_pings), names,
                        f"drift from the {first.burst} and {last.burst} bursts, {span:.0f} s apart")
    mid = (first.watch_s + last.watch_s) / 2
    mean = (first.offset_s + last.offset_s) / 2
    spread = abs(last.offset_s - first.offset_s) / 2
    return ClockFit(mean, 0.0, mid, max(h1, h2) + spread, bound, 2, len(all_pings), names,
                    f"the bursts are {span:.0f} s apart, too close to measure drift (it could be off by "
                    f"{bound:.0f} ppm): their mean offset, drift 0")


def _clock(sidecar: dict[str, Any], key: str) -> float:
    try:
        return float(sidecar["clock"][key])
    except (KeyError, TypeError, ValueError) as e:
        raise WatchAppError(f"the sidecar has no clock.{key}") from e


def sync_guess(sidecar: dict[str, Any], clip_sidecar: dict[str, Any]) -> dict[str, Any]:
    """sync.run's first guess from the pings: watch_s = guess_s + (1 + drift_ppm / 1e6) * phone_s.

    phone_s counts from the clip's first sound sample (the audio clock sync.run uses) and
    watch_s from the watch file's seconds_elapsed = 0. Also gives the wall clocks' guess
    (what sync.run would use without this), so the two can be compared.
    """
    fit = fit_pings(pings(sidecar))
    clock = clip_sidecar.get("clock") or {}
    a = clock.get("first_audio_pts_s")
    if not isinstance(a, (int, float)):
        raise WatchAppError("the clip sidecar has no clock.first_audio_pts_s (a clip without sound)")
    z = _clock(sidecar, "uptime_at_zero_s")
    d = fit.drift_ppm * 1e-6
    # phone = (1 + d) * uptime + offset - d * ref, so uptime = (phone - offset + d * ref) / (1 + d)
    guess = (float(a) - fit.offset_s + d * fit.ref_watch_s) / (1.0 + d) - z
    out: dict[str, Any] = {
        "guess_s": guess,
        "drift_ppm": (1.0 / (1.0 + d) - 1.0) * 1e6,
        "unc_s": fit.unc_s,
        "basis": f"WatchConnectivity pings ({fit.note})",
        "fit": asdict(fit),
        "wall_clock_guess_s": None,
        "pings_minus_wall_clock_ms": None,
    }
    utc_ms = clock.get("first_audio_sample_utc_ms")
    to_unix = (sidecar.get("clock") or {}).get("uptime_to_unix_s")
    if isinstance(utc_ms, (int, float)) and isinstance(to_unix, (int, float)):
        wall = float(utc_ms) / 1000.0 - (z + float(to_unix))
        out["wall_clock_guess_s"] = wall
        out["pings_minus_wall_clock_ms"] = (guess - wall) * 1000.0
    return out


def load_phone_clock(path: str | Path) -> dict[str, Any]:
    """The phone's own copy of the pings, <clip base>.watchclock.json; refuses anything else."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise WatchAppError(f"{path}: not JSON ({e})") from e
    if not isinstance(data, dict) or data.get("schema") != PHONE_CLOCK_SCHEMA:
        raise WatchAppError(f"{path}: schema is {data.get('schema') if isinstance(data, dict) else None!r}, "
                            f"expected {PHONE_CLOCK_SCHEMA!r}")
    return data


def phone_clock_for(clip_json: str | Path, clip_sidecar: dict[str, Any]) -> Path | None:
    """The phone's copy of the pings beside a clip: the sidecar's watch.clock_file, else <clip base>.watchclock.json."""
    clip_json = Path(clip_json)
    watch = clip_sidecar.get("watch")
    name = watch.get("clock_file") if isinstance(watch, dict) else None
    candidates = [clip_json.parent / name] if isinstance(name, str) and name and Path(name).name == name else []
    candidates.append(clip_json.with_name(clip_json.stem + PHONE_CLOCK_SUFFIX))
    return next((c for c in candidates if c.is_file()), None)


def phone_clock_problems(phone_clock: dict[str, Any]) -> list[str]:
    """Where the offsets the phone chose disagree with the minimum-delay pick made here (they should not)."""
    out = []
    all_pings = pings(phone_clock)
    for c in (phone_clock.get("clock") or {}).get("chosen") or []:
        burst = c.get("burst")
        usable = [p for p in all_pings if p.burst == burst and 0.0 < p.delay_s <= MAX_DELAY_S and p.t3 >= p.t2]
        if not usable:
            out.append(f"the phone chose a ping in the {burst} burst, but none is usable")
            continue
        best = min(usable, key=lambda p: p.delay_s)
        try:
            off, bound = float(c["offset_s"]), float(c["bound_s"])
        except (KeyError, TypeError, ValueError):
            out.append(f"the phone's choice for the {burst} burst has no offset_s or bound_s")
            continue
        if abs(off - best.offset_s) > 1e-6 or abs(bound - best.delay_s / 2) > 1e-6:
            out.append(f"{burst} burst: the phone chose {off:.6f} s +- {bound * 1000:.1f} ms, the pings give "
                       f"{best.offset_s:.6f} s +- {best.delay_s / 2 * 1000:.1f} ms")
    return out


def clock_source(watch_sidecar: dict[str, Any] | None,
                 phone_clock: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """The pings to use: the watch's own copy when it has any, else the phone's."""
    if watch_sidecar is not None and pings(watch_sidecar):
        return watch_sidecar, f"the watch's {SIDECAR_NAME}"
    if phone_clock is not None and pings(phone_clock):
        return phone_clock, f"the phone's copy ({PHONE_CLOCK_SUFFIX})"
    raise WatchAppError(f"no clock pings, in the watch's {SIDECAR_NAME} or the phone's {PHONE_CLOCK_SUFFIX}")


def clip_files(clip: str | Path) -> tuple[Path, Path]:
    """(the clip's GhostCapture sidecar, its sound file) from either one."""
    clip = Path(clip)
    if clip.suffix.lower() == ".json":
        try:
            named = json.loads(clip.read_text(encoding="utf-8")).get("video_file")
        except (OSError, ValueError, AttributeError):
            named = None
        names = ([named] if isinstance(named, str) and Path(named).name == named else []) + [
            clip.stem + ext for ext in (".mov", ".MOV", ".wav", ".WAV")]
        media = next((clip.with_name(n) for n in names if clip.with_name(n).is_file()), None)
        if media is None:
            raise WatchAppError(f"{clip}: no clip (.mov or .wav) beside it")
        return clip, media
    sidecar = clip.with_suffix(".json")
    if not sidecar.is_file():
        raise WatchAppError(f"{clip}: no GhostCapture sidecar (.json) beside it")
    return sidecar, clip


def difference_ms(handshake: tuple[float, float], claps: tuple[float, float],
                  phone_s: list[float] | np.ndarray) -> np.ndarray:
    """Handshake minus claps, in ms of watch time, at each phone time. Each is (offset_s, drift_ppm) in sync.run's model."""
    (g, dh), (o, dc) = handshake, claps
    p = np.asarray(phone_s, float)
    return ((g + (1.0 + dh * 1e-6) * p) - (o + (1.0 + dc * 1e-6) * p)) * 1000.0


def bench_verdict(diffs_ms: Sequence[Sequence[float] | np.ndarray], names: Sequence[str] | None = None, *,
                  target_ms: float = C3_TARGET_MS, need: int = BENCH_RECORDINGS) -> dict[str, Any]:
    """The bench rule, from handshake minus claps at each clap: one list per bench recording.

    The clap fit carries the watch's knock lag and the pings do not, so the lag is taken as a
    constant: the usual gap is the median over every clap of every recording. The pings can
    replace the claps only if every clap of every recording is within target_ms of it, over at
    least `need` recordings (fewer can't show that the gap stays put).
    """
    arrays = [np.asarray(d, float).ravel() for d in diffs_ms]
    if not arrays or any(a.size == 0 for a in arrays):
        raise WatchAppError("no claps to compare at")
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise WatchAppError("a difference at a clap is not a number")
    names = [str(n) for n in names] if names is not None else [f"recording {i + 1}" for i in range(len(arrays))]
    if len(names) != len(arrays):
        raise WatchAppError(f"{len(names)} names for {len(arrays)} recordings")
    usual = float(np.median(np.concatenate(arrays)))
    each = [float(np.max(np.abs(a - usual))) for a in arrays]
    i = int(np.argmax(each))
    worst, n = each[i], len(arrays)
    steady, enough = worst <= target_ms, n >= need
    gap = (f"the usual gap ({usual:+.2f} ms, the median of handshake minus claps over "
           f"{sum(a.size for a in arrays)} claps)")
    if not steady:
        line = f"{worst:.2f} ms from {gap} at worst, on {names[i]}: over {target_ms:g} ms, so the claps stay."
    elif not enough:
        line = (f"every clap is within {target_ms:g} ms of {gap}, {worst:.2f} ms at worst, but that is {n} of the "
                f"{need} recordings the rule needs: record {need - n} more and run compare on them all.")
    else:
        line = (f"every clap of all {n} recordings is within {target_ms:g} ms of {gap}, {worst:.2f} ms at worst: "
                f"the pings can replace the claps, with the usual gap as the knock lag between them.")
    return {"usual_gap_ms": usual, "worst_ms": worst, "worst_recording": names[i],
            "each": [{"recording": nm, "worst_from_usual_ms": x} for nm, x in zip(names, each)],
            "target_ms": target_ms, "recordings": n, "need": need, "steady": steady, "enough": enough,
            "within": steady and enough, "line": line}


KNOCK_LAG_NOTE = ("The clap fit's offset includes the watch's own lag (its motion filter and where a knock is timed, "
                  "half-way up its rise); the pings' offset does not. The rule takes that lag as a constant: the usual "
                  "gap is the median of handshake minus claps over every clap of every bench recording, and only the "
                  "distance from it counts against the target. A steady one-sided Bluetooth delay would be counted "
                  "in the usual gap too.")


def compare(clip: str | Path, watch: str | Path, *, distance_m: float | None = None,
            target_ms: float = C3_TARGET_MS, need: int = BENCH_RECORDINGS,
            sync_fn: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """One bench recording: the pings' offset and drift next to the clap fit's, and handshake minus claps at each clap.

    The clap fit is sync.run.sync_files with claps only (read-only use of the existing code),
    started from the pings' guess. Both are in sync.run's model, phone_s on the clip's audio
    clock. distance_m (phone to where you clapped) takes the sound's travel time off the claps;
    without it the claps carry about 2.9 ms per metre, which the comparison would count. Its
    verdict is this recording alone; compare_bench gives the verdict over all of them.
    """
    from capture.sidecar import load_sidecar as load_clip_sidecar

    clip_json, media = clip_files(clip)
    clip_sc = load_clip_sidecar(clip_json)
    watch_sc = load_sidecar(watch)
    phone_path = phone_clock_for(clip_json, clip_sc)
    phone_clock = load_phone_clock(phone_path) if phone_path is not None else None
    source, source_name = clock_source(watch_sc, phone_clock)
    hs = sync_guess(source, clip_sc)
    if sync_fn is None:
        from sync.run import sync_files as sync_fn
    cl = sync_fn(media, watch, distance_m=distance_m, events="claps", guess_s=hs["guess_s"])
    if not isinstance(cl.get("offset_s"), (int, float)) or not cl.get("pairs"):
        raise WatchAppError(f"the clap fit matched no claps ({cl.get('method', 'no method')})")
    clap_t = [float(p["phone_s"]) for p in cl["pairs"]]
    d = difference_ms((hs["guess_s"], hs["drift_ppm"]), (float(cl["offset_s"]), float(cl["drift_ppm"])), clap_t)
    problems = phone_clock_problems(phone_clock) if phone_clock is not None else []
    if distance_m is None:
        problems.append("no --distance-m: the claps keep the sound's travel time (about 2.9 ms per metre), "
                        "and the difference counts it")
    return {
        "recording_id": watch_sc.get("recording_id"),
        "clip": str(media),
        "model": "watch_s = offset_s + (1 + drift_ppm / 1e6) * phone_s, phone_s on the clip's audio clock",
        "handshake": {"offset_s": hs["guess_s"], "drift_ppm": hs["drift_ppm"], "unc_ms": hs["unc_s"] * 1000.0,
                      "source": source_name, "pings": len(pings(source)), "basis": hs["basis"],
                      "phone_copy": str(phone_path) if phone_path is not None else None},
        "claps": {"offset_s": float(cl["offset_s"]), "drift_ppm": float(cl["drift_ppm"]),
                  "drift_fitted": bool(cl.get("drift_fitted")), "offset_unc_ms": cl.get("offset_unc_ms"),
                  "rms_ms": cl.get("rms_ms"), "worst_ms": cl.get("worst_ms"), "n": len(clap_t),
                  "sound_delay_ms": cl.get("sound_delay_ms"), "label": cl.get("label")},
        "difference": {"at_claps_ms": [round(float(x), 3) for x in d], "clap_phone_s": [round(t, 4) for t in clap_t],
                       "mean_ms": float(np.mean(d)), "median_ms": float(np.median(d)),
                       "at_clip_start_ms": float(difference_ms(
                           (hs["guess_s"], hs["drift_ppm"]), (float(cl["offset_s"]), float(cl["drift_ppm"])), [0.0])[0]),
                       "drift_ppm": hs["drift_ppm"] - float(cl["drift_ppm"])},
        "verdict": bench_verdict([d], [str(watch_sc.get("recording_id") or media.stem)], target_ms=target_ms,
                                 need=need),
        "note": KNOCK_LAG_NOTE,
        "problems": problems,
    }


def bench_pairs(folder: str | Path) -> tuple[list[tuple[Path, Path]], list[dict[str, str]]]:
    """Every clip in a bench folder with its watch files, as (clip sidecar, watch folder or .zip), and what was left out.

    A clip is a GhostCapture sidecar (<clip>.json). Its watch files are the folder its sidecar
    names (watch.motion_folder), else <clip>_watch, either as a folder or as the .zip the
    phone's Share button makes. Other .json files (the phone's .watchclock.json, saved output)
    are not clips and are passed over.
    """
    from capture.sidecar import SCHEMA as CLIP_SCHEMA

    folder = Path(folder)
    if not folder.is_dir():
        raise WatchAppError(f"{folder}: no such folder")
    pairs: list[tuple[Path, Path]] = []
    left_out: list[dict[str, str]] = []
    for js in sorted(folder.glob("*.json")):
        if js.name.endswith(PHONE_CLOCK_SUFFIX):
            continue
        try:
            sc = json.loads(js.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            left_out.append({"clip": str(js), "why": "not JSON"})
            continue
        if not isinstance(sc, dict) or sc.get("schema") != CLIP_SCHEMA:
            continue
        w = sc.get("watch")
        named = w.get("motion_folder") if isinstance(w, dict) else None
        names = ([named] if isinstance(named, str) and named and Path(named).name == named else []) + [f"{js.stem}_watch"]
        found = [folder / n for n in names if (folder / n).is_dir()] + [
            folder / f"{n}.zip" for n in names if (folder / f"{n}.zip").is_file()]
        if not found:
            left_out.append({"clip": str(js), "why": "no watch folder or .zip beside it"})
            continue
        pairs.append((js, found[0]))
    return pairs, left_out


def compare_bench(pairs: Sequence[tuple[str | Path, str | Path]], *, distance_m: float | None = None,
                  target_ms: float = C3_TARGET_MS, need: int = BENCH_RECORDINGS,
                  sync_fn: Callable[..., dict[str, Any]] | None = None) -> dict[str, Any]:
    """The bench test over every bench recording: compare() on each, then the rule over all of them (bench_verdict).

    A recording that can't be compared (no claps matched, no pings) is listed with why, and
    does not count towards the recordings the rule needs.
    """
    done: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    for clip, watch in pairs:
        try:
            done.append(compare(clip, watch, distance_m=distance_m, target_ms=target_ms, need=need, sync_fn=sync_fn))
        except (ValueError, OSError, zipfile.BadZipFile) as e:  # WatchAppError, sync's SyncFitError, slowed audio
            failed.append({"clip": str(clip), "why": str(e)})
    verdict = None
    if done:
        verdict = bench_verdict([r["difference"]["at_claps_ms"] for r in done],
                                [r["recording_id"] or Path(r["clip"]).stem for r in done], target_ms=target_ms, need=need)
    return {"recordings": done, "not_compared": failed, "verdict": verdict, "note": KNOCK_LAG_NOTE}


def _print_compare(r: dict[str, Any]) -> None:
    h, c, d = r["handshake"], r["claps"], r["difference"]
    print(f"{r['recording_id']}: handshake vs claps, in {r['model']}")
    print(f"  handshake ({h['source']}, {h['pings']} pings): offset {h['offset_s']:.4f} s +- {h['unc_ms']:.1f} ms, "
          f"drift {h['drift_ppm']:.1f} ppm")
    print(f"  claps ({c['n']} matched, sound delay {c['sound_delay_ms']} ms taken off): offset {c['offset_s']:.4f} s "
          f"+- {c['offset_unc_ms']} ms, drift {c['drift_ppm']:.1f} ppm ({'fitted' if c['drift_fitted'] else 'held'}), "
          f"rms {c['rms_ms']} ms")
    print(f"  handshake minus claps: {d['at_claps_ms'][0]:+.2f} ms at the first clap, {d['at_claps_ms'][-1]:+.2f} ms "
          f"at the last, median {d['median_ms']:+.2f} ms")
    for p in r["problems"]:
        print(f"  PROBLEM: {p}")


def _print_bench(b: dict[str, Any]) -> None:
    for r in b["recordings"]:
        _print_compare(r)
    for f in b.get("left_out", []):
        print(f"{Path(f['clip']).name}: left out, {f['why']}")
    for f in b["not_compared"]:
        print(f"{Path(f['clip']).name}: not compared: {f['why']}")
    v = b["verdict"]
    print(f"Usual gap, handshake minus claps: {v['usual_gap_ms']:+.2f} ms (the median over every clap of "
          f"{v['recordings']} recording{'s' if v['recordings'] != 1 else ''}). Each clip's worst clap from it:")
    for e in v["each"]:
        print(f"  {e['recording']}: {e['worst_from_usual_ms']:.2f} ms")
    print(f"VERDICT: {v['line']}")
    print(f"Note: {b['note']}")


def _motion_rows(path: Path) -> int | None:
    z, files = _members(path)
    if MOTION_NAME not in files:
        return None
    data = z.read(files[MOTION_NAME]) if z else Path(files[MOTION_NAME]).read_bytes()
    lines = [ln for ln in data.splitlines()[1:] if ln.strip()]
    return len(lines)


def summary(path: str | Path) -> dict[str, Any]:
    """The recording's numbers, for a person: rate, gaps, what kept it running, the pings."""
    path = Path(path)
    sc = load_sidecar(path)
    motion = sc.get("motion") or {}
    all_pings = pings(sc)
    out: dict[str, Any] = {
        "recording_id": sc.get("recording_id"),
        "block": sc.get("block"),
        "started_by": sc.get("started_by"),
        "stopped_by": sc.get("stopped_by"),
        "device": sc.get("device_model"),
        "watchos": sc.get("watchos_version"),
        "session_type": sc.get("session_type"),
        "requested_rate_hz": motion.get("requested_rate_hz"),
        "achieved_rate_hz": motion.get("achieved_rate_hz"),
        "samples": motion.get("sample_count"),
        "rows_in_csv": _motion_rows(path),
        "duration_s": motion.get("duration_s"),
        "gaps": motion.get("gap_count"),
        "longest_gap_s": motion.get("longest_gap_s"),
        "pings": {b: sum(p.burst == b for p in all_pings) for b in dict.fromkeys(p.burst for p in all_pings)},
        "fit": None,
        "problems": [],
    }
    if out["rows_in_csv"] is None:
        out["problems"].append(f"no {MOTION_NAME}")
    elif out["samples"] is not None and out["rows_in_csv"] != out["samples"]:
        out["problems"].append(f"{MOTION_NAME} has {out['rows_in_csv']} rows but the sidecar says {out['samples']}")
    try:
        out["fit"] = asdict(fit_pings(all_pings))
    except WatchAppError as e:
        out["problems"].append(str(e))
    return out


def main_compare(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m wrist.watch_app compare",
                                 description="Bench test: the clock pings against the claps, over every bench recording.")
    ap.add_argument("files", nargs="*", help="instead of --folder: a clip's GhostCapture sidecar (.json) or the clip "
                                             "(.mov), then the watch app's folder (<clip>_watch) or its .zip; more "
                                             "pairs may follow")
    ap.add_argument("--folder", help="the bench folder: every clip in it that has its watch files beside it")
    ap.add_argument("--distance-m", type=float, help="phone to where you clapped, metres (takes the sound's travel time off)")
    ap.add_argument("--json", help="also write the numbers here")
    a = ap.parse_args(argv)
    if bool(a.folder) == bool(a.files) or len(a.files) % 2:
        ap.error("give --folder, or each clip followed by its watch files")
    left_out: list[dict[str, str]] = []
    try:
        if a.folder:
            pairs, left_out = bench_pairs(a.folder)
            if not pairs:
                raise WatchAppError(f"{a.folder}: no clip with its watch files beside it")
        else:
            pairs = list(zip(a.files[0::2], a.files[1::2]))
        b = compare_bench(pairs, distance_m=a.distance_m)
    except (ValueError, OSError, zipfile.BadZipFile) as e:  # WatchAppError, a folder that can't be read
        print(f"error: {e}", file=sys.stderr)
        return 1
    b["left_out"] = left_out
    if b["verdict"] is None:  # not one recording could be compared
        for f in b["not_compared"]:
            print(f"error: {f['clip']}: {f['why']}", file=sys.stderr)
        return 1
    _print_bench(b)
    if a.json:
        Path(a.json).write_text(json.dumps(b, indent=1, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        return main_compare(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("watch", help="the watch app's folder (<clip>_watch) or its .zip")
    ap.add_argument("--clip", help="the clip (.mov) or its GhostCapture sidecar (.json), for sync.run's first guess")
    ap.add_argument("--json", help="also write the numbers here")
    a = ap.parse_args(argv)
    try:
        info = summary(a.watch)
        print(f"{info['recording_id']}  block {info['block']}  ({info['started_by']} started, stopped by {info['stopped_by']})")
        print(f"  {info['device']} on watchOS {info['watchos']}, kept running by: {info['session_type']}")
        rate = info["achieved_rate_hz"]
        print(f"  {info['samples']} samples over {info['duration_s'] or 0:.1f} s at "
              f"{rate if rate is None else round(rate, 2)} Hz (asked {info['requested_rate_hz']}), "
              f"{info['gaps']} gaps, longest {info['longest_gap_s'] or 0:.3f} s")
        print(f"  pings: {info['pings']}")
        if info["fit"]:
            f = info["fit"]
            print(f"  phone minus watch: {f['offset_s']:.4f} s +- {f['unc_s'] * 1000:.1f} ms, drift {f['drift_ppm']:.1f} ppm "
                  f"({f['note']})")
        for p in info["problems"]:
            print(f"  PROBLEM: {p}")
        if a.clip:
            from capture.sidecar import load_sidecar as load_clip_sidecar, sidecar_for

            clip = Path(a.clip)
            clip_json = clip if clip.suffix.lower() == ".json" else sidecar_for(clip)
            if clip_json is None:
                raise WatchAppError(f"{clip}: no GhostCapture sidecar (.json) beside it")
            clip_sc = load_clip_sidecar(clip_json)
            phone_path = phone_clock_for(clip_json, clip_sc)
            source, source_name = clock_source(load_sidecar(a.watch),
                                               load_phone_clock(phone_path) if phone_path is not None else None)
            g = sync_guess(source, clip_sc)
            g["pings_from"] = source_name
            info["sync_guess"] = g
            print(f"  first guess for sync.run: --guess-s {g['guess_s']:.4f} (+- {g['unc_s'] * 1000:.0f} ms)")
            if g["pings_minus_wall_clock_ms"] is not None:
                print(f"  the wall clocks alone would guess {g['wall_clock_guess_s']:.4f} s "
                      f"({g['pings_minus_wall_clock_ms']:+.0f} ms from the pings)")
            print("  The claps do the fine sync: python -m sync.run <clip> <watch> --guess-s ...")
        if a.json:
            Path(a.json).write_text(json.dumps(info, indent=1, default=str))
    except (WatchAppError, OSError, zipfile.BadZipFile) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
