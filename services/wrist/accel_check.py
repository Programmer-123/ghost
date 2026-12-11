"""Accelerometer-only watch exports: sync each clip to the watch, and compare peak wrist acceleration.

Sensor Logger on the watch saves only the accelerometer (WatchAccelerometerUncalibrated.csv) unless its
Wrist Motion sensor is switched on. wrist.watch_export refuses such an export, because the forearm roll
needs the gyroscope, so the hit table gets no watch numbers. Two things still come out of it:

1. Sync. A racket impact is a sharp jerk spike on the wrist: |da/dt| above max(300 g/s, the recording's
   99.5th percentile), at least 0.5 s apart. The spikes are fitted against the clip's sound onsets with
   sync.clocks.fit_clocks, after the racket-to-microphone sound delay (Geometry d2 / c) is taken off.
   Every onset is offered, whatever acoustic label it got, because the watch feels only impacts and the
   sound labeller can call a hit's sound "wall" or "unknown". A clap is a matched impact whose sound has
   no other onset 0.05 to 0.4 s after it (a drive's ball reaches the front wall in that time). Claps are
   left out of the fit and checked against it afterwards.
2. Peak acceleration. For each impact, the largest |a| in the 150 ms before the impact sample, with the
   impact sample itself left out. It is an acceleration, not a roll angle: with no gyroscope the
   forearm's roll is not measured.

Labels: impact times, sound onsets and peaks are MEASURED. The sound delay is ESTIMATED from the
session.yaml positions; it moves every pair of a clip by the same amount, so it never changes a residual.
A threshold set between two blocks' medians is chosen after looking at those blocks, so its counts on
them are post hoc; only a block it was not set on tests it.
"""

from __future__ import annotations

import io
import statistics
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from sync.clocks import fit_clocks

ACCEL_NAMES = ("WatchAccelerometerUncalibrated.csv", "WatchAccelerometer.csv")
JERK_FLOOR_GPS = 300.0  # an impact jumps by at least this much, g per second
JERK_PERCENTILE = 99.5  # ...and stands above this share of the recording's jumps
MIN_GAP_S = 0.5  # two impacts are at least this far apart
PEAK_WINDOW_S = 0.15  # the peak is looked for in this long before the impact sample
CLAP_QUIET_S = (0.05, 0.4)  # a clap's sound has no other onset in this window after it
SWING_MIN_PEAK_G = 6.0  # an impact with a smaller peak before it is not a swing (a tap, a pickup)
REFINE_WINDOW_S = 0.03  # the refits look this far either side of the racket-sound fit
GUESS_S = 0.5  # the clip's start is its creation time cut to the second, so the watch reads 0 to 1 s ahead


@dataclass
class Impacts:
    t: np.ndarray  # unix seconds of the sample after the jump
    jerk_gps: np.ndarray
    fs_hz: float
    threshold_gps: float


def accel_csv_bytes(export: str | Path) -> bytes:
    """The accelerometer CSV of a Sensor Logger watch export: a folder, or the .zip it shares."""
    export = Path(export)
    if export.is_dir():
        for name in ACCEL_NAMES:
            if (export / name).is_file():
                return (export / name).read_bytes()
    elif zipfile.is_zipfile(export):
        with zipfile.ZipFile(export) as z:
            members = {Path(n).name: n for n in z.namelist()}
            for name in ACCEL_NAMES:
                if name in members:
                    return z.read(members[name])
    raise FileNotFoundError(f"{export}: no watch accelerometer file ({' or '.join(ACCEL_NAMES)})")


def load_accel(export: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Unix seconds (from the 'time' column, nanoseconds) and acceleration in g, columns x, y, z."""
    df = pd.read_csv(io.BytesIO(accel_csv_bytes(export)))
    missing = [c for c in ("time", "x", "y", "z") if c not in df.columns]
    if missing:
        raise ValueError(f"{export}: accelerometer file has no {', '.join(missing)} column")
    t = df["time"].to_numpy(float) / 1e9
    a = df[["x", "y", "z"]].to_numpy(float)
    order = np.argsort(t, kind="stable")
    return t[order], a[order]


def find_impacts(t: np.ndarray, a: np.ndarray, floor_gps: float = JERK_FLOOR_GPS,
                 percentile: float = JERK_PERCENTILE, min_gap_s: float = MIN_GAP_S) -> Impacts:
    """Jerk spikes: |a[i+1] - a[i]| x rate above max(floor, the percentile), at least min_gap_s apart."""
    t, a = np.asarray(t, float), np.asarray(a, float)
    fs = 1.0 / float(np.median(np.diff(t)))
    jerk = np.linalg.norm(np.diff(a, axis=0), axis=1) * fs
    threshold = max(floor_gps, float(np.percentile(jerk, percentile)))
    peaks, _ = find_peaks(jerk, height=threshold, distance=max(1, int(min_gap_s * fs)))
    return Impacts(t=t[1:][peaks], jerk_gps=jerk[peaks], fs_hz=fs, threshold_gps=threshold)


def peak_before(t: np.ndarray, a: np.ndarray, t_impact: float, fs_hz: float,
                window_s: float = PEAK_WINDOW_S) -> float | None:
    """Largest |a| over the round(window x rate) samples before the impact sample, which is left out."""
    i = int(np.argmin(np.abs(np.asarray(t, float) - t_impact)))
    n = max(1, int(round(window_s * fs_hz)))
    if i - n < 0:
        return None
    return float(np.linalg.norm(np.asarray(a, float)[i - n:i], axis=1).max())


def _quiet_after(onsets: np.ndarray, t0: float) -> bool:
    d = onsets - t0
    return not bool(np.any((d > CLAP_QUIET_S[0]) & (d < CLAP_QUIET_S[1])))


def sync_clip(onsets_s: list[float] | np.ndarray, labels: list[str], impacts_rel_s: np.ndarray,
              sound_delay_s: float, guess_s: float = GUESS_S,
              swings_rel_s: np.ndarray | None = None) -> dict[str, Any]:
    """Fit the watch to one clip from its impacts and sound onsets; claps are left out and checked after.

    onsets_s: the clip's sound onsets in clip seconds (any label). impacts_rel_s: the watch impacts in
    unix seconds minus the clip's start in unix seconds. swings_rel_s: the impacts with a swing's peak
    before them (same clock); such an impact is never taken for a clap. Returns the fit (watch = offset +
    slope x clip time, both relative to the clip start), the matched pairs, the claps and the unmatched
    impacts.
    """
    on = np.asarray(onsets_s, float)
    lab = list(labels)
    w = np.sort(np.asarray(impacts_rel_s, float))
    p = on - sound_delay_s
    # The coarse match uses the racket sounds only: a phone behind the player hears each drive's wall
    # sound about 0.1 s after its racket sound, and every onset at once can line the impacts up with
    # the wall sounds instead. The fit is then redone on every onset within REFINE_WINDOW_S of it,
    # which picks up racket sounds the labeller called something else.
    racket = p[[x == "racket" for x in lab]] if lab else p
    seed = fit_clocks(racket, w, guess=guess_s) if racket.size >= 3 else fit_clocks(p, w, guess=guess_s)
    first = fit_clocks(p, w, guess=float(seed["fit"].offset_s), window=REFINE_WINDOW_S)
    clap_p, clap_w = [], []
    for pair in first["pairs"]:
        swing = swings_rel_s is not None and bool(np.any(np.abs(np.asarray(swings_rel_s) - pair["watch_s"]) < 1e-4))
        if not swing and _quiet_after(on, pair["phone_s"] + sound_delay_s):
            clap_p.append(pair["phone_s"])
            clap_w.append(pair["watch_s"])
    keep_p = np.array([x for x in p if not any(abs(x - c) < 1e-4 for c in clap_p)])
    keep_w = np.array([x for x in w if not any(abs(x - c) < 1e-4 for c in clap_w)])
    final = fit_clocks(keep_p, keep_w, guess=float(first["fit"].offset_s), window=REFINE_WINDOW_S) if clap_p else first
    fit = final["fit"]

    def label_of(phone_s: float) -> str:
        return lab[int(np.argmin(np.abs(p - phone_s)))]

    pairs = [{"t_sound_s": round(pr["phone_s"] + sound_delay_s, 4), "t_watch_rel_s": pr["watch_s"],
              "residual_ms": pr["residual_ms"], "sound_label": label_of(pr["phone_s"])} for pr in final["pairs"]]
    claps = [{"t_sound_s": round(cp + sound_delay_s, 4), "t_watch_rel_s": round(cw, 5),
              "residual_ms": round(1000 * (cw - float(fit.to_watch(cp))), 2)} for cp, cw in zip(clap_p, clap_w)]
    matched_w = {round(x["t_watch_rel_s"], 5) for x in pairs} | {round(c["t_watch_rel_s"], 5) for c in claps}
    lo, hi = (float(on.min()), float(on.max())) if on.size else (0.0, 0.0)
    unmatched = []
    for x in w:
        t_clip = float(fit.to_phone(x)) + sound_delay_s
        if lo - 1.0 <= t_clip <= hi + 1.0 and round(float(x), 5) not in matched_w:
            near = float(on[np.argmin(np.abs(on - t_clip))]) if on.size else None
            unmatched.append({"t_on_clip_s": round(t_clip, 3),
                              "nearest_sound_ms": None if near is None else round(1000 * (near - t_clip), 1)})
    return {
        "fit": fit,
        "rms_ms": final["rms_ms"],
        "worst_ms": final["worst_ms"],
        "pairs": pairs,
        "claps": claps,
        "unmatched_impacts": unmatched,
        "dropped": final["dropped"],
        "coarse": final["coarse"],
    }


def threshold_rule(peaks: dict[str, list[float]], normal: str, fault: str) -> dict[str, Any]:
    """Threshold halfway between the normal and fault blocks' median peaks; how many of each block fall below it."""
    if not peaks.get(normal) or not peaks.get(fault):
        raise ValueError(f"need peaks for both {normal!r} and {fault!r}")
    threshold = (statistics.median(peaks[normal]) + statistics.median(peaks[fault])) / 2
    blocks = {}
    for name, vals in peaks.items():
        v = sorted(vals)
        blocks[name] = {
            "swings": len(v),
            "below": sum(1 for x in v if x < threshold),
            "median_g": round(statistics.median(v), 2) if v else None,
            "min_g": round(v[0], 2) if v else None,
            "max_g": round(v[-1], 2) if v else None,
            "set_on": name in (normal, fault),
        }
    return {"threshold_g": round(threshold, 2), "normal_block": normal, "fault_block": fault, "blocks": blocks}
