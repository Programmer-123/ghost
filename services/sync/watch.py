"""Knocks in the watch's acceleration, timed more finely than one sample.

The watch samples about every 10 ms. A racket impact or a clap is a knock whose rise
takes a sample or two, so the biggest sample can be up to one sample late. Each knock is
timed where its rising edge crosses half its height above the local floor, linearly
interpolated between the two samples either side of the crossing ("rise"). When the rise
spans more than one sample this recovers the timing to a fraction of a sample. When the
whole rise falls between two samples, the crossing still lands in the right interval, and
the uncertainty says so (one sample / sqrt(12)).

The knocks themselves come from wrist.sync.find_spikes: acceleration minus its 70 ms
running median, peaks above median + 8 x MAD, with the forearm's turn rate nearby. A knock
with the arm turning fast is a "swing" knock (a racket impact); with the arm still it is a
"still" knock (a clap or a tap). Times are on the watch's own clock.
"""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wrist.impact import G
from wrist.load import Recording
from wrist.sync import MIN_SWING_DPS, SPIKE_K, find_spikes, spike_signal

RISE_FRACTION = 0.5
FLOOR_WINDOW_S = (0.15, 0.03)  # the local floor: median of the signal this long before the peak


@dataclass(frozen=True)
class WatchEvent:
    t: float  # watch seconds: the half-height crossing on the rising edge
    t_peak: float  # the biggest sample
    height_g: float  # high-passed acceleration at the peak, in g
    gyro_dps: float  # fastest forearm turn within 0.1 s
    unc_s: float  # timing uncertainty of t (one sigma, rough)
    kind: str  # "swing" (arm turning: a racket impact) or "still" (a clap or tap)


def rise_time(t: np.ndarray, hp: np.ndarray, i_peak: int, fraction: float = RISE_FRACTION) -> tuple[float, float]:
    """(time, uncertainty) of the rising edge's crossing at `fraction` of the knock's height above the floor."""
    dt = float(np.median(np.diff(t))) if t.size > 1 else 0.01
    a = max(0, i_peak - int(round(FLOOR_WINDOW_S[0] / dt)))
    b = max(a + 1, i_peak - int(round(FLOOR_WINDOW_S[1] / dt)))
    floor = float(np.median(hp[a:b])) if b > a else 0.0
    peak = float(hp[i_peak])
    level = floor + fraction * (peak - floor)
    k = i_peak
    while k > 0 and hp[k - 1] >= level:
        k -= 1
    if k == 0:  # no sample below the level before the peak: the best is the first sample
        return float(t[0]), dt / np.sqrt(12)
    lo, hi = float(hp[k - 1]), float(hp[k])
    frac = (level - lo) / (hi - lo) if hi > lo else 0.5
    crossing = float(t[k - 1] + frac * (t[k] - t[k - 1]))
    # A rise with a sample part-way up carries sub-sample information; a single step does not.
    one_step = lo <= floor + 0.15 * (peak - floor) and hi >= floor + 0.85 * (peak - floor)
    return crossing, (dt / np.sqrt(12) if one_step else dt / 8)


def watch_events(rec: Recording, kinds: tuple[str, ...] = ("swing", "still"), k: float = SPIKE_K,
                 min_height_g: float = 0.0) -> list[WatchEvent]:
    """Every knock in the recording of the given kinds, in time order."""
    hp = spike_signal(rec)
    out = []
    for s in find_spikes(rec, k):
        kind = "swing" if s.gyro_dps >= MIN_SWING_DPS else "still"
        if kind not in kinds or s.height < min_height_g * G:
            continue
        i = int(np.argmin(np.abs(rec.t - s.t)))
        t_rise, unc = rise_time(rec.t, hp, i)
        out.append(WatchEvent(t=t_rise, t_peak=s.t, height_g=s.height / G, gyro_dps=s.gyro_dps, unc_s=unc, kind=kind))
    return out


def export_start_unix_s(path: str | Path) -> float | None:
    """The Unix time of the export's seconds_elapsed = 0, from the accelerometer's first row; None if unknown.

    Sensor Logger writes both `time` (Unix nanoseconds, the watch's wall clock) and
    `seconds_elapsed`. The sync uses it only for a first guess, so None just widens the search.
    """
    path = Path(path)
    text = None
    try:
        if path.is_dir():
            for p in sorted(path.rglob("*.csv")):
                if p.stem.lower() in ("accelerometer", "totalacceleration"):
                    text = p.read_text(encoding="utf-8-sig")
                    break
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                for n in z.namelist():
                    if Path(n).stem.lower() in ("accelerometer", "totalacceleration"):
                        text = z.read(n).decode("utf-8-sig")
                        break
    except (OSError, zipfile.BadZipFile):
        return None
    if not text:
        return None
    rows = csv.DictReader(io.StringIO(text))
    for row in rows:
        row = {(k or "").strip().lower(): v for k, v in row.items()}
        try:
            unix = float(row["time"]) / 1e9
            elapsed = float(row.get("seconds_elapsed") or 0.0)
        except (KeyError, TypeError, ValueError):
            return None
        return unix - elapsed if unix > 1e9 else None  # a real Unix time, not a relative one
    return None
