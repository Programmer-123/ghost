"""Find sharp impacts (racket, front wall, claps) in the phone's sound.

Two steps.

1. Coarse detector (the one that worked on the 14 Nov court audio, IMG_5341):
   band-pass 1.5 to 7.5 kHz, step every 0.5 ms, and score each step as
       10 * log10( mean power over the next 3 ms / mean power over the 20 ms before,
                   skipping the last 1 ms before the step )
   Peaks above 9 dB that are at least 30 ms apart are candidate impacts.

2. Fine timing: inside a short window around each candidate, the onset is the sample
   where the band-passed signal changes from "background" to "impact". It is picked
   two ways: the Akaike information criterion (AIC) picker used for earthquake
   arrivals, which finds the split point where the signal is best described as two
   pieces with different variance, and a threshold crossing (the first sample where
   the smoothed envelope rises 6 dB above the background just before). The reported
   time is the AIC pick; the reported uncertainty is the larger of two samples and the
   disagreement between the two picks. On synthetic hits in noise with a reverberant
   tail the AIC pick is within 0.1 ms of the truth (see the tests).

Times are in seconds on the audio clock of the file (the master clock of the session).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, sosfiltfilt

from acoustic.audio import Audio

BAND_HZ = (1500.0, 7500.0)
STEP_S = 0.0005
NEXT_S = 0.003
BEFORE_S = 0.020
SKIP_S = 0.001
THRESHOLD_DB = 9.0
MIN_GAP_S = 0.030

# Fine-timing window around a coarse pick (the coarse pick is the start of the 3 ms
# window with the highest score, so the true onset is close to it).
FINE_HIGHPASS_HZ = 1000.0
FINE_BEFORE_S = 0.012
FINE_AFTER_S = 0.004
ENVELOPE_S = 0.001  # smoothing for the threshold-crossing pick
CROSS_DB = 6.0  # above the 90th percentile of the background just before
SUSTAIN_S = 0.001  # the envelope must stay above the threshold this long


@dataclass(frozen=True)
class Onset:
    t: float  # onset time, s, on the file's audio clock
    unc_s: float  # one-sigma style timing uncertainty, s
    score_db: float  # coarse detector score: how sharply the level stepped up
    level_db: float  # band level in the 3 ms after the onset, dB relative to the file's median level
    rise_ms: float  # time for the envelope to go from 10% to 90% of its first peak

    def to_dict(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def bandpass(x: np.ndarray, rate: int, band: tuple[float, float] = BAND_HZ) -> np.ndarray:
    lo, hi = band
    hi = min(hi, 0.45 * rate)
    sos = butter(4, [lo, hi], btype="band", fs=rate, output="sos")
    return sosfiltfilt(sos, x)


def onset_score(power: np.ndarray, rate: int, step_s: float = STEP_S) -> tuple[np.ndarray, np.ndarray]:
    """Coarse onset score (dB) at every step. Returns (step start samples, score)."""
    step = max(1, int(round(step_s * rate)))
    n_next = max(1, int(round(NEXT_S * rate)))
    n_before = max(1, int(round(BEFORE_S * rate)))
    n_skip = int(round(SKIP_S * rate))
    c = np.concatenate([[0.0], np.cumsum(power)])
    starts = np.arange(n_before, len(power) - n_next, step)
    nxt = (c[starts + n_next] - c[starts]) / n_next
    lo = starts - n_before
    hi = starts - n_skip
    before = (c[hi] - c[lo]) / max(1, hi[0] - lo[0]) if len(starts) else np.array([])
    eps = 1e-14
    return starts, 10 * np.log10((nxt + eps) / (before + eps))


def _aic_pick(seg: np.ndarray) -> int:
    """Index in seg where the variance changes (AIC picker, Maeda 1985)."""
    n = len(seg)
    if n < 8:
        return n // 2
    x = seg - seg.mean()
    c1 = np.cumsum(x**2)
    k = np.arange(1, n - 1)
    left = c1[k - 1] / k
    right = (c1[-1] - c1[k - 1]) / (n - k)
    aic = k * np.log(left + 1e-30) + (n - k - 1) * np.log(right + 1e-30)
    return int(k[np.argmin(aic)])


def _threshold_pick(env_db: np.ndarray, background_db: float, sustain: int) -> int | None:
    """First sample from which the envelope stays above background + CROSS_DB for `sustain` samples."""
    above = env_db > background_db + CROSS_DB
    if sustain > 1:
        run = np.convolve(above.astype(int), np.ones(sustain, int), "valid") == sustain
        idx = np.nonzero(run)[0]
    else:
        idx = np.nonzero(above)[0]
    return int(idx[0]) if len(idx) else None


def _rise_ms(env: np.ndarray, start: int, rate: int) -> float:
    seg = env[start : start + int(0.015 * rate)]
    if len(seg) < 3:
        return float("nan")
    peak_i = int(np.argmax(seg))
    peak = seg[peak_i]
    base = env[max(0, start - int(0.004 * rate)) : start].mean() if start > 0 else 0.0
    lo, hi = base + 0.1 * (peak - base), base + 0.9 * (peak - base)
    i10 = np.nonzero(seg[: peak_i + 1] >= lo)[0]
    i90 = np.nonzero(seg[: peak_i + 1] >= hi)[0]
    if not len(i10) or not len(i90):
        return float("nan")
    return 1000.0 * (i90[0] - i10[0]) / rate


def onsets(
    audio: Audio,
    threshold_db: float = THRESHOLD_DB,
    min_gap_s: float = MIN_GAP_S,
    band: tuple[float, float] = BAND_HZ,
    t_range: tuple[float, float] | None = None,
) -> list[Onset]:
    """All sharp impacts in the file, earliest first."""
    rate = audio.rate
    x = audio.samples
    offset = 0
    if t_range is not None:
        a, b = (max(0, int(t * rate)) for t in t_range)
        x, offset = x[a:b], a
    if x.size < int(0.010 * rate):  # a slice cut short by the end of the file: too little to filter
        return []
    y = bandpass(x, rate, band)
    power = y**2
    # Fine timing uses a causal high-pass (forward filter only): the zero-phase band-pass
    # above spreads a little energy before the true onset and biases picks early.
    sos_hp = butter(2, FINE_HIGHPASS_HZ, btype="high", fs=rate, output="sos")
    y_fine = sosfilt(sos_hp, x)
    starts, score = onset_score(power, rate)
    if not len(score):
        return []
    step = max(1, int(round(STEP_S * rate)))
    peaks, props = find_peaks(score, height=threshold_db, distance=max(1, int(round(min_gap_s * rate / step))))
    median_power = float(np.median(power)) + 1e-20
    env = np.convolve(power, np.ones(max(1, int(ENVELOPE_S * rate))) / max(1, int(ENVELOPE_S * rate)), "same")
    env_db = 10 * np.log10(env + 1e-20)
    out: list[Onset] = []
    n_before = int(FINE_BEFORE_S * rate)
    n_after = int(FINE_AFTER_S * rate)
    n_next = max(1, int(round(NEXT_S * rate)))
    for p, h in zip(peaks, props["peak_heights"]):
        s0 = int(starts[p])
        a, b = max(0, s0 - n_before), min(len(y), s0 + n_after)
        k_aic = a + _aic_pick(y_fine[a:b])
        bg_lo, bg_hi = max(0, s0 - int(BEFORE_S * rate)), max(1, s0 - int(SKIP_S * rate))
        background_db = float(np.percentile(env_db[bg_lo:bg_hi], 90)) if bg_hi > bg_lo else float(env_db[a])
        # The envelope is a centred moving average, so it starts rising half a window early.
        k_thr_rel = _threshold_pick(env_db[a:b], background_db, max(1, int(SUSTAIN_S * rate)))
        if k_thr_rel is not None:
            k_thr_rel += int(ENVELOPE_S * rate) // 2
        k_thr = a + k_thr_rel if k_thr_rel is not None else k_aic
        unc = max(2.0 / rate, abs(k_thr - k_aic) / rate)
        level = 10 * np.log10(power[k_aic : k_aic + n_next].mean() / median_power + 1e-20)
        out.append(
            Onset(
                t=(offset + k_aic) / rate,
                unc_s=unc,
                score_db=float(h),
                level_db=float(level),
                rise_ms=_rise_ms(env, k_aic, rate),
            )
        )
    return out


DIP_DROP_DB = 15.0
DIP_SEARCH_S = (0.030, 0.030)


def dip_near(audio: Audio, t: float, search_s: tuple[float, float] = DIP_SEARCH_S) -> dict | None:
    """A sudden drop in level near time t, like the one before many second sounds.

    On the 14 Nov iPad audio the band level often falls by 15 to 25 dB for a few
    milliseconds just before the second sound, then jumps back up. Probably the
    device's automatic gain reacting to the loud sound. When a second onset sits next to
    such a dip, where the sound "really" starts is ambiguous: just before the dip or just
    after it. Returns the dip time and the first time after it that the level is back
    within 6 dB of the level before the dip, or None when there is no dip.
    """
    rate = audio.rate
    a = max(0, int((t - search_s[0] - 0.040) * rate))
    b = min(len(audio.samples), int((t + search_s[1] + 0.020) * rate))
    y = bandpass(audio.samples[a:b], rate) ** 2
    hop = max(1, int(0.001 * rate))
    n = len(y) // hop * hop
    if n < 50 * hop:
        return None
    lv = 10 * np.log10(y[:n].reshape(-1, hop).mean(1) + 1e-14)
    times = a / rate + (np.arange(len(lv)) + 0.5) * hop / rate
    ref = np.median(lv[:40])
    inside = (times >= t - search_s[0]) & (times <= t + search_s[1])
    low = np.nonzero(inside & (lv < ref - DIP_DROP_DB))[0]
    if not len(low):
        return None
    i = int(low[np.argmin(lv[low])])
    back = np.nonzero((np.arange(len(lv)) > i) & (lv > ref - 6.0))[0]
    t_after = float(times[back[0]] - 0.5 * hop / rate) if len(back) else None
    return {"t_dip_s": float(times[i]), "depth_db": float(ref - lv[i]), "t_after_s": t_after}
