"""The clock fit, sound and watch matching for a delivery, and the switches. Owner: aryan.

speed_of_sound, Switches, SETTINGS, Clock, clock_prior, coarse_offset, fit_clock, match_onsets, WatchInfo and
watch_contacts are copied from services/rallytrack/events.py (a test compares them with that file's text), because
rallytrack's isolation test forbids importing it. Clocks, as there: the phone's audio clock is the master; a video
sample at row v of frame k happened at stamp_k + d_clip + T_ro (v / H - 1/2); a sound made at X at time t is heard at
t + |X - M| / c (M the lens); watch time goes to phone time through the session's clock fit (sync.json's pairs). The
three clock numbers (d_clip, T_ro, 1/c) are fitted per clip by robust least squares from dual events, here the pitch
cusps the picture shows on both sides with a matched pitch sound, with rallytrack's priors.

What is new for cricket:

- The pitch sound's onset comes PITCH_DELAY_S after its arrival (ASSUMED 1.0 ms, SD 0.5 ms: a soft thud's onset is
  found late), on top of the travel time. Pitch sounds are heard on a planted low share; nothing needs one.
- The release: the watch's arm-whip peak (sync.watch's "swing" event) comes WHIP_OFFSET_S after the ball leaves the
  hand (ASSUMED 12 ms, SD 4 ms). A delivery takes the peak nearest its own picture release (the flight carried back
  to the bowler's popping crease) within the larger of 3 combined SDs and WHIP_GATE_S; one peak serves one delivery.
- The bat: a sound in the window where the post-pitch flight reaches the batter (BAT_Y_M) is the bat's when the
  picture's post-pitch track ends there too; the contact column says bat, none (the track goes on past the stumps)
  or unknown. Sound has no classifier: an onset means something only by its timing against the picture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

D_CLIP_SD_S = 0.030  # ASSUMED (rallytrack's)
T_RO_PRIOR = 0.75  # of the recorded frame period, SD 0.25 of it (ASSUMED)
T_RO_SD = 0.25
INVC_REL_SD = 0.015  # temperature and wind (ASSUMED)
DEFAULT_TEMP_C = 20.0
HIST_HALF_S = 0.060
HIST_BIN_S = 0.002
MATCH_K = 3.0
MATCH_MIN_S = 0.003
MIN_DUAL_FULL = 4
WINDOW_PAD_S = 0.5
CUSP_T_SD_S = 0.0012  # a seen cusp's instant from the picture, one sigma (ASSUMED, for matching only)
# cricket's own (ASSUMED, set before any run)
PITCH_DELAY_S = 0.0010
PITCH_DELAY_SD_S = 0.0005
WHIP_OFFSET_S = 0.012
WHIP_OFFSET_SD_S = 0.004
WHIP_GATE_S = 0.060  # a watch peak further than this (and 3 combined SDs) from the picture's release is not its
RELEASE_PIC_SD_S = 0.015  # the picture's own release instant (the flight carried back to the crease), for matching
BAT_Y_M = (-0.2, 2.4)  # the bat meets the ball between these lengths (ASSUMED)
BAT_PIC_SD_S = 0.010  # the instant the post-pitch flight reaches the bat zone, for matching
VOTE_HALF_S = 0.060  # the coarse offset: searched over +-60 ms (the prior's 2 SD) ...
VOTE_STEP_S = 0.0005  # ... in these steps
VOTE_MIN_EVENTS = 2  # ... and taken only when at least 2 events (one a pitch) have an onset within 2 of their SDs


def speed_of_sound(temp_c: float) -> float:
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


@dataclass
class Switches:
    sound: bool = True
    watch: bool = True

    @property
    def name(self) -> str:
        if self.sound and self.watch:
            return "all on"
        if not self.sound and not self.watch:
            return "both off"
        return "sound off" if not self.sound else "watch off"


SETTINGS = (Switches(True, True), Switches(False, True), Switches(True, False), Switches(False, False))


@dataclass
class Clock:
    d_clip: float
    t_ro: float
    invc: float
    cov: np.ndarray  # 3 x 3 over (d_clip, t_ro, invc)
    n_dual: int
    fitted: str  # "all three", "d_clip only", "priors only"
    flags: list[str] = field(default_factory=list)


def clock_prior(frame_period_s: float, temp_c: float | None) -> Clock:
    c = speed_of_sound(DEFAULT_TEMP_C if temp_c is None else temp_c)
    t_ro = T_RO_PRIOR * frame_period_s
    cov = np.diag([D_CLIP_SD_S ** 2, (T_RO_SD * frame_period_s) ** 2, (INVC_REL_SD / c) ** 2])
    return Clock(0.0, t_ro, 1.0 / c, cov, 0, "priors only")


def coarse_offset(onsets: np.ndarray, arrivals: np.ndarray) -> float | None:
    if not len(onsets) or not len(arrivals):
        return None
    d = (onsets[None, :] - arrivals[:, None]).ravel()
    d = d[np.abs(d) <= HIST_HALF_S]
    if not len(d):
        return None
    bins = np.arange(-HIST_HALF_S, HIST_HALF_S + 1e-9, HIST_BIN_S)
    h, e = np.histogram(d, bins)
    k = int(np.argmax(h))
    if h[k] < 2:
        return None
    sel = d[(d >= e[k] - HIST_BIN_S) & (d <= e[k + 1] + HIST_BIN_S)]
    return float(np.median(sel))


def vote_offset(onsets: np.ndarray, arrivals: np.ndarray, sds: np.ndarray, kinds: list[str]
                ) -> tuple[float | None, int]:
    """Cricket's coarse offset (new, not rallytrack's histogram: a delivery gives one pitch sound at best, heard on a
    low share, and the picture's bat instant is good to about 8 ms only). Each event votes with a Gaussian of its own
    SD for every onset; the offset with the largest vote is taken when VOTE_MIN_EVENTS events, one a pitch, have an
    onset within 2 SDs there. Returns (offset or None, events in support)."""
    if not len(onsets) or not len(arrivals):
        return None, 0
    grid = np.arange(-VOTE_HALF_S, VOTE_HALF_S + 1e-12, VOTE_STEP_S)
    D = onsets[None, :] - arrivals[:, None]  # (events, onsets)
    score = np.zeros(len(grid))
    for e in range(len(arrivals)):
        g = D[e][np.abs(D[e]) <= VOTE_HALF_S + 4 * sds[e]]
        if len(g):
            score += np.exp(-0.5 * ((grid[:, None] - g[None, :]) / sds[e]) ** 2).max(axis=1)
    k = int(np.argmax(score))
    d0 = float(grid[k])
    near = np.min(np.abs(D - d0), axis=1) <= 2 * sds
    n = int(near.sum())
    if n < VOTE_MIN_EVENTS or not any(near[e] and kinds[e] == "pitch" for e in range(len(kinds))):
        return None, n
    return d0, n


def fit_clock(prior: Clock, duals: list[dict[str, float]], exclude: int | None = None) -> Clock:
    """Robust least squares of (d_clip, T_ro, 1/c) from dual events: obs = t_vid + d + T_ro x row + dist x invc."""
    rows = [d for k, d in enumerate(duals) if k != exclude]
    if not rows:
        return prior
    full = len(rows) >= MIN_DUAL_FULL
    mu = np.array([prior.d_clip, prior.t_ro, prior.invc])
    Pinv = np.linalg.inv(prior.cov)
    A = np.array([[1.0, d["row"], d["dist"]] for d in rows])
    y = np.array([d["obs"] - d["t_vid"] for d in rows])
    s = np.array([d["sd"] for d in rows])
    if not full:
        A = A.copy()
    x = mu.copy()
    w = np.ones(len(rows))
    for _ in range(4):
        if full:
            Wd = (w / s ** 2)
            N = A.T @ (A * Wd[:, None]) + Pinv
            b = A.T @ (y * Wd) + Pinv @ mu
            x = np.linalg.solve(N, b)
            cov = np.linalg.inv(N)
        else:
            Wd = (w / s ** 2)
            yy = y - A[:, 1] * mu[1] - A[:, 2] * mu[2]
            N = float((Wd).sum()) + 1.0 / prior.cov[0, 0]
            d = (float((Wd * yy).sum()) + mu[0] / prior.cov[0, 0]) / N
            x = np.array([d, mu[1], mu[2]])
            cov = prior.cov.copy()
            cov[0, 0] = 1.0 / N
            cov[0, 1:] = cov[1:, 0] = 0.0
        res = (y - A @ x) / s
        w = np.where(np.abs(res) <= 2.5, 1.0, 2.5 / np.maximum(np.abs(res), 1e-9))
    return Clock(float(x[0]), float(x[1]), float(x[2]), cov, len(rows), "all three" if full else "d_clip only")


def _arrival_sd(d: dict[str, float], clock: Clock) -> float:
    return math.sqrt(d["on_sd"] ** 2 + d["pic_sd"] ** 2 + clock.cov[0, 0] + (d["dist"] * INVC_REL_SD * clock.invc) ** 2)


def match_onsets(onset_t: np.ndarray, onset_sd: np.ndarray, picture: list[dict[str, Any]], clock: Clock
                 ) -> dict[int, int]:
    """picture: events with t_vid (video clock), row, dist, pic_sd. Each takes the nearest onset within 3 combined
    SDs (at least 3 ms); one onset serves one event (nearest first)."""
    pairs = []
    for k, p in enumerate(picture):
        arr = p["t_vid"] + clock.d_clip + clock.t_ro * p["row"] + p["dist"] * clock.invc
        if not len(onset_t):
            continue
        j = int(np.argmin(np.abs(onset_t - arr)))
        sd = math.sqrt(onset_sd[j] ** 2 + p["pic_sd"] ** 2 + clock.cov[0, 0] +
                       (p["dist"] * INVC_REL_SD * clock.invc) ** 2)
        gap = abs(float(onset_t[j]) - arr)
        if gap <= max(MATCH_K * sd, MATCH_MIN_S):
            pairs.append((gap, k, j))
        # the second nearest, in case the nearest is taken
        if len(onset_t) > 1:
            o = np.argsort(np.abs(onset_t - arr))[1]
            gap2 = abs(float(onset_t[o]) - arr)
            if gap2 <= max(MATCH_K * sd, MATCH_MIN_S):
                pairs.append((gap2, k, int(o)))
    pairs.sort()
    used_e, used_o, out = set(), set(), {}
    for _, k, j in pairs:
        if k in used_e or j in used_o:
            continue
        used_e.add(k)
        used_o.add(j)
        out[k] = j
    return out


@dataclass
class WatchInfo:
    t: np.ndarray  # contact instants on the phone clock
    sd: np.ndarray  # each one's own SD
    tie_sd: float  # the clock line's SD (a common shift, considered)
    window: tuple[float, float] | None
    reason: str = ""


def watch_contacts(rec: Any, sync: dict[str, Any] | None) -> WatchInfo:
    """Contacts from sync.watch.watch_events (kind "swing") moved to the phone clock through the session's fit."""
    if rec is None:
        return WatchInfo(np.zeros(0), np.zeros(0), 0.0, None, "no watch recording")
    if not sync:
        return WatchInfo(np.zeros(0), np.zeros(0), 0.0, None, "no clock fit for the watch (run sync first)")
    from measure.watch import clock_fit_from_sync
    from sync.watch import watch_events

    fit = clock_fit_from_sync(sync)
    ev = watch_events(rec, kinds=("swing",))
    t = np.array([float(fit.to_phone(e.t)) for e in ev])
    sd = np.array([e.unc_s for e in ev])
    mid = float(np.mean(t)) if len(t) else float(fit.x_mean)
    tie = float(fit.line_unc_s(mid))
    lo, hi = float(fit.to_phone(rec.t[0])), float(fit.to_phone(rec.t[-1]))
    return WatchInfo(t, sd, tie, (lo + WINDOW_PAD_S, hi - WINDOW_PAD_S))


