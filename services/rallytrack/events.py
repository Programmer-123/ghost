"""Junction kinds, the clock fit, sound and watch matching, and who hit (SPEC 4.3 step 3, 4.4). Owner: aryan.

Clocks. The phone's audio clock is the master. A video sample at row v of frame k happened at
stamp_k + d_clip + T_ro (v / H - 1/2). A sound made at X at time t is heard at t + |X - M| / c, M the lens position
(ASSUMED: the microphone is within 0.1 m of it). Watch time goes to phone time through the session's clock fit
(sync.json's pairs, rebuilt by measure.watch.clock_fit_from_sync). The three clock numbers per clip (d_clip, T_ro,
1/c) are fitted by robust least squares from dual events (a seen bounce or hit with a matched sound or watch
contact), with priors d_clip 0 SD 30 ms, T_ro 0.75 of the frame period SD 0.25 of it, 1/c from the air temperature
(20 C if none) SD 1.5% (ASSUMED). With fewer than 4 dual events only d_clip is fitted.

Sound has no classifier: an onset gets a meaning only by timing against the picture. A coarse offset from a
histogram (2 ms bins over +-60 ms); then each seen event takes the nearest onset within 3 combined SDs (at least
3 ms), one onset per event; a bounce the chain needs but the picture missed takes the onset nearest the flight's
own predicted touch-down inside the allowed interval. An onset the chain does not need never makes a bounce.

Who hit. A hit with a watch contact within the larger of 30 ms and 3 SDs is the wearer's; a hit inside the watch's
valid window with no contact within 60 ms is "other"; else "unknown" with the reason. In one rally all the wearer's
hits come from one end: a clash makes the disagreeing hits "unknown" and flags them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import court as ct
from . import fit as ft
from .camera import Camera
from .link import Chain, Piece
from .sport import Sport, Surface

D_CLIP_SD_S = 0.030  # ASSUMED
T_RO_PRIOR = 0.75  # of the recorded frame period, SD 0.25 of it (ASSUMED)
T_RO_SD = 0.25
INVC_REL_SD = 0.015  # temperature and wind (ASSUMED)
DEFAULT_TEMP_C = 20.0
HIST_HALF_S = 0.060
HIST_BIN_S = 0.002
MATCH_K = 3.0
MATCH_MIN_S = 0.003
MIN_DUAL_FULL = 4
WEARER_S = 0.030
OTHER_S = 0.060
CUSP_T_SD_S = 0.0012  # a seen cusp's instant from the picture, one sigma (ASSUMED, for matching only)
HIT_T_SD_S = 0.004  # a hit's instant from the picture's two tracks (ASSUMED, for matching only)
INSERT_T_SD_S = 0.015  # a missed bounce's instant from the flight alone (ASSUMED, for matching only)
WINDOW_PAD_S = 0.5
SAME_SPAN_S = 0.10  # the one-flight test: samples within this of the junction on each side
SAME_MAX_SD = 3.0  # ... one flight through them all with an RMS of at most this many SDs means one flight
ONE_SIDE_ARC_S = 0.25  # a touch-down seen on one side only: that side's samples within this of the gap
ONE_SIDE_N = 5  # ... with at least this many samples on that side
MIN_EVENT_GAP_S = 0.15  # a missed touch-down is placed at least this far from either hit
MIN_HIT_GAP_S = 0.40  # two hits closer than this cannot both be hits (the ball must cross the court)
SAME_TOL_PX = 3.0  # a sample lies on a bounce's start arc within this (a missed hit's place, `_consistent`)
SAME_ACC_ERR = 2.0  # ... plus the start flight's error growing with time (m/s2: lift not known, start velocity)
BOUNCE_K_MAX = 1.05  # a touch-down never speeds the ball up along the court (friction only slows it)
BOUNCE_VZ_MIN = 2.0  # m/s: a touch-down falls at least this fast (ASSUMED; a rally ball falls 4 to 12 m/s)
BOUNCE_TURN_MAX_DEG = 30.0  # a touch-down barely turns the ball sideways (development junctions: 99% under 6 deg)
BOUNCE_V_MAX = 50.0  # m/s: the fastest serve (55 m/s off the racket) has slowed below this when it lands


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


# ---- junctions and the event sequence ------------------------------------------------------------------------

@dataclass
class RallyStart:
    """A rally's samples, events and start values (shared by all four settings)."""

    idx: np.ndarray  # candidate indices of the chain's samples
    events: list[ft.Event]
    t_last: float
    flags: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


def _is_bounce(s: ft.Start | None, sport: Sport, one_side: bool = False) -> bool:
    """A touch-down the picture supports: both sides, or (one_side) at least ONE_SIDE_N samples on one side."""
    if s is None:
        return False
    if one_side:
        if max(s.n_in, s.n_out) < ONE_SIDE_N:
            return False
    elif s.n_in < 1 or s.n_out < 1 or s.n_in + s.n_out < 5:
        return False
    vi, vo = s.vin, s.vout
    if not (vi[2] < -BOUNCE_VZ_MIN and vo[2] > 0.5 * BOUNCE_VZ_MIN):
        return False
    e = vo[2] / -vi[2]
    hi, ho = vi[:2], vo[:2]
    ni, no = float(np.hypot(*hi)), float(np.hypot(*ho))
    if ni < 1.0 or not (0.3 <= e <= 1.4) or float(hi @ ho) <= 0 or not (0.2 <= no / ni <= BOUNCE_K_MAX):
        return False
    if float(hi @ ho) < math.cos(math.radians(BOUNCE_TURN_MAX_DEG)) * ni * no or np.linalg.norm(vi) > BOUNCE_V_MAX:
        return False
    # a ball in play lands moving away from the net: a near-half touch-down comes from the far side
    if float(vi[1]) * (float(s.bxy[1]) - ct.NET_Y_M) <= 0:
        return False
    if np.linalg.norm(vi) > sport.top_speed_mps or not ct.in_hull(s.bxy[None, :])[0]:
        return False
    return s.rms_px <= 3.0


def _consistent(cam: Camera, s: ft.Start, side: str, t: np.ndarray, uv: np.ndarray, sport: Sport, surf: Surface,
                tb_ref: float) -> bool:
    """Do these samples lie on the bounce's start arc (side "out" forwards, "in" backwards)?"""
    X = ft.start_flight(s, t, side, sport, surf)
    P = cam.project(X)
    if not np.all(np.isfinite(P)):
        return False
    d = np.hypot(*(P - uv).T)
    ppm = cam.f / np.maximum(cam.depth(X), 1.0)
    tau = np.abs(t - tb_ref)
    tol = SAME_TOL_PX + 0.5 * SAME_ACC_ERR * tau ** 2 * ppm
    return bool(np.median(d / tol) <= 1.0)


def _closest_time(a_t, a_uv, b_t, b_uv, lo: float, hi: float) -> float:
    ts = np.linspace(lo, hi, max(3, int((hi - lo) / 0.001) + 1))
    from .link import _quad
    na, nb = min(5, len(a_t)), min(5, len(b_t))
    pa = _quad(a_t[-na:], a_uv[-na:], ts)
    pb = _quad(b_t[:nb], b_uv[:nb], ts)
    return float(ts[int(np.argmin(np.hypot(*(pa - pb).T)))])


def _one_side(cam: Camera, t_s: np.ndarray, uv: np.ndarray, sd: np.ndarray, a: np.ndarray, b: np.ndarray, last: str,
              sport: Sport, surf: Surface, fdt: float) -> tuple[str, ft.Start] | None:
    """A touch-down in a junction's gap seen on one side only: ("in", start) just after piece a ends (only after a
    hit: the ball must touch down before the next hit), or ("out", start) just before piece b starts.

    One side alone cannot tell the instant from the depth (an earlier touch-down nearer the lens fits as well), so
    the start instant is held half a frame into the gap; the joint solve moves it with the neighbours' flights."""
    ta, tb_ = float(t_s[a].max()), float(t_s[b].min())
    if tb_ - ta < 2.0 * fdt:
        return None
    if last == "hit":
        t0 = ta + 0.5 * fdt
        s = ft.start_bounce(cam, t_s[a], uv[a], sd[a], t0, t0, fdt, sport, surf, arc_s=ONE_SIDE_ARC_S)
        if _is_bounce(s, sport, one_side=True) and s.n_out == 0:
            return "in", s
    t0 = tb_ - 0.5 * fdt
    s = ft.start_bounce(cam, t_s[b], uv[b], sd[b], t0, t0, fdt, sport, surf, arc_s=ONE_SIDE_ARC_S)
    if _is_bounce(s, sport, one_side=True) and s.n_in == 0:
        return "out", s
    return None


def _hit_between(cam: Camera, s: ft.Start, side: str, t_s: np.ndarray, uv: np.ndarray, sd: np.ndarray,
                 piece: np.ndarray, lo: float, hi: float, sport: Sport, surf: Surface) -> float:
    """A hit's start instant in [lo, hi]: where the bounce's flight (side) and the piece's own flight meet."""
    if hi <= lo:
        return 0.5 * (lo + hi)
    ts = np.linspace(lo, hi, 41)
    near = piece[np.argsort(np.abs(t_s[piece] - (hi if side == "out" else lo)))[:12]]
    t0 = float(np.mean(t_s[near]))
    o = ft.flight_ls(cam, t_s[near], uv[near], sd[near], t0, sport.k_drag)
    if o is None:
        return 0.5 * (lo + hi)
    sol = o[0]
    Xp = ft._flight_ls_pos(sol, ts - t0, ft._drag_h(sol[3:6], sport.k_drag))
    Xb = ft.start_flight(s, ts, side, sport, surf)
    gap = np.linalg.norm(Xp - Xb, axis=1)
    return float(ts[int(np.nanargmin(gap))]) if np.isfinite(gap).any() else 0.5 * (lo + hi)


def rally_start(chain: Chain, t_s: np.ndarray, uv: np.ndarray, sd: np.ndarray, cam: Camera, sport: Sport,
                surf: Surface, fdt: float) -> RallyStart:
    """Junction kinds along one chain, the repaired event sequence, and every event's start values.

    t_s: every candidate's time on the audio clock with the clock's prior numbers (d_clip 0, T_ro prior).
    Each junction is one flight seen through a gap when one flight (the linear trick, gravity held) passes through
    the samples on both sides; else a bounce when the bounce trick fits a touch-down that obeys `_is_bounce`; else a
    hit. Of two hits closer than MIN_HIT_GAP_S the one nearer to one flight is merged. Then the repair."""
    counts = {"merged": 0, "bounce": 0, "hit": 0, "one_side": 0, "inserted_bounce": 0, "inserted_hit": 0,
              "second_bounce": 0, "close_hits": 0}
    segs = [p.idx for p in chain.pieces]
    nj = len(segs) - 1
    kind: list[str] = []
    one_sd: list[float] = []
    two: list[ft.Start | None] = []
    for k in range(nj):
        a, b = segs[k], segs[k + 1]
        ia = a[t_s[a] >= t_s[a].max() - SAME_SPAN_S]
        ib = b[t_s[b] <= t_s[b].min() + SAME_SPAN_S]
        sel = np.r_[ia, ib]
        o = ft.flight_ls(cam, t_s[sel], uv[sel], sd[sel], 0.5 * (float(t_s[ia].max()) + float(t_s[ib].min())),
                         sport.k_drag)
        one_sd.append(o[1] if o is not None else math.inf)
        if o is not None and o[1] <= SAME_MAX_SD:
            two.append(None)
            kind.append("same")
            continue
        ab = np.r_[a, b]
        st = ft.start_bounce(cam, t_s[ab], uv[ab], sd[ab], float(t_s[a].max()) - 1.5 * fdt,
                             float(t_s[b].min()) + 0.5 * fdt, fdt, sport, surf)
        two.append(st)
        kind.append("bounce" if _is_bounce(st, sport) else "hit")
    # two hits too close together even at the far ends of their gaps: the junction nearer to one flight was one
    prev_h: tuple[int, float] | None = (-1, float(t_s[segs[0]].min()))
    for k in range(nj):
        if kind[k] == "bounce":
            prev_h = None
        elif kind[k] == "hit":
            t_k = float(t_s[segs[k + 1]].min())
            if prev_h is not None and t_k - prev_h[1] < MIN_HIT_GAP_S:
                counts["close_hits"] += 1
                j = prev_h[0]
                if j < 0 or one_sd[k] <= one_sd[j]:
                    kind[k] = "same"
                    continue
                kind[j] = "same"
            prev_h = (k, float(t_s[segs[k]].max()))
    # the events, in order; a hit junction with a long gap may hold a touch-down seen on one side only
    events: list[ft.Event] = [ft.Event("hit", float(t_s[segs[0]].min()) - 0.5 * fdt, info={"first": True})]
    for k in range(nj):
        a, b = segs[k], segs[k + 1]
        ta, tb_ = float(t_s[a].max()), float(t_s[b].min())
        if kind[k] == "same":
            counts["merged"] += 1
            continue
        if kind[k] == "bounce":
            events.append(ft.Event("bounce", two[k].tb, start=two[k]))
            counts["bounce"] += 1
            continue
        last = events[-1].kind
        got = _one_side(cam, t_s, uv, sd, a, b, last, sport, surf, fdt)
        if got is None:
            events.append(ft.Event("hit", _closest_time(t_s[a], uv[a], t_s[b], uv[b], ta, tb_)))
            counts["hit"] += 1
            continue
        side, sb = got
        counts["one_side"] += 1
        if side == "in":
            # after a hit: the touch-down just after the last sample, then a hit if there is room before the next
            events.append(ft.Event("bounce", sb.tb, start=sb))
            if tb_ - sb.tb >= MIN_EVENT_GAP_S:
                events.append(ft.Event("hit", _hit_between(cam, sb, "out", t_s, uv, sd, b, sb.tb + MIN_EVENT_GAP_S,
                                                           tb_, sport, surf)))
                counts["hit"] += 1
        else:
            # the touch-down just before the next sample; after a bounce a hit comes first, in the gap
            if last == "bounce" and sb.tb - ta >= MIN_EVENT_GAP_S:
                events.append(ft.Event("hit", _hit_between(cam, sb, "in", t_s, uv, sd, a, ta,
                                                           sb.tb - MIN_EVENT_GAP_S, sport, surf)))
                counts["hit"] += 1
            events.append(ft.Event("bounce", sb.tb, start=sb))
    idx_all = np.unique(np.concatenate(segs))
    t_last = float(t_s[idx_all].max())
    # repair: a bounce between two hits; a hit between two bounces that reverse, else a second bounce ends it
    out: list[ft.Event] = []
    for e in events:
        if out and out[-1].kind == "hit" and e.kind == "hit":
            out.append(ft.Event("bounce", 0.5 * (out[-1].t + e.t), inserted=True))
            counts["inserted_bounce"] += 1
        if out and out[-1].kind == "bounce" and e.kind == "bounce":
            p, q = out[-1].start, e.start
            if p is not None and q is not None and float(p.vout[:2] @ q.vin[:2]) < 0:
                ts = np.linspace(p.tb + 0.1, q.tb - 0.1, 81) if q.tb - p.tb > 0.25 else np.array([0.5 * (p.tb + q.tb)])
                gap = np.linalg.norm(ft.start_flight(p, ts, "out", sport, surf) - ft.start_flight(q, ts, "in", sport,
                                                                                                  surf), axis=1)
                out.append(ft.Event("hit", float(ts[int(np.nanargmin(gap))]) if np.isfinite(gap).any() else
                                    0.5 * (p.tb + q.tb), info={"inserted": True}))
                counts["inserted_hit"] += 1
            else:
                counts["second_bounce"] += 1
                t_last = e.t - 0.01
                break
        out.append(e)
    return RallyStart(idx=idx_all[t_s[idx_all] <= t_last + 1e-9], events=out, t_last=t_last, flags=[],
                      counts=counts)


def place_inserted(rs: RallyStart, t_s: np.ndarray, uv: np.ndarray, sd: np.ndarray, cam: Camera, sport: Sport,
                   surf: Surface, fdt: float) -> None:
    """Start values for bounces the picture missed, and for floating flights, from the neighbours."""
    ev = rs.events
    idx = rs.idx
    tt = t_s[idx]
    for i, e in enumerate(ev):
        if e.kind != "bounce" or not e.inserted:
            continue
        lo, hi = ev[i - 1].t, (ev[i + 1].t if i + 1 < len(ev) else rs.t_last)
        sel = (tt > lo + 0.01) & (tt < hi - 0.01)
        j = idx[sel]
        if len(j) == 0:
            # neither side seen: a short scan between the hits with the law alone
            j = idx[(tt > lo - 0.3) & (tt < hi + 0.3)]
        t_in = t_s[j]
        # a touch-down at least MIN_EVENT_GAP_S from either hit
        a, b = lo + MIN_EVENT_GAP_S, hi - MIN_EVENT_GAP_S
        if b <= a:
            a = b = 0.5 * (lo + hi)
        s = ft.start_bounce(cam, t_in, uv[j], sd[j], a, b, fdt, sport, surf, arc_s=0.25)
        if s is None:
            e.flags.append("start_failed")
            continue
        e.start = s
        e.t = s.tb
    # floating flights: the velocity leaving the hit, from its samples and the hit's start point
    for i, e in enumerate(ev):
        if e.kind != "hit":
            continue
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        if nxt is not None and nxt.kind == "bounce":
            continue
        prev = ev[i - 1] if i > 0 else None
        if prev is None or prev.kind != "bounce" or prev.start is None:
            continue
        s = prev.start
        tau = e.t - s.tb - surf.tc_s
        X0 = np.array([s.bxy[0] + s.vout[0] * tau, s.bxy[1] + s.vout[1] * tau,
                       sport.radius_m + s.vout[2] * tau + 0.5 * s.aout * tau ** 2])
        hi = nxt.t if nxt is not None else rs.t_last + 1e-6
        j = idx[(tt > e.t + 0.005) & (tt <= hi)]
        got = ft.start_from_point(cam, t_s[j], uv[j], sd[j], X0, e.t, sport.k_drag)
        if got is not None:
            e.info["v_float"] = got[0]


def hit_point_guess(rs: RallyStart, i: int, sport: Sport, surf: Surface) -> np.ndarray | None:
    """A hit's place from its neighbours' start arcs (for sound travel and the end of the court)."""
    ev = rs.events
    nxt = ev[i + 1] if i + 1 < len(ev) else None
    prev = ev[i - 1] if i > 0 else None
    th = ev[i].t
    for b, side in ((nxt, "in"), (prev, "out")):
        if b is None or b.kind != "bounce" or b.start is None:
            continue
        s = b.start
        if side == "in":
            tau = th - s.tb
            v, a = s.vin, s.ain
            base = np.array([s.bxy[0], s.bxy[1], sport.radius_m])
        else:
            tau = th - s.tb - surf.tc_s
            v, a = s.vout, s.aout
            base = np.array([s.bxy[0], s.bxy[1], sport.radius_m])
        return base + v * tau + np.array([0.0, 0.0, 0.5 * a * tau ** 2])
    return None


# ---- clocks and sound -----------------------------------------------------------------------------------------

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


# ---- the watch --------------------------------------------------------------------------------------------------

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


def who_hit(hits: list[dict[str, Any]], w: WatchInfo | None, use_watch: bool) -> None:
    """Sets hit["hitter"], hit["watch"] (time, SD) and reasons. hits: dicts with t, t_sd, end, rally."""
    for h in hits:
        h["watch"] = None
        if not use_watch:
            h["hitter"], h["hitter_why"] = "unknown", "watch switched off"
            continue
        if w is None or w.window is None:
            h["hitter"], h["hitter_why"] = "unknown", (w.reason if w is not None else "no watch")
            continue
        if not (w.window[0] <= h["t"] <= w.window[1]):
            h["hitter"], h["hitter_why"] = "unknown", "outside the watch's valid window"
            continue
        if len(w.t):
            j = int(np.argmin(np.abs(w.t - h["t"])))
            gap = abs(float(w.t[j]) - h["t"])
            sd = math.sqrt(float(w.sd[j]) ** 2 + w.tie_sd ** 2 + h["t_sd"] ** 2)
        else:
            j, gap, sd = -1, np.inf, 0.0
        if gap <= max(WEARER_S, 3 * sd):
            h["hitter"], h["hitter_why"] = "wearer", ""
            h["watch"] = (float(w.t[j]), math.sqrt(float(w.sd[j]) ** 2))
            h["watch_j"] = j
        elif gap > OTHER_S:
            h["hitter"], h["hitter_why"] = "other", ""
        else:
            h["hitter"], h["hitter_why"] = "unknown", "a watch contact 30 to 60 ms away"
    # one contact serves one hit
    by_j: dict[int, list[dict[str, Any]]] = {}
    for h in hits:
        if h.get("watch") is not None:
            by_j.setdefault(h["watch_j"], []).append(h)
    for j, hs in by_j.items():
        if len(hs) > 1:
            hs.sort(key=lambda h: abs(h["watch"][0] - h["t"]))
            for h in hs[1:]:
                h["hitter"], h["hitter_why"], h["watch"] = "unknown", "its watch contact went to a nearer hit", None
    # a clash of ends within a rally
    rallies = {h["rally"] for h in hits}
    for r in rallies:
        hs = [h for h in hits if h["rally"] == r and h["hitter"] == "wearer"]
        ends = [h["end"] for h in hs]
        if len(set(ends)) > 1:
            n_near = ends.count("near")
            n_far = ends.count("far")
            keep = "near" if n_near > n_far else ("far" if n_far > n_near else None)
            for h in hs:
                if keep is None or h["end"] != keep:
                    h["hitter"], h["hitter_why"], h["watch"] = (
                        "unknown", "clash: the wearer's hits came from both ends", None)
                    h.setdefault("flags", []).append("hitter_clash")
