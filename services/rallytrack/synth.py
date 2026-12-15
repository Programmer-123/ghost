"""The MOCK world: truth, the list world, pixel windows, sound and the watch, for the worlds below. Owner: aryan.

Cloud only, no footage. Every planted size is ASSUMED and everything a simulated run prints is MOCK. The two worlds
the MOCK bars are read on (BARS.md section 5) are the constants VERDICT and MISMATCH below, committed before the first
run on validate seeds; the three REPORT worlds follow them. A test pins them to the registered table.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class World:
    """One planted world. A pair (lo, hi) is drawn evenly; one draw per session unless the name says otherwise."""

    name: str
    size: tuple[int, int]  # frame width, height
    render_fps: float
    seen_every: int  # the tracker sees every n-th rendered frame ...
    seen_phase: int  # ... starting at this one
    exposure_ms: tuple[float, float]
    rolling_ms: tuple[float, float]  # rolling shutter, first row to last
    offset_ms: tuple[float, float]  # video minus audio offset, one draw per clip
    hfov_deg: float  # what the estimator is told
    hfov_within_deg: float  # the true field of view is within this of it
    distortion_px: tuple[float, float]  # shift at the frame corner, one radial term
    cam_height_m: tuple[float, float]
    cam_back_m: tuple[float, float]  # behind the near baseline
    cam_off_m: float  # off the centre line, up to this either side
    line_clicks: bool  # 12 line clicks besides the named points in frame
    click_sd_px: tuple[float, float]
    contrast: tuple[float, float]  # ball over court, grey levels of the ball channel
    noise_sd: tuple[float, float]  # pixel noise, grey levels of the ball channel
    mesh_factor: float  # contrast times this through the net mesh
    line_factor: float  # and this over a painted line
    shift_sd_px: float  # common centroid shift per clip, SD each axis
    clutter_rate: float  # false candidates per frame (Poisson mean)
    other_balls: tuple[int, int]  # other courts with a ball in play
    lost_in_front: float  # a ball in front of a player's image box is not found on this share of frames
    player_w_m: float
    player_h_m: float
    cd: tuple[float, float]  # drag coefficient, one draw per rally
    wind_mps: tuple[float, float]  # steady, any direction
    topspin_rpm: tuple[float, float]
    slice_share: float
    slice_rpm: tuple[float, float]
    serve_rpm: tuple[float, float]
    tilt_deg: float  # spin axis tilt, rally shots
    serve_tilt_deg: float
    lift_per_s: float  # CL = this x S (S = radius x spin / speed) ...
    lift_max: float  # ... at most this
    spin_decay_s: float
    restitution: tuple[float, float]
    friction: tuple[float, float]
    contact_ms: tuple[float, float]
    speed_mps: tuple[float, float]
    serve_speed_mps: tuple[float, float]
    more_shots: tuple[int, int]  # a serve and this many more shots
    near_line_share: float
    air_temp_c: tuple[float, float]
    temp_told_within_c: float | None  # None: the estimator is told nothing and uses 20 C
    sound_wind_pull: float  # up to this share of the speed of sound
    onset_sd_hit_ms: float
    onset_sd_bounce_ms: float
    heard_hit_near: float
    heard_hit_far: float
    heard_bounce_12m: float  # within 12 m ...
    heard_bounce_30m: float  # ... and at 30 m, a straight line between
    false_onsets_per_s: float
    wearer_near_share: float
    watch_missed: float
    watch_swings_per_rally: float
    watch_offset_s: float
    watch_drift_ppm: float
    clap_groups: int
    claps_per_group: int
    watch_tie_extra_sd_ms: float


VERDICT = World(
    name="verdict", size=(1920, 1080), render_fps=240.0, seen_every=4, seen_phase=0,
    exposure_ms=(0.5, 3.0), rolling_ms=(2.0, 4.0), offset_ms=(-20.0, 20.0),
    hfov_deg=69.4, hfov_within_deg=1.5, distortion_px=(0.0, 0.0),
    cam_height_m=(2.6, 3.2), cam_back_m=(5.0, 6.4), cam_off_m=1.5, line_clicks=True, click_sd_px=(1.0, 2.0),
    contrast=(60.0, 120.0), noise_sd=(3.0, 5.0), mesh_factor=0.8, line_factor=0.6, shift_sd_px=0.15,
    clutter_rate=0.3, other_balls=(0, 2), lost_in_front=0.85, player_w_m=0.5, player_h_m=1.8,
    cd=(0.45, 0.57), wind_mps=(0.0, 0.0),
    topspin_rpm=(500.0, 3500.0), slice_share=0.2, slice_rpm=(500.0, 2500.0), serve_rpm=(1000.0, 4000.0),
    tilt_deg=25.0, serve_tilt_deg=60.0, lift_per_s=0.6, lift_max=0.35, spin_decay_s=6.0,
    restitution=(0.70, 0.80), friction=(0.50, 0.75), contact_ms=(3.5, 5.5),
    speed_mps=(18.0, 32.0), serve_speed_mps=(35.0, 55.0), more_shots=(3, 9), near_line_share=0.40,
    air_temp_c=(8.0, 32.0), temp_told_within_c=3.0, sound_wind_pull=0.0,
    onset_sd_hit_ms=0.3, onset_sd_bounce_ms=0.5, heard_hit_near=0.98, heard_hit_far=0.90,
    heard_bounce_12m=0.80, heard_bounce_30m=0.40, false_onsets_per_s=0.4,
    wearer_near_share=0.5, watch_missed=0.03, watch_swings_per_rally=0.5,
    watch_offset_s=41.3, watch_drift_ppm=25.0, clap_groups=2, claps_per_group=5, watch_tie_extra_sd_ms=0.0,
)

MISMATCH = replace(
    VERDICT, name="mismatch", exposure_ms=(2.5, 4.0), rolling_ms=(3.0, 4.0), offset_ms=(-40.0, 40.0),
    hfov_within_deg=3.0, distortion_px=(0.5, 1.5), cam_height_m=(1.9, 2.4), cam_back_m=(4.0, 5.0), cam_off_m=3.0,
    line_clicks=False, click_sd_px=(2.0, 3.0), contrast=(30.0, 60.0), noise_sd=(5.0, 8.0), mesh_factor=0.6,
    line_factor=0.4, shift_sd_px=0.30, clutter_rate=1.0, other_balls=(2, 3), lost_in_front=0.95,
    player_w_m=0.6, player_h_m=1.9, wind_mps=(0.0, 5.0), lift_per_s=0.75, lift_max=0.45, spin_decay_s=2.0,
    restitution=(0.78, 0.88), friction=(0.75, 0.95), contact_ms=(3.0, 7.0), temp_told_within_c=None,
    sound_wind_pull=0.015, onset_sd_hit_ms=1.0, onset_sd_bounce_ms=1.5, heard_hit_near=0.90, heard_hit_far=0.60,
    heard_bounce_12m=0.40, heard_bounce_30m=0.10, false_onsets_per_s=2.0, watch_missed=0.15,
    watch_swings_per_rally=1.5, watch_tie_extra_sd_ms=5.0,
)

# Three more worlds, REPORT only (SPEC 6.6), each on a small fixed set.
NATIVE60 = replace(VERDICT, name="native60", render_fps=60.0, seen_every=1, exposure_ms=(4.0, 12.0),
                   rolling_ms=(8.0, 14.0))
UHD = replace(VERDICT, name="uhd", size=(3840, 2160))
ALL240 = replace(VERDICT, name="all240", seen_every=1)

WORLDS = {w.name: w for w in (VERDICT, MISMATCH, NATIVE60, UHD, ALL240)}


# ====================================================================================================================
# The generator. Everything below is MOCK; every size is ASSUMED.
# ====================================================================================================================

import math  # noqa: E402
from typing import Any  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from rallytrack import camera as cm  # noqa: E402
from rallytrack import court as ct  # noqa: E402
from rallytrack import detect as dt  # noqa: E402
from rallytrack.core import RallyError  # noqa: E402
from rallytrack.sport import AIR_DENSITY, TENNIS  # noqa: E402

R_BALL = TENNIS.radius_m
KL_TRUE = AIR_DENSITY * TENNIS.area_m2 / (2.0 * TENNIS.mass_kg)
ALPHA_I = 0.55  # a tennis ball's moment of inertia over m r^2 (a thick shell), ASSUMED
G = 9.81
SHOOT_H = 0.01  # shooting step (RK4, error under a micrometre); the stored truth uses TRUTH_H
TRUTH_H = 0.001  # SPEC 6.1: steps of 1 ms
PLAYER_DEPTH_M = 0.3  # the box's depth along the court, ASSUMED
PLAYER_BESIDE_M = 0.7  # SPEC 6.1
MIC_WITHIN_M = 0.1  # the microphone is within this of the lens (ASSUMED)
CLAP_DISTANCE_M = 1.5  # the claps are made this far from the phone (ASSUMED)
CLIP_START_S = 0.0
REC_FPS = 240.0
# The six list-world constants (SPEC 6.2): sigma_c = a0 + a1 / d + a2 x streak; p = clip(b0 + b1 log(snr d), 0, b2).
# Set from development pixel windows (render_window, with contrast_scale probes for the find law) by a one-off
# fit outside the package: least squares for b0 to b2, a robust fit for a0 to a2 (RALLYTRACK.md). Frozen here.
LIST_LAW = {"a0": 0.0096, "a1": 0.159, "a2": 0.0022, "b0": -1.725, "b1": 0.701, "b2": 0.979}


def u(rng: np.random.Generator, lohi: tuple[float, float], n: int | None = None) -> Any:
    lo, hi = lohi
    return rng.uniform(lo, hi, n) if n is not None else float(rng.uniform(lo, hi))


# ---- truth flight --------------------------------------------------------------------------------------------------

def truth_acc(v: np.ndarray, w: np.ndarray, kd: np.ndarray, wind: np.ndarray, lift_k: float, lift_max: float
              ) -> np.ndarray:
    """(N, 3): gravity, drag and spin lift (Magnus along w x v, CL = lift_k S at most lift_max), air moving at wind."""
    vr = v - wind
    vx, vy, vz = vr[:, 0], vr[:, 1], vr[:, 2]
    s = np.sqrt(vx * vx + vy * vy + vz * vz) + 1e-12
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    wn = np.sqrt(wx * wx + wy * wy + wz * wz)
    CL = np.minimum(lift_k * R_BALL * wn / s, lift_max)
    mx = wy * vz - wz * vy
    my = wz * vx - wx * vz
    mz = wx * vy - wy * vx
    mn = np.sqrt(mx * mx + my * my + mz * mz) + 1e-12
    f = KL_TRUE * s * s * CL / mn
    d = kd * s
    a = np.empty_like(vr)
    a[:, 0] = -d * vx + f * mx
    a[:, 1] = -d * vy + f * my
    a[:, 2] = -d * vz + f * mz - G
    return a


class TruthRun:
    """A batched truth integration (RK4, fixed step h) from N starts, run in chunks until every run has crossed its
    stop level (or t_max); keeps every step. coord, level, sign: the stop is coordinate `coord` passing `level`
    going in direction `sign` (+1 up, -1 down)."""

    CHUNK = 60

    def __init__(self, p0, v0, w0, kd, wind, lift_k, lift_max, decay_s, h, t_max, coord=2, level=None, sign=None,
                 count=1):
        N = len(p0)
        self.h = h
        p, v = np.array(p0, float), np.array(v0, float)
        w0 = np.array(w0, float)
        kd = np.asarray(kd, float)
        wind = np.asarray(wind, float)
        lam = 1.0 / decay_s
        Ps, Vs = [p.copy()], [v.copy()]
        n_max = int(math.ceil(t_max / h))
        level = np.full(N, R_BALL) if level is None else np.asarray(level, float)
        sign = -np.ones(N) if sign is None else np.asarray(sign, float)
        self.coord, self.level, self.sign = coord, level, sign
        prev = p[:, coord] - level
        hits = np.zeros(N, int)
        i = 0
        while i < n_max:
            for _ in range(self.CHUNK):
                t = i * h
                wa = w0 * math.exp(-lam * t)
                wb = w0 * math.exp(-lam * (t + 0.5 * h))
                wc = w0 * math.exp(-lam * (t + h))
                a1 = truth_acc(v, wa, kd, wind, lift_k, lift_max)
                v2 = v + 0.5 * h * a1
                a2 = truth_acc(v2, wb, kd, wind, lift_k, lift_max)
                v3 = v + 0.5 * h * a2
                a3 = truth_acc(v3, wb, kd, wind, lift_k, lift_max)
                v4 = v + h * a3
                a4 = truth_acc(v4, wc, kd, wind, lift_k, lift_max)
                p = p + h / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
                v = v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
                Ps.append(p)
                Vs.append(v)
                cur = p[:, coord] - level
                hits += ((sign * prev < 0) & (sign * cur >= 0)).astype(int)
                prev = cur
                i += 1
                if i >= n_max:
                    break
            if (hits >= count).all():
                break
        self.P = np.stack(Ps)
        self.V = np.stack(Vs)
        self.n = len(Ps) - 1
        self.w0, self.lam = w0, lam

    def spin_at(self, t: np.ndarray) -> np.ndarray:
        return self.w0 * np.exp(-self.lam * np.asarray(t, float))[:, None]

    def crossing(self, which: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """For each run, the which-th time its coordinate passes the stop level in the stop direction: (time from the
        start, position, velocity, step index before it); NaN (and -1) when it never does."""
        x = self.P[:, :, self.coord] - self.level[None, :]
        s = self.sign[None, :]
        ok = (s * x[:-1] < 0) & (s * x[1:] >= 0)
        csum = np.cumsum(ok, axis=0)
        ok = ok & (csum == which)
        any_ = ok.any(axis=0)
        k = np.argmax(ok, axis=0)
        N = self.P.shape[1]
        t = np.full(N, np.nan)
        pos = np.full((N, 3), np.nan)
        vel = np.full((N, 3), np.nan)
        kout = np.full(N, -1)
        ii = np.flatnonzero(any_)
        if not len(ii):
            return t, pos, vel, kout
        kk = k[ii]
        p0, p1 = self.P[kk, ii], self.P[kk + 1, ii]
        v0, v1 = self.V[kk, ii], self.V[kk + 1, ii]
        h = self.h
        lo, hi = np.zeros(len(ii)), np.ones(len(ii))
        lv = self.level[ii]
        sg = self.sign[ii]
        for _ in range(30):  # bisection on the Hermite cubic
            mid = 0.5 * (lo + hi)
            q = _herm(p0, v0, p1, v1, mid, h)[:, self.coord] - lv
            up = sg * q >= 0
            hi = np.where(up, mid, hi)
            lo = np.where(up, lo, mid)
        tau = 0.5 * (lo + hi)
        t[ii] = (kk + tau) * h
        pos[ii] = _herm(p0, v0, p1, v1, tau, h)
        vel[ii] = _herm_v(p0, v0, p1, v1, tau, h)
        kout[ii] = kk
        return t, pos, vel, kout

    def at(self, i: int, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity of run i at time t from its start (Hermite between steps)."""
        s = t / self.h
        k = int(min(max(math.floor(s), 0), self.n - 1))
        tau = np.array([s - k])
        p = _herm(self.P[k, i:i + 1], self.V[k, i:i + 1], self.P[k + 1, i:i + 1], self.V[k + 1, i:i + 1], tau, self.h)
        v = _herm_v(self.P[k, i:i + 1], self.V[k, i:i + 1], self.P[k + 1, i:i + 1], self.V[k + 1, i:i + 1], tau,
                    self.h)
        return p[0], v[0]


def _herm(p0, v0, p1, v1, tau, h):
    t2, t3 = tau * tau, tau * tau * tau
    return ((2 * t3 - 3 * t2 + 1)[:, None] * p0 + ((t3 - 2 * t2 + tau) * h)[:, None] * v0
            + (-2 * t3 + 3 * t2)[:, None] * p1 + ((t3 - t2) * h)[:, None] * v1)


def _herm_v(p0, v0, p1, v1, tau, h):
    t2 = tau * tau
    return (((6 * t2 - 6 * tau) / h)[:, None] * p0 + (3 * t2 - 4 * tau + 1)[:, None] * v0
            + ((-6 * t2 + 6 * tau) / h)[:, None] * p1 + (3 * t2 - 2 * tau)[:, None] * v1)


def spin_vector(v: np.ndarray, rpm: np.ndarray, kind: np.ndarray, tilt_rad: np.ndarray) -> np.ndarray:
    """(N, 3) spin: topspin (kind +1) or slice (kind -1) about the horizontal axis across the flight, tilted about
    the flight direction by tilt (sidespin)."""
    vh = v.copy()
    vh[:, 2] = 0.0
    vh /= np.maximum(np.linalg.norm(vh, axis=1, keepdims=True), 1e-9)
    top_axis = np.cross([0.0, 0.0, 1.0], vh)  # z x v_h: topspin (Magnus down)
    axis = kind[:, None] * top_axis
    # tilt the axis about the flight direction
    c, s = np.cos(tilt_rad)[:, None], np.sin(tilt_rad)[:, None]
    axis = axis * c + np.cross(vh, axis) * s
    return axis * (rpm * 2 * math.pi / 60.0)[:, None]


def launch_v(speed: np.ndarray, elev: np.ndarray, azim: np.ndarray) -> np.ndarray:
    """Velocity from speed, elevation and azimuth (azimuth from +y towards +x)."""
    ce = np.cos(elev)
    return np.column_stack([speed * ce * np.sin(azim), speed * ce * np.cos(azim), speed * np.sin(elev)])


def truth_bounce(v_in: np.ndarray, w_in: np.ndarray, e: np.ndarray, mu: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide or grip with friction (SPEC 6.1; on purpose not the estimator's bounce law): (v_out, w_out, gripped)."""
    m = 1.0
    vz = v_in[:, 2]
    jn = m * (1 + e) * np.abs(vz)
    rc = np.array([0.0, 0.0, -R_BALL])
    slip = v_in.copy()
    slip[:, 2] = 0.0
    slip += np.cross(w_in, np.broadcast_to(rc, w_in.shape))
    slip[:, 2] = 0.0
    j_grip = -slip * m / (1.0 + 1.0 / ALPHA_I)
    jg = np.linalg.norm(j_grip, axis=1)
    lim = mu * jn
    grip = jg <= lim
    sn = np.linalg.norm(slip, axis=1)
    j_slide = -lim[:, None] * slip / np.maximum(sn, 1e-12)[:, None]
    J = np.where(grip[:, None], j_grip, j_slide)
    v_out = v_in + J / m
    v_out[:, 2] = -e * vz
    I = ALPHA_I * m * R_BALL ** 2
    w_out = w_in + np.cross(np.broadcast_to(rc, J.shape), J) / I
    return v_out, w_out, grip


# ---- shots and rallies ----------------------------------------------------------------------------------------------

@dataclass
class RallySpec:
    """What one rally's simulation starts from."""

    rng: np.random.Generator
    world: World
    cam: cm.Camera  # the true camera, only to test "lands outside the frame"
    server_end: str
    cd: float = 0.5
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    n_shots: int = 4
    last_kind: str = "not_returned"


def _kd(cd: float) -> float:
    return AIR_DENSITY * cd * TENNIS.area_m2 / (2.0 * TENNIS.mass_kg)


def draw_on_edges(rng: np.random.Generator, a: ct.Area) -> tuple[float, float]:
    """BARS.md 5: a point drawn evenly along the painted edges of the area (never its net edge), then moved evenly up
    to 0.10 m to either side of that edge."""
    edges = []
    for on, k in zip(a.painted, range(4)):
        if on:
            length = (a.y1 - a.y0) if k < 2 else (a.x1 - a.x0)
            edges.append((k, length))
    total = sum(L for _, L in edges)
    pick = rng.uniform(0, total)
    off = rng.uniform(-0.10, 0.10)
    for k, L in edges:
        if pick <= L:
            s = pick
            break
        pick -= L
    if k == 0:
        return a.x0 + off, a.y0 + s
    if k == 1:
        return a.x1 + off, a.y0 + s
    if k == 2:
        return a.x0 + s, a.y0 + off
    return a.x0 + s, a.y1 + off


def _out_of_frame_target(rng: np.random.Generator, end: str, cam: cm.Camera) -> tuple[float, float] | None:
    W, H = cam.width, cam.height
    for _ in range(40):
        if end == "far":
            x = float(rng.choice([-1, 1])) * rng.uniform(ct.XD + 0.5, ct.XD + 5.0)
            y = rng.uniform(0.3, 9.0)
        else:
            x = rng.uniform(-ct.XD - 4.0, ct.XD + 4.0)
            y = rng.uniform(ct.LENGTH_M + 1.0, ct.LENGTH_M + 9.0)
        X = np.array([[x, y, R_BALL]])
        uv = cam.project(X)[0]
        d = float(cam.ball_px(X)[0])
        if not np.all(np.isfinite(uv)) or uv[0] < -2 * d or uv[0] > W - 1 + 2 * d or uv[1] < -2 * d \
                or uv[1] > H - 1 + 2 * d:
            return x, y
    return None


def _draw_shot(sp: RallySpec, j: int, end: str, p_hit: np.ndarray) -> dict[str, Any]:
    """One shot's draws (target, speed, spin) for rally sp at shot index j hit from `end` at p_hit."""
    rng, w = sp.rng, sp.world
    is_serve = j == 0
    last = j == sp.n_shots - 1
    kind = sp.last_kind if last else "rally"
    mode = "land"
    if is_serve:
        speed = u(rng, w.serve_speed_mps)
        rpm, spin_kind = u(rng, w.serve_rpm), 1.0
        tilt = math.radians(rng.uniform(-w.serve_tilt_deg, w.serve_tilt_deg))
    else:
        speed = u(rng, w.speed_mps)
        if rng.random() < w.slice_share:
            rpm, spin_kind = u(rng, w.slice_rpm), -1.0
        else:
            rpm, spin_kind = u(rng, w.topspin_rpm), 1.0
        tilt = math.radians(rng.uniform(-w.tilt_deg, w.tilt_deg))
    area = ct.target_area(is_serve, end, float(p_hit[0]))
    near_line = False
    target: tuple[float, float]
    net_z = 0.0
    if kind == "net":
        mode = "net"
        tx = rng.uniform(-ct.XS + 0.3, ct.XS - 0.3)
        net_z = rng.uniform(0.25, float(ct.net_top(tx)) - 0.08)
        target = (tx, net_z)
    elif kind == "out_of_frame":
        got = _out_of_frame_target(rng, end, sp.cam)
        if got is None:
            kind = "not_returned"
        else:
            target = got
    if kind in ("rally", "not_returned"):
        if rng.random() < w.near_line_share:
            target, near_line = draw_on_edges(rng, area), True
        else:
            target = (rng.uniform(area.x0, area.x1), rng.uniform(area.y0, area.y1))
    e, mu, tc = u(rng, w.restitution), u(rng, w.friction), u(rng, w.contact_ms) / 1000.0
    return {"is_serve": is_serve, "last": last, "kind": kind, "mode": mode, "speed": speed, "rpm": rpm,
            "spin_kind": spin_kind, "tilt": tilt, "target": np.array(target, float), "net_z": net_z, "area": area,
            "near_line_drawn": near_line, "end": end, "e": e, "mu": mu, "tc": tc, "u_recv": float(rng.random())}


def _guess_elev(p0: np.ndarray, target: np.ndarray, speed: float, mode: str) -> float:
    if mode == "net":
        R = abs(ct.NET_Y_M - p0[1])
        dz = target[1] - p0[2]
    else:
        R = float(np.hypot(target[0] - p0[0], target[1] - p0[1]))
        dz = R_BALL - p0[2]
    v2 = speed * speed
    disc = v2 * v2 - G * (G * R * R + 2 * dz * v2)
    if disc < 0 or R < 1e-6:
        return 0.5
    return math.atan((v2 - math.sqrt(disc)) / (G * R)) + math.radians(1.5)


def shoot(shots: list[dict[str, Any]], p0: np.ndarray, kd: np.ndarray, wind: np.ndarray, w: World
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Launch angles that put each ball on its target with the truth flight: (elevation, azimuth, converged).
    land: touch-down (centre at r, falling) on the target (x, y); net: the net plane crossed at the target (x, z)."""
    N = len(shots)
    speed = np.array([s["speed"] for s in shots])
    rpm = np.array([s["rpm"] for s in shots])
    kind = np.array([s["spin_kind"] for s in shots])
    tilt = np.array([s["tilt"] for s in shots])
    tgt = np.array([s["target"] for s in shots])
    net = np.array([s["mode"] == "net" for s in shots])
    dirn = np.array([1.0 if s["end"] == "near" else -1.0 for s in shots])
    az = np.array([math.atan2(t[0] - p[0], (ct.NET_Y_M if n else t[1]) - p[1]) if not n else
                   math.atan2(t[0] - p[0], ct.NET_Y_M - p[1]) for t, p, n in zip(tgt, p0, net)])
    el = np.array([_guess_elev(p, t, s["speed"], s["mode"]) for p, t, s in zip(p0, tgt, shots)])
    ok = np.zeros(N, bool)
    alive = np.ones(N, bool)
    eps = 1e-3
    for _ in range(12):
        idx = np.flatnonzero(alive & ~ok)
        if not len(idx):
            break
        E = np.concatenate([el[idx], el[idx] + eps, el[idx]])
        A = np.concatenate([az[idx], az[idx], az[idx] + eps])
        S3 = np.tile(speed[idx], 3)
        v0 = launch_v(S3, E, A)
        w0 = spin_vector(v0, np.tile(rpm[idx], 3), np.tile(kind[idx], 3), np.tile(tilt[idx], 3))
        P0 = np.tile(p0[idx], (3, 1))
        is_net = np.tile(net[idx], 3)
        coord_net = np.tile(dirn[idx], 3)
        # run land rows and net rows with their own stop levels: y for net rows, z for land rows
        F = np.full((3 * len(idx), 2), np.nan)
        for want_net in (False, True):
            rows = np.flatnonzero(is_net == want_net)
            if not len(rows):
                continue
            if want_net:
                run = TruthRun(P0[rows], v0[rows], w0[rows], np.tile(kd[idx], 3)[rows],
                               np.tile(wind[idx], (3, 1))[rows],
                               w.lift_per_s, w.lift_max, w.spin_decay_s, SHOOT_H, 2.5, coord=1,
                               level=np.full(len(rows), ct.NET_Y_M), sign=coord_net[rows])
                _, pos, _, _ = run.crossing()
                F[rows] = pos[:, [0, 2]]
            else:
                run = TruthRun(P0[rows], v0[rows], w0[rows], np.tile(kd[idx], 3)[rows],
                               np.tile(wind[idx], (3, 1))[rows],
                               w.lift_per_s, w.lift_max, w.spin_decay_s, SHOOT_H, 3.0)
                _, pos, _, _ = run.crossing()
                F[rows] = pos[:, :2]
        n = len(idx)
        f0, fe, fa = F[:n], F[n:2 * n], F[2 * n:]
        T = tgt[idx]
        r0 = f0 - T
        bad = ~np.isfinite(r0).all(axis=1) | ~np.isfinite(fe).all(axis=1) | ~np.isfinite(fa).all(axis=1)
        done = np.isfinite(r0).all(axis=1) & (np.abs(r0).max(axis=1) < 0.001)
        ok[idx[done]] = True
        Jm = np.stack([(fe - f0) / eps, (fa - f0) / eps], axis=2)  # (n, 2, 2): d F / d (el, az)
        for q in np.flatnonzero(~done & ~bad):
            try:
                step = np.linalg.solve(Jm[q], -r0[q])
            except np.linalg.LinAlgError:
                alive[idx[q]] = False
                continue
            sc = min(1.0, 0.15 / max(np.abs(step).max(), 1e-12))
            el[idx[q]] += sc * step[0]
            az[idx[q]] += sc * step[1]
            if not (-0.6 < el[idx[q]] < 1.2):
                alive[idx[q]] = False
        for q in np.flatnonzero(bad & ~done):
            if not np.isfinite(r0[q]).all():  # never reached: lift it
                el[idx[q]] += 0.1
                if el[idx[q]] > 1.2:
                    alive[idx[q]] = False
            else:
                alive[idx[q]] = False
    return el, az, ok


@dataclass
class RallyTruth:
    """One rally's truth: the ball's path (knots, linear between them: 1 ms steps in flight, finer in a contact),
    its events and its shots. Times are seconds from the serve's hit; the session adds its own start."""

    knots_t: np.ndarray
    knots_p: np.ndarray
    events: list[dict[str, Any]]
    shots: list[dict[str, Any]]
    end_kind: str
    cd: float
    wind: np.ndarray

    @property
    def t_end(self) -> float:
        return float(self.knots_t[-1])

    def shifted(self, dt: float) -> "RallyTruth":
        ev = [{**e, "t": e["t"] + dt} for e in self.events]
        sh = [{**s, **{k: s[k] + dt for k in ("t_hit", "tb") if s.get(k) is not None}} for s in self.shots]
        return RallyTruth(self.knots_t + dt, self.knots_p, ev, sh, self.end_kind, self.cd, self.wind)

    def pos(self, t: np.ndarray) -> np.ndarray:
        """(n, 3) the ball at times t; NaN before the serve and after the rally's end."""
        t = np.asarray(t, float)
        out = np.column_stack([np.interp(t, self.knots_t, self.knots_p[:, k]) for k in range(3)])
        out[(t < self.knots_t[0]) | (t > self.knots_t[-1])] = np.nan
        return out


def _contact_knots(tb: float, B: np.ndarray, v_in: np.ndarray, v_out: np.ndarray, tc: float, n: int = 19
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The truth contact: horizontal velocity changes evenly from in to out; the centre dips below r as a half
    sine (depth |vz_in| tc / pi). Lift-off is at (bx, by, r) + (tc / 2)(h_in + h_out), tc after touch-down."""
    tau = np.linspace(0.0, tc, n)
    h_in, h_out = v_in[:2], v_out[:2]
    xy = B[:2][None, :] + h_in[None, :] * tau[:, None] + (h_out - h_in)[None, :] * (tau ** 2 / (2 * tc))[:, None]
    dip = abs(v_in[2]) * tc / math.pi
    z = R_BALL - dip * np.sin(math.pi * tau / tc)
    return tb + tau, np.column_stack([xy, z])


def _parabola(t0: float, p0: np.ndarray, v0: np.ndarray, dur: float, step: float = 0.005
              ) -> tuple[np.ndarray, np.ndarray]:
    tau = np.arange(step, dur + 1e-9, step)
    p = p0[None, :] + v0[None, :] * tau[:, None]
    p[:, 2] = np.maximum(p0[2] + v0[2] * tau - 0.5 * G * tau ** 2, R_BALL)
    return t0 + tau, p


CANDIDATES = 4  # shots drawn at once per rally; the first acceptable in draw order is kept (a sequential redraw)


def _finish_shots(good, ci, draws, el, az, p_hit, kd_all, wind_all, ends, w) -> dict[int, dict[str, Any]]:
    """The 1 ms truth for converged candidates, the net check, the bounce and the receiver's window: the candidates
    (by index) that pass, with what the commit needs."""
    gi = ci[good]
    dr_g = [draws[q] for q in good]
    v0 = launch_v(np.array([d["speed"] for d in dr_g]), el[good], az[good])
    w0 = spin_vector(v0, np.array([d["rpm"] for d in dr_g]), np.array([d["spin_kind"] for d in dr_g]),
                     np.array([d["tilt"] for d in dr_g]))
    is_net = np.array([d["mode"] == "net" for d in dr_g])
    passed: dict[int, dict[str, Any]] = {}
    for want_net in (False, True):
        rows = np.flatnonzero(is_net == want_net)
        if not len(rows):
            continue
        rr = gi[rows]
        if want_net:
            dirn = np.array([1.0 if ends[i] == "near" else -1.0 for i in rr])
            run = TruthRun(p_hit[rr], v0[rows], w0[rows], kd_all[rr], wind_all[rr], w.lift_per_s, w.lift_max,
                           w.spin_decay_s, TRUTH_H, 2.5, coord=1, level=np.full(len(rr), ct.NET_Y_M), sign=dirn)
        else:
            run = TruthRun(p_hit[rr], v0[rows], w0[rows], kd_all[rr], wind_all[rr], w.lift_per_s, w.lift_max,
                           w.spin_decay_s, TRUTH_H, 3.0)
        tcross, pos, vel, kstep = run.crossing()
        out_rows = []
        for q, i in enumerate(rr):
            d = dr_g[rows[q]]
            cand = int(good[rows[q]])
            if not np.isfinite(tcross[q]):
                continue
            seg = {"draw": d, "q": q, "i": i, "tcross": float(tcross[q]), "pos": pos[q], "vel": vel[q],
                   "k": int(kstep[q]), "run": run, "cand": cand}
            if want_net:
                passed[cand] = seg
                continue
            yy = run.P[: kstep[q] + 2, q, 1] - ct.NET_Y_M  # net clearance: the ball's bottom above the tape
            sgn = 1.0 if ends[i] == "near" else -1.0
            cr = np.flatnonzero((sgn * yy[:-1] < 0) & (sgn * yy[1:] >= 0))
            if not len(cr):
                continue
            c0 = cr[0]
            fr = -yy[c0] / (yy[c0 + 1] - yy[c0])
            pz = run.P[c0, q] + fr * (run.P[c0 + 1, q] - run.P[c0, q])
            if pz[2] - R_BALL <= float(ct.net_top(pz[0])):
                continue
            w_in = (w0[rows][q] * math.exp(-tcross[q] / w.spin_decay_s))[None, :]
            vo, wo, grip = truth_bounce(vel[q:q + 1], w_in, np.array([d["e"]]), np.array([d["mu"]]))
            seg.update(e=d["e"], mu=d["mu"], tc=d["tc"], v_out=vo[0], w_out=wo[0], grip=bool(grip[0]))
            out_rows.append(seg)
        if not out_rows:
            continue
        B = np.array([s_["pos"] for s_ in out_rows])
        B[:, 2] = R_BALL
        vin = np.array([s_["vel"] for s_ in out_rows])
        vout = np.array([s_["v_out"] for s_ in out_rows])
        tcs = np.array([s_["tc"] for s_ in out_rows])
        lo = B.copy()
        lo[:, :2] += 0.5 * tcs[:, None] * (vin[:, :2] + vout[:, :2])
        ii = np.array([s_["i"] for s_ in out_rows])
        long_ = any(s_["draw"]["kind"] != "rally" for s_ in out_rows)
        orun = TruthRun(lo, vout, np.array([s_["w_out"] for s_ in out_rows]), kd_all[ii], wind_all[ii],
                        w.lift_per_s, w.lift_max, w.spin_decay_s, TRUTH_H, 1.8 if long_ else 0.62)
        t2, p2, v2, k2 = orun.crossing()
        for q2, s_ in enumerate(out_rows):
            d = s_["draw"]
            s_.update(orun=orun, q2=q2, t2=float(t2[q2]), p2=p2[q2], v2=v2[q2], k2=int(k2[q2]), B=B[q2])
            if d["kind"] == "rally":
                lim2 = t2[q2] if np.isfinite(t2[q2]) else orun.n * TRUTH_H
                tt = np.arange(0.25, 0.6 + 1e-9, 0.001) - s_["tc"]
                tt = tt[(tt > 0) & (tt < lim2 - 0.03) & (tt < orun.n * TRUTH_H - 0.002)]
                if not len(tt):
                    continue
                kk = np.clip(np.round(tt / TRUTH_H).astype(int), 0, orun.n)
                z = orun.P[kk, q2, 2]
                okz = (z >= 0.3) & (z <= 2.6)
                if not okz.any():
                    continue
                feas = tt[okz]
                s_["t_recv"] = float(feas[min(int(d["u_recv"] * len(feas)), len(feas) - 1)])
            passed[s_["cand"]] = s_
    return passed


def simulate(specs: list[RallySpec]) -> list[RallyTruth]:
    """All rallies of the specs at once, shot by shot (batched over rallies; each rally has its own generator, so a
    rally does not depend on the others in the batch)."""
    N = len(specs)
    if not N:
        return []
    w = specs[0].world
    kd_all = np.array([_kd(s.cd) for s in specs])
    wind_all = np.array([s.wind for s in specs], float)
    t_hit = np.zeros(N)
    p_hit = np.zeros((N, 3))
    ends = [s.server_end for s in specs]
    for i, s in enumerate(specs):
        side = s.rng.choice([-1.0, 1.0])
        y = -s.rng.uniform(0.1, 0.5) if s.server_end == "near" else ct.LENGTH_M + s.rng.uniform(0.1, 0.5)
        p_hit[i] = [side * s.rng.uniform(0.3, 2.0), y, s.rng.uniform(2.5, 2.9)]
    seg_t: list[list[np.ndarray]] = [[np.array([0.0])] for _ in range(N)]
    seg_p: list[list[np.ndarray]] = [[p_hit[i:i + 1].copy()] for i in range(N)]
    events: list[list[dict[str, Any]]] = [[] for _ in range(N)]
    shots: list[list[dict[str, Any]]] = [[] for _ in range(N)]
    end_kind = ["" for _ in range(N)]
    active = np.ones(N, bool)
    j = 0
    while active.any():
        todo = np.flatnonzero(active)
        accepted: dict[int, dict[str, Any]] = {}
        for attempt in range(20):
            pend = [i for i in todo if i not in accepted]
            if not pend:
                break
            K = CANDIDATES
            cand_i = [i for i in pend for _ in range(K)]
            draws = [_draw_shot(specs[i], j, ends[i], p_hit[i]) for i in cand_i]
            if attempt >= 10:  # a long run of refusals: soften the speed draw, never the target rules
                for dr in draws:
                    dr["speed"] *= 0.85
            ci = np.array(cand_i)
            el, az, ok = shoot(draws, p_hit[ci], kd_all[ci], wind_all[ci], w)
            good = np.flatnonzero(ok)
            passed: dict[int, dict[str, Any]] = {}
            if len(good):
                passed = _finish_shots(good, ci, draws, el, az, p_hit, kd_all, wind_all, ends, w)
            for q in range(len(cand_i)):  # each rally takes its first acceptable candidate, in draw order
                i = cand_i[q]
                if i not in accepted and q in passed:
                    accepted[i] = passed[q]
        # commit the shot
        for i in todo:
            if i not in accepted:  # no acceptable shot at all: the rally ends here with the ball gone
                end_kind[i] = end_kind[i] or "ended"
                active[i] = False
                continue
            s_ = accepted[i]
            d = s_["draw"]
            run, q = s_["run"], s_["q"]
            th = t_hit[i]
            k = s_["k"]
            events[i].append({"kind": "hit", "t": th, "p": p_hit[i].copy(), "end": ends[i], "shot": j,
                              "is_serve": d["is_serve"]})
            seg_t[i].append(th + np.arange(1, k + 1) * TRUTH_H)
            seg_p[i].append(run.P[1:k + 1, q])
            tb = th + s_["tcross"]
            rec = {"shot": j, "is_serve": d["is_serve"], "end": ends[i], "t_hit": th, "p_hit": p_hit[i].copy(),
                   "area": d["area"].name, "target": d["target"], "near_line_drawn": d["near_line_drawn"],
                   "kind": d["kind"], "tb": None, "B": None}
            if d["mode"] == "net":
                pn = s_["pos"]
                seg_t[i].append(np.array([tb]))
                seg_p[i].append(pn[None, :])
                events[i].append({"kind": "net", "t": tb, "p": pn, "shot": j})
                rec["net"] = True
                shots[i].append(rec)
                end_kind[i] = "net"
                active[i] = False
                continue
            B = s_["B"]
            seg_t[i].append(np.array([tb]))
            seg_p[i].append(B[None, :])
            ct_t, ct_p = _contact_knots(tb, B, s_["vel"], s_["v_out"], s_["tc"])
            seg_t[i].append(ct_t[1:])
            seg_p[i].append(ct_p[1:])
            events[i].append({"kind": "bounce", "t": tb, "p": B.copy(), "v_in": s_["vel"].copy(),
                              "v_out": s_["v_out"].copy(), "tc": s_["tc"], "e": s_["e"], "mu": s_["mu"],
                              "first": True, "shot": j})
            rec.update(tb=tb, B=B.copy())
            shots[i].append(rec)
            orun, q2 = s_["orun"], s_["q2"]
            t_lift = tb + s_["tc"]
            if d["kind"] == "rally":
                tr = s_["t_recv"]
                k_end = int(math.floor(tr / TRUTH_H))
                seg_t[i].append(t_lift + np.arange(1, k_end + 1) * TRUTH_H)
                seg_p[i].append(orun.P[1:k_end + 1, q2])
                ph, _ = orun.at(q2, tr)
                t_hit[i] = t_lift + tr
                p_hit[i] = ph
                seg_t[i].append(np.array([t_hit[i]]))
                seg_p[i].append(ph[None, :])
                ends[i] = "far" if ends[i] == "near" else "near"
                continue
            # the last shot lands: out of frame, or not returned (two bounces)
            if np.isfinite(s_["t2"]):
                k2 = s_["k2"]
                seg_t[i].append(t_lift + np.arange(1, k2 + 1) * TRUTH_H)
                seg_p[i].append(orun.P[1:k2 + 1, q2])
                tb2 = t_lift + s_["t2"]
                B2 = s_["p2"].copy()
                B2[2] = R_BALL
                seg_t[i].append(np.array([tb2]))
                seg_p[i].append(B2[None, :])
                vo2 = s_["v2"].copy()
                vo2[:2] *= 0.7
                vo2[2] = -0.75 * vo2[2]
                events[i].append({"kind": "bounce", "t": tb2, "p": B2, "v_in": s_["v2"].copy(), "v_out": vo2,
                                  "tc": s_["tc"], "first": False, "shot": j})
                pt, pp = _parabola(tb2, B2, vo2, 0.3)
                seg_t[i].append(pt)
                seg_p[i].append(pp)
            else:
                seg_t[i].append(t_lift + np.arange(1, orun.n + 1) * TRUTH_H)
                seg_p[i].append(orun.P[1:, q2])
            end_kind[i] = d["kind"]
            active[i] = False
        j += 1
    out = []
    for i in range(N):
        t = np.concatenate(seg_t[i])
        p = np.concatenate(seg_p[i])
        keep = np.concatenate([[True], np.diff(t) > 1e-9])
        out.append(RallyTruth(t[keep], p[keep], events[i], shots[i], end_kind[i], specs[i].cd,
                              np.asarray(specs[i].wind, float)))
    return out


# ---- sessions: camera, clicks, players, the list world, sound, watch ---------------------------------------------

OTHER_COURTS = ((-18.3, 0.0), (18.3, 0.0), (0.0, 36.6))  # court origins beside and beyond (ASSUMED layout)


@dataclass
class Inputs:
    """All the estimator may read from one MOCK session. Holds no truth (a test checks)."""

    name: str
    world: str
    size: tuple[int, int]
    rec_fps: float  # the recorded frame rate
    stamps: np.ndarray  # each seen frame's time stamp on the phone's audio clock (FrameClock's t)
    frame_no: np.ndarray  # its frame number in the recording
    cand: dict[str, np.ndarray]  # f (seen frame index), u, v, strength, area, length, angle
    boxes: dict[str, np.ndarray]  # f, u0, v0, u1, v1: player boxes as the detector reports them
    clicks: cm.Clicks
    hfov_deg: float
    temp_c: float | None  # what the estimator is told (None: nothing)
    onsets: dict[str, np.ndarray]  # t, unc, level (acoustic.onsets' fields)
    watch: Any  # wrist.load.Recording or None
    sync: dict[str, Any] | None  # the session's clock fit, as sync.json holds it
    label: str = "MOCK"


@dataclass
class Scene:
    """What the renderer needs to draw a window: the planted picture's numbers."""

    contrast: float
    noise_sd: float
    mesh_factor: float
    line_factor: float
    exposure_s: float
    t_ro: float
    d_clip: float
    shift: np.ndarray
    players: dict[str, tuple[np.ndarray, np.ndarray]]  # end: (times, (n, 2) centres)
    player_w: float
    player_h: float


@dataclass
class Truth:
    cam: cm.Camera
    scene: Scene
    temp_c: float
    c_sound: float
    mic: np.ndarray
    rallies: list[RallyTruth]
    bounces: list[dict[str, Any]]  # every first bounce, with its flags
    hits: list[dict[str, Any]]
    wearer: str
    ball_frames: dict[str, np.ndarray]  # per seen frame: true exposure-mean centroid, found, cand index, ...
    watch_window: tuple[float, float] | None
    clip_s: float


def draw_camera(rng: np.random.Generator, w: World) -> tuple[cm.Camera, float]:
    """BARS.md 5's draw rule: aimed at the centre line 11 to 16 m up, rolled by at most 1 deg, redrawn until both ends
    of the far baseline (doubles) and of the near service line are at least 40 px inside the frame."""
    W, H = w.size
    for _ in range(200):
        C = np.array([rng.uniform(-w.cam_off_m, w.cam_off_m), -u(rng, w.cam_back_m), u(rng, w.cam_height_m)])
        aim = np.array([0.0, rng.uniform(11.0, 16.0), 0.0])
        R = cm.look_at(C, aim, rng.uniform(-1.0, 1.0))
        hfov = w.hfov_deg + rng.uniform(-w.hfov_within_deg, w.hfov_within_deg)
        k1 = 0.0
        if w.distortion_px[1] > 0:
            k1 = float(rng.choice([-1.0, 1.0])) * u(rng, w.distortion_px)
        cam = cm.Camera(R, C, cm.focal_from_hfov(W, hfov), W, H, k1)
        pts = np.array([[-ct.XD, ct.LENGTH_M, 0], [ct.XD, ct.LENGTH_M, 0], [-ct.XS, ct.Y_NEAR_SERVICE, 0],
                        [ct.XS, ct.Y_NEAR_SERVICE, 0]], float)
        uv = cam.project(pts)
        if np.all(np.isfinite(uv)) and (uv[:, 0] >= 40).all() and (uv[:, 0] <= W - 1 - 40).all() and \
                (uv[:, 1] >= 40).all() and (uv[:, 1] <= H - 1 - 40).all():
            return cam, hfov
    raise RallyError("no camera met the draw rule in 200 draws")


def draw_clicks(rng: np.random.Generator, cam: cm.Camera, w: World) -> cm.Clicks:
    """Named points in frame (and the 12 design line clicks in the verdict world), each with the session's click SD."""
    sd = u(rng, w.click_sd_px)
    exact = cm.exact_clicks(cam, w.line_clicks, margin_px=2.0)
    pts = {n: q + rng.normal(0, sd, 2) for n, q in exact.points.items()}
    lines = {n: [q + rng.normal(0, sd, 2) for q in qs] for n, qs in exact.lines.items()}
    return cm.Clicks(points=pts, lines=lines, size=(cam.width, cam.height), source="MOCK synthetic clicks",
                     clicked_by="synthetic", clip="mock", frame=0)


def _player_track(hits: list[dict[str, Any]], end: str, rng: np.random.Generator, t0: float, t1: float
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The player's box centre over time: 0.7 m beside each of their contact points, walking between them."""
    own = [h for h in hits if h["end"] == end]
    if not own:
        y = 1.0 if end == "near" else ct.LENGTH_M - 1.0
        return np.array([t0, t1]), np.array([[0.0, y], [0.0, y]])
    ts, xy = [], []
    for h in own:
        fore = rng.random() < 0.75
        side = (1.0 if end == "far" else -1.0) * (1.0 if fore else -1.0)  # right-handed: the ball on the right
        ts.append(h["t"])
        xy.append([h["p"][0] + side * PLAYER_BESIDE_M, h["p"][1]])
    ts = [t0] + ts + [t1]
    xy = [xy[0]] + xy + [xy[-1]]
    return np.array(ts), np.array(xy)


def box_corners(centre: np.ndarray, w_m: float, h_m: float) -> np.ndarray:
    """(8, 3) the corners of a player's box standing at centre (x, y)."""
    x, y = centre
    dx, dy = w_m / 2, PLAYER_DEPTH_M / 2
    return np.array([[x + sx * dx, y + sy * dy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, h_m)])


def box_image(cam: cm.Camera, centre: np.ndarray, w_m: float, h_m: float) -> tuple[np.ndarray, float] | None:
    """((u0, v0, u1, v1), nearest depth) of the box's image, or None behind the lens."""
    X = box_corners(centre, w_m, h_m)
    uv = cam.project(X)
    if not np.all(np.isfinite(uv)):
        return None
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()]), float(cam.depth(X).min())


def players_at(scene: Scene, t: float) -> dict[str, np.ndarray]:
    return {e: np.array([np.interp(t, ts, xy[:, 0]), np.interp(t, ts, xy[:, 1])])
            for e, (ts, xy) in scene.players.items()}


def net_view(C: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For balls X (n, 3) seen from C: (beyond the net, where the ray meets the net plane (n, 3), the ball's radius
    there, whether that point is between the posts)."""
    beyond = X[:, 1] > ct.NET_Y_M
    s = (ct.NET_Y_M - C[1]) / np.where(np.abs(X[:, 1] - C[1]) < 1e-9, 1e-9, X[:, 1] - C[1])
    Np = C + s[:, None] * (X - C)
    rr = R_BALL * s
    return beyond, Np, rr, np.abs(Np[:, 0]) <= ct.POST_X_M


def boxes_over_time(cam: cm.Camera, scene: Scene, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For times t (n,): every player's box image (n, P, 4) as (u0, v0, u1, v1) and its nearest depth (n, P);
    NaN behind the lens."""
    ends = list(scene.players)
    rects = np.full((len(t), len(ends), 4), np.nan)
    depth = np.full((len(t), len(ends)), np.nan)
    dx, dy = scene.player_w / 2, PLAYER_DEPTH_M / 2
    off = np.array([[sx * dx, sy * dy, z] for sx in (-1, 1) for sy in (-1, 1) for z in (0.0, scene.player_h)])
    for k, e in enumerate(ends):
        ts, xy = scene.players[e]
        c = np.column_stack([np.interp(t, ts, xy[:, 0]), np.interp(t, ts, xy[:, 1]), np.zeros(len(t))])
        X = (c[:, None, :] + off[None, :, :]).reshape(-1, 3)
        uv = cam.project(X).reshape(len(t), 8, 2)
        dz = cam.depth(X).reshape(len(t), 8)
        okk = np.isfinite(uv).all(axis=(1, 2))
        rects[okk, k] = np.column_stack([uv[okk, :, 0].min(1), uv[okk, :, 1].min(1), uv[okk, :, 0].max(1),
                                         uv[okk, :, 1].max(1)])
        depth[okk, k] = dz[okk].min(1)
    return rects, depth


def occlusion(cam: cm.Camera, X: np.ndarray, uv: np.ndarray, d: np.ndarray, rects: np.ndarray, rdepth: np.ndarray
              ) -> dict[str, np.ndarray]:
    """Per ball sample: hidden (behind a box, the tape or a post), in front of a box (its image grown by one ball),
    through the mesh, over a painted line. rects, rdepth: the boxes at each sample's time (boxes_over_time)."""
    C = cam.C
    depth = cam.depth(X)
    r = (d / 2)[:, None]
    uu, vv = uv[:, 0:1], uv[:, 1:2]
    with np.errstate(invalid="ignore"):
        over = (uu + r >= rects[..., 0]) & (uu - r <= rects[..., 2]) & (vv + r >= rects[..., 1]) & \
            (vv - r <= rects[..., 3])
        g = d[:, None]
        near = (uu + r >= rects[..., 0] - g) & (uu - r <= rects[..., 2] + g) & (vv + r >= rects[..., 1] - g) & \
            (vv - r <= rects[..., 3] + g)
        behind = depth[:, None] > rdepth
    hidden = (over & behind).any(axis=1)
    front = (near & ~behind).any(axis=1)
    beyond, Np, rr, inside = net_view(C, X)
    top = ct.net_top(Np[:, 0])
    tape = beyond & inside & (Np[:, 2] + rr >= top - ct.TAPE_DEPTH_M) & (Np[:, 2] - rr <= top)
    mesh = beyond & inside & (Np[:, 2] + rr < top - ct.TAPE_DEPTH_M)
    post = beyond & (np.minimum(np.abs(Np[:, 0] - ct.POST_X_M), np.abs(Np[:, 0] + ct.POST_X_M)) <= 0.04 + rr) & \
        (Np[:, 2] - rr <= ct.NET_HEIGHT_POST_M)
    hidden = hidden | tape | post
    down = X[:, 2] < C[2] - 1e-6
    sg = np.where(down, (0.0 - C[2]) / np.where(down, X[:, 2] - C[2], -1.0), np.nan)
    Gp = C + sg[:, None] * (X - C)
    foot = R_BALL * np.where(down, sg, 0.0)
    line = np.zeros(len(X), bool)
    with np.errstate(invalid="ignore"):
        for x0, x1, y0, y1 in ct.PAINT:
            line |= down & (Gp[:, 0] >= x0 - foot) & (Gp[:, 0] <= x1 + foot) & (Gp[:, 1] >= y0 - foot) & \
                (Gp[:, 1] <= y1 + foot)
    return {"hidden": hidden, "front": front & ~hidden, "mesh": mesh & ~hidden, "line": line}


def law(d: np.ndarray, snr: np.ndarray, streak: np.ndarray, L: dict[str, float] | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
    """The list world's laws (SPEC 6.2): (find chance, centroid SD px)."""
    L = LIST_LAW if L is None else L
    p = np.clip(L["b0"] + L["b1"] * np.log(np.maximum(snr * d, 1e-6)), 0.0, L["b2"])
    sig = L["a0"] + L["a1"] / np.maximum(d, 0.5) + L["a2"] * streak
    return p, sig


def ball_samples(cam: cm.Camera, rally: RallyTruth, stamps: np.ndarray, scene: Scene, H: int
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each stamp: (row time, exposure-mean centroid (n, 2), the ball at the row time (n, 3), streak length px,
    the 9 sub-pixels (n, 9, 2)). The row time is stamp + d_clip + T_ro (v / H - 1/2), solved for the ball's row."""
    tr = stamps + scene.d_clip
    for _ in range(3):
        X = rally.pos(tr)
        uv = cam.project(X)
        vv = np.where(np.isfinite(uv[:, 1]), uv[:, 1], H / 2)
        tr = stamps + scene.d_clip + scene.t_ro * (vv / H - 0.5)
    sub = tr[:, None] + scene.exposure_s * (np.arange(9) / 8.0 - 0.5)[None, :]
    Xs = rally.pos(sub.ravel())
    uvs = cam.project(Xs).reshape(len(stamps), 9, 2)
    cen = uvs.mean(axis=1)
    streak = np.hypot(*(uvs[:, -1] - uvs[:, 0]).T)
    return tr, cen, rally.pos(tr), streak, uvs


def _other_ball_path(rng: np.random.Generator, origin: tuple[float, float], t_end: float
                     ) -> tuple[np.ndarray, np.ndarray]:
    """A ball in play on another court: drag-free flights between its baselines, rallies of 5 to 12 s with breaks."""
    ox, oy = origin
    ts, ps = [], []
    t = rng.uniform(0.0, 3.0)
    while t < t_end:
        rally_end = t + rng.uniform(5.0, 12.0)
        end = rng.choice([0, 1])
        p = np.array([ox + rng.uniform(-3, 3), oy + (rng.uniform(-1, 0.5) if end == 0 else rng.uniform(23.2, 24.8)),
                      1.0])
        while t < min(rally_end, t_end):
            ty = oy + (rng.uniform(13.5, 22.5) if end == 0 else rng.uniform(1.3, 10.4))
            tx = ox + rng.uniform(-4.0, 4.0)
            vh = rng.uniform(14.0, 26.0)
            dist = math.hypot(tx - p[0], ty - p[1])
            T = dist / vh
            vz = (R_BALL - p[2] + 0.5 * G * T * T) / T
            vx, vy = (tx - p[0]) / T, (ty - p[1]) / T
            tau = np.arange(0.0, T, 0.004)
            ts.append(t + tau)
            ps.append(np.column_stack([p[0] + vx * tau, p[1] + vy * tau, p[2] + vz * tau - 0.5 * G * tau ** 2]))
            vz2 = 0.75 * (G * T - vz)
            T2 = rng.uniform(0.3, 0.55)
            tau2 = np.arange(0.0, T2, 0.004)
            bx, by = tx, ty
            ts.append(t + T + tau2)
            ps.append(np.column_stack([bx + 0.65 * vx * tau2, by + 0.65 * vy * tau2,
                                       R_BALL + vz2 * tau2 - 0.5 * G * tau2 ** 2]))
            p = np.array([bx + 0.65 * vx * T2, by + 0.65 * vy * T2, R_BALL + vz2 * T2 - 0.5 * G * T2 ** 2])
            p[2] = max(p[2], 0.3)
            t = t + T + T2
            end = 1 - end
        t = rally_end + rng.uniform(2.0, 6.0)
    if not ts:
        return np.zeros(0), np.zeros((0, 3))
    return np.concatenate(ts), np.concatenate(ps)


WATCH_G = 9.80665  # the watch code's g (wrist.impact.G, typed here: wrist.impact is not an allowed import)


def _watch_recording(rng: np.random.Generator, w: World, wearer_hits: list[float], claps: list[float],
                     swings: list[float], clip_s: float) -> Any:
    """A 100 Hz MOCK watch (watch clock): a knock at each of the wearer's contacts (sync.synth's knock shape), still
    knocks at the claps, swings with no ball, the planted offset and drift."""
    from sync.synth import knock
    from wrist.load import Recording

    GW = WATCH_G

    slope = 1.0 + w.watch_drift_ppm * 1e-6
    to_w = lambda t: w.watch_offset_s + slope * np.asarray(t, float)  # noqa: E731
    t = np.arange(to_w(0.0) - 1.0, to_w(clip_s) + 1.0, 0.01)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = GW
    gyro = np.zeros((t.size, 3))
    for tw in to_w(wearer_hits):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc += (8.0 * GW) * knock(t, float(tw), 0.015, 0.015)[:, None] * d
    for tw in to_w(wearer_hits) if len(wearer_hits) else []:
        turn = np.exp(-0.5 * ((t - tw) / 0.08) ** 2)
        acc[:, 1] -= 3.0 * GW * np.exp(-0.5 * ((t - tw) / 0.12) ** 2)
        gyro[:, 2] += np.radians(900.0) * turn
    for tw in to_w(swings) if len(swings) else []:
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc += (3.0 * GW) * knock(t, float(tw), 0.015, 0.015)[:, None] * d  # the follow-through's jolt, no ball
        turn = np.exp(-0.5 * ((t - tw) / 0.08) ** 2)
        acc[:, 1] -= 3.0 * GW * np.exp(-0.5 * ((t - tw) / 0.12) ** 2)
        gyro[:, 2] += np.radians(900.0) * turn
    tie = w.watch_tie_extra_sd_ms / 1000.0
    for tw in to_w(claps):
        tw = float(tw) + (rng.normal(0, tie) if tie else 0.0)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc += (4.0 * GW) * knock(t, tw, 0.015, 0.015)[:, None] * d
        gyro[:, 0] += np.radians(60.0) * np.exp(-0.5 * ((t - tw) / 0.08) ** 2)
    acc += rng.normal(0, 0.02 * GW, acc.shape)
    gyro += rng.normal(0, np.radians(2.0), gyro.shape)
    return Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=100.0, orientation="none", mock=True,
                     source="synthetic watch (MOCK)", device="watch")


def _clock_fit(rec: Any, clap_onsets: np.ndarray, w: World) -> dict[str, Any] | None:
    """The session's clock fit, made by the real sync code from the claps (as sync.run would write sync.json)."""
    from sync.clocks import SyncFitError, fit_clocks
    from sync.watch import watch_events

    still = [e.t for e in watch_events(rec, kinds=("still",))]
    phone = np.asarray(clap_onsets, float) - CLAP_DISTANCE_M / 343.0
    try:
        res = fit_clocks(phone, still, guess=w.watch_offset_s, window=3.0)
    except SyncFitError:
        return None
    f = res["fit"]
    return {"label": MOCK_LABEL, "source": "sync.clocks.fit_clocks on the planted claps (MOCK)", "pairs": res["pairs"],
            "drift_fitted": bool(f.drift_fitted), "drift_ppm": float(f.drift_ppm), "offset_s": float(f.offset_s),
            "rms_ms": float(res["rms_ms"]), "t_mid_s": float(f.x_mean)}


MOCK_LABEL = "MOCK"


def make_sessions(w: World, seeds: list[np.random.SeedSequence], names: list[str] | None = None
                  ) -> list[tuple[Inputs, Truth]]:
    """MOCK sessions of world w, one per seed: 2 rallies each, all rallies simulated together."""
    W, H = w.size
    pre = []
    specs: list[RallySpec] = []
    for si, seed in enumerate(seeds):
        kids = seed.spawn(4)
        rng = np.random.default_rng(kids[0])
        cam, hfov_true = draw_camera(rng, w)
        clicks = draw_clicks(rng, cam, w)
        scene_nums = {"exposure_s": u(rng, w.exposure_ms) / 1000.0, "t_ro": u(rng, w.rolling_ms) / 1000.0,
                      "d_clip": u(rng, w.offset_ms) / 1000.0, "shift": rng.normal(0, w.shift_sd_px, 2),
                      "contrast": u(rng, w.contrast), "noise_sd": u(rng, w.noise_sd)}
        temp = u(rng, w.air_temp_c)
        told = None if w.temp_told_within_c is None else temp + rng.uniform(-w.temp_told_within_c,
                                                                            w.temp_told_within_c)
        wearer = "near" if rng.random() < w.wearer_near_share else "far"
        n_other = int(rng.integers(w.other_balls[0], w.other_balls[1] + 1))
        rr = []
        for k in range(2):
            r_rng = np.random.default_rng(kids[1 + k])
            ws = u(r_rng, w.wind_mps)
            wd = r_rng.uniform(0, 2 * math.pi)
            sp = RallySpec(rng=r_rng, world=w, cam=cam, server_end=str(r_rng.choice(["near", "far"])),
                           cd=u(r_rng, w.cd), wind=(ws * math.cos(wd), ws * math.sin(wd), 0.0),
                           n_shots=1 + int(r_rng.integers(w.more_shots[0], w.more_shots[1] + 1)),
                           last_kind=str(r_rng.choice(["net", "out_of_frame", "not_returned"], p=[0.3, 0.2, 0.5])))
            rr.append(len(specs))
            specs.append(sp)
        pre.append({"rng": rng, "cam": cam, "hfov_true": hfov_true, "clicks": clicks, "scene": scene_nums,
                    "temp": temp, "told": told, "wearer": wearer, "n_other": n_other, "rallies": rr,
                    "extra": np.random.default_rng(kids[3])})
    truths = simulate(specs)
    out = []
    for si, p in enumerate(pre):
        name = names[si] if names else f"{w.name}-{si:03d}"
        out.append(_assemble(w, p, [truths[k] for k in p["rallies"]], [specs[k] for k in p["rallies"]], name))
    return out


def _assemble(w: World, p: dict[str, Any], rallies0: list[RallyTruth], specs: list[RallySpec], name: str
              ) -> tuple[Inputs, Truth]:
    rng, ex = p["rng"], p["extra"]
    cam = p["cam"]
    W, H = w.size
    # the timeline: claps, rally 1, a gap of more than 2.5 s, rally 2, claps
    claps1 = 1.0 + 0.4 * np.arange(w.claps_per_group) + rng.uniform(0, 0.05, w.claps_per_group)
    t1 = 4.5 + rng.uniform(0.0, 1.0)
    r1 = rallies0[0].shifted(t1)
    t2 = r1.t_end + rng.uniform(4.0, 6.0)
    r2 = rallies0[1].shifted(t2)
    rallies = [r1, r2]
    c2 = r2.t_end + 2.0
    claps2 = c2 + 0.4 * np.arange(w.claps_per_group) + rng.uniform(0, 0.05, w.claps_per_group)
    claps = np.concatenate([claps1, claps2]) if w.clap_groups >= 2 else claps1
    clip_s = float(claps2[-1] + 1.5)
    k = np.arange(0, int(clip_s * w.render_fps) + 1)
    seen_k = k[(k - w.seen_phase) % w.seen_every == 0]
    stamps = CLIP_START_S + seen_k / w.render_fps
    hits = [e for r in rallies for e in r.events if e["kind"] == "hit"]
    sc = p["scene"]
    players = {e: _player_track(hits, e, rng, 0.0, clip_s) for e in ("near", "far")}
    scene = Scene(contrast=sc["contrast"], noise_sd=sc["noise_sd"], mesh_factor=w.mesh_factor,
                  line_factor=w.line_factor, exposure_s=sc["exposure_s"], t_ro=sc["t_ro"], d_clip=sc["d_clip"],
                  shift=sc["shift"], players=players, player_w=w.player_w_m, player_h=w.player_h_m)
    F = len(stamps)
    rects, rdepth = boxes_over_time(cam, scene, stamps + scene.d_clip)
    # the ball, frame by frame
    bf = {k_: np.full(F, np.nan) for k_ in ("u", "v", "u_obs", "v_obs", "d", "p", "sig", "streak", "tr", "x", "y",
                                             "z")}
    bf.update(found=np.zeros(F, bool), rally=np.full(F, -1), hidden=np.zeros(F, bool), front=np.zeros(F, bool),
              mesh=np.zeros(F, bool), line=np.zeros(F, bool), cand=np.full(F, -1))
    for ri, r in enumerate(rallies):
        idx = np.flatnonzero((stamps >= r.knots_t[0] - 0.05) & (stamps <= r.t_end + 0.05))
        if not len(idx):
            continue
        tr, cen, X, streak, _ = ball_samples(cam, r, stamps[idx], scene, H)
        ok = np.isfinite(X).all(axis=1) & np.isfinite(cen).all(axis=1)
        idx, tr, cen, X, streak = idx[ok], tr[ok], cen[ok], X[ok], streak[ok]
        d = cam.ball_px(X)
        occ = occlusion(cam, X, cen, d, rects[idx], rdepth[idx])
        inside = (cen[:, 0] >= d / 2) & (cen[:, 0] <= W - 1 - d / 2) & (cen[:, 1] >= d / 2) & \
            (cen[:, 1] <= H - 1 - d / 2)
        fac = np.where(occ["mesh"], w.mesh_factor, 1.0) * np.where(occ["line"], w.line_factor, 1.0)
        snr = scene.contrast * fac / scene.noise_sd
        pd, sig = law(d, snr, streak)
        planted = pd * inside * ~occ["hidden"] * np.where(occ["front"], 1.0 - w.lost_in_front, 1.0)
        found = inside & ~occ["hidden"] & (ex.random(len(idx)) < pd)
        lost = occ["front"] & (ex.random(len(idx)) < w.lost_in_front)
        found &= ~lost
        obs = cen + scene.shift + ex.normal(0, 1, (len(idx), 2)) * sig[:, None]
        bf["u"][idx], bf["v"][idx] = cen[:, 0], cen[:, 1]
        bf["u_obs"][idx], bf["v_obs"][idx] = obs[:, 0], obs[:, 1]
        bf["d"][idx], bf["p"][idx], bf["sig"][idx], bf["streak"][idx], bf["tr"][idx] = d, planted, sig, streak, tr
        bf["x"][idx], bf["y"][idx], bf["z"][idx] = X[:, 0], X[:, 1], X[:, 2]
        bf["found"][idx], bf["rally"][idx] = found, ri
        for kk in ("hidden", "front", "mesh", "line"):
            bf[kk][idx] = occ[kk]
    # candidates: the ball, clutter, other courts' balls, rackets and hands near a hit
    rows: list[tuple] = []  # (f, u, v, strength, area, length, angle, is_ball)
    for f in np.flatnonzero(bf["found"]):
        d, st = bf["d"][f], bf["streak"][f]
        strength = scene.contrast / scene.noise_sd * min(d, 8.0) / 4.0
        rows.append((f, bf["u_obs"][f], bf["v_obs"][f], strength, math.pi * d * d / 4 + st * d, d + st, 0.0, True))
    n_cl = ex.poisson(w.clutter_rate, F)
    for f in np.flatnonzero(n_cl):
        for _ in range(int(n_cl[f])):
            rows.append((f, ex.uniform(0, W - 1), ex.uniform(0, H - 1), scene.contrast / scene.noise_sd *
                         ex.uniform(0.3, 1.5), ex.uniform(3, 60), ex.uniform(2, 10), ex.uniform(0, math.pi), False))
    for _ in range(p["n_other"]):
        org = OTHER_COURTS[int(ex.integers(0, len(OTHER_COURTS)))]
        ot, op = _other_ball_path(ex, org, clip_s)
        if not len(ot):
            continue
        Xo = np.column_stack([np.interp(stamps + scene.d_clip, ot, op[:, j]) for j in range(3)])
        live = (stamps + scene.d_clip >= ot[0]) & (stamps + scene.d_clip <= ot[-1])
        gaps = np.interp(stamps + scene.d_clip, ot[1:], np.diff(ot)) > 0.05
        uvo = cam.project(Xo)
        do = cam.ball_px(Xo)
        okk = live & ~gaps & np.isfinite(uvo).all(axis=1) & (uvo[:, 0] >= 0) & (uvo[:, 0] <= W - 1) & \
            (uvo[:, 1] >= 0) & (uvo[:, 1] <= H - 1) & (ex.random(F) < 0.7)
        for f in np.flatnonzero(okk):
            rows.append((f, uvo[f, 0] + ex.normal(0, 0.5), uvo[f, 1] + ex.normal(0, 0.5),
                         scene.contrast / scene.noise_sd * ex.uniform(0.3, 1.0), math.pi * do[f] ** 2 / 4,
                         do[f], 0.0, False))
    for h in hits:
        nb = int(ex.integers(0, 3))
        if not nb:
            continue
        near_f = np.flatnonzero(np.abs(stamps + scene.d_clip - h["t"]) <= 0.08)
        for _ in range(nb):
            th0, rad, om = ex.uniform(0, 2 * math.pi), ex.uniform(0.4, 0.9), ex.choice([-25.0, 25.0])
            for f in near_f:
                if ex.random() > 0.6:
                    continue
                c = players_at(scene, float(stamps[f] + scene.d_clip))[h["end"]]
                ang = th0 + om * (stamps[f] + scene.d_clip - h["t"])
                X = np.array([[c[0] + rad * math.cos(ang), c[1], 1.4 + rad * math.sin(ang)]])
                uvb = cam.project(X)[0]
                if not np.all(np.isfinite(uvb)) or not (0 <= uvb[0] <= W - 1 and 0 <= uvb[1] <= H - 1):
                    continue
                db = float(cam.ball_px(X)[0]) * ex.uniform(0.6, 1.5)
                rows.append((f, uvb[0] + ex.normal(0, 0.5), uvb[1] + ex.normal(0, 0.5),
                             scene.contrast / scene.noise_sd * ex.uniform(0.3, 1.2), math.pi * db * db / 4, db,
                             ex.uniform(0, math.pi), False))
    order = sorted(range(len(rows)), key=lambda q: (rows[q][0], -rows[q][3], ex.random()))
    kept, per = [], {}
    for q in order:
        f = rows[q][0]
        if per.get(f, 0) >= 12:
            continue
        per[f] = per.get(f, 0) + 1
        kept.append(q)
    cand = {"f": np.array([rows[q][0] for q in kept], int), "u": np.array([rows[q][1] for q in kept]),
            "v": np.array([rows[q][2] for q in kept]), "strength": np.array([rows[q][3] for q in kept]),
            "area": np.array([rows[q][4] for q in kept]), "length": np.array([rows[q][5] for q in kept]),
            "angle": np.array([rows[q][6] for q in kept])}
    is_ball = np.array([rows[q][7] for q in kept], bool)
    bf["cand"][cand["f"][is_ball]] = np.flatnonzero(is_ball)
    bf["found"] &= bf["cand"] >= 0
    # player boxes as the detector reports them (5% size noise)
    bx = []
    for f in range(F):
        for kk in range(rects.shape[1]):
            rct = rects[f, kk]
            if not np.isfinite(rct).all() or rct[2] < 0 or rct[0] > W - 1 or rct[3] < 0 or rct[1] > H - 1:
                continue
            cxy = 0.5 * (rct[:2] + rct[2:])
            half = 0.5 * (rct[2:] - rct[:2]) * (1.0 + ex.normal(0, 0.05, 2))
            lo, hi = np.clip(cxy - half, 0, [W - 1, H - 1]), np.clip(cxy + half, 0, [W - 1, H - 1])
            bx.append((f, lo[0], lo[1], hi[0], hi[1]))
    boxes = {k_: np.array([b[j] for b in bx]) for j, k_ in enumerate(("f", "u0", "v0", "u1", "v1"))}
    boxes["f"] = boxes["f"].astype(int) if len(bx) else np.zeros(0, int)
    # sound
    temp = p["temp"]
    c_sound = 331.3 * math.sqrt(1.0 + temp / 273.15)
    off = rng.normal(size=3)
    off = off / np.linalg.norm(off) * rng.uniform(0.0, MIC_WITHIN_M)
    mic = cam.C + off
    on_t, on_kind = [], []
    for ri, r in enumerate(rallies):
        wind = r.wind
        for e in r.events:
            if e["kind"] not in ("hit", "bounce"):
                continue
            dist = float(np.linalg.norm(e["p"] - mic))
            nvec = (mic - e["p"]) / max(dist, 1e-9)
            c_eff = c_sound * (1.0 + w.sound_wind_pull * float(np.dot(wind, nvec)) / 5.0)
            if e["kind"] == "hit":
                heard = w.heard_hit_near if e["p"][1] < ct.NET_Y_M else w.heard_hit_far
                sd = w.onset_sd_hit_ms / 1000.0
            else:
                fr = min(max((dist - 12.0) / 18.0, 0.0), 1.0)
                heard = w.heard_bounce_12m + fr * (w.heard_bounce_30m - w.heard_bounce_12m)
                sd = w.onset_sd_bounce_ms / 1000.0
            if ex.random() < heard:
                on_t.append(e["t"] + dist / c_eff + ex.normal(0, sd))
                on_kind.append(e["kind"])
    clap_on = claps + CLAP_DISTANCE_M / c_sound + ex.normal(0, 0.0003, len(claps))
    on_t += list(clap_on)
    on_kind += ["clap"] * len(claps)
    nf = ex.poisson(w.false_onsets_per_s * clip_s)
    on_t += list(ex.uniform(0.0, clip_s, nf))
    on_kind += ["false"] * nf
    lvl = {"hit": (28.0, 6.0), "bounce": (20.0, 6.0), "clap": (30.0, 5.0), "false": (18.0, 7.0)}
    order = np.argsort(on_t)
    onsets = {"t": np.asarray(on_t)[order], "unc": ex.uniform(0.0002, 0.0006, len(on_t)),
              "level": np.array([ex.normal(*lvl[on_kind[q]]) for q in order])}
    # the watch
    wearer = p["wearer"]
    w_hits = [h["t"] for h in hits if h["end"] == wearer and ex.random() >= w.watch_missed]
    swings = []
    for r in rallies:
        for _ in range(ex.poisson(w.watch_swings_per_rally)):
            swings.append(ex.uniform(r.knots_t[0], r.t_end))
    rec = _watch_recording(ex, w, w_hits, list(claps), swings, clip_s)
    sync = _clock_fit(rec, clap_on, w)
    slope = 1.0 + w.watch_drift_ppm * 1e-6
    window = ((rec.t[0] - w.watch_offset_s) / slope + 0.5, (rec.t[-1] - w.watch_offset_s) / slope - 0.5)
    # truth rows
    bounces = []
    for ri, r in enumerate(rallies):
        for s in r.shots:
            if s.get("B") is None:
                continue
            B = s["B"]
            a = ct.AREAS[s["area"]]
            uvb = cam.project(B[None, :])[0]
            db = float(cam.ball_px(B[None, :])[0])
            in_view = bool(np.all(np.isfinite(uvb)) and uvb[0] >= 2 * db and uvb[0] <= W - 1 - 2 * db and
                           uvb[1] >= 2 * db and uvb[1] <= H - 1 - 2 * db)
            fr_in = (bf["rally"] == ri) & bf["found"]
            before = int((fr_in & (bf["tr"] < s["tb"]) & (bf["tr"] >= s["tb"] - SEEN_WIN)).sum())
            after = int((fr_in & (bf["tr"] > s["tb"]) & (bf["tr"] <= s["tb"] + SEEN_WIN)).sum())
            dist, edge = ct.painted_edge_distance(B[None, :2], a)
            vb = uvb[1] if np.isfinite(uvb[1]) else H / 2
            bounces.append({"rally": ri, "shot": s["shot"], "is_serve": s["is_serve"], "end": s["end"],
                            "tb": s["tb"], "x": float(B[0]), "y": float(B[1]), "area": s["area"],
                            "in_true": bool(ct.is_in(B[None, :2], a)[0]), "edge_dist": float(dist[0]),
                            "near_line": bool(dist[0] <= 0.10), "line_group": ct.line_group(str(edge[0]), a),
                            "in_view": in_view, "seen": before >= 3 and after >= 3, "seen_before": before,
                            "seen_after": after, "t_video": s["tb"] - scene.d_clip - scene.t_ro * (vb / H - 0.5),
                            "zone": ct.zone(float(B[1])), "half": "near" if B[1] < ct.NET_Y_M else "far",
                            "t_hit": s["t_hit"], "kind": s["kind"]})
    hit_rows = [{"t": h["t"], "p": h["p"], "end": h["end"], "wearer": h["end"] == wearer, "shot": h["shot"],
                 "in_window": window[0] <= h["t"] <= window[1]} for h in hits]
    inputs = Inputs(name=name, world=w.name, size=(W, H), rec_fps=w.render_fps, stamps=stamps, frame_no=seen_k,
                    cand=cand, boxes=boxes, clicks=p["clicks"], hfov_deg=w.hfov_deg, temp_c=p["told"],
                    onsets=onsets, watch=rec, sync=sync)
    truth = Truth(cam=cam, scene=scene, temp_c=temp, c_sound=c_sound, mic=mic, rallies=rallies, bounces=bounces,
                  hits=hit_rows, wearer=wearer, ball_frames=bf, watch_window=window, clip_s=clip_s)
    return inputs, truth


SEEN_WIN = 0.10


# ---- pixel windows (SPEC 6.3): the detector's own test, G2, and the list world's six constants ---------------------

WIN_W, WIN_H = 256, 160
WIN_RENDER_S = 0.30  # frames rendered round the touch-down
WIN_SCORE_S = 0.20  # frames scored round the touch-down (BARS.md 2, G2)
WIN_BLUR_PX = 0.6  # sensor blur, Gaussian SD
WIN_SUBS = 17  # sub-times over the exposure for the swept disc
LINE_LEVEL = 40.0  # a painted line over the court in the ball channel, grey levels (ASSUMED)
TAPE_LEVEL = 60.0  # the net tape (ASSUMED)
MESH_LEVEL = 8.0  # the net mesh (ASSUMED)
PLAYER_LEVEL = 30.0  # a player's box (ASSUMED)
TEXTURE_LEVEL = 3.0  # slow court texture, peak grey levels (ASSUMED)
WIN_NEAR_M, WIN_FAR_M = 14.0, 22.0  # distance groups from the lens (near, middle, far) for G2
WIN_PER_GROUP = 20


def _fill(img: np.ndarray, poly: np.ndarray, level: float, origin: tuple[int, int], ss: int = 4) -> None:
    """Add `level` over a polygon (full-frame pixel coordinates) with area coverage from a 4x supersample."""
    if not np.all(np.isfinite(poly)):
        return
    h, w = img.shape
    m = np.zeros((h * ss, w * ss), np.uint8)
    p = (poly - np.array(origin, float) + 0.5) * ss - 0.5
    cv2.fillPoly(m, [np.round(p * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    cov = m.reshape(h, ss, w, ss).mean(axis=(1, 3)) / 255.0
    img += level * cov


def _disc_cover(shape: tuple[int, int], centres: np.ndarray, radius: float) -> np.ndarray:
    """Mean coverage over the sub-positions of a disc (antialiased edge), on a window of `shape`."""
    h, w = shape
    out = np.zeros(shape, np.float64)
    if not len(centres):
        return out
    lo = np.floor(centres.min(0) - radius - 2).astype(int)
    hi = np.ceil(centres.max(0) + radius + 2).astype(int)
    u0, v0 = max(lo[0], 0), max(lo[1], 0)
    u1, v1 = min(hi[0], w - 1), min(hi[1], h - 1)
    if u1 < u0 or v1 < v0:
        return out
    yy, xx = np.mgrid[v0:v1 + 1, u0:u1 + 1]
    acc = np.zeros(xx.shape)
    for c in centres:
        dist = np.hypot(xx - c[0], yy - c[1])
        acc += np.clip(radius - dist + 0.5, 0.0, 1.0)
    out[v0:v1 + 1, u0:u1 + 1] = acc / len(centres)
    return out


def render_window(inputs: Any, truth: Truth, b: dict[str, Any], rng: np.random.Generator,
                  contrast_scale: float = 1.0) -> dict[str, Any]:
    """One bounce's pixel window: the ball channel of every seen frame within WIN_RENDER_S, then the package's own
    detector on it. Returns per scored frame the planted list-world numbers and what the detector found.
    contrast_scale (tuning only, development seeds): a fainter ball, to see where the detector starts to miss."""
    cam, sc = truth.cam, truth.scene
    sc = replace(sc, contrast=sc.contrast * contrast_scale)
    W, H = inputs.size
    r = R_BALL
    B = np.array([b["x"], b["y"], r])
    uvb = cam.project(B[None, :])[0]
    ou = int(np.clip(round(uvb[0] - WIN_W / 2), 0, W - WIN_W))
    ov = int(np.clip(round(uvb[1] - WIN_H / 2), 0, H - WIN_H))
    origin = (ou, ov)
    stamps = np.asarray(inputs.stamps, float)
    t_vid = stamps + sc.d_clip
    fs = np.flatnonzero(np.abs(t_vid - b["tb"]) <= WIN_RENDER_S)
    rally = truth.rallies[b["rally"]]
    # the static picture: texture, painted lines, the net (tape, mesh, posts)
    yy, xx = np.mgrid[0:WIN_H, 0:WIN_W]
    ph = rng.uniform(0, 2 * math.pi, 3)
    base = TEXTURE_LEVEL * (np.sin((xx + ou) / 37.0 + ph[0]) * np.cos((yy + ov) / 23.0 + ph[1]) +
                            0.5 * np.sin((xx + yy + ou + ov) / 51.0 + ph[2])) / 1.5
    base = base.astype(np.float64)
    for x0, x1, y0, y1 in ct.PAINT:
        corners = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
        _fill(base, cam.project(corners), LINE_LEVEL, origin)
    net = dt.net_image(cam)
    x = np.linspace(-ct.POST_X_M, ct.POST_X_M, len(net["top"]))
    ground = cam.project(np.column_stack([x, np.full(len(x), ct.NET_Y_M), np.zeros(len(x))]))
    _fill(base, np.vstack([net["bottom"], ground[::-1]]), MESH_LEVEL, origin)
    _fill(base, np.vstack([net["top"], net["bottom"][::-1]]), TAPE_LEVEL, origin)
    for key in ("post_L", "post_R"):
        p = net[key]
        wpx = float(np.nan_to_num(cam.ball_px(np.array([[ct.POST_X_M, ct.NET_Y_M, 0.5]]), 0.08)[0], nan=1.0))
        _fill(base, np.vstack([p + [-wpx / 2, 0], (p + [wpx / 2, 0])[::-1]]), TAPE_LEVEL, origin)
    rects, _ = boxes_over_time(cam, sc, t_vid[fs])
    bf = truth.ball_frames
    frames = []
    stack = []
    for q, f in enumerate(fs):
        img = base.copy()
        for rect in rects[q]:
            if np.all(np.isfinite(rect)):
                poly = np.array([[rect[0], rect[1]], [rect[2], rect[1]], [rect[2], rect[3]], [rect[0], rect[3]]])
                _fill(img, poly, PLAYER_LEVEL, origin, ss=1)
        info = None
        if int(bf["rally"][f]) == b["rally"] and np.isfinite(bf["tr"][f]):
            tr = float(bf["tr"][f])
            sub = tr + sc.exposure_s * (np.arange(WIN_SUBS) / (WIN_SUBS - 1) - 0.5)
            uvs = cam.project(rally.pos(sub))
            if np.all(np.isfinite(uvs)) and not bool(bf["hidden"][f]):
                d = float(bf["d"][f])
                fac = (sc.mesh_factor if bf["mesh"][f] else 1.0) * (sc.line_factor if bf["line"][f] else 1.0)
                img += sc.contrast * fac * _disc_cover(img.shape, uvs - np.array(origin, float), d / 2)
            info = {"f": int(f), "cen": uvs.mean(axis=0) if np.all(np.isfinite(uvs)) else None}
        img = cv2.GaussianBlur(img, (0, 0), WIN_BLUR_PX)
        img += rng.normal(0.0, sc.noise_sd, img.shape)
        stack.append(img.astype(np.float32))
        frames.append(info)
    if not stack:
        return {"bounce": b, "frames": [], "origin": origin}
    bg = np.median(np.stack(stack), axis=0)
    ball_px_at = dt.court_ball_px(cam)
    ppm = dt.px_per_m(cam)
    out = []
    for q, f in enumerate(fs):
        info = frames[q]
        if info is None or info["cen"] is None or abs(t_vid[f] - b["tb"]) > WIN_SCORE_S:
            continue
        cen = info["cen"]
        d = float(bf["d"][f])
        if not (ou + d / 2 <= cen[0] <= ou + WIN_W - 1 - d / 2 and ov + d / 2 <= cen[1] <= ov + WIN_H - 1 - d / 2):
            continue
        diff = stack[q] - bg
        noise = dt.row_noise(diff)
        got = dt.detect(diff, noise, ball_px_at, 1.0 / (inputs.rec_fps / 4.0), ppm, origin=(float(ou), float(ov)))
        err = None
        cand = None
        if len(got.u):
            dd = np.hypot(got.u - cen[0], got.v - cen[1])
            k = int(np.argmin(dd))
            if dd[k] <= max(2.0, d):
                err = (float(got.u[k] - cen[0]), float(got.v[k] - cen[1]))
                cand = (float(got.u[k]), float(got.v[k]), float(got.area[k]), float(got.length[k]))
        out.append({"f": int(f), "d": d, "streak": float(bf["streak"][f]), "p": float(bf["p"][f]),
                    "sig": float(bf["sig"][f]), "snr": sc.contrast * (sc.mesh_factor if bf["mesh"][f] else 1.0) *
                    (sc.line_factor if bf["line"][f] else 1.0) / sc.noise_sd, "found": err is not None,
                    "err": err, "cand": cand, "list_found": bool(bf["found"][f]),
                    "front": bool(bf["front"][f]), "hidden": bool(bf["hidden"][f])})
    return {"bounce": b, "frames": out, "origin": origin, "dist": float(np.linalg.norm(B - cam.C))}


def window_bounces(sessions: list[tuple[Any, Truth]], per_group: int = WIN_PER_GROUP
                   ) -> list[tuple[int, dict[str, Any], str]]:
    """The G2 bounces: seen, in view, the first per_group of each distance group in session order."""
    got: dict[str, list] = {"near": [], "middle": [], "far": []}
    for si, (_, tr) in enumerate(sessions):
        for b in tr.bounces:
            if not (b["in_view"] and b["seen"]):
                continue
            dist = float(np.linalg.norm(np.array([b["x"], b["y"], R_BALL]) - tr.cam.C))
            g = "near" if dist < WIN_NEAR_M else ("middle" if dist < WIN_FAR_M else "far")
            if len(got[g]) < per_group:
                got[g].append((si, b, g))
    return got["near"] + got["middle"] + got["far"]
