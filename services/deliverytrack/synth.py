"""The MOCK delivery world: truth, the list world, pixel windows, sound and the bowler's watch. Owner: aryan.

Cloud only, no footage. Every planted size is ASSUMED and everything a simulated run prints is MOCK. The worlds the
bars are read on are the constants VERDICT (open and nets sessions) and MISMATCH (the watch's release-to-peak offset
and the pitch-sound delay planted 2 SD away from the estimator's priors, nothing else changed); FPS120 is VERDICT
seen at every 2nd frame (REPORT). They were committed before the first run on validate seeds.

Truth (one session = one clip, one bowler wearing the watch, one batter, 6 deliveries about 6 s apart, claps at both
ends for the watch's clock fit): a delivery leaves the hand at a planted release point with a planted speed (seam 100
to 145 km/h, spin 70 to 95 km/h, both arms, over and round), flies with drag, gravity, a vertical lift (backspin or
dip) and a swing that grows over the flight (seam: late swing, its side force ramping up over 0.25 s; spin: a steady
drift), pitches on a target drawn by the rules below, bounces by a turf law (restitution falling with the impact
speed, a friction loss, the seam or the turn turning the ball sideways, the centre dipping 2 mm as a half sine over a
contact of 0.8 to 2.5 ms), and then is hit by the bat (a share of balls) or passes to the keeper. None of that is the
estimator's law (constant lateral force, constant restitution and keep, no turn). The bowler is a box near the camera
with an arm box at the release that hides the ball round the release; the batter and the keeper are boxes too.

Two levels, as in rallytrack: the list world (each seen frame's candidates drawn by a find law and a centroid SD law
set from the package's own detector on rendered pixel windows of development seeds) carries the bars; pixel windows
round at least 60 pitches check it (G2). Sound is a list of onsets with the planted shares and delays; the watch is a
100 Hz recording with a knock at each arm whip (sync.synth's knock shape, as rallytrack plants it), its swing events
found by the real sync.watch code and its clock fitted by the real sync.clocks code from the claps. `Inputs` holds no
truth (a test walks it) and the estimator is given `Inputs` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from . import camera as cm
from . import core
from . import detect as dt
from . import pitch as pt
from .sport import AIR_DENSITY, CRICKET


@dataclass(frozen=True)
class World:
    """One planted world. A pair (lo, hi) is drawn evenly; one draw per session unless the name says otherwise."""

    name: str
    size: tuple[int, int]
    render_fps: float
    seen_every: int  # the tracker sees every n-th rendered frame ...
    seen_phase: int  # ... starting at this one
    exposure_ms: tuple[float, float]
    rolling_ms: tuple[float, float]  # rolling shutter, first row to last
    offset_ms: tuple[float, float]  # video minus audio offset, one draw per clip
    hfov_deg: float  # what the estimator is told
    hfov_within_deg: float
    cam_behind_m: tuple[float, float]  # behind the bowler's stumps
    cam_height_m: tuple[float, float]
    cam_off_m: float  # off the middle-stump line, up to this either side
    look_y_m: tuple[float, float]  # aimed at this length on the middle-stump line
    marks_share: float  # sessions with the tape marks laid and clicked
    click_sd_px: tuple[float, float]
    contrast: tuple[float, float]  # ball over pitch, grey levels of the ball channel
    noise_sd: tuple[float, float]
    shift_sd_px: float  # common centroid shift per clip, SD each axis
    nets_share: float  # sessions in the nets (side netting, other nets' balls); the rest on an open pitch
    clutter_open: float  # false candidates per seen frame (Poisson mean), open pitch
    clutter_nets: float  # ... in the nets (the side mesh glints)
    other_nets: tuple[int, int]  # other nets with a ball in play, nets sessions
    mesh_factor: float  # contrast times this through the side netting
    lost_in_front: float  # a ball in front of a player's image box is not found on this share of frames
    cd: tuple[float, float]  # drag coefficient, one draw per delivery
    seam_kph: tuple[float, float]
    spin_kph: tuple[float, float]
    seam_release_z_m: tuple[float, float]
    spin_release_z_m: tuple[float, float]
    release_y_m: tuple[float, float]
    release_x_sd_m: float  # about bowltarget's release spot for the arm and side
    swing_c: float  # seam: lateral lift number up to this either way, ramping up over swing_ramp_s
    swing_ramp_s: float
    drift_c: float  # spin: a steady lateral lift number up to this either way
    seam_lift: tuple[float, float]  # vertical lift number (backspin)
    spin_lift: tuple[float, float]  # (topspin dip)
    edge_share: float  # targets drawn within 0.10 m of a length edge of the good length zone
    seam_length_m: tuple[float, float]
    spin_length_m: tuple[float, float]
    line_off_m: tuple[float, float]  # target line, metres to the off side
    restitution: tuple[float, float]  # at an impact of 4 m/s down; it falls by restitution_per_mps faster
    restitution_per_mps: float
    friction_loss: tuple[float, float]  # share of the horizontal speed lost at the bounce
    seam_deg: tuple[float, float]  # seam movement off the pitch, either way
    turn_deg: tuple[float, float]  # spin's turn off the pitch, the bowler's own way
    contact_ms: tuple[float, float]
    dip_m: float
    bat_share: float
    bat_y_m: tuple[float, float]
    keeper_y_seam_m: tuple[float, float]
    keeper_y_spin_m: tuple[float, float]
    bowler_w_m: float
    bowler_h_m: float
    arm_after_s: tuple[float, float]  # the arm box stays this long after the release
    batter_w_m: float
    batter_h_m: float
    keeper_h_m: float
    air_temp_c: tuple[float, float]
    temp_told_within_c: float
    pitch_heard: float  # a share of pitch sounds heard (ASSUMED low)
    pitch_delay_ms: float  # the pitch sound's onset comes this late after its arrival (mean) ...
    pitch_delay_sd_ms: float  # ... with this SD
    onset_sd_pitch_ms: float
    bat_heard: float
    onset_sd_bat_ms: float
    keeper_heard: float
    foot_heard: float  # the front foot's landing, a false onset before the release
    false_open_per_s: float
    false_nets_per_s: float
    whip_offset_ms: float  # the watch's arm-whip instant after the release (mean) ...
    whip_offset_sd_ms: float  # ... with this SD
    watch_missed: float
    no_ball_runups: float  # arm whips with no ball, per delivery
    watch_offset_s: float
    watch_drift_ppm: float
    clap_groups: int
    claps_per_group: int
    deliveries: int  # per session
    gap_s: tuple[float, float]  # between deliveries


VERDICT = World(
    name="verdict", size=(1920, 1080), render_fps=240.0, seen_every=4, seen_phase=0,
    exposure_ms=(0.5, 2.0), rolling_ms=(2.0, 4.0), offset_ms=(-20.0, 20.0), hfov_deg=69.4, hfov_within_deg=1.5,
    cam_behind_m=(3.5, 4.5), cam_height_m=(2.7, 3.3), cam_off_m=0.5, look_y_m=(7.0, 9.0), marks_share=0.5,
    click_sd_px=(1.0, 2.0), contrast=(50.0, 100.0), noise_sd=(3.0, 5.0), shift_sd_px=0.15, nets_share=0.5,
    clutter_open=0.2, clutter_nets=0.8, other_nets=(1, 2), mesh_factor=0.6, lost_in_front=0.85,
    cd=(0.40, 0.50), seam_kph=(100.0, 145.0), spin_kph=(70.0, 95.0), seam_release_z_m=(2.0, 2.4),
    spin_release_z_m=(1.8, 2.2), release_y_m=(18.35, 19.45), release_x_sd_m=0.12,
    swing_c=0.25, swing_ramp_s=0.25, drift_c=0.12, seam_lift=(0.0, 0.05), spin_lift=(-0.08, 0.0),
    edge_share=0.30, seam_length_m=(1.0, 11.0), spin_length_m=(1.5, 8.0), line_off_m=(-0.3, 0.6),
    restitution=(0.45, 0.60), restitution_per_mps=0.01, friction_loss=(0.05, 0.20), seam_deg=(0.0, 1.5),
    turn_deg=(2.0, 8.0), contact_ms=(0.8, 2.5), dip_m=0.002, bat_share=0.5, bat_y_m=(0.4, 1.8),
    keeper_y_seam_m=(-14.0, -10.0), keeper_y_spin_m=(-1.0, -0.6), bowler_w_m=0.6, bowler_h_m=1.9,
    arm_after_s=(0.02, 0.06), batter_w_m=0.6, batter_h_m=1.8, keeper_h_m=1.2,
    air_temp_c=(8.0, 32.0), temp_told_within_c=3.0,
    pitch_heard=0.35, pitch_delay_ms=1.0, pitch_delay_sd_ms=0.5, onset_sd_pitch_ms=0.5, bat_heard=0.98,
    onset_sd_bat_ms=0.3, keeper_heard=0.6, foot_heard=0.5, false_open_per_s=0.4, false_nets_per_s=1.2,
    whip_offset_ms=12.0, whip_offset_sd_ms=4.0, watch_missed=0.05, no_ball_runups=0.10,
    watch_offset_s=41.3, watch_drift_ppm=25.0, clap_groups=2, claps_per_group=5, deliveries=6, gap_s=(5.0, 7.0),
)

# The estimator's priors are core-free constants in events.py (WHIP_OFFSET_S 12 ms, SD 4 ms; PITCH_DELAY_S 1.0 ms,
# SD 0.5 ms). The mismatch world plants both 2 SD away from them and changes nothing else (BARS.md C7m).
MISMATCH = replace(VERDICT, name="mismatch", whip_offset_ms=VERDICT.whip_offset_ms + 2 * VERDICT.whip_offset_sd_ms,
                   pitch_delay_ms=VERDICT.pitch_delay_ms + 2 * VERDICT.pitch_delay_sd_ms)
FPS120 = replace(VERDICT, name="fps120", seen_every=2)  # REPORT: every bar again at 120 fps, the same truth

WORLDS = {w.name: w for w in (VERDICT, MISMATCH, FPS120)}

R_BALL = pt.BALL_RADIUS_M
KL_TRUE = AIR_DENSITY * CRICKET.area_m2 / (2.0 * CRICKET.mass_kg)
G = 9.81
TRUTH_H = 0.001  # the stored truth: steps of 1 ms
MIC_WITHIN_M = 0.1  # the microphone is within this of the lens (ASSUMED)
CLAP_DISTANCE_M = 1.5
WATCH_G = 9.80665  # the watch code's g, typed here
KNOCK_RISE_S = 0.015  # sync.synth's knock rise. The watch code's crossing lags a knock's start by the same amount for
# a clap knock and a whip knock, and the clap-fitted clock maps that lag out: on the phone clock a watch event lands at
# its knock's start. So a whip is planted as a knock starting at release + offset. (Found on development seeds, before
# any validate run: planting it RISE / 2 earlier put the watch's events 6.3 ms early, a planted mismatch by mistake.)
LANE_X_M = 3.05  # the next net's middle-stump line is this far to either side (ASSUMED)
NETS_HALF_M = 1.6  # the side netting hangs this far from our middle-stump line (ASSUMED)
BOX_SIZE_NOISE = 0.05
EDGE_BALLS = 1.0  # a sample is in frame when its centre is at least one ball width inside every edge
# The six list-world constants (rallytrack SPEC 6.2's form): sigma_c = a0 + a1 / d + a2 x streak;
# p = clip(b0 + b1 log(snr d), 0, b2). Set from development pixel windows (render_window with contrast_scale
# probes) by a one-off fit outside the package; frozen here (DELIVERYTRACK.md says how).
# The list world's six constants (rallytrack SPEC 6.2's form), set on development seeds from the package's own
# detector on rendered pixel windows (24 sessions, world "windows", 1480 scored frames): the centroid SD's a0 and a1
# by maximum likelihood with the streak term a2 held at 0 (its free fit, -0.0014, is not resolved); b2 the plateau
# (the detector found all 1480). b0 and b1 are rallytrack's: this world's ball is never faint enough to leave the
# plateau (log(snr x d) 3.9 to 5.5), so they cannot be fitted here and change nothing.
LIST_LAW = {"a0": 0.0148, "a1": 0.1464, "a2": 0.0, "b0": -1.725, "b1": 0.701, "b2": 1.0}


def u(rng: np.random.Generator, lohi: tuple[float, float], n: int | None = None) -> Any:
    lo, hi = lohi
    return rng.uniform(lo, hi, n) if n is not None else float(rng.uniform(lo, hi))


# ---- truth flight ------------------------------------------------------------------------------------------------

def truth_acc(v: np.ndarray, t_since: np.ndarray, kd: np.ndarray, c_lat: np.ndarray, ramp: np.ndarray,
              c_vert: np.ndarray) -> np.ndarray:
    """(N, 3): gravity, drag, a vertical lift kL v^2 c_vert n1 and a lateral one kL v^2 c_lat(t) n2, with
    c_lat(t) = c_lat min(1, t_since / ramp) (ramp 0: steady). n1, n2 as flight.accel's."""
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    hh = vx * vx + vy * vy
    s = np.sqrt(hh + vz * vz)
    h = np.maximum(np.sqrt(hh), 1e-9)
    grow = np.where(ramp > 0, np.clip(t_since / np.maximum(ramp, 1e-9), 0.0, 1.0), 1.0)
    c1 = c_vert * KL_TRUE * s / h
    c2 = c_lat * grow * KL_TRUE * s * s / h
    kds = kd * s
    out = np.empty_like(v)
    out[:, 0] = -kds * vx - c1 * vz * vx + c2 * vy
    out[:, 1] = -kds * vy - c1 * vz * vy - c2 * vx
    out[:, 2] = -G - kds * vz + c1 * hh
    return out


def fly(p0: np.ndarray, v0: np.ndarray, t_since0: np.ndarray, kd: np.ndarray, c_lat: np.ndarray, ramp: np.ndarray,
        c_vert: np.ndarray, dur: float, h: float = TRUTH_H, stop_z: float | None = None
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RK4 of N balls for dur seconds (or until every ball is below stop_z): (P, V, t) with P (n+1, N, 3)."""
    p = np.array(p0, float, ndmin=2)
    v = np.array(v0, float, ndmin=2)
    n = int(math.ceil(dur / h - 1e-9))
    P = [p.copy()]
    V = [v.copy()]
    ts = t_since0.astype(float).copy()
    for _ in range(n):
        a1 = truth_acc(v, ts, kd, c_lat, ramp, c_vert)
        v2 = v + 0.5 * h * a1
        a2 = truth_acc(v2, ts + 0.5 * h, kd, c_lat, ramp, c_vert)
        v3 = v + 0.5 * h * a2
        a3 = truth_acc(v3, ts + 0.5 * h, kd, c_lat, ramp, c_vert)
        v4 = v + h * a3
        a4 = truth_acc(v4, ts + h, kd, c_lat, ramp, c_vert)
        p = p + h / 6.0 * (v + 2 * v2 + 2 * v3 + v4)
        v = v + h / 6.0 * (a1 + 2 * a2 + 2 * a3 + a4)
        ts = ts + h
        P.append(p.copy())
        V.append(v.copy())
        if stop_z is not None and np.all(p[:, 2] < stop_z):
            break
    return np.array(P), np.array(V), np.arange(len(P)) * h


def _touch(P: np.ndarray, V: np.ndarray, r: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time from the start, point, velocity) where each ball first comes down to height r (linear in a step)."""
    N = P.shape[1]
    tt = np.full(N, np.nan)
    pp = np.full((N, 3), np.nan)
    vv = np.full((N, 3), np.nan)
    for i in range(N):
        z = P[:, i, 2]
        k = np.flatnonzero((z[:-1] >= r) & (z[1:] < r))
        if not len(k):
            continue
        k = int(k[0])
        f = (z[k] - r) / max(z[k] - z[k + 1], 1e-12)
        tt[i] = (k + f) * h
        pp[i] = P[k, i] + f * (P[k + 1, i] - P[k, i])
        vv[i] = V[k, i] + f * (V[k + 1, i] - V[k, i])
    return tt, pp, vv


def launch_v(speed: np.ndarray, elev: np.ndarray, azim: np.ndarray) -> np.ndarray:
    """Velocity towards the batter (-y): elevation up, azimuth to +x."""
    return np.column_stack([speed * np.cos(elev) * np.sin(azim), -speed * np.cos(elev) * np.cos(azim),
                            speed * np.sin(elev)])


def shoot(p0: np.ndarray, speed: np.ndarray, target: np.ndarray, kd: np.ndarray, c_lat: np.ndarray,
          ramp: np.ndarray, c_vert: np.ndarray, iters: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """(elevation, azimuth) of N deliveries so that each touches down (height r) on its target (x, y), by Newton
    steps with finite differences, all N at once (3 copies each)."""
    N = len(speed)
    d = p0[:, 1] - target[:, 1]
    el = -np.arctan2(p0[:, 2], d) + 0.5 * G * d / np.maximum(speed, 1.0) ** 2
    az = np.arctan2(target[:, 0] - p0[:, 0], d)
    eps = 1e-4
    for _ in range(iters):
        E = np.r_[el, el + eps, el]
        A = np.r_[az, az, az + eps]
        P, V, _ = fly(np.tile(p0, (3, 1)), launch_v(np.tile(speed, 3), E, A), np.zeros(3 * N), np.tile(kd, 3),
                      np.tile(c_lat, 3), np.tile(ramp, 3), np.tile(c_vert, 3), 1.6, h=0.002, stop_z=R_BALL)
        _, pp, _ = _touch(P, V, R_BALL, 0.002)
        x0, xe, xa = pp[:N, :2], pp[N:2 * N, :2], pp[2 * N:, :2]
        err = x0 - target
        for i in range(N):
            if not np.all(np.isfinite([*x0[i], *xe[i], *xa[i]])):
                el[i] -= 0.02
                continue
            J = np.column_stack([(xe[i] - x0[i]) / eps, (xa[i] - x0[i]) / eps])
            try:
                step = np.linalg.solve(J, err[i])
            except np.linalg.LinAlgError:
                continue
            el[i] -= float(np.clip(step[0], -0.05, 0.05))
            az[i] -= float(np.clip(step[1], -0.05, 0.05))
    return el, az


def turf_bounce(v_in: np.ndarray, e4: float, e_slope: float, loss: float, turn_rad: float) -> np.ndarray:
    """The MOCK's turf law (not the estimator's): vertical out = e |vz in| with e = e4 - e_slope (|vz| - 4); the
    horizontal speed loses a share `loss`, then turns by turn_rad (seam or spin)."""
    vz = abs(float(v_in[2]))
    e = max(0.2, e4 - e_slope * (vz - 4.0))
    h = np.asarray(v_in[:2], float) * (1.0 - loss)
    c, s = math.cos(turn_rad), math.sin(turn_rad)
    h = np.array([c * h[0] - s * h[1], s * h[0] + c * h[1]])
    return np.array([h[0], h[1], e * vz])


# ---- one session's truth -------------------------------------------------------------------------------------------

@dataclass
class Delivery:
    """One delivery's truth (audio clock, seconds)."""

    kind: str  # seam or spin
    arm: str
    side: str
    t_release: float
    p_release: np.ndarray
    v_release: np.ndarray
    speed_kph: float
    t_pitch: float
    p_pitch: np.ndarray  # (x, y, r) at touch-down
    v_in: np.ndarray
    v_out: np.ndarray
    tc: float
    contact: str  # bat or none
    t_contact: float | None
    t_end: float
    near_edge: bool
    target: np.ndarray
    path_t: np.ndarray  # 1 ms knots, release to end
    path_p: np.ndarray
    params: dict[str, float] = field(default_factory=dict)

    def pos(self, t: np.ndarray) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, float))
        return np.column_stack([np.interp(t, self.path_t, self.path_p[:, k]) for k in range(3)])


@dataclass
class Box:
    """A player box: centre (x, y) on the pitch, size, and when it is there (None: always)."""

    name: str
    centre: np.ndarray  # (x, y) at t_ref
    w: float
    d: float
    h: float
    z0: float = 0.0
    t_on: float = -1e9
    t_off: float = 1e9
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # m/s on the pitch
    t_ref: float = 0.0

    def corners(self, t: float) -> np.ndarray | None:
        if not (self.t_on <= t <= self.t_off):
            return None
        c = self.centre + self.vel * (t - self.t_ref)
        xs = (c[0] - self.w / 2, c[0] + self.w / 2)
        ys = (c[1] - self.d / 2, c[1] + self.d / 2)
        zs = (self.z0, self.z0 + self.h)
        return np.array([[x, y, z] for x in xs for y in ys for z in zs])


@dataclass
class Inputs:
    """Everything the estimator may read (no truth): what a real session would give."""

    name: str
    label: str
    clicks: cm.Clicks
    hfov_deg: float
    size: tuple[int, int]
    stamps: np.ndarray  # seen frames, video clock (s)
    seen_fps: float
    render_fps: float
    seen_every: int
    cand: dict[str, np.ndarray]  # f, u, v, area, length, strength
    boxes: dict[str, np.ndarray]  # f, rect (n, 4)
    onsets: dict[str, np.ndarray]  # t, unc, level (audio clock)
    watch: Any  # a wrist.load.Recording (MOCK) or None
    sync: dict[str, Any] | None
    temp_c: float | None
    batter: str
    bowler_arm: str
    world: str


@dataclass
class Truth:
    """The planted world of one session (never given to the estimator)."""

    cam: cm.Camera
    d_clip: float
    t_ro: float
    shift: np.ndarray
    temp_c: float
    deliveries: list[Delivery]
    boxes: list[Box]
    nets: bool
    seen: list[dict[str, Any]]  # per delivery: flags and counts (in view, release seen)
    params: dict[str, Any]
    frames: list[dict[str, Any]] = field(default_factory=list)  # per delivery: the list world's per-frame numbers
    marks: bool = False


# ---- drawing a session ------------------------------------------------------------------------------------------

def draw_camera(rng: np.random.Generator, w: World) -> tuple[cm.Camera, float]:
    behind = u(rng, w.cam_behind_m)
    hgt = u(rng, w.cam_height_m)
    off = float(rng.uniform(-w.cam_off_m, w.cam_off_m))
    look = u(rng, w.look_y_m)
    hfov = w.hfov_deg + float(rng.uniform(-w.hfov_within_deg, w.hfov_within_deg))
    C = np.array([off, pt.PITCH_LENGTH_M + behind, hgt])
    cam = cm.Camera(cm.look_at(C, np.array([0.0, look, 0.0])), C, cm.focal_from_hfov(w.size[0], hfov), w.size[0],
                    w.size[1])
    return cam, hfov


def draw_clicks(rng: np.random.Generator, cam: cm.Camera, w: World) -> cm.Clicks:
    marks = bool(rng.random() < w.marks_share)
    ck = cm.exact_clicks(cam, marks=marks, margin_px=4.0)
    sd = u(rng, w.click_sd_px)
    ck.points = {k: v + rng.normal(0.0, sd, 2) for k, v in ck.points.items()}
    ck.source, ck.clicked_by = "MOCK clicks (exact plus planted noise)", "mock"
    return ck


def _target(rng: np.random.Generator, w: World, kind: str, batter: str) -> tuple[np.ndarray, bool]:
    if rng.random() < w.edge_share:
        edge = pt.GOOD_FROM_M if rng.random() < 0.5 else pt.GOOD_TO_M
        y = edge + float(rng.uniform(-core.C4_EDGE_M, core.C4_EDGE_M))
        near = True
    else:
        y = u(rng, w.seam_length_m if kind == "seam" else w.spin_length_m)
        near = abs(pt.length_margin(y)) <= core.C4_EDGE_M
    off = u(rng, w.line_off_m)
    return np.array([float(pt.x_from_off(off, batter)), y]), near


def _deliveries(rng: np.random.Generator, w: World, kind: str, arm: str, batter: str, t_first: float
                ) -> list[Delivery]:
    n = w.deliveries
    sides = [("over" if rng.random() < 0.5 else "round") for _ in range(n)]
    tr = t_first + np.r_[0.0, np.cumsum(u(rng, w.gap_s, n - 1))]
    p0 = np.zeros((n, 3))
    speed = np.zeros(n)
    targets = np.zeros((n, 2))
    near = np.zeros(n, bool)
    kd = np.zeros(n)
    c_lat = np.zeros(n)
    ramp = np.zeros(n)
    c_vert = np.zeros(n)
    for i in range(n):
        rx, _ = pt.release_xy(arm, sides[i])
        zlo = w.seam_release_z_m if kind == "seam" else w.spin_release_z_m
        p0[i] = [rx + rng.normal(0.0, w.release_x_sd_m), u(rng, w.release_y_m), u(rng, zlo)]
        speed[i] = u(rng, w.seam_kph if kind == "seam" else w.spin_kph) / 3.6
        targets[i], near[i] = _target(rng, w, kind, batter)
        cd = u(rng, w.cd)
        kd[i] = AIR_DENSITY * cd * CRICKET.area_m2 / (2.0 * CRICKET.mass_kg)
        if kind == "seam":
            c_lat[i] = float(rng.uniform(-w.swing_c, w.swing_c))
            ramp[i] = w.swing_ramp_s
            c_vert[i] = u(rng, w.seam_lift)
        else:
            c_lat[i] = float(rng.uniform(-w.drift_c, w.drift_c))
            c_vert[i] = u(rng, w.spin_lift)
    el, az = shoot(p0, speed, targets, kd, c_lat, ramp, c_vert)
    v0 = launch_v(speed, el, az)
    P, V, ts = fly(p0, v0, np.zeros(n), kd, c_lat, ramp, c_vert, 1.6, stop_z=R_BALL)
    tt, pp, vv = _touch(P, V, R_BALL, TRUTH_H)
    turn_sign = 1.0 if rng.random() < 0.5 else -1.0  # the spinner's own way (off or leg break), one per session
    out = []
    for i in range(n):
        if not np.isfinite(tt[i]):
            continue
        k = int(np.floor(tt[i] / TRUTH_H))
        path_t = list(tr[i] + ts[:k + 1])
        path_p = list(P[:k + 1, i])
        path_t.append(tr[i] + tt[i])
        path_p.append(pp[i])
        e4 = u(rng, w.restitution)
        loss = u(rng, w.friction_loss)
        if kind == "seam":
            turn = math.radians(u(rng, w.seam_deg)) * (1.0 if rng.random() < 0.5 else -1.0)
        else:
            turn = math.radians(u(rng, w.turn_deg)) * turn_sign
        v_out = turf_bounce(vv[i], e4, w.restitution_per_mps, loss, turn)
        tc = u(rng, w.contact_ms) / 1000.0
        tb = tr[i] + tt[i]
        # the contact: the centre dips below r as a half sine, the horizontal speed blends from in to out
        for s in np.linspace(0.0, 1.0, 9)[1:]:
            hv = (1.0 - s) * vv[i][:2] + s * v_out[:2]
            xy = pp[i][:2] + 0.5 * tc * s * (vv[i][:2] + hv)
            path_t.append(tb + s * tc)
            path_p.append(np.array([xy[0], xy[1], R_BALL - w.dip_m * math.sin(math.pi * s)]))
        p_off = np.array([*(pp[i][:2] + 0.5 * tc * (vv[i][:2] + v_out[:2])), R_BALL])
        bat = rng.random() < w.bat_share
        y_bat = u(rng, w.bat_y_m)
        Po, Vo, to = fly(p_off, v_out, np.array([10.0]), kd[i:i + 1], np.array([0.0]), np.array([0.0]),
                         np.array([0.0]), 1.2)
        yo = Po[:, 0, 1]
        t_contact = None
        if bat and yo.min() < y_bat < pp[i][1]:
            kc = int(np.flatnonzero(yo <= y_bat)[0])
            t_contact = tb + tc + float(to[kc])
            path_t += list(tb + tc + to[1:kc + 1])
            path_p += list(Po[1:kc + 1, 0])
            back = rng.random() < 0.5
            sp = float(rng.uniform(5.0, 30.0))
            ang = float(rng.uniform(-1.2, 1.2))
            vy = sp * math.cos(ang) * (1.0 if back else 0.3)
            vc = np.array([sp * math.sin(ang), vy, float(rng.uniform(0.0, 8.0))])
            Pc, _, tcs = fly(Po[kc], vc, np.array([10.0]), kd[i:i + 1], np.array([0.0]), np.array([0.0]),
                             np.array([0.0]), 0.5)
            path_t += list(t_contact + tcs[1:])
            path_p += list(Pc[1:, 0])
            contact = "bat"
        else:
            keeper_y = u(rng, w.keeper_y_seam_m if kind == "seam" else w.keeper_y_spin_m)
            past = np.flatnonzero(yo <= keeper_y)
            kc = int(past[0]) if len(past) else len(yo) - 1
            path_t += list(tb + tc + to[1:kc + 1])
            path_p += list(Po[1:kc + 1, 0])
            contact = "none"
        path_t = np.asarray(path_t)
        path_p = np.asarray(path_p)
        order = np.argsort(path_t, kind="stable")
        path_t, path_p = path_t[order], path_p[order]
        keep = np.r_[True, np.diff(path_t) > 1e-9]
        out.append(Delivery(
            kind=kind, arm=arm, side=sides[i], t_release=float(tr[i]), p_release=p0[i].copy(), v_release=v0[i].copy(),
            speed_kph=float(np.linalg.norm(v0[i]) * 3.6), t_pitch=float(tb), p_pitch=pp[i].copy(), v_in=vv[i].copy(),
            v_out=v_out, tc=tc, contact=contact, t_contact=t_contact, t_end=float(path_t[-1]),
            near_edge=bool(abs(pt.length_margin(float(pp[i][1]))) <= core.C4_EDGE_M), target=targets[i].copy(),
            path_t=path_t[keep], path_p=path_p[keep],
            params={"cd_kd": float(kd[i]), "c_lat": float(c_lat[i]), "c_vert": float(c_vert[i]), "e4": e4,
                    "loss": loss, "turn_deg": math.degrees(turn), "y_bat": y_bat if bat else float("nan")}))
    return out


def _player_boxes(rng: np.random.Generator, w: World, dl: list[Delivery], batter: str) -> list[Box]:
    boxes = []
    for d in dl:
        side = 1.0 if d.p_release[0] >= 0 else -1.0
        # the bowler: runs in from behind the phone and follows through, veering off the pitch to the arm's side
        body = np.array([d.p_release[0] + 0.25 * side, d.p_release[1] + 0.45])
        boxes.append(Box("bowler", body, w.bowler_w_m, 0.45, w.bowler_h_m, t_on=d.t_release - 1.2,
                         t_off=d.t_release + 1.0, vel=np.array([1.0 * side, -4.0]), t_ref=d.t_release))
        arm_off = u(rng, w.arm_after_s)
        boxes.append(Box("arm", np.array([d.p_release[0], d.p_release[1] + 0.12]), 0.25, 0.25,
                         d.p_release[2] + 0.15 - 1.4, z0=1.4, t_on=d.t_release - 0.15, t_off=d.t_release + arm_off))
    xb = float(pt.x_from_off(-0.2, batter))  # the batter's body 0.2 m to the leg side of middle (ASSUMED)
    boxes.append(Box("batter", np.array([xb, 1.0]), w.batter_w_m, 0.35, w.batter_h_m))
    ky = float(np.mean(w.keeper_y_seam_m if dl and dl[0].kind == "seam" else w.keeper_y_spin_m))
    boxes.append(Box("keeper", np.array([0.3 * float(pt.off_sign(batter)), ky]), 0.6, 0.5, w.keeper_h_m))
    return boxes


def box_rect(cam: cm.Camera, corners: np.ndarray) -> tuple[np.ndarray, float] | None:
    """The image rect (u0, v0, u1, v1) of a box's corners in front of the lens, and its nearest depth."""
    dep = cam.depth(corners)
    ok = dep > 0.2
    if not ok.any():
        return None
    uv = cam.project(corners[ok])
    rect = np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])
    if rect[2] < 0 or rect[0] > cam.width - 1 or rect[3] < 0 or rect[1] > cam.height - 1:
        return None
    return rect, float(dep[ok].min())


def law(d: np.ndarray, snr: np.ndarray, streak: np.ndarray, L: dict[str, float] | None = None
        ) -> tuple[np.ndarray, np.ndarray]:
    """(sigma_c px, p_det) of the list world (rallytrack SPEC 6.2's form)."""
    L = LIST_LAW if L is None else L
    sig = L["a0"] + L["a1"] / np.maximum(d, 0.5) + L["a2"] * streak
    p = np.clip(L["b0"] + L["b1"] * np.log(np.maximum(snr * d, 1e-6)), 0.0, L["b2"])
    return sig, p


def ball_frames(cam: cm.Camera, path: Any, stamps: np.ndarray, d_clip: float, t_ro: float, exp_s: float,
                H: int) -> dict[str, np.ndarray]:
    """Per seen frame: the ball's exposure-mean pixel at its own row time (9 sub-times), its streak, its width and
    its depth, with the row's true time. path(t) gives (n, 3) truth points."""
    t0 = stamps + d_clip
    X = path(t0)
    uv = cam.project(X)
    t = t0
    for _ in range(2):
        t = t0 + t_ro * (np.nan_to_num(uv[:, 1], nan=H / 2) / H - 0.5)
        uv = cam.project(path(t))
    subs = np.linspace(-0.5, 0.5, 9) * exp_s
    U = np.stack([cam.project(path(t + s)) for s in subs])
    mean = U.mean(axis=0)
    streak = np.hypot(*(U[-1] - U[0]).T)
    Xm = path(t)
    dep = cam.depth(Xm)
    d = 2 * R_BALL * cam.f / np.maximum(dep, 0.1)
    return {"uv": mean, "streak": streak, "d": d, "depth": dep, "t": t, "X": Xm}


def occlusion(cam: cm.Camera, uv: np.ndarray, d: np.ndarray, depth: np.ndarray, rects: list[tuple[np.ndarray, float]]
              ) -> tuple[np.ndarray, np.ndarray]:
    """(behind, in_front): the ball's disc overlaps a box's image rect and the box is nearer (behind), or the ball is
    nearer and inside the rect grown by one ball (in front)."""
    behind = np.zeros(len(uv), bool)
    front = np.zeros(len(uv), bool)
    for rect, rdep in rects:
        r = d / 2
        over = (uv[:, 0] + r >= rect[0]) & (uv[:, 0] - r <= rect[2]) & (uv[:, 1] + r >= rect[1]) & \
               (uv[:, 1] - r <= rect[3])
        behind |= over & (depth > rdep)
        grown = (uv[:, 0] + d >= rect[0]) & (uv[:, 0] - d <= rect[2]) & (uv[:, 1] + d >= rect[1]) & \
                (uv[:, 1] - d <= rect[3])
        front |= grown & (depth <= rdep)
    return behind, front


def in_frame(uv: np.ndarray, d: np.ndarray, W: int, H: int) -> np.ndarray:
    m = EDGE_BALLS * d
    with np.errstate(invalid="ignore"):
        return (np.isfinite(uv).all(axis=1) & (uv[:, 0] >= m) & (uv[:, 0] <= W - 1 - m) & (uv[:, 1] >= m) &
                (uv[:, 1] <= H - 1 - m))


def _other_net_path(rng: np.random.Generator, x_lane: float, t_rel: float) -> Delivery | None:
    """A delivery in the next net (MOCK clutter): no swing, pitched somewhere on its own pitch."""
    p0 = np.array([[x_lane + float(rng.normal(0, 0.3)), u(rng, (18.4, 19.4)), u(rng, (1.9, 2.3))]])
    sp = np.array([u(rng, (22.0, 40.0))])
    tgt = np.array([[x_lane + float(rng.normal(0, 0.2)), u(rng, (2.0, 10.0))]])
    kd = np.array([AIR_DENSITY * 0.45 * CRICKET.area_m2 / (2 * CRICKET.mass_kg)])
    z = np.zeros(1)
    el, az = shoot(p0, sp, tgt, kd, z, z, z, iters=4)
    P, V, ts = fly(p0, launch_v(sp, el, az), z, kd, z, z, z, 1.6, h=0.002, stop_z=R_BALL)
    tt, pp, vv = _touch(P, V, R_BALL, 0.002)
    if not np.isfinite(tt[0]):
        return None
    k = int(np.floor(tt[0] / 0.002))
    vo = turf_bounce(vv[0], 0.52, 0.01, 0.12, 0.0)
    Po, _, to = fly(pp[0], vo, z, kd, z, z, z, 0.5, h=0.002)
    path_t = np.r_[t_rel + ts[:k + 1], t_rel + tt[0] + to[1:]]
    path_p = np.vstack([P[:k + 1, 0], Po[1:, 0]])
    return Delivery("seam", "right", "over", t_rel, p0[0], np.zeros(3), 0.0, t_rel + tt[0], pp[0], vv[0], vo, 0.0,
                    "none", None, float(path_t[-1]), False, tgt[0], path_t, path_p)


def _watch_recording(rng: np.random.Generator, w: World, whips: list[float], claps: list[float],
                     clip_s: float) -> Any:
    """A 100 Hz MOCK watch (watch clock): a knock with a fast forearm turn at each arm whip (sync.synth's knock
    shape, written as rallytrack's synth plants a swing), still knocks at the claps, the planted offset and drift.
    Copied from rallytrack/synth.py's _watch_recording, the swing kind only."""
    from sync.synth import knock
    from wrist.load import Recording

    GW = WATCH_G
    slope = 1.0 + w.watch_drift_ppm * 1e-6
    to_w = lambda t: w.watch_offset_s + slope * np.asarray(t, float)  # noqa: E731
    t = np.arange(to_w(0.0) - 1.0, to_w(clip_s) + 1.0, 0.01)
    acc = np.zeros((t.size, 3))
    acc[:, 2] = GW
    gyro = np.zeros((t.size, 3))
    for tw in to_w(whips) if len(whips) else []:
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc += (8.0 * GW) * knock(t, float(tw), KNOCK_RISE_S, 0.015)[:, None] * d
        turn = np.exp(-0.5 * ((t - tw) / 0.08) ** 2)
        acc[:, 1] -= 3.0 * GW * np.exp(-0.5 * ((t - tw) / 0.12) ** 2)
        gyro[:, 2] += np.radians(1500.0) * turn
    for tw in to_w(claps):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        acc += (4.0 * GW) * knock(t, float(tw), 0.015, 0.015)[:, None] * d
        gyro[:, 0] += np.radians(60.0) * np.exp(-0.5 * ((t - tw) / 0.08) ** 2)
    acc += rng.normal(0, 0.02 * GW, acc.shape)
    gyro += rng.normal(0, np.radians(2.0), gyro.shape)
    return Recording(t=t, acc=acc, gyro=gyro, quat=None, rate_hz=100.0, orientation="none", mock=True,
                     source="synthetic watch (MOCK)", device="watch")


def _clock_fit(rec: Any, clap_onsets: np.ndarray, w: World) -> dict[str, Any] | None:
    """The session's clock fit, made by the real sync code from the claps (rallytrack's _clock_fit, copied)."""
    from sync.clocks import SyncFitError, fit_clocks
    from sync.watch import watch_events

    still = [e.t for e in watch_events(rec, kinds=("still",))]
    phone = np.asarray(clap_onsets, float) - CLAP_DISTANCE_M / 343.0
    try:
        res = fit_clocks(phone, still, guess=w.watch_offset_s, window=3.0)
    except SyncFitError:
        return None
    f = res["fit"]
    return {"label": core.MOCK, "source": "sync.clocks.fit_clocks on the planted claps (MOCK)", "pairs": res["pairs"],
            "drift_fitted": bool(f.drift_fitted), "drift_ppm": float(f.drift_ppm), "offset_s": float(f.offset_s),
            "rms_ms": float(res["rms_ms"]), "t_mid_s": float(f.x_mean)}


def speed_of_sound(temp_c: float) -> float:
    return 331.3 * math.sqrt(1.0 + temp_c / 273.15)


def make_session(w: World, seed: np.random.SeedSequence, name: str, index: int = 0) -> tuple[Inputs, Truth]:
    """One MOCK session. The truth, sound and watch streams are their own children of the seed, so a world that
    differs only in what the tracker sees (FPS120) has the same truth, sound and watch."""
    s_truth, s_list, s_sound, s_watch = seed.spawn(4)
    rng = np.random.default_rng(s_truth)
    cam, hfov = draw_camera(rng, w)
    clicks = draw_clicks(rng, cam, w)
    nets = bool(index % 2 == 1) if w.nets_share == 0.5 else bool(rng.random() < w.nets_share)
    kind = "spin" if (index % 10) in (2, 5, 8) else "seam"  # 30% of sessions (and deliveries) spin
    arm = "right" if rng.random() < 0.6 else "left"
    batter = "right" if rng.random() < 0.6 else "left"
    d_clip = u(rng, w.offset_ms) / 1000.0
    t_ro = u(rng, w.rolling_ms) / 1000.0
    exp_s = u(rng, w.exposure_ms) / 1000.0
    temp = u(rng, w.air_temp_c)
    told = temp + float(rng.uniform(-w.temp_told_within_c, w.temp_told_within_c))
    contrast = u(rng, w.contrast)
    noise = u(rng, w.noise_sd)
    shift = rng.normal(0.0, w.shift_sd_px, 2)
    claps0 = list(0.6 + 0.35 * np.arange(w.claps_per_group))
    dl = _deliveries(rng, w, kind, arm, batter, t_first=4.0)
    t_last = max(d.t_end for d in dl) if dl else 10.0
    claps1 = list(t_last + 1.5 + 0.35 * np.arange(w.claps_per_group))
    claps = claps0 + (claps1 if w.clap_groups > 1 else [])
    clip_s = claps[-1] + 1.0
    boxes = _player_boxes(rng, w, dl, batter)
    others: list[Delivery] = []
    if nets:
        for _ in range(int(rng.integers(w.other_nets[0], w.other_nets[1] + 1))):
            lane = LANE_X_M * (1.0 if rng.random() < 0.5 else -1.0)
            for tt in np.arange(u(rng, (2.0, 6.0)), clip_s - 2.0, u(rng, (5.0, 9.0))):
                od = _other_net_path(rng, lane, float(tt))
                if od is not None:
                    others.append(od)
    W, H = w.size
    n_render = int(clip_s * w.render_fps)
    seen_idx = np.arange(w.seen_phase, n_render, w.seen_every)
    stamps = seen_idx / w.render_fps
    seen_fps = w.render_fps / w.seen_every
    # ---- the list world -------------------------------------------------------------------------------------
    lr = np.random.default_rng(s_list)
    cf, cu, cv, ca, cl, cs = [], [], [], [], [], []
    seen_info = []
    box_rects_by_frame: dict[int, list[tuple[np.ndarray, float]]] = {}

    def rects_at(k: int) -> list[tuple[np.ndarray, float]]:
        if k not in box_rects_by_frame:
            t = float(stamps[k] + d_clip)
            out = []
            for b in boxes:
                c = b.corners(t)
                if c is None:
                    continue
                r = box_rect(cam, c)
                if r is not None:
                    out.append(r)
            box_rects_by_frame[k] = out
        return box_rects_by_frame[k]

    def add_ball(path_obj: Delivery, factor: float, own: bool) -> dict[str, Any]:
        k0 = int(np.searchsorted(stamps + d_clip, path_obj.path_t[0]))
        k1 = int(np.searchsorted(stamps + d_clip, path_obj.path_t[-1]))
        ks = np.arange(k0, min(k1, len(stamps)))
        if not len(ks):
            return {"k": ks, "visible": np.zeros(0, bool), "t": np.zeros(0), "uv": np.zeros((0, 2))}
        bf = ball_frames(cam, path_obj.pos, stamps[ks], d_clip, t_ro, exp_s, H)
        inside = in_frame(bf["uv"], bf["d"], W, H) & (bf["depth"] > 0.5)
        behind = np.zeros(len(ks), bool)
        front = np.zeros(len(ks), bool)
        if own:
            for j, k in enumerate(ks):
                rs = rects_at(int(k))
                if rs and inside[j]:
                    b, f_ = occlusion(cam, bf["uv"][j:j + 1], bf["d"][j:j + 1], bf["depth"][j:j + 1], rs)
                    behind[j], front[j] = bool(b[0]), bool(f_[0])
        visible = inside & ~behind
        snr = contrast * factor / noise
        sig, p = law(bf["d"], np.full(len(ks), snr), bf["streak"])
        p = np.where(front, p * (1.0 - w.lost_in_front), p)
        found = visible & (lr.random(len(ks)) < p)
        noise_uv = lr.normal(0.0, 1.0, (len(ks), 2)) * sig[:, None]
        uvc = bf["uv"] + shift + noise_uv
        area = math.pi * bf["d"] ** 2 / 4.0 + bf["streak"] * bf["d"]
        length = bf["d"] + bf["streak"]
        for j in np.flatnonzero(found):
            cf.append(int(ks[j]))
            cu.append(float(uvc[j, 0]))
            cv.append(float(uvc[j, 1]))
            ca.append(float(area[j]))
            cl.append(float(length[j]))
            cs.append(float(contrast * factor * area[j] / noise))
        return {"k": ks, "visible": visible, "t": bf["t"], "uv": bf["uv"], "found": found, "sig": sig, "p": p,
                "front": front, "d": bf["d"], "streak": bf["streak"], "snr": np.full(len(ks), snr)}

    infos = []
    for d in dl:
        info = add_ball(d, 1.0, True)
        seen_info.append(_seen_flags(d, info))
        infos.append(info)
    for od in others:
        add_ball(od, w.mesh_factor, False)
    rate = w.clutter_nets if nets else w.clutter_open
    nclut = lr.poisson(rate, len(stamps))
    for k in np.flatnonzero(nclut):
        for _ in range(int(nclut[k])):
            dd = float(lr.uniform(2.0, 8.0))
            cf.append(int(k))
            cu.append(float(lr.uniform(0, W - 1)))
            cv.append(float(lr.uniform(0, H - 1)))
            ca.append(math.pi * dd * dd / 4.0)
            cl.append(dd)
            cs.append(float(lr.uniform(5.0, 40.0)))
    order = np.lexsort((np.asarray(cu), np.asarray(cf))) if cf else np.zeros(0, int)
    cand = {"f": np.asarray(cf, int)[order], "u": np.asarray(cu)[order], "v": np.asarray(cv)[order],
            "area": np.asarray(ca)[order], "length": np.asarray(cl)[order], "strength": np.asarray(cs)[order]}
    bfr, brect = [], []
    for k in range(len(stamps)):
        t = float(stamps[k] + d_clip)
        if not any(b.corners(t) is not None for b in boxes if b.name in ("bowler", "arm")) and \
                not _near_any(t, dl):
            continue
        for rect, _ in rects_at(k):
            g = 1.0 + lr.normal(0.0, BOX_SIZE_NOISE)
            c = 0.5 * (rect[:2] + rect[2:])
            half = 0.5 * (rect[2:] - rect[:2]) * g
            bfr.append(k)
            brect.append(np.r_[c - half, c + half])
    boxes_in = {"f": np.asarray(bfr, int), "rect": np.asarray(brect, float).reshape(-1, 4)}
    # ---- sound ---------------------------------------------------------------------------------------------------
    sr = np.random.default_rng(s_sound)
    c_true = speed_of_sound(temp)
    mic = cam.C + np.array([0.0, 0.0, -0.05])
    ons_t, ons_sd, ons_lv = [], [], []

    def onset(t_event: float, X: np.ndarray, sd_ms: float, level: tuple[float, float], extra: float = 0.0) -> None:
        arr = t_event + float(np.linalg.norm(np.asarray(X) - mic)) / c_true + extra
        ons_t.append(arr + sr.normal(0.0, sd_ms / 1000.0))
        ons_sd.append(sd_ms / 1000.0)
        ons_lv.append(float(sr.uniform(*level)))

    for t in claps:
        onset(t, mic + np.array([CLAP_DISTANCE_M, 0.0, 0.0]), 0.3, (-20.0, -8.0))
    for d in dl:
        if sr.random() < w.pitch_heard:
            delay = max(0.0, sr.normal(w.pitch_delay_ms, w.pitch_delay_sd_ms)) / 1000.0
            onset(d.t_pitch, d.p_pitch, w.onset_sd_pitch_ms, (-40.0, -22.0), delay)
        if d.contact == "bat" and d.t_contact is not None and sr.random() < w.bat_heard:
            onset(d.t_contact, d.pos(d.t_contact)[0], w.onset_sd_bat_ms, (-25.0, -6.0))
        if d.contact == "none" and sr.random() < w.keeper_heard:
            onset(d.t_end, d.path_p[-1], 0.5, (-35.0, -15.0))
        if sr.random() < w.foot_heard:
            onset(d.t_release - u(sr, (0.04, 0.12)), d.p_release * [1, 1, 0], 0.8, (-38.0, -20.0))
    fr = w.false_nets_per_s if nets else w.false_open_per_s
    for t in sr.uniform(0.0, clip_s, sr.poisson(fr * clip_s)):
        ons_t.append(float(t))
        ons_sd.append(0.0008)
        ons_lv.append(float(sr.uniform(-42.0, -8.0)))
    oo = np.argsort(ons_t)
    onsets = {"t": np.asarray(ons_t)[oo], "unc": np.asarray(ons_sd)[oo], "level": np.asarray(ons_lv)[oo]}
    # ---- the watch -------------------------------------------------------------------------------------------
    wr = np.random.default_rng(s_watch)
    whips, offs = [], []
    for d in dl:
        off = wr.normal(w.whip_offset_ms, w.whip_offset_sd_ms) / 1000.0
        offs.append(off)
        if wr.random() >= w.watch_missed:
            whips.append(d.t_release + off)
    n_nb = wr.poisson(w.no_ball_runups * len(dl))
    for t in wr.uniform(3.0, clip_s - 3.0, n_nb):
        if all(abs(t - d.t_release) > 1.0 for d in dl):
            whips.append(float(t))
    rec = _watch_recording(wr, w, sorted(whips), claps, clip_s)
    clap_on = np.array([o for o, lv in zip(onsets["t"], onsets["level"])
                        if any(abs(o - c) < 0.02 for c in claps)])
    sync = _clock_fit(rec, clap_on, w)
    inputs = Inputs(name=name, label=core.MOCK, clicks=clicks, hfov_deg=w.hfov_deg, size=w.size, stamps=stamps,
                    seen_fps=seen_fps, render_fps=w.render_fps, seen_every=w.seen_every, cand=cand, boxes=boxes_in,
                    onsets=onsets, watch=rec, sync=sync, temp_c=told, batter=batter, bowler_arm=arm, world=w.name)
    truth = Truth(cam=cam, d_clip=d_clip, t_ro=t_ro, shift=shift, temp_c=temp, deliveries=dl, boxes=boxes, nets=nets,
                  seen=seen_info, params={"hfov_deg": hfov, "exposure_s": exp_s, "contrast": contrast,
                                          "noise_sd": noise, "kind": kind, "batter": batter, "arm": arm,
                                          "whip_offsets_s": offs, "n_other_net_balls": len(others),
                                          "click_sd_px": None}, frames=infos,
                  marks=any(n.startswith("mark_") for n in clicks.points))
    return inputs, truth


def _near_any(t: float, dl: list[Delivery]) -> bool:
    return any(d.t_release - 1.2 <= t <= d.t_end + 0.2 for d in dl)


def _seen_flags(d: Delivery, info: dict[str, Any]) -> dict[str, Any]:
    """BARS.md 1: in view when the truth's pitching point is on the pitch and the ball is unoccluded on at least 3
    tracker frames each side of the touch-down within 0.10 s; release seen: 3 tracker frames within 0.10 s after the
    release."""
    t, vis = info["t"], info["visible"]
    before = int(np.sum(vis & (t < d.t_pitch) & (t >= d.t_pitch - core.SEEN_WINDOW_S)))
    after = int(np.sum(vis & (t > d.t_pitch) & (t <= d.t_pitch + core.SEEN_WINDOW_S)))
    rel = int(np.sum(vis & (t > d.t_release) & (t <= d.t_release + core.SEEN_WINDOW_S)))
    on = pt.on_pitch(float(d.p_pitch[0]), float(d.p_pitch[1]))
    return {"in_view": bool(on and before >= core.SEEN_MIN_FRAMES and after >= core.SEEN_MIN_FRAMES),
            "on_pitch": on, "n_before": before, "n_after": after, "release_seen": rel >= core.SEEN_MIN_FRAMES,
            "n_release": rel, "n_found": int(np.sum(info.get("found", np.zeros(0, bool))))}


def make_sessions(w: World, seeds: list[np.random.SeedSequence], names: list[str] | None = None,
                  start_index: int = 0) -> list[tuple[Inputs, Truth]]:
    out = []
    for i, s in enumerate(seeds):
        nm = names[i] if names else f"{w.name}-{start_index + i}"
        out.append(make_session(w, s, nm, start_index + i))
    return out


# ---- pixel windows: the detector's own test (G2) and the list world's six constants ---------------------------------

WIN_W, WIN_H = 256, 160
WIN_RENDER_S = 0.30  # frames rendered round the pitch (the background median's stack)
WIN_SCORE_S = 0.10  # frames scored round the pitch (BARS.md 1's window for "in view")
WIN_BLUR_PX = 0.6  # sensor blur, Gaussian SD (rallytrack's)
WIN_SUBS = 17  # sub-times over the exposure for the swept disc (rallytrack's)
CREASE_LEVEL = 60.0  # white paint in the ball channel, grey levels (ASSUMED)
PLAYER_LEVEL = 30.0  # a player's box (ASSUMED, rallytrack's)
TEXTURE_LEVEL = 4.0  # slow pitch texture (worn turf, footmarks), peak grey levels (ASSUMED)
CREASE_HALF_W_M = 0.025  # crease lines are 5 cm wide


def _fill(img: np.ndarray, poly: np.ndarray, level: float, origin: tuple[int, int], ss: int = 4) -> None:
    """rallytrack's: add `level` over a polygon (full-frame pixels) with area coverage from a supersample."""
    import cv2

    if not np.all(np.isfinite(poly)):
        return
    h, w = img.shape
    m = np.zeros((h * ss, w * ss), np.uint8)
    q = (poly - np.array(origin, float) + 0.5) * ss - 0.5
    cv2.fillPoly(m, [np.round(q * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    img += level * (m.reshape(h, ss, w, ss).mean(axis=(1, 3)) / 255.0)


def _disc_cover(shape: tuple[int, int], centres: np.ndarray, radius: float) -> np.ndarray:
    """rallytrack's: mean coverage over the sub-positions of a disc (antialiased edge)."""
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
        acc += np.clip(radius - np.hypot(xx - c[0], yy - c[1]) + 0.5, 0.0, 1.0)
    out[v0:v1 + 1, u0:u1 + 1] = acc / len(centres)
    return out


def _paint(cam: cm.Camera, marks: bool) -> list[np.ndarray]:
    """Ground polygons of the white paint: the creases at both ends and, when laid, the tape marks (ASSUMED 0.3 m
    long, 5 cm wide, along x from each return crease)."""
    hw = CREASE_HALF_W_M
    polys = []
    for y in (pt.POPPING_M, 0.0, pt.BOWLER_POPPING_Y_M, pt.PITCH_LENGTH_M):
        polys.append([(-pt.CREASE_MARK_HALF_M, y - hw), (pt.CREASE_MARK_HALF_M, y - hw),
                      (pt.CREASE_MARK_HALF_M, y + hw), (-pt.CREASE_MARK_HALF_M, y + hw)])
    for x in (-pt.RETURN_HALF_M, pt.RETURN_HALF_M):
        for y0, y1 in ((-1.22, pt.POPPING_M), (pt.BOWLER_POPPING_Y_M, pt.PITCH_LENGTH_M + 1.22)):
            polys.append([(x - hw, y0), (x + hw, y0), (x + hw, y1), (x - hw, y1)])
    if marks:
        for y in pt.MARKS_M:
            for x in (-pt.RETURN_HALF_M, pt.RETURN_HALF_M):
                polys.append([(x - 0.15, y - hw), (x + 0.15, y - hw), (x + 0.15, y + hw), (x - 0.15, y + hw)])
    out = []
    for q in polys:
        P = np.array([[a, b, 0.0] for a, b in q])
        uv = cam.project(P)
        if np.all(np.isfinite(uv)):
            out.append(uv)
    return out


def render_window(inputs: Inputs, truth: Truth, di: int, rng: np.random.Generator) -> dict[str, Any]:
    """One delivery's pixel window round its pitch: the ball channel of every seen frame within WIN_RENDER_S (pitch
    texture, white paint, player boxes, the swept white disc, blur, noise), then the package's own detector on it.
    Returns per scored frame (ball unhidden and inside the window, within WIN_SCORE_S of the pitch) the planted list
    numbers and what the detector found."""
    import cv2

    cam = truth.cam
    d = truth.deliveries[di]
    info = truth.frames[di]
    W, H = inputs.size
    uvb = cam.project(d.p_pitch[None, :])[0]
    ou = int(np.clip(round(uvb[0] - WIN_W / 2), 0, W - WIN_W))
    ov = int(np.clip(round(uvb[1] - WIN_H / 2), 0, H - WIN_H))
    origin = (ou, ov)
    stamps = np.asarray(inputs.stamps, float)
    t_true = stamps + truth.d_clip
    fs = np.flatnonzero(np.abs(t_true - d.t_pitch) <= WIN_RENDER_S)
    yy, xx = np.mgrid[0:WIN_H, 0:WIN_W]
    ph = rng.uniform(0, 2 * math.pi, 3)
    base = TEXTURE_LEVEL * (np.sin((xx + ou) / 37.0 + ph[0]) * np.cos((yy + ov) / 23.0 + ph[1]) +
                            0.5 * np.sin((xx + yy + ou + ov) / 51.0 + ph[2])) / 1.5
    base = base.astype(np.float64)
    for poly in _paint(cam, truth.marks):
        _fill(base, poly, CREASE_LEVEL, origin)
    contrast, noise = float(truth.params["contrast"]), float(truth.params["noise_sd"])
    exp_s = float(truth.params["exposure_s"])
    k_of = {int(k): j for j, k in enumerate(info["k"])}
    stack, scored = [], []
    for f in fs:
        img = base.copy()
        tf = float(t_true[f])
        for b in truth.boxes:
            c = b.corners(tf)
            if c is None:
                continue
            r = box_rect(cam, c)
            if r is not None:
                rect = r[0]
                poly = np.array([[rect[0], rect[1]], [rect[2], rect[1]], [rect[2], rect[3]], [rect[0], rect[3]]])
                _fill(img, poly, PLAYER_LEVEL, origin, ss=1)
        j = k_of.get(int(f))
        if j is not None and bool(info["visible"][j]):
            tr = float(info["t"][j])
            sub = tr + exp_s * (np.arange(WIN_SUBS) / (WIN_SUBS - 1) - 0.5)
            uvs = cam.project(d.pos(sub))
            if np.all(np.isfinite(uvs)):
                img += contrast * _disc_cover(img.shape, uvs - np.array(origin, float), float(info["d"][j]) / 2)
                cen = uvs.mean(axis=0)
                dj = float(info["d"][j])
                inside = (ou + dj / 2 <= cen[0] <= ou + WIN_W - 1 - dj / 2
                          and ov + dj / 2 <= cen[1] <= ov + WIN_H - 1 - dj / 2)
                if inside and abs(tr - d.t_pitch) <= WIN_SCORE_S and not bool(info["front"][j]):
                    scored.append((len(stack), j, cen))
        img = cv2.GaussianBlur(img, (0, 0), WIN_BLUR_PX)
        img += rng.normal(0.0, noise, img.shape)
        stack.append(img.astype(np.float32))
    if not stack:
        return {"di": di, "frames": [], "origin": origin}
    bg = np.median(np.stack(stack), axis=0)
    ball_px_at = dt.court_ball_px(cam)
    ppm = dt.px_per_m(cam)
    out = []
    for q, j, cen in scored:
        diff = stack[q] - bg
        got = dt.detect(diff, dt.row_noise(diff), ball_px_at, 1.0 / inputs.seen_fps, ppm, origin=(float(ou), float(ov)))
        dj = float(info["d"][j])
        err = None
        if len(got.u):
            dd = np.hypot(got.u - cen[0], got.v - cen[1])
            k = int(np.argmin(dd))
            if dd[k] <= max(2.0, dj):
                err = (float(got.u[k] - cen[0]), float(got.v[k] - cen[1]))
        out.append({"d": dj, "streak": float(info["streak"][j]), "snr": float(info["snr"][j]),
                    "p": float(info["p"][j]), "sig": float(info["sig"][j]), "list_found": bool(info["found"][j]),
                    "found": err is not None, "err": err})
    return {"di": di, "frames": out, "origin": origin, "dist": float(np.linalg.norm(d.p_pitch - cam.C))}


def window_pitches(sessions: list[tuple[Inputs, Truth]], n: int) -> list[tuple[int, int]]:
    """The G2 pitches: (session index, delivery index) of the first n deliveries that pitch in view."""
    got = []
    for si, (_, tr) in enumerate(sessions):
        for di, sf in enumerate(tr.seen):
            if sf["in_view"] and len(got) < n:
                got.append((si, di))
    return got
