"""A made-up forehand swing with a racket, cameras, a watch gyro and a ball. Everything here is MOCK. Owner: aryan.

The swing is built from smooth ramps (tanh) with random size and timing per swing:

- the racket forearm's heading, elevation and roll (pronation), giving its orientation F(t);
- the wrist's two angles w(t) (flexion and sideways deviation), which snap through contact;
- the upper arm and shoulder, which carry the wrist joint's position p(t).

The racket sits in the hand by a planted grip rotation G and its orientation is R = F W(w) G. The watch sits
on the forearm by a planted mounting rotation M and reads M^T (forearm turning rate), with scale error, bias,
noise, 100-a-second sampling, a clock offset and clipping. The ball is struck by the planted rigid impact
(racket.ball). Sizes and rates are ASSUMED, of the order published for the squash forehand (Elliott, Marshall
and Noffal 1996 measured forearm pronation and wrist flexion among the main sources of racket-head speed).

Frames: forearm x from elbow to wrist, z out of the back of the forearm (where the watch's face points),
y = z cross x (the thumb side for a right arm). Pronation is a negative turn about forearm x.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares

from racket import ball as ballmod
from racket import so3
from racket.camera import BACK_EXPOSURE_S, BACK_FPS, SECOND_EXPOSURE_S, SECOND_FPS, Camera
from racket.keypoints import BallTrack, GyroData, Keypoints, Points3D, SwingData, ray_points
from racket.model import RacketModel, face_angles, normal_from_angles

LABEL = "MOCK"
DEG = np.pi / 180.0
GRAVITY = np.array([0.0, -9.81, 0.0])

# The plan's example positions (services/model/synthetic.py INFO), in court coordinates for a right-hander.
PHONE_POSITION = np.array([3.2, 1.3, 9.5])
HITTING_SPOT = np.array([5.4, 0.6, 5.0])
# Second camera: the iPad Pro (same capture app). Position ASSUMED: at the front on the backhand side, 1 m from
# the front wall and 1 m from the backhand side wall, lens 1 m high. The twoview build's placement tool picks the
# real spot.
SECOND_POSITION = np.array([1.0, 1.0, 1.0])

M0 = np.diag([-1.0, -1.0, 1.0])  # nominal watch-to-forearm rotation: watch x points from the wrist to the elbow
GRIP_BETA0 = 45.0 * DEG  # nominal angle of the shaft from the hand's thumb-side axis towards the fingers
WRIST_IN_RACKET0 = np.array([0.06, 0.0, 0.04])  # ASSUMED: the wrist joint sits 6 cm up the handle, 4 cm behind it
FOREARM_M0 = 0.26  # ASSUMED forearm length, elbow to wrist


def grip_rotation(beta: float) -> np.ndarray:
    """Racket-to-hand rotation for a forehand grip: the shaft lies across the palm at `beta` from the thumb-side
    axis, and the hitting face's normal is the palm's."""
    s, c = np.sin(beta), np.cos(beta)
    return np.array([[s, c, 0.0], [c, -s, 0.0], [0.0, 0.0, -1.0]])


G0 = grip_rotation(GRIP_BETA0)


@dataclass(frozen=True)
class SimConfig:
    hand: str = "right"
    markers: bool = True  # three squares of tape (True) or six bare-frame points from a detector (False)
    sigma_tape_px: float = 1.0
    sigma_bare_px: float = 3.0  # ASSUMED: what a careful click or a good detector manages on a bare frame
    blur_tape: float = 0.15  # ASSUMED: a blob's centre is lost along its streak by this share of the streak
    blur_bare: float = 0.29  # a point placed anywhere along the streak: 1 / sqrt(12)
    sigma_wrist_px: float = 4.0  # ASSUMED pose-landmark noise
    sigma_elbow_px: float = 5.0
    miss: float = 0.10  # chance a point is not seen in a frame
    second_camera: bool = False
    watch: bool = True
    gyro_noise: float = 2.0 * DEG  # per sample, as in the fusion build's simulator
    gyro_bias_sd: float = 1.0 * DEG
    gyro_scale_sd: float = 0.01  # ASSUMED 1 per cent per axis
    gyro_full_scale: float = 2000.0 * DEG
    gyro_rate_hz: float = 100.0
    clock_sd_s: float = 0.003  # the watch-to-video sync error (claim C3's 3 ms)
    contact_time_sd_s: float = 0.0005  # ASSUMED error of the sound-timed contact
    clip: bool = False  # fast-roll swings whose roll rate passes the gyro's range before contact
    window: tuple[float, float] = (-0.30, 0.05)
    ball_px: float = 1.0
    launch_angle_sd_deg: float = 0.5
    launch_speed_sd: float = 0.01  # relative
    focal_px: float = 1400.0
    n_blocks: int = 6


@dataclass(frozen=True)
class SessionTruth:
    G: np.ndarray
    M: np.ndarray
    c: np.ndarray
    forearm_m: float
    scale: np.ndarray
    impact: ballmod.Impact
    twist_gain: float  # forearm roll-rate step (rad/s) per metre off centre per newton second
    label: str = LABEL


@dataclass
class SwingTruth:
    t_contact: float
    par: dict
    session: SessionTruth
    bias: np.ndarray
    clock_offset: float
    R_c: np.ndarray = field(default=None)
    face: np.ndarray = field(default=None)  # face_open_deg, face_side_deg
    shaft: np.ndarray = field(default=None)
    v_head: np.ndarray = field(default=None)  # the string centre's velocity
    v_cp: np.ndarray = field(default=None)  # the struck point's velocity
    uv: np.ndarray = field(default=None)  # contact point on the strings (m)
    v_in: np.ndarray = field(default=None)
    v_out: np.ndarray = field(default=None)
    launch: np.ndarray = field(default=None)  # speed, elevation deg, direction deg
    wall: np.ndarray = field(default=None)  # x, y on the front wall (PREDICTED by the flight model)
    clipped_ms: float = 0.0
    forearm_roll_deg: float = 0.0
    label: str = LABEL

    def state(self, tau: np.ndarray, side: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return _state(self.par, self.session, np.asarray(tau, float), side)

    def racket(self, tau: np.ndarray, side: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Racket orientation and butt position at times tau (seconds from contact)."""
        F, w, p = self.state(tau, side)
        R = F @ so3.exp(_sw(w)) @ self.session.G
        return R, p - R @ self.session.c


@dataclass
class SimSwing:
    data: SwingData
    truth: SwingTruth


@dataclass
class SimSession:
    truth: SessionTruth
    swings: list[SimSwing]
    config: SimConfig
    model: RacketModel
    label: str = LABEL


def _sw(w: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros(w.shape[:-1] + (1,)), w], axis=-1)


def _ramp(tau: np.ndarray, A: float, tau0: float, T: float) -> np.ndarray:
    return 0.5 * A * (np.tanh((tau - tau0) / T) - np.tanh(-tau0 / T))


def _axis(i: int, a: np.ndarray) -> np.ndarray:
    v = np.zeros(np.shape(a) + (3,))
    v[..., i] = a
    return so3.exp(v)


def _direction(psi: np.ndarray, theta: np.ndarray) -> np.ndarray:
    return np.stack([np.sin(psi) * np.cos(theta), np.sin(theta), np.cos(psi) * np.cos(theta)], axis=-1)


def _state(par: dict, ses: SessionTruth, tau: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forearm orientation F, wrist angles w and wrist position p. side: -1 forces the before-contact motion,
    +1 the after-contact motion, 0 picks by the sign of tau."""
    post = (tau > 0) if side == 0 else np.full(tau.shape, side > 0)
    psi = par["psi_c"] + _ramp(tau, *par["psi"])
    theta = par["theta_c"] + _ramp(tau, *par["theta"])
    rho = par["rho_c"] + _ramp(tau, *par["rho"])
    td = par["twist_tau"]
    rho = rho + np.where(post, par["roll_step"] * (tau - td * (1.0 - np.exp(-np.clip(tau, -1.0, None) / td))), 0.0)
    F = _axis(1, psi - np.pi / 2) @ _axis(2, theta) @ _axis(0, rho)
    w = np.stack([par["w_c"][0] + _ramp(tau, *par["w1"]), par["w_c"][1] + _ramp(tau, *par["w2"])], axis=-1)
    w = np.where(post[..., None], par["w_c"] + par["keep"] * (w - par["w_c"]), w)
    upper = _direction(par["upsi_c"] + _ramp(tau, *par["upsi"]), par["uth_c"] + _ramp(tau, *par["uth"]))
    shoulder = par["shoulder_c"] + tau[..., None] * par["shoulder_v"]
    p = shoulder + par["upper_m"] * upper + ses.forearm_m * F[..., :, 0]
    return F, w, p


def make_session_truth(rng: np.random.Generator, scale_sd: float = 0.01) -> SessionTruth:
    G = grip_rotation(GRIP_BETA0 + rng.normal(0.0, 6.0 * DEG)) @ so3.exp(rng.normal(0.0, 5.0 * DEG, 3))
    M = so3.exp(rng.normal(0.0, 10.0 * DEG, 3)) @ M0
    return SessionTruth(G=G, M=M, c=WRIST_IN_RACKET0 + rng.normal(0.0, 0.01, 3),
                        forearm_m=FOREARM_M0 + rng.normal(0.0, 0.01), scale=rng.normal(0.0, 1.0, 3) * scale_sd,
                        impact=ballmod.Impact(), twist_gain=0.3 / 2.0e-3)


def _draw_motion(rng: np.random.Generator, ses: SessionTruth, cfg: SimConfig, model: RacketModel) -> dict:
    """Random sizes and timings for one swing. Angles in radians, times in seconds from contact."""
    def vary(A: float, tau0: float, T: float) -> tuple[float, float, float]:
        return A * (1 + 0.12 * rng.normal()), tau0 + 0.008 * rng.normal(), T * (1 + 0.10 * rng.normal())

    rho = (-170 * DEG, -0.012, 0.045) if cfg.clip else (-90 * DEG, -0.005, 0.055)
    par = {
        "psi": vary(140 * DEG, 0.010, 0.085), "theta": vary(-90 * DEG, -0.100, 0.060), "rho": vary(*rho),
        "w1": vary(60 * DEG, 0.005, 0.035), "w2": vary(-30 * DEG, -0.010, 0.050),
        "upsi": vary(90 * DEG, -0.050, 0.080), "uth": vary(-40 * DEG, -0.110, 0.070),
        "theta_c": (-58 + 4 * rng.normal()) * DEG,
        "w_c": np.array([-10 + 6 * rng.normal(), 15 + 5 * rng.normal()]) * DEG,
        "upsi_c": (120 + 8 * rng.normal()) * DEG, "uth_c": (-65 + 5 * rng.normal()) * DEG,
        "upper_m": 0.30, "shoulder_v": np.array([0.4, 0.0, -1.0]) * (1 + 0.2 * rng.normal()),
        "keep": 0.6, "twist_tau": 0.008, "roll_step": 0.0, "psi_c": (95 + 6 * rng.normal()) * DEG, "rho_c": 0.0,
        "shoulder_c": np.zeros(3),
    }
    target = np.array([8.0 + 4.0 * rng.normal(), 3.0 * rng.normal()])

    sign = 1.0 if cfg.hand == "right" else -1.0

    def miss(x: np.ndarray) -> np.ndarray:
        q = dict(par, rho_c=x[0], w_c=np.array([x[1], par["w_c"][1]]))
        F, w, _ = _state(q, ses, np.zeros(1), -1)
        n = (F @ so3.exp(_sw(w)) @ ses.G)[0, :, 2]  # the palm-side face: it must look at the front wall
        return np.array([np.arcsin(np.clip(n[1], -1, 1)), np.arctan2(sign * n[0], -n[2])]) / DEG - target

    # the player sets the face with the forearm's roll and the wrist's flexion
    best = None
    for r0 in (0, 60, -60, 120, -120, 180):
        sol = least_squares(miss, np.array([r0 * DEG, par["w_c"][0]]), xtol=1e-12, ftol=1e-12)
        if np.max(np.abs(sol.fun)) < 1e-4 and abs(sol.x[1]) < 50 * DEG:
            best = sol
            break
    if best is None:
        raise ValueError("the simulator could not find a forearm roll and wrist angle that give the planted face")
    par["rho_c"], par["w_c"] = float(best.x[0]), np.array([float(best.x[1]), par["w_c"][1]])
    F, w, p = _state(par, ses, np.zeros(1), -1)
    R = (F @ so3.exp(_sw(w)) @ ses.G)[0]
    spot = HITTING_SPOT + rng.normal(0.0, 0.08, 3) * np.array([1.0, 0.5, 1.0])
    want_p = spot - R @ (model.point("string_centre") - ses.c)
    par["shoulder_c"] = want_p - p[0]
    return par


def cameras(cfg: SimConfig) -> tuple[Camera, Camera]:
    back = Camera.look_at(PHONE_POSITION, HITTING_SPOT, f=cfg.focal_px, exposure_s=BACK_EXPOSURE_S, fps=BACK_FPS,
                          name="back")
    second = Camera.look_at(SECOND_POSITION, HITTING_SPOT, f=cfg.focal_px, exposure_s=SECOND_EXPOSURE_S,
                            fps=SECOND_FPS, name="second")
    return back, second


def _observe(rng: np.random.Generator, cam: Camera, truth: SwingTruth, model: RacketModel, cfg: SimConfig,
             names: tuple[str, ...], body: bool) -> Keypoints:
    """One camera's noisy points at its own frame times. Noise grows along the motion streak (blur)."""
    lo, hi = cfg.window
    tau = np.arange(lo + rng.uniform(0, 1.0 / cam.fps), hi, 1.0 / cam.fps)
    sigma0, kb = (cfg.sigma_tape_px, cfg.blur_tape) if cfg.markers else (cfg.sigma_bare_px, cfg.blur_bare)
    mpts = model.array(names)
    all_names = names + (("wrist", "elbow") if body else ())

    def project(t: np.ndarray) -> np.ndarray:
        R, butt = truth.racket(t)
        X = np.einsum("kij,pj->kpi", R, mpts) + butt[:, None, :]
        if body:
            F, _, p = truth.state(t)
            X = np.concatenate([X, p[:, None, :], (p - truth.session.forearm_m * F[:, :, 0])[:, None, :]], axis=1)
        return cam.project(X), cam.depth(X)

    uv, depth = project(tau)
    h = 0.5 * cam.exposure_s
    streak = project(tau + h)[0] - project(tau - h)[0]  # pixels moved during the exposure
    sig = np.full(len(all_names), sigma0)
    blur = np.full(len(all_names), kb)
    if body:
        sig[-2:], blur[-2:] = (cfg.sigma_wrist_px, cfg.sigma_elbow_px), 0.0
    cov = sig[None, :, None, None] ** 2 * np.eye(2) + blur[None, :, None, None] ** 2 * np.einsum(
        "kpi,kpj->kpij", streak, streak)
    noise = np.einsum("kpij,kpj->kpi", np.linalg.cholesky(cov), rng.normal(size=uv.shape))
    xy = uv + noise
    seen = (depth > 0.3) & (rng.uniform(size=depth.shape) > cfg.miss)
    seen &= (xy[..., 0] > 0) & (xy[..., 0] < cam.size[0]) & (xy[..., 1] > 0) & (xy[..., 1] < cam.size[1])
    return Keypoints(times=truth.t_contact + tau, names=all_names, xy=xy, cov=cov, seen=seen, source=LABEL)


def body_rate(truth: SwingTruth, tau: np.ndarray, dt: float = 2e-5) -> np.ndarray:
    """The forearm's turning rate in its own frame (rad/s), one-sided across contact."""
    out = np.zeros(tau.shape + (3,))
    for side, pick in ((-1, tau <= 0), (1, tau > 0)):
        if np.any(pick):
            Fa, _, _ = truth.state(tau[pick] - dt, side)
            Fb, _, _ = truth.state(tau[pick] + dt, side)
            out[pick] = so3.log(np.swapaxes(Fa, -1, -2) @ Fb) / (2 * dt)
    return out


def _gyro(rng: np.random.Generator, truth: SwingTruth, cfg: SimConfig) -> GyroData:
    step = 1.0 / cfg.gyro_rate_hz
    tau = np.arange(-0.50 + rng.uniform(0, step), 0.20, step)
    watch = body_rate(truth, tau) @ truth.session.M  # M^T omega for each row
    meas = (1.0 + truth.session.scale) * watch + truth.bias + rng.normal(0.0, cfg.gyro_noise, watch.shape)
    meas = np.clip(meas, -cfg.gyro_full_scale, cfg.gyro_full_scale)
    return GyroData(t=truth.t_contact + tau + truth.clock_offset, omega=meas, full_scale=cfg.gyro_full_scale)


def _ball(rng: np.random.Generator, cam: Camera, truth: SwingTruth, model: RacketModel, cfg: SimConfig,
          t_frames: np.ndarray) -> BallTrack:
    tau = t_frames - truth.t_contact
    tau = tau[(tau > -0.06) & (tau < 0.04)]
    n = truth.R_c[:, 2]
    start = truth.R_c @ (model.point("string_centre") + np.array([truth.uv[0], truth.uv[1], 0.0]) - truth.session.c)
    _, _, p0 = truth.state(np.zeros(1), -1)
    x_c = p0[0] + start + ballmod.BALL_RADIUS_M * n
    vel = np.where((tau > 0)[:, None], truth.v_out, truth.v_in)
    X = x_c + vel * tau[:, None] + 0.5 * GRAVITY * tau[:, None] ** 2
    uv = cam.project(X)
    streak = cam.project(X + 0.5 * cam.exposure_s * vel) - cam.project(X - 0.5 * cam.exposure_s * vel)
    cov = cfg.ball_px ** 2 * np.eye(2) + cfg.blur_tape ** 2 * np.einsum("ki,kj->kij", streak, streak)
    xy = uv + np.einsum("kij,kj->ki", np.linalg.cholesky(cov), rng.normal(size=uv.shape))
    seen = rng.uniform(size=len(tau)) > 2 * cfg.miss
    sd = np.array([cfg.launch_speed_sd * truth.launch[0], cfg.launch_angle_sd_deg, cfg.launch_angle_sd_deg])
    return BallTrack(times=truth.t_contact + tau, xy=xy, cov=cov, seen=seen, launch=truth.launch + rng.normal(0, sd),
                     launch_sd=sd, v_in=ballmod.DEFAULT_V_IN.copy())


def make_swing(rng: np.random.Generator, ses: SessionTruth, cfg: SimConfig, model: RacketModel, block: int = 0,
               hit_id: str = "mock") -> SimSwing:
    par = _draw_motion(rng, ses, cfg, model)
    truth = SwingTruth(t_contact=10.0 + rng.uniform(0, 1), par=par, session=ses,
                       bias=rng.normal(0.0, cfg.gyro_bias_sd, 3), clock_offset=rng.normal(0.0, cfg.clock_sd_s))
    # the contact point, the ball and the twist it gives the forearm
    truth.uv = np.array([rng.normal(0.0, 0.03), rng.normal(0.0, 0.02)])
    dt = 2e-5
    Ra, ba = truth.racket(np.array([-2 * dt, 0.0]), -1)
    truth.R_c = Ra[1]
    truth.face = face_angles(truth.R_c[:, 2], cfg.hand)
    truth.shaft = truth.R_c[:, 0]
    centre = model.point("string_centre")
    struck = centre + np.array([truth.uv[0], truth.uv[1], 0.0])
    pos = lambda m: np.einsum("kij,j->ki", Ra, m) + ba  # noqa: E731
    truth.v_head = (pos(centre)[1] - pos(centre)[0]) / (2 * dt)
    truth.v_cp = (pos(struck)[1] - pos(struck)[0]) / (2 * dt)
    truth.v_in = ballmod.DEFAULT_V_IN + rng.normal(0.0, 1.0, 3)
    n = -truth.R_c[:, 2] if truth.R_c[2, 2] > 0 else truth.R_c[:, 2]
    truth.v_out = ballmod.strike(truth.v_in, truth.v_cp, n, ses.impact)
    truth.launch = ballmod.launch_of(truth.v_out)
    impulse = ballmod.BALL_MASS_KG * abs((truth.v_out - truth.v_in) @ n)
    par["roll_step"] = ses.twist_gain * truth.uv[1] * impulse * float(np.exp(rng.normal(0.0, 0.3)))
    back, second = cameras(cfg)
    names = ("tip", "hoop_left", "hoop_right") if cfg.markers else (
        "butt", "grip_top", "throat", "hoop_left", "hoop_right", "tip")
    kp = _observe(rng, back, truth, model, cfg, names, body=True)
    gyro = _gyro(rng, truth, cfg) if cfg.watch else None
    if gyro is not None:
        t_video = gyro.t - truth.clock_offset
        near = (t_video - truth.t_contact > -0.05) & (t_video <= truth.t_contact)
        hit = np.any(np.abs(gyro.omega) >= 0.98 * cfg.gyro_full_scale, axis=1)
        truth.clipped_ms = 1000.0 * float(np.sum(near & hit)) / cfg.gyro_rate_hz
        swing = (gyro.t > truth.t_contact - 0.25) & (gyro.t <= truth.t_contact)
        truth.forearm_roll_deg = float(np.sum(gyro.omega[swing, 0]) / cfg.gyro_rate_hz / DEG)
    p3 = None
    if cfg.second_camera:
        k2 = _observe(rng, second, truth, model, replace(cfg, miss=cfg.miss), names, body=False)
        kk, pp = np.nonzero(k2.seen)
        depth = float(np.linalg.norm(HITTING_SPOT - second.C))
        p3 = ray_points(second, k2.times[kk], tuple(names[i] for i in pp), k2.xy[kk, pp], k2.cov[kk, pp], depth)
    ball = _ball(rng, back, truth, model, cfg, kp.times)
    truth.wall = ballmod.wall_point(ball_start(truth, model), truth.launch)
    data = SwingData(camera=back, keypoints=kp, t_contact=truth.t_contact + rng.normal(0.0, cfg.contact_time_sd_s),
                     gyro=gyro, points3d=p3, ball=ball, hand=cfg.hand, block=block, hit_id=hit_id, label=LABEL)
    return SimSwing(data=data, truth=truth)


def ball_start(truth: SwingTruth, model: RacketModel) -> np.ndarray:
    """Where the ball's centre is at contact (court coordinates)."""
    _, _, p0 = truth.state(np.zeros(1), -1)
    m = model.point("string_centre") + np.array([truth.uv[0], truth.uv[1], 0.0]) - truth.session.c
    n = truth.R_c[:, 2] if truth.R_c[2, 2] < 0 else -truth.R_c[:, 2]
    return p0[0] + truth.R_c @ m + ballmod.BALL_RADIUS_M * n


def make_session(seed: int, n_swings: int = 30, config: SimConfig | None = None,
                 model: RacketModel | None = None) -> SimSession:
    """A session: planted grip, mounting and gyro scale shared by every swing; the same seed gives the same data."""
    cfg, model = config or SimConfig(), model or RacketModel()
    rng = np.random.default_rng(seed)
    ses = make_session_truth(rng, cfg.gyro_scale_sd)
    swings = [make_swing(rng, ses, cfg, model, block=(i * cfg.n_blocks) // max(n_swings, 1),
                         hit_id=f"mock{seed}-{i:03d}")
              for i in range(n_swings)]
    return SimSession(truth=ses, swings=swings, config=cfg, model=model)


def with_config(session_seed: int, n_swings: int, **changes: object) -> SimSession:
    return make_session(session_seed, n_swings, replace(SimConfig(), **changes))


def gauge_angle(ses: SessionTruth, M0_: np.ndarray = M0) -> float:
    """The twist of the planted mounting about the forearm's long axis: the one freedom no sensor sees."""
    twist, _ = so3.swing_twist_x(ses.M @ M0_.T)
    return float(twist)


def truth_consts(ses: SessionTruth, M0_: np.ndarray = M0) -> dict:
    """The planted constants in the estimator's gauge (mounting twist set to nominal)."""
    a = gauge_angle(ses, M0_)
    Mg = so3.rot_x(-a) @ ses.M
    return {"G": so3.rot_x(-a) @ ses.G, "mu": so3.log(Mg @ M0_.T)[1:3], "M": Mg, "s": ses.scale.copy(),
            "c": ses.c.copy(),
            "Lf": ses.forearm_m}


def truth_knots(truth: SwingTruth, t: np.ndarray, kc: int, M0_: np.ndarray = M0) -> tuple[np.ndarray, np.ndarray]:
    """The planted motion at knot times t in the estimator's layout and gauge: F (K, 3, 3) and x (K, 24).

    Knots up to index kc use the before-contact motion, later ones the after-contact motion.
    """
    a = gauge_angle(truth.session, M0_)
    Rg = so3.rot_x(a)
    rot2 = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    K, h = len(t), 1e-4
    F, x = np.zeros((K, 3, 3)), np.zeros((K, 24))
    for side, pick in ((-1, np.arange(K) <= kc), (1, np.arange(K) > kc)):
        tau = t[pick] - truth.t_contact
        vals = [truth.state(tau + d * h, side) for d in (-2, -1, 0, 1, 2)]
        Fs = [v[0] @ Rg for v in vals]
        ws = [v[1] @ rot2.T for v in vals]
        ps = [v[2] for v in vals]
        F[pick] = Fs[2]
        om = lambda i, j: so3.log(np.swapaxes(Fs[i], -1, -2) @ Fs[j]) / ((j - i) * h)  # noqa: E731
        x[pick, 3:6] = om(1, 3)
        x[pick, 6:9] = (om(2, 4) - om(0, 2)) / (2 * h)
        for c0, d, q in ((9, 2, ws), (15, 3, ps)):
            x[pick, c0:c0 + d] = q[2]
            x[pick, c0 + d:c0 + 2 * d] = (q[3] - q[1]) / (2 * h)
            x[pick, c0 + 2 * d:c0 + 3 * d] = (q[3] - 2 * q[2] + q[1]) / (h * h)
    return F, x


__all__ = ["G0", "HITTING_SPOT", "M0", "PHONE_POSITION", "SECOND_POSITION", "SessionTruth", "SimConfig", "SimSession",
           "SimSwing", "SwingTruth", "ball_start", "body_rate", "cameras", "gauge_angle", "grip_rotation",
           "make_session", "make_swing", "truth_consts", "truth_knots", "with_config"]
