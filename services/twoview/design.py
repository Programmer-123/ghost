"""Error propagation for one second-camera position: what would it measure, and how well. Owner: aryan.

For a candidate position the swing is filmed without noise, and the same fits the estimator uses are
run on those noise-free detections, each weighted by its chance of being found. The fits land on the
truth, and the inverse of their normal matrices is the predicted covariance of the wrist, the racket
face and the ball's launch. Nothing is tuned to a Monte Carlo run: bar T6 checks that the two agree.

Precision is nearly the same from many positions, so the ranking is by safety margin: the weakest of four
ratios, each 1.0 when it is just comfortable (precision against its targets, the sight line to the racket
hand under stress cases, the swing fitting the frame under stress cases, and the ball's distance). Drives
pulled or sliced 10 to 30 degrees off line are worked out and reported beside the margin, not ranked.

Everything is worked out for a right-hander. A left-hander's court is the mirror image, and distances
"from the front wall" and "from the backhand side wall" mean the same thing in both.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from physics.ball import predict_ball_path

from twoview.body import HOOP_NAMES, L_HIP, R_HIP, R_WRIST, Swing, SwingSpec, make_swing
from twoview.calibrate import CLICK_SD_PX, SIDECAR_PRIOR, TAPE_SD_M, design_cov, visible_landmarks
from twoview.camera import IPAD, N_CAM_PARAMS, PHONE, Camera, Device, look_at
from twoview.court import L, W, landmark_array, to_tape
from twoview.errors import FitError
from twoview.noise import NoiseModel
from twoview.occlusion import nearest_part, seen, segment_distance, sight_clearance
from twoview.pipeline import QUANTITIES, SwingSolution, solve_swing
from twoview.rigid import pose_controls
from twoview.simulate import Clock, RawView, SimSetup, film, frame_stamps
from twoview.triangulate import View, crossing_angle_deg

TARGETS = {"hand_z_m": 0.010, "face_tilt_deg": 2.0, "face_lr_deg": 2.0, "launch_elev_deg": 0.5,
           "launch_dir_deg": 0.5}  # the precision each number is useful at; the score is the rms of total sd / target
WALL_GAP_M = 0.30  # how far from a wall the lens of a standing tablet sits
HEIGHTS_M = (0.1, 0.5, 1.0, 1.5, 2.0)
MIN_CLEARANCE_M = 1.0
MIN_LANDMARKS = 6
MIN_SEEN_SHARE = 0.6  # the racket hand must be in view for this share of the swing window
MIN_SIGHT_CLEAR_M = 0.10  # at contact the sight lines to the hand and the strings must clear the body by this much
MIN_CROSSING_DEG = 50.0  # bar T4 checks the accuracy only where the two sight lines cross at 50 degrees or more
# Stress cases: the real player will not stand exactly like the MOCK one. All ASSUMED.
STRESS_TURN_DEG = 15.0  # the body turned this far either way about the vertical
STRESS_MOVES_M = ((0.0, -0.5), (0.0, 0.5), (0.3, 0.0), (-0.3, 0.0))  # hitting spot moved (across, along) the court
STRESS_FOV = 0.85  # the second camera's field of view may be this share of the assumed one
SIGHT_COMFORT_M = 0.10  # the worst stress case should still leave this much between sight line and body
BALL_COMFORT_M = 2.0  # a straight drive should pass at least this far away to be comfortable
FLOOR_LENS_M = 0.25  # a lens this low means the device stands on the floor and leans on the wall behind it
# Mis-hit drives, reported beside the margin but not part of it (ASSUMED angles). A pull goes towards the middle of
# the court, a slice towards the forehand side wall. PULL_NEAR_M is the distance the report calls "within reach".
PULL_DEG = (10, 15, 20, 25, 30)
SLICE_DEG = (15, 20)
PULL_NEAR_M = 1.0


@dataclass(frozen=True)
class Scene:
    """The court set-up the placement tool works on. Device numbers are ASSUMED."""

    phone: tuple[float, float, float] = (3.2, 1.3, 9.5)  # court xyz of the first camera's lens
    contact: tuple[float, float, float] = (5.4, 0.6, 5.0)  # court xyz of the ball at contact
    hand: str = "R"
    device_a: Device = PHONE
    device_b: Device = IPAD
    fps_b: float = 240.0
    shutter_a: float = 1.0 / 1000.0
    shutter_b: float = 1.0 / 1000.0
    setup: SimSetup = field(default_factory=SimSetup)
    tie_sd_s: float = 0.002  # what the sound tie leaves of the clock offset before the motion refines it
    click_sd_px: float = CLICK_SD_PX
    tape_sd_m: float | None = TAPE_SD_M  # each lens position is also tape-measured this well; None: lines only
    margin: float = 0.04  # share of the frame that must stay free round the player and racket
    min_line_px: float = 1.0  # painted lines thinner than this in the picture cannot be clicked (calibrate.py)

    def swing(self) -> Swing:
        return make_swing(SwingSpec(contact=tuple(self.contact)))

    def camera_a(self) -> Camera:
        """The phone behind the player, level, looking straight down the court at the front wall."""
        return look_at(self.phone, [self.phone[0], self.phone[1], 0.0], self.device_a, exposure_s=self.shutter_a)

    def camera_b(self, position: np.ndarray, aim: np.ndarray, portrait: bool = False) -> Camera:
        """The second camera at position, pointed at aim, or as near to it as its stand allows (floor_aim)."""
        return look_at(position, floor_aim(position, aim), self.device_b, portrait=portrait, fps=self.fps_b,
                       exposure_s=self.shutter_b)


def stand_for(height_m: float) -> str:
    """What the device has to stand on for its lens to be at a height."""
    if height_m <= FLOOR_LENS_M:
        return "the floor, leaning on the wall"
    if height_m <= 0.7:
        return "a chair"
    return "a tripod or a high stool" if height_m <= 1.2 else "a tripod"


def walls_behind(position: np.ndarray) -> list[np.ndarray]:
    """The inward normals of the walls a position is standing against (within reach of WALL_GAP_M)."""
    x, _, z = np.asarray(position, float)
    near = WALL_GAP_M + 0.05
    walls = [np.array([0.0, 0.0, 1.0])] if z <= near else ([np.array([0.0, 0.0, -1.0])] if z >= L - near else [])
    if x <= near:
        walls.append(np.array([1.0, 0.0, 0.0]))
    elif x >= W - near:
        walls.append(np.array([-1.0, 0.0, 0.0]))
    return walls


def floor_aim(position: np.ndarray, aim: np.ndarray) -> np.ndarray:
    """Where a device at position can really point when asked to point at aim.

    On a chair or a tripod it can be turned any way. On the floor it leans on the wall behind it, so its lens
    looks straight out from that wall and only the lean (up or down) is free. In a corner it leans on both
    walls and can be turned anywhere between them.
    """
    position, aim = np.asarray(position, float), np.asarray(aim, float)
    walls = walls_behind(position)
    if position[1] > FLOOR_LENS_M or len(walls) != 1:
        return aim
    out = max(float((aim - position) @ walls[0]), 1.0)
    return position + out * walls[0] + np.array([0.0, aim[1] - position[1], 0.0])


def swing_box(swing: Swing, window: tuple[float, float]) -> np.ndarray:
    """Every joint and hoop point through the swing window, (n, 3): what has to fit in the frame."""
    t = np.arange(swing.tc + window[0], swing.tc + window[1] + 1e-9, 0.01)
    s = swing.state(t)
    return np.concatenate([s["joints"].reshape(-1, 3), s["hoop"].reshape(-1, 3)])


def aim_point(swing: Swing, window: tuple[float, float]) -> np.ndarray:
    """The middle of the box the swing fills: where the second camera points."""
    pts = swing_box(swing, window)
    return 0.5 * (pts.min(0) + pts.max(0))


def frame_margin(cam: Camera, pts: np.ndarray) -> float:
    """The smallest gap between the points and the frame's edge as a share of the frame. Negative: cut off."""
    if np.any(cam.depth(pts) < 0.3):
        return -1.0
    uv = cam.project(pts)
    return float(np.min([uv[:, 0] / cam.width, 1 - uv[:, 0] / cam.width, uv[:, 1] / cam.height,
                         1 - uv[:, 1] / cam.height]))


def drive_paths(scene: Scene, racket_speed: float = 30.0, azimuths: tuple[float, ...] = (-3.0, 2.3, 7.0)
                ) -> list[np.ndarray]:
    """Where forehand drives and their rebounds travel: by default a small fan round the planted straight drive
    (about 5 degrees either way), at two speeds and three launch heights."""
    paths = []
    for speed in (0.7 * racket_speed, racket_speed):
        for elev in (6.0, 10.0, 16.0):
            for az in azimuths:
                paths.append(np.array(predict_ball_path(speed, elev, az, contact=tuple(scene.contact))["points"]))
    return paths


def mishit_paths(scene: Scene) -> dict[str, dict[int, list[np.ndarray]]]:
    """Drives that go off line, by how many degrees: {"pull": {deg: paths}, "slice": {deg: paths}}. A pull goes
    towards the middle of the court, a slice towards the forehand side wall (physics.ball's azimuth, + = towards
    the right wall, so the signs follow the side of the court the hitting spot is on)."""
    to_middle = -1.0 if scene.contact[0] > W / 2 else 1.0
    return {"pull": {d: drive_paths(scene, azimuths=(to_middle * d,)) for d in PULL_DEG},
            "slice": {d: drive_paths(scene, azimuths=(-to_middle * d,)) for d in SLICE_DEG}}


def mishit_clearance(position: np.ndarray, mishits: dict[str, dict[int, list[np.ndarray]]]
                     ) -> dict[str, dict[int, float]]:
    """The closest each off-line drive or its rebound comes to a position (m), worst of its speeds and heights."""
    return {kind: {d: ball_clearance(position, paths) for d, paths in by_deg.items()}
            for kind, by_deg in mishits.items()}


def pull_within_reach(clear: dict[str, dict[int, float]]) -> int | None:
    """The smallest pull (degrees towards the middle) whose drive passes within PULL_NEAR_M of the lens, or None."""
    return next((d for d in sorted(clear.get("pull", {})) if clear["pull"][d] < PULL_NEAR_M), None)


def ball_clearance(position: np.ndarray, paths: list[np.ndarray]) -> float:
    """The closest any drive or rebound path comes to a position, in metres."""
    p = np.asarray(position, float)[None, :]
    return float(min(segment_distance(p, p, path[:-1], path[1:]).min() for path in paths))


def seen_share(views: list[View], cam: Camera, n_frames: int) -> float:
    """The share of a camera's n_frames in which a track was found, read from that camera's own view.

    track_views leaves out a camera that found nothing, so a view's place in the list does not say which camera
    it is: the view is picked by its camera. No view from that camera gives 0."""
    v = next((v for v in views if v.cam is cam), None)
    if v is None or n_frames <= 0:
        return 0.0
    found = len(v.t) if v.w is None else int(np.sum(v.w > 0))
    return float(found / n_frames)


def candidates(heights: tuple[float, ...] = HEIGHTS_M) -> list[tuple[str, np.ndarray]]:
    """The grid of second-camera positions: front wall, both side walls and the front corners."""
    g = WALL_GAP_M
    spots = [("front wall", x, g) for x in (0.8, 1.6, 2.4, 3.2, 4.0, 4.8, 5.6)]
    spots += [("front corner, backhand side", g, g), ("front corner, forehand side", W - g, g)]
    spots += [("backhand side wall", g, float(z)) for z in range(1, 10)]
    spots += [("forehand side wall", W - g, float(z)) for z in range(1, 10)]
    return [(zone, np.array([x, h, z])) for zone, x, z in spots for h in heights]


def cam_sensitivity(fit: object, views: list[View], noise: NoiseModel, cams: list[Camera]) -> np.ndarray:
    """How a fit's unknowns move when the cameras' 11 calibration numbers each move (n_unknown x 11 per camera)."""
    blocks = []
    for v in views:
        X, V = fit.points(v)
        _, JX, Jp = v.cam.project_jac(X, True)
        Lw = noise.whiten(v.cam.f, v.cam.depth(X), np.einsum("nij,nj->ni", JX, V), v.cam.exposure_s)
        Jc = Lw @ Jp
        if v.w is not None:
            Jc = Jc * np.sqrt(v.w)[:, None, None]
        full = np.zeros((len(X), 2, N_CAM_PARAMS * len(cams)))
        k = next(i for i, c in enumerate(cams) if c is v.cam)
        full[:, :, N_CAM_PARAMS * k:N_CAM_PARAMS * (k + 1)] = Jc
        blocks.append(full.reshape(-1, N_CAM_PARAMS * len(cams)))
    return -fit.cov @ fit.J.T @ np.vstack(blocks)


def truth_pose_start(swing: Swing, cfg: SimSetup) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The racket's true pose as spline controls: where the noise-free racket fit starts."""
    t0, t1 = swing.tc + cfg.hoop_window[0], swing.tc + cfg.hoop_window[1]
    ts = np.linspace(t0, t1, 15)
    st = swing.state(ts)
    return pose_controls(ts, st["R"], st["origin"], t0, t1)


def predicted_sd(fit: object, row: np.ndarray, views: list[View]) -> float:
    """The spread a Monte Carlo run should show for the number `row` reads off a noise-free fit.

    Two parts. The first is the estimate's covariance round a fixed truth (solver.solve's cov_err). The second
    allows for detections going missing at random: the covariance of a swing that happens to lose more of them
    is larger, and the average of inverses is larger than the inverse of the average. To second order the
    extra variance is the sum over detections of (1 - p) / p x a' S a, with a = J C row and S = J C J' for
    that detection's two rows (C the stated covariance, J already scaled by the square root of p).
    """
    var = float(row @ fit.cov_err @ row)
    p = np.concatenate([np.ones(len(v.t)) if v.w is None else v.w for v in views])
    G = fit.J @ fit.cov
    a = (G @ row).reshape(-1, 2)
    S = np.einsum("nik,njk->nij", G.reshape(len(p), 2, -1), fit.J.reshape(len(p), 2, -1))
    extra = float(np.sum((1 - p) / np.maximum(p, 1e-9) * np.einsum("ni,nij,nj->n", a, S, a)))
    return float(np.sqrt(var + extra))


def propagate(swing: Swing, cam_a: Camera, cam_b: Camera | None, cfg: SimSetup, tie_sd: float,
              filmed_a: tuple[RawView, dict] | None = None, clock_b: Clock = Clock(),
              contact_prior: tuple[np.ndarray, float] | None = None) -> tuple[SwingSolution, dict[str, float]]:
    """The noise-free solve and the predicted per-swing standard deviation of each headline number.

    The fits' stated covariance (the inverse normal matrix) is a little cautious; predicted_sd turns it into
    the spread to expect over many swings."""
    raw_a, w_a = filmed_a if filmed_a is not None else film(swing, cam_a, Clock(), cfg, None)
    raw_b, w_b = film(swing, cam_b, clock_b, cfg, None) if cam_b is not None else (None, None)
    sol = solve_swing(raw_a, raw_b, (clock_b.a, clock_b.b), tie_sd, swing.tc, cfg, w_a, w_b, robust=False,
                      racket_start=truth_pose_start(swing, cfg), contact_prior=contact_prior)
    sd = {k: float("inf") for k in QUANTITIES}
    for name, (fit, row, views) in sol.readouts().items():
        sd[name] = predicted_sd(fit, row, views)
    last = np.zeros(len(sol.wrist.cov))
    last[-1] = 1.0
    sd["delta_s"] = predicted_sd(sol.wrist, last, sol.views["wrist"]) if sol.wrist.delta_free else 0.0
    return sol, sd


def session_sd(sol: SwingSolution, cfg: SimSetup, cams: list[Camera], cam_cov: np.ndarray) -> dict[str, float]:
    """The standard deviation each headline number gets from the calibration: shared by every swing of a session."""
    noise = {"hand_z_m": cfg.joint_noise, "face_tilt_deg": cfg.hoop_noise, "face_lr_deg": cfg.hoop_noise,
             "launch_elev_deg": cfg.ball_noise, "launch_dir_deg": cfg.ball_noise}
    out, cache = {}, {}
    for name, (fit, row, views) in sol.readouts().items():
        if id(fit) not in cache:
            cache[id(fit)] = cam_sensitivity(fit, views, noise[name], cams)
        s = row @ cache[id(fit)]
        out[name] = float(np.sqrt(s @ cam_cov @ s))
    return out


def blur_at_contact(swing: Swing, cam: Camera) -> dict[str, float]:
    """Length of the blur streak in pixels at contact for the wrist, the racket tip and the ball just after."""
    tc = np.array([swing.tc])
    out = {}
    for name, pos, vel in (("wrist", swing.joint_pos(R_WRIST, tc), swing.joint_pos(R_WRIST, tc, 1)),
                           ("racket_tip", swing.hoop_pos(0, tc), swing.hoop_pos(0, tc, 1)),
                           ("ball", swing.ball_pos(tc + 0.005), swing.ball_pos(tc + 0.005, 1))):
        _, JX, _ = cam.project_jac(pos, False)
        out[name] = float(np.linalg.norm(JX[0] @ vel[0]) * cam.exposure_s)
    return out


def scene_frames(cam: Camera, swing: Swing, cfg: SimSetup) -> np.ndarray:
    """The frame stamps a camera takes over the swing window."""
    return frame_stamps(cam.fps, Clock(), swing.tc + cfg.window[0], swing.tc + cfg.window[1], 0.37)


def sight_gap_part(position: np.ndarray, swing: Swing) -> tuple[float, str]:
    """The smaller gap (m) between the body and the sight lines to the racket hand and to the strings at contact,
    and the body part (a capsule's name) that sight line passes closest to."""
    st = swing.state(np.array([swing.tc]))
    return min(nearest_part(position, st["joints"][:, R_WRIST], st["joints"], ("racket forearm",)),
               nearest_part(position, st["hoop"].mean(1), st["joints"]))


def sight_gap(position: np.ndarray, swing: Swing) -> float:
    """The smaller gap (m) between the body and the sight lines to the racket hand and to the strings at contact."""
    return sight_gap_part(position, swing)[0]


def moved_swings(scene: Scene) -> list[tuple[str, Swing, np.ndarray]]:
    """The stress cases that move the player: (what moved, the swing there, the box that swing fills)."""
    out = []
    for dx, dz in STRESS_MOVES_M:
        if dz:
            what = f"player {abs(dz):.1f} m {'nearer the' if dz < 0 else 'farther from the'} front wall"
        else:
            what = f"player {abs(dx):.1f} m {'nearer the' if dx > 0 else 'farther from the'} forehand wall"
        sw = make_swing(SwingSpec(contact=(scene.contact[0] + dx, scene.contact[1], scene.contact[2] + dz)))
        out.append((what, sw, swing_box(sw, scene.setup.window)))
    return out


def stress(scene: Scene, swing: Swing, position: np.ndarray, portrait: bool,
           moved: list[tuple[str, Swing, np.ndarray]] | None = None) -> list[dict[str, object]]:
    """What happens at a position when the player does not stand like the MOCK one. One dict per stress case:
    the gap between sight line and body (m) with the nearest body part, and the spare frame; None where the case
    does not change it."""
    position = np.asarray(position, float)
    st = swing.state(np.array([swing.tc]))
    hip = 0.5 * (st["joints"][0, L_HIP] + st["joints"][0, R_HIP])
    cases: list[dict[str, object]] = []
    for deg, way in ((-STRESS_TURN_DEG, "one way"), (STRESS_TURN_DEG, "the other way")):
        c, sn = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        d = position - hip  # turning the lens round the hips one way is turning the body the other way
        turned = hip + np.array([c * d[0] + sn * d[2], d[1], -sn * d[0] + c * d[2]])
        gap, part = sight_gap_part(turned, swing)
        cases.append({"case": f"body turned {STRESS_TURN_DEG:.0f} deg {way}", "clear_m": gap, "nearest": part,
                      "frame": None})
    aim = aim_point(swing, scene.setup.window)
    cam = scene.camera_b(position, aim, portrait)
    for what, sw, box in (moved_swings(scene) if moved is None else moved):
        gap, part = sight_gap_part(position, sw)
        cases.append({"case": what, "clear_m": gap, "nearest": part, "frame": frame_margin(cam, box)})
    narrow = replace(scene, device_b=replace(scene.device_b, fov_deg=STRESS_FOV * scene.device_b.fov_deg))
    cases.append({"case": f"field of view {100 * (1 - STRESS_FOV):.0f}% narrower than assumed", "clear_m": None,
                  "nearest": None, "frame": frame_margin(narrow.camera_b(position, aim, portrait),
                                        swing_box(swing, scene.setup.window))})
    return cases


def evaluate(scene: Scene, swing: Swing, position: np.ndarray, portrait: bool, zone: str = "",
             filmed_a: tuple[RawView, dict] | None = None, paths: list[np.ndarray] | None = None,
             cal_a: np.ndarray | None = None,
             moved: list[tuple[str, Swing, np.ndarray]] | None = None,
             mishits: dict[str, dict[int, list[np.ndarray]]] | None = None) -> dict[str, object]:
    """Everything the placement table shows for one second-camera position and orientation. mishits (from
    mishit_paths) adds how close off-line drives pass; they are reported, not ranked."""
    cfg, tc = scene.setup, swing.tc
    cam_a = filmed_a[0].cam if filmed_a is not None else scene.camera_a()
    aim = floor_aim(position, aim_point(swing, cfg.window))
    cam_b = scene.camera_b(position, aim, portrait)
    st = swing.state(np.array([tc]))
    wrist = st["joints"][:, R_WRIST]
    hoop_seen = int(sum(seen(cam_b, st["hoop"][:, k], st["joints"])[0] for k in range(len(HOOP_NAMES))))
    cases = stress(scene, swing, position, portrait, moved)
    out: dict[str, object] = {
        "zone": zone, "position": np.asarray(position, float), "portrait": portrait, "aim": aim,
        "stand": stand_for(float(position[1])),
        "turn_fixed": bool(position[1] <= FLOOR_LENS_M and len(walls_behind(position)) == 1),
        **to_tape(position, "R"),
        "crossing_deg": crossing_angle_deg(cam_a, cam_b, wrist[0]),
        "hand_seen": bool(seen(cam_b, wrist, st["joints"], ("racket forearm",))[0]),
        "hand_clear_m": float(sight_clearance(cam_b.C, wrist, st["joints"], ("racket forearm",))[0]),
        "hand_nearest": nearest_part(cam_b.C, wrist, st["joints"], ("racket forearm",))[1],
        "racket_clear_m": float(sight_clearance(cam_b.C, st["hoop"].mean(1), st["joints"])[0]),
        "hoop_seen": hoop_seen,
        "frame_margin": frame_margin(cam_b, swing_box(swing, cfg.window)),
        "clearance_m": ball_clearance(position, paths if paths is not None else drive_paths(scene)),
        "mishit_clear_m": {} if mishits is None else mishit_clearance(position, mishits),
        "blur_px": blur_at_contact(swing, cam_b),
        "stress": cases,
        "stress_clear_m": float(min(c["clear_m"] for c in cases if c["clear_m"] is not None)),
        "stress_nearest": min((c for c in cases if c["clear_m"] is not None), key=lambda c: c["clear_m"])["nearest"],
        "stress_frame": float(min(c["frame"] for c in cases if c["frame"] is not None)),
    }
    marks = visible_landmarks(cam_b, min_line_px=scene.min_line_px)
    out["landmarks"] = len(marks)
    try:
        sol, sd = propagate(swing, cam_a, cam_b, cfg, scene.tie_sd_s, filmed_a)
    except (FitError, np.linalg.LinAlgError, ValueError):
        sol, sd = None, {k: float("inf") for k in QUANTITIES} | {"delta_s": float("inf")}
    out["sd"] = sd
    out["session_sd"] = {}
    out["pull_within_reach_deg"] = pull_within_reach(out["mishit_clear_m"])
    out["hand_seen_share"] = (seen_share(sol.views["wrist"], cam_b, len(scene_frames(cam_b, swing, cfg)))
                              if sol is not None else 0.0)
    if sol is not None and len(marks) >= MIN_LANDMARKS:
        marks_a = visible_landmarks(cam_a, min_line_px=scene.min_line_px)
        cov_a = cal_a if cal_a is not None else design_cov(cam_a, landmark_array(marks_a)[1], scene.click_sd_px,
                                                           SIDECAR_PRIOR, scene.tape_sd_m)
        cov = np.zeros((2 * N_CAM_PARAMS, 2 * N_CAM_PARAMS))
        cov[:N_CAM_PARAMS, :N_CAM_PARAMS] = cov_a
        cov[N_CAM_PARAMS:, N_CAM_PARAMS:] = design_cov(cam_b, landmark_array(marks)[1], scene.click_sd_px,
                                                       SIDECAR_PRIOR, scene.tape_sd_m)
        out["session_sd"] = session_sd(sol, cfg, [cam_a, cam_b], cov)
    ses = out["session_sd"]
    out["total_sd"] = {k: float(np.hypot(sd[k], ses.get(k, np.inf))) for k in QUANTITIES}
    out["score"] = float(np.sqrt(np.mean([(out["total_sd"][k] / TARGETS[k]) ** 2 for k in QUANTITIES])))
    ratios = {"precision": 1.0 / out["score"] if out["score"] > 0 else 0.0,
              "sight line": out["stress_clear_m"] / SIGHT_COMFORT_M,
              "frame": out["stress_frame"] / scene.margin,
              "ball": out["clearance_m"] / BALL_COMFORT_M}
    out["ratios"] = ratios
    out["limited_by"] = min(ratios, key=ratios.get)
    out["margin"] = float(ratios[out["limited_by"]])
    why = []
    lost = out["turn_fixed"] and out["frame_margin"] < scene.margin  # the picture misses the swing altogether
    if lost:
        why.append("on the floor it leans on the wall and looks straight out from it: the swing is not in that picture")
    elif not out["hand_seen"]:
        why.append("the body hides the racket hand at contact")
    elif out["hand_clear_m"] < MIN_SIGHT_CLEAR_M or out["racket_clear_m"] < MIN_SIGHT_CLEAR_M:
        why.append(f"the sight line to the hand or racket passes within {100 * MIN_SIGHT_CLEAR_M:.0f} cm of the body "
                   f"at contact (hand {100 * out['hand_clear_m']:.0f} cm, racket {100 * out['racket_clear_m']:.0f} cm)")
    elif out["hand_seen_share"] < MIN_SEEN_SHARE:
        why.append(f"the racket hand is in view for only {100 * out['hand_seen_share']:.0f}% of the swing")
    if hoop_seen < 3 and not lost:
        why.append(f"only {hoop_seen} of 4 hoop points in view at contact")
    if out["frame_margin"] < scene.margin and not lost:
        why.append("the player and racket do not fit in the frame")
    if len(marks) < MIN_LANDMARKS:
        why.append(f"only {len(marks)} court landmarks can be clicked (calibration needs {MIN_LANDMARKS})")
    if out["clearance_m"] < MIN_CLEARANCE_M:
        why.append(f"a straight drive or its rebound passes {out['clearance_m']:.1f} m away")
    if out["crossing_deg"] < MIN_CROSSING_DEG:
        why.append(f"its view is too like the phone's (the sight lines cross at {out['crossing_deg']:.0f} degrees)")
    if not np.isfinite(out["score"]) and not lost:
        why.append("the racket or the ball cannot be solved from here")
    out["eligible"], out["why_not"] = not why, why
    return out


def _rank(r: dict[str, object]) -> tuple:
    return (not r["eligible"], -r["margin"] if np.isfinite(r["margin"]) else 1e9)


def survey(scene: Scene, heights: tuple[float, ...] = HEIGHTS_M,
           spots: list[tuple[str, np.ndarray]] | None = None) -> list[dict[str, object]]:
    """Evaluate every candidate position in both orientations and rank them: usable ones first, then by safety
    margin, the largest first. spots replaces the grid (used by the tests to keep them fast)."""
    return survey_and_check(scene, heights, spots)[0]


def survey_and_check(scene: Scene, heights: tuple[float, ...] = HEIGHTS_M,
                     spots: list[tuple[str, np.ndarray]] | None = None,
                     extra: list[tuple[str, np.ndarray]] | None = None
                     ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """survey, plus the same evaluation for extra positions the user names (kept out of the ranking)."""
    swing = scene.swing()
    cam_a = scene.camera_a()
    filmed_a = film(swing, cam_a, Clock(), scene.setup, None)
    paths = drive_paths(scene)
    mishits = mishit_paths(scene)
    moved = moved_swings(scene)
    cal_a = design_cov(cam_a, landmark_array(visible_landmarks(cam_a, min_line_px=scene.min_line_px))[1],
                       scene.click_sd_px, SIDECAR_PRIOR, scene.tape_sd_m)

    def best_way(zone: str, pos: np.ndarray) -> dict[str, object]:
        return min((evaluate(scene, swing, pos, portrait, zone, filmed_a, paths, cal_a, moved, mishits)
                    for portrait in (False, True)), key=_rank)

    rows = [best_way(zone, pos) for zone, pos in (candidates(heights) if spots is None else spots)]
    return sorted(rows, key=_rank), [best_way(zone, pos) for zone, pos in (extra or [])]


def with_shutter(scene: Scene, shutter_b: float | None = None, fps_b: float | None = None) -> Scene:
    """The same scene with another shutter time or frame rate on the second camera."""
    return replace(scene, shutter_b=scene.shutter_b if shutter_b is None else shutter_b,
                   fps_b=scene.fps_b if fps_b is None else fps_b)
