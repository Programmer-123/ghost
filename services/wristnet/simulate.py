"""MOCK court sessions for the wrist window, built on wrist/synth.py and sync/synth.py. Owner: aryan.

Every number made here is MOCK: no real swing, ball or camera is involved. A session is 10 blocks of 20 forehands
(the blocks of model/synthetic.py). Each swing is wrist/synth's motion (a backswing, a forward swing about the
phone's z, a forearm roll about the forearm) with its own timing, the watch strapped with its x along the forearm,
the racket's knock from sync/synth at contact, sensor noise, about 100 samples a second with jittered time stamps
resampled to an even grid (as wrist/load.py does), and optionally the watch's 2000 deg/s and 32 g limits. The
three numbers come from the repo's own measure/watch.py on that recording, and the window from windows.cut.

The hidden quantity is tau: when the forearm roll is fastest, relative to contact (ms). Outcome worlds put a known
share of the wall height's spread on tau (the planted signal), on the measured forearm roll only, or on nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from measure.watch import Track, Zero, watch_numbers
from sync.clocks import ClockFit
from sync.synth import knock
from wrist.load import Recording
from wrist.synth import _Motion
from wristnet.windows import ACC_FULL_SCALE_G, CHANNELS, GRID_S, GYRO_FULL_SCALE_DPS, Window, WindowSet, G, cut

LABEL = "MOCK"
PHONE_BASE = Rotation.from_euler("xyz", [20, -35, 60], degrees=True)  # wrist/synth's base orientation (phone -> world)
WATCH_IN_PHONE = Rotation.from_euler("z", 90, degrees=True)  # watch axes -> phone axes: watch x along the forearm
CALIBRATION = PHONE_BASE * WATCH_IN_PHONE  # the watch in the calibration pose (no swing, no roll)
SPAN_S = (-1.6, 0.7)  # recording kept around each contact: watch_numbers reads 1 s back for the backswing
RAW_RATE_HZ = 100.0
HIT_SPACING_S = 8.0
BLOCKS = ("normal", "slow", "hard", "early", "late", "open", "closed", "big-turn", "arm-only", "normal-2")
HITS_PER_BLOCK = 20
SCALAR_COLUMNS = ("forearm_roll_deg", "roll_rate_dps", "heading_change_deg")  # model.data.WATCH_FEATURES
CAMERA_COLUMNS = ("elbow_deg", "shoulder_turn_deg", "stance_deg", "hand_vs_front_foot_m", "hand_speed_mps",
                  "contact_height_m")  # model.data.CAMERA_FEATURES
# What each block changes (fixed before any result was looked at; see docs/frontier/WRISTNET.md).
SHIFTS: dict[str, dict[str, float]] = {
    "normal": {}, "slow": {"swing": 0.85}, "hard": {"swing": 1.15},
    "early": {"tau_ms": 6.0, "hand_foot_m": 0.15}, "late": {"tau_ms": -6.0, "hand_foot_m": -0.15},
    "open": {"r0_deg": -15.0}, "closed": {"r0_deg": 15.0}, "big-turn": {"back_deg": 15.0},
    "arm-only": {"back_deg": -15.0, "elbow_deg": -10.0}, "normal-2": {},
}
# The outcome worlds: wall height (m) with a block offset and a spread within blocks.
WALL_MEAN_M = 1.75
WALL_WITHIN_SD_M = 0.24
WALL_BLOCK_SD_M = 0.05


class SimulationError(ValueError):
    """Settings the simulator can't use."""


@dataclass(frozen=True)
class World:
    """How the swings are drawn. NORMAL and FAST below are the two worlds validate uses."""

    tau_mean_ms: float = 10.0  # roll fastest this long after contact (wrist/synth's +10 ms)
    tau_sd_ms: float = 12.0  # a club player's shot-to-shot timing spread
    nu_sd_ms: float = 6.0  # swing-speed peak relative to contact
    swing_mean_deg: float = 200.0
    swing_sd_deg: float = 10.0
    swing_width_s: float = 0.04  # 200 deg over this width peaks near 1250 deg/s
    roll_mean_deg: float = 22.0
    roll_sd_deg: float = 5.0
    roll_width_s: float = 0.035
    r0_sd_deg: float = 6.0  # forearm roll at address, relative to the calibration pose
    back_mean_deg: float = 70.0
    back_sd_deg: float = 5.0
    lead_s: tuple[float, float] = (0.55, 0.65)
    knock_g: tuple[float, float] = (6.0, 10.0)
    knock_rise_s: float = 0.015
    knock_decay_s: float = 0.015
    gyro_noise_rad_s: float = 0.02
    acc_noise_g: float = 0.02
    jitter_s: float = 0.0007  # time-stamp jitter before resampling to the even grid
    radius_m: float = 0.25  # watch to the turning centre (wrist/synth.ARM_RADIUS_M) at the mean elbow angle
    radius_per_elbow_deg: float = 0.004  # a straighter elbow puts the watch further out


NORMAL = World()
FAST = World(swing_mean_deg=240.0, swing_sd_deg=25.0, swing_width_s=0.03)  # peaks near 2000 deg/s


class _HitMotion(_Motion):
    """wrist/synth's motion for one swing, with this swing's roll timing, swing timing and address roll."""

    def __init__(self, c: float, swing_deg: float, roll_deg: float, back_deg: float, lead_s: float, tau_s: float,
                 nu_s: float, r0_deg: float, world: World):
        cc = np.array([c])
        super().__init__(cc, np.array([swing_deg]), np.array([roll_deg]), np.array([back_deg]), np.array([lead_s]))
        A, D, B, R0 = (np.radians(np.array([v])) for v in (swing_deg, roll_deg, back_deg, r0_deg))
        self.phi_steps = [(-B, cc - lead_s, 0.06), (A, cc + nu_s, world.swing_width_s), (-(A - B), cc + 1.2, 0.25)]
        # The address roll is a step long before the swing, so it is constant through the recording.
        self.psi_steps = [(R0, cc - 30.0, 1.0), (D, cc + tau_s, world.roll_width_s), (-D, cc + 1.2, 0.25)]


@dataclass
class Hit:
    """One MOCK swing: its hidden truth, the three numbers, the camera numbers and the window."""

    hit_id: str
    block: str
    t_contact_s: float  # true contact on the recording's clock
    delta_ms: float  # misalignment: the window and the numbers were read at contact + delta
    truth: dict[str, float]  # tau_ms, nu_ms, swing_deg, roll_deg, back_deg, r0_deg, knock_g, radius_m
    scalars: dict[str, float]  # the three numbers from measure/watch.py
    camera: dict[str, float]  # what a camera would measure (MOCK)
    raw_peak_dps: float  # largest rotation rate on any axis inside the window, before any clipping
    raw_peak_g: float  # largest acceleration on any axis inside the window, before any clipping
    near_peak_dps: float  # the same over the window and 20 ms either side (the samples its flags can see)
    near_peak_g: float
    window: Window
    reasons: list[str] = field(default_factory=list)
    recording: Recording | None = field(default=None, repr=False)  # the even-grid watch recording it came from


@dataclass
class Session:
    """A MOCK session: the usable hits in order, and the ones left out."""

    world: World
    seed: int
    misalign_ms: float
    clipped: bool
    hits: list[Hit]
    left_out: list[dict[str, str]]
    blocks: tuple[str, ...] = BLOCKS
    hits_per_block: int = HITS_PER_BLOCK
    label: str = LABEL

    @property
    def n(self) -> int:
        return len(self.hits)

    @property
    def X(self) -> np.ndarray:
        return np.stack([h.window.data for h in self.hits])

    @property
    def groups(self) -> np.ndarray:
        return np.array([h.block for h in self.hits])

    @property
    def scalars(self) -> np.ndarray:
        return np.array([[h.scalars[c] for c in SCALAR_COLUMNS] for h in self.hits])

    @property
    def camera(self) -> np.ndarray:
        return np.array([[h.camera[c] for c in CAMERA_COLUMNS] for h in self.hits])

    @property
    def nine(self) -> np.ndarray:
        """The nine features the model reads (coach/hit_table.py FEATURE_COLUMNS): three watch, six camera."""
        return np.hstack([self.scalars, self.camera])

    def truth(self, key: str) -> np.ndarray:
        return np.array([h.truth[key] for h in self.hits])

    def window_set(self) -> WindowSet:
        return WindowSet(session=f"mock-seed-{self.seed}", label=LABEL, windows=[h.window for h in self.hits],
                         left_out=self.left_out)


IDENTITY_FIT = ClockFit(offset_s=0.0, drift_ppm=0.0, drift_fitted=False, x_mean=0.0, sxx=0.0, sigma_s=0.002, n=10)


def _draw_swing(block: str, world: World, rng: np.random.Generator) -> dict[str, float]:
    """One swing's hidden truth and camera numbers, always drawn in the same order."""
    sh = SHIFTS[block]
    swing = sh.get("swing", 1.0) * rng.normal(world.swing_mean_deg, world.swing_sd_deg)
    roll = max(2.0, rng.normal(world.roll_mean_deg, world.roll_sd_deg))
    back = rng.normal(world.back_mean_deg + sh.get("back_deg", 0.0), world.back_sd_deg)
    lead = rng.uniform(*world.lead_s)
    tau = rng.normal(world.tau_mean_ms + sh.get("tau_ms", 0.0), world.tau_sd_ms)
    nu = rng.normal(0.0, world.nu_sd_ms)
    r0 = rng.normal(sh.get("r0_deg", 0.0), world.r0_sd_deg)
    knock_g = rng.uniform(*world.knock_g)
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    elbow = rng.normal(145.0 + sh.get("elbow_deg", 0.0), 5.0)
    hand_foot = rng.normal(0.20 + sh.get("hand_foot_m", 0.0), 0.05)
    height = rng.normal(0.60, 0.05)
    shoulder = 25.0 + 0.3 * (back - 70.0) + rng.normal(0.0, 3.0)
    stance = rng.normal(30.0, 5.0)
    speed_noise = rng.normal(0.0, 0.3)
    return {"swing_deg": swing, "roll_deg": roll, "back_deg": back, "lead_s": lead, "tau_ms": tau, "nu_ms": nu,
            "r0_deg": r0, "knock_g": knock_g, "dir_x": direction[0], "dir_y": direction[1], "dir_z": direction[2],
            "elbow_deg": elbow, "hand_foot_m": hand_foot, "contact_height_m": height, "shoulder_turn_deg": shoulder,
            "stance_deg": stance, "speed_noise": speed_noise,
            "radius_m": world.radius_m + world.radius_per_elbow_deg * (elbow - 145.0)}


def _watch_signals(motion: _HitMotion, t: np.ndarray, radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotation rate (rad/s) and user acceleration (m/s^2) in the watch's axes, before noise and knock.

    The watch is a point on a rigid forearm radius_m out along its x from the turning centre:
    a = w x (w x r) + dw/dt x r, all in the watch's own axes.
    """
    to_watch = WATCH_IN_PHONE.inv()
    w = to_watch.apply(motion.gyro(t))
    h = 1e-4
    dw = (to_watch.apply(motion.gyro(t + h)) - to_watch.apply(motion.gyro(t - h))) / (2.0 * h)
    r = np.array([radius_m, 0.0, 0.0])
    acc = np.cross(w, np.cross(w, r)) + np.cross(dw, r)
    return w, acc


def simulate_hit(hit_id: str, block: str, c: float, swing: dict[str, float], world: World, rng: np.random.Generator,
                 delta_ms: float = 0.0, clip: bool = False) -> Hit:
    """One swing's recording, the three numbers read at contact + delta, and the window cut there (MOCK)."""
    motion = _HitMotion(c, swing["swing_deg"], swing["roll_deg"], swing["back_deg"], swing["lead_s"],
                        swing["tau_ms"] / 1000.0, swing["nu_ms"] / 1000.0, swing["r0_deg"], world)
    n_raw = int(round((SPAN_S[1] - SPAN_S[0]) * RAW_RATE_HZ)) + 1
    t_raw = c + SPAN_S[0] + rng.uniform(0.0, 1.0 / RAW_RATE_HZ) + np.arange(n_raw) / RAW_RATE_HZ
    t_raw = np.sort(t_raw + rng.normal(0.0, world.jitter_s, n_raw))
    gyro, acc = _watch_signals(motion, t_raw, swing["radius_m"])
    true_peak = float(np.linalg.norm(gyro, axis=1).max())  # before noise: what a camera's hand speed follows
    direction = np.array([swing["dir_x"], swing["dir_y"], swing["dir_z"]])
    acc_g = acc / G + swing["knock_g"] * knock(t_raw, c, world.knock_rise_s, world.knock_decay_s)[:, None] * direction
    gyro = gyro + rng.normal(0.0, world.gyro_noise_rad_s, gyro.shape)
    acc_g = acc_g + rng.normal(0.0, world.acc_noise_g, acc_g.shape)
    t_read = c + delta_ms / 1000.0
    inside = (t_raw >= t_read + GRID_S[0]) & (t_raw <= t_read + GRID_S[-1])
    near = (t_raw >= t_read + GRID_S[0] - 0.02) & (t_raw <= t_read + GRID_S[-1] + 0.02)
    raw_peak_dps = float(np.degrees(np.abs(gyro[inside])).max())
    raw_peak_g = float(np.abs(acc_g[inside]).max())
    near_peak_dps = float(np.degrees(np.abs(gyro[near])).max())
    near_peak_g = float(np.abs(acc_g[near]).max())
    if clip:  # the watch's own limits: every axis saturates at full scale
        lim = np.radians(GYRO_FULL_SCALE_DPS)
        gyro = np.clip(gyro, -lim, lim)
        acc_g = np.clip(acc_g, -ACC_FULL_SCALE_G, ACC_FULL_SCALE_G)
    # Resample to an even grid from the first time stamp, as wrist/load.py does.
    t = t_raw[0] + np.arange(int(np.floor((t_raw[-1] - t_raw[0]) * RAW_RATE_HZ)) + 1) / RAW_RATE_HZ
    gyro_u = np.column_stack([np.interp(t, t_raw, gyro[:, k]) for k in range(3)])
    acc_u = np.column_stack([np.interp(t, t_raw, acc_g[:, k]) for k in range(3)]) * G
    rots = motion.rotation(t, PHONE_BASE) * WATCH_IN_PHONE
    rec = Recording(t=t, acc=acc_u, gyro=gyro_u, quat=rots.as_quat(), rate_hz=RAW_RATE_HZ, orientation="quaternion",
                    mock=True, source="wristnet.simulate (MOCK)", device="watch")
    track = Track(rec=rec, fit=IDENTITY_FIT, rots=rots, orientation="the watch's own orientation", sign=1, sync={},
                  span_w=(float(t[0]), float(t[-1])))
    nums, why = watch_numbers(track, t_read, Zero(rot=CALIBRATION, pose=None, slip_deg=None, reasons=[]))
    window = cut(t, gyro_u, acc_u, t_read, hit_id=hit_id, block=block, sync_unc_ms=nums.get("sync_unc_ms"),
                 label=LABEL)
    camera = {"elbow_deg": swing["elbow_deg"], "shoulder_turn_deg": swing["shoulder_turn_deg"],
              "stance_deg": swing["stance_deg"], "hand_vs_front_foot_m": swing["hand_foot_m"],
              "hand_speed_mps": 0.45 * true_peak + swing["speed_noise"], "contact_height_m": swing["contact_height_m"]}
    truth = {k: float(swing[k]) for k in ("tau_ms", "nu_ms", "swing_deg", "roll_deg", "back_deg", "r0_deg", "knock_g",
                                          "radius_m")}
    scalars = {k: float(nums[k]) for k in SCALAR_COLUMNS if k in nums}
    return Hit(hit_id=hit_id, block=block, t_contact_s=c, delta_ms=delta_ms, truth=truth, scalars=scalars,
               camera=camera, raw_peak_dps=raw_peak_dps, raw_peak_g=raw_peak_g, near_peak_dps=near_peak_dps,
               near_peak_g=near_peak_g, window=window, reasons=list(why), recording=rec)


def simulate_session(seed: int, world: World = NORMAL, misalign_ms: float = 0.0, clip: bool = False,
                     blocks: tuple[str, ...] = BLOCKS, hits_per_block: int = HITS_PER_BLOCK) -> Session:
    """A MOCK session. The same seed gives the same swings whatever misalign_ms and clip are, so runs pair up."""
    if hits_per_block < 1 or not blocks:
        raise SimulationError("a session needs at least one block of at least one hit")
    unknown = [b for b in blocks if b not in SHIFTS]
    if unknown:
        raise SimulationError(f"unknown block names {unknown}: use names from simulate.BLOCKS")
    rng = np.random.default_rng([seed, 0])
    rng_delta = np.random.default_rng([seed, 1])
    hits: list[Hit] = []
    left_out: list[dict[str, str]] = []
    k = 0
    for block in blocks:
        for j in range(hits_per_block):
            c = 10.0 + HIT_SPACING_S * k + rng.uniform(0.0, 1.0)
            swing = _draw_swing(block, world, rng)
            delta = float(rng_delta.uniform(-misalign_ms, misalign_ms)) if misalign_ms > 0 else 0.0
            hit = simulate_hit(f"{block}-{j + 1:02d}", block, c, swing, world, rng, delta_ms=delta, clip=clip)
            k += 1
            missing = [col for col in SCALAR_COLUMNS if col not in hit.scalars]
            if missing or not hit.window.usable:
                left_out.append({"hit": hit.hit_id, "why": "; ".join(hit.reasons + hit.window.reasons)
                                 or f"no {', '.join(missing)}"})
                continue
            hits.append(hit)
    return Session(world=world, seed=seed, misalign_ms=misalign_ms, clipped=clip, hits=hits, left_out=left_out,
                   blocks=tuple(blocks), hits_per_block=hits_per_block)


# ---- outcome worlds (wall height, m; MOCK) -------------------------------------------------------------------

def _block_offsets(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Each block's own offset in wall height, N(0, 0.05^2) m, one per block in order of play."""
    names = list(dict.fromkeys(groups.tolist()))
    u = dict(zip(names, rng.normal(0.0, WALL_BLOCK_SD_M, len(names))))
    return np.array([u[g] for g in groups.tolist()])


def within_sd(values: np.ndarray, groups: np.ndarray) -> float:
    """The pooled spread of values within blocks."""
    resid = values.astype(float).copy()
    for g in np.unique(groups):
        m = groups == g
        resid[m] -= resid[m].mean()
    dof = values.size - np.unique(groups).size
    return float(np.sqrt((resid ** 2).sum() / max(dof, 1)))


def planted_wall(session: Session, share: float, rng: np.random.Generator) -> np.ndarray:
    """Wall height where tau carries `share` of the spread within blocks (the planted signal; share 0 is the null).

    y = 1.75 + u_block + gamma (tau - 10 ms) + e, gamma = 0.24 sqrt(share) / 12 m per ms, e ~ N(0, 0.24^2 (1 - share)).
    At share 0.25 that is 1 cm of wall height per ms of roll timing.
    """
    if not 0.0 <= share <= 1.0:
        raise SimulationError(f"share must be between 0 and 1, not {share}")
    w = session.world
    gamma = WALL_WITHIN_SD_M * np.sqrt(share) / w.tau_sd_ms
    noise = rng.normal(0.0, WALL_WITHIN_SD_M * np.sqrt(1.0 - share), session.n)
    return WALL_MEAN_M + _block_offsets(session.groups, rng) + gamma * (session.truth("tau_ms") - w.tau_mean_ms) + noise


def scalar_wall(session: Session, share: float, rng: np.random.Generator,
                column: str = "forearm_roll_deg") -> np.ndarray:
    """Wall height that depends on one of the three numbers only (its measured value), `share` of the spread."""
    x = session.scalars[:, SCALAR_COLUMNS.index(column)]
    z = (x - x.mean()) / within_sd(x, session.groups)
    noise = rng.normal(0.0, np.sqrt(1.0 - share), session.n)
    return WALL_MEAN_M + _block_offsets(session.groups, rng) + WALL_WITHIN_SD_M * (np.sqrt(share) * z + noise)


def tau_and_roll_wall(session: Session, rng: np.random.Generator) -> np.ndarray:
    """Wall height with a quarter of its spread on tau and a quarter on the measured forearm roll."""
    w = session.world
    zt = (session.truth("tau_ms") - w.tau_mean_ms) / w.tau_sd_ms
    x = session.scalars[:, SCALAR_COLUMNS.index("forearm_roll_deg")]
    zr = (x - x.mean()) / within_sd(x, session.groups)
    noise = rng.normal(0.0, np.sqrt(0.5), session.n)
    return WALL_MEAN_M + _block_offsets(session.groups, rng) + WALL_WITHIN_SD_M * (0.5 * zt + 0.5 * zr + noise)


def paired(session: Session, misalign_ms: float = 0.0, clip: bool = False) -> Session:
    """The same swings again, read with another misalignment or clipping: for paired comparisons."""
    return simulate_session(session.seed, world=session.world, misalign_ms=misalign_ms, clip=clip,
                            blocks=session.blocks, hits_per_block=session.hits_per_block)


__all__ = ["BLOCKS", "CAMERA_COLUMNS", "CHANNELS", "FAST", "HITS_PER_BLOCK", "Hit", "LABEL", "NORMAL",
           "SCALAR_COLUMNS", "SHIFTS", "Session", "SimulationError", "World", "paired", "planted_wall", "scalar_wall",
           "simulate_hit", "simulate_session", "tau_and_roll_wall", "within_sd"]
