"""The names, settings and records the fusion package shares. Owner: aryan.

    SOLVED, BONES, GROUPS      the 12 joints the estimator solves, the 12 bones between them, and each joint's group
    FusionConfig               every setting of fuse(), with the design's defaults
    WatchWindow                the watch's gyro around one swing, on the video's clock
    FusionError                bad input, said in plain words

Joint numbers are MediaPipe's (physics/skeleton.py). The swing file's frame is used throughout: metres,
hip-centred, y up, and z is the camera's depth axis (away from the phone).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REPORT_ONLY = True  # nothing in this package feeds the coach, the trial runner or the hit table
MEASURED, PREDICTED, MOCK = "MEASURED", "PREDICTED", "MOCK"


def fused_label(inputs_label: str) -> str:
    """The label of a number the estimator made from inputs labelled `inputs_label`: it is the estimator's output,
    so PREDICTED for recorded (MEASURED) inputs; MOCK stays MOCK and PREDICTED stays PREDICTED."""
    return PREDICTED if inputs_label == MEASURED else inputs_label


L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 23, 24, 25, 26, 27, 28
N_LANDMARKS = 33

# The joints the estimator solves, in the order their unknowns are stored.
SOLVED: tuple[int, ...] = (L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)
SLOT: dict[int, int] = {j: i for i, j in enumerate(SOLVED)}  # MediaPipe joint number -> place in SOLVED

# The bones (MediaPipe joint numbers): shoulders, hips, the two trunk sides, then each limb from the trunk outwards.
BONES: tuple[tuple[int, int], ...] = (
    (L_SH, R_SH), (L_HIP, R_HIP), (L_SH, L_HIP), (R_SH, R_HIP),
    (L_SH, L_EL), (L_EL, L_WR), (R_SH, R_EL), (R_EL, R_WR),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
)
BONE_NAMES: tuple[str, ...] = tuple(f"{a}-{b}" for a, b in BONES)

# The motion prior's strength q is set once per group of joints.
GROUPS: tuple[str, ...] = ("arm", "trunk", "leg")
GROUP_OF: dict[int, str] = {
    L_SH: "trunk", R_SH: "trunk", L_HIP: "trunk", R_HIP: "trunk",
    L_EL: "arm", R_EL: "arm", L_WR: "arm", R_WR: "arm",
    L_KNEE: "leg", R_KNEE: "leg", L_ANKLE: "leg", R_ANKLE: "leg",
}
ARM: dict[str, dict[str, int]] = {
    "R": {"sh": R_SH, "el": R_EL, "wr": R_WR},
    "L": {"sh": L_SH, "el": L_EL, "wr": L_WR},
}

# Which solved segment carries each of the other 21 landmarks: (kind, joints of the segment).
# "trunk" uses both shoulders and the hip centre; a "limb" uses the two joints of one bone, the second
# being the end the landmark hangs from.
CARRIED: dict[int, tuple[str, tuple[int, ...]]] = {
    **{j: ("trunk", (L_SH, R_SH)) for j in range(0, 11)},
    **{j: ("limb", (L_EL, L_WR)) for j in (17, 19, 21)},
    **{j: ("limb", (R_EL, R_WR)) for j in (18, 20, 22)},
    **{j: ("limb", (L_KNEE, L_ANKLE)) for j in (29, 31)},
    **{j: ("limb", (R_KNEE, R_ANKLE)) for j in (30, 32)},
}


class FusionError(ValueError):
    """Input the estimator can't use: wrong shapes, times out of order, too few joints seen."""


def nominal_mounting(hand: str) -> np.ndarray:
    """The watch-to-forearm rotation when the watch is strapped the usual way (reference/virtual_watch.py).

    The forearm's own axes: e1 from the elbow to the wrist, e3 out of the back of the wrist, e2 = e3 x e1.
    The watch's axes with the Digital Crown setting "right": z out of its face (the back of the wrist), and x
    along the forearm, towards the elbow on a right wrist and towards the hand on a left wrist. So a right
    wrist's watch is the forearm's axes turned half a turn about e3, and a left wrist's watch is the forearm's
    axes as they are."""
    if hand == "R":
        return np.diag([-1.0, -1.0, 1.0])
    if hand == "L":
        return np.eye(3)
    raise FusionError(f"hand must be 'R' or 'L', not {hand!r}")


def pronation_sign(hand: str) -> float:
    """+1 or -1: the forearm's turn rate about e1 (elbow to wrist) times this is roll with pronation as +,
    the hit table's sign for roll_rate_dps (reference/watch.py)."""
    if hand not in ("R", "L"):
        raise FusionError(f"hand must be 'R' or 'L', not {hand!r}")
    return -1.0 if hand == "R" else 1.0


@dataclass(frozen=True)
class WatchWindow:
    """The watch's gyro around one swing.

    t: (n,) sample times in seconds on the same clock as the swing's frame times (the phone's audio clock).
    gyro: (n, 3) turn rates about the watch's own x, y, z in rad/s (what Core Motion's rotationRate gives)."""

    t: np.ndarray
    gyro: np.ndarray
    range_dps: float = 2000.0  # Apple Watch Series 4: readings stop at +-2000 deg/s
    sync_unc_s: float = 0.0  # how far the clock mapping could be off (the hit table's sync_unc_ms / 1000)
    mounting: np.ndarray | None = None  # the nominal watch-to-forearm rotation; None = nominal_mounting(hand)
    mock: bool = False
    source: str = ""

    def __post_init__(self) -> None:
        t = np.asarray(self.t, dtype=float)
        g = np.asarray(self.gyro, dtype=float)
        if t.ndim != 1 or g.shape != (t.size, 3):
            raise FusionError(f"a watch window needs n times and an (n, 3) gyro array, not {t.shape} and {g.shape}")
        if t.size < 2 or not np.all(np.diff(t) > 0) or not np.isfinite(t).all() or not np.isfinite(g).all():
            raise FusionError("a watch window needs at least two samples with finite values and increasing times")


@dataclass(frozen=True)
class FusionConfig:
    """Every setting of fuse(). The defaults are the design's; None means "work it out from the swing"."""

    # The camera (the pose model's joints).
    sd_plane: float | None = None  # m, noise across the image; None = estimated from the swing
    kappa: float | None = None  # sd_depth / sd_plane; None = estimated from the swing
    kappa_default: float = 4.0  # used when the swing has too few frames to estimate it
    sd_floor: float = 0.002  # m, the smallest noise the estimate may claim
    huber_k: float = 2.5  # the Huber loss turns linear beyond this many sd
    visibility_gain: float = 2.0  # a joint at visibility v has its sd multiplied by 1 + gain * (1 - v)
    depth_bias: bool = True  # try a slowly wandering depth error per joint (first-order Markov) and keep it
    #                          when the swing's own data prefer it (fusion/noise.py); False = white noise only
    depth_bias_sd: float | None = None  # m, its long-run size; None = estimated from the swing
    depth_bias_tau_s: float | None = None  # s, its correlation time; None = estimated from the swing

    # The motion prior: white noise on acceleration, strength q (m^2 / s^3) per joint group.
    q: dict[str, float] | None = None  # {"arm": .., "trunk": .., "leg": ..}; None = estimated from the swing
    q_bounds: tuple[float, float] = (1e-2, 1e5)
    q_per: str = "group"  # "group": one q per joint group (the design); "joint": one per joint
    q_frames: str = "dense"  # the frames the scales are fitted on: "dense" = the stretch the swing file keeps
    #                          at the full frame rate, where the swing happens; "all" = every frame

    # The bones.
    bone_sd: float = 0.002  # m
    bone_prior_sd: float = 0.05  # m, the weak prior on each length at the robust median of the raw lengths
    hip_centre_sd: float | None = 0.001  # m: the hip centre is the origin of the swing file's frame; None = off

    # The watch's gyro.
    gyro_noise_dps: float = 2.0  # white noise of one sample, deg/s
    axis_sd_deg: float = 1.0  # how closely the forearm's own e1 follows the line from elbow to wrist
    mount_prior_sd_deg: float = 30.0
    gyro_bias_prior_dps: float = 1.0
    saturation: float = 0.98  # an interval holding a sample at this share of the range gets no gyro factor
    rate_prior_dps: float = 3000.0  # a weak prior on the forearm's turn rate: keeps a clipped stretch well posed
    estimate_offset: bool = False  # also solve the watch-to-video clock offset (prior sd = watch.sync_unc_s)
    offset_prior_floor_s: float = 0.0005
    offset_margin_s: float = 0.02  # with the offset solved, gaps this near the gyro's first or last sample are left out

    # The solver.
    max_iterations: int = 40
    cost_tol: float = 1e-7  # stop when the next step would lower the cost by less than this share of it

    extra: dict[str, float] = field(default_factory=dict)  # room for a new source's own settings


__all__ = ["ARM", "BONES", "BONE_NAMES", "CARRIED", "GROUPS", "GROUP_OF", "MEASURED", "MOCK", "N_LANDMARKS",
           "PREDICTED", "REPORT_ONLY", "SLOT", "SOLVED", "FusionConfig", "FusionError", "WatchWindow",
           "fused_label", "nominal_mounting", "pronation_sign"]
