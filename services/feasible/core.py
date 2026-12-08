"""The feasible package's fixed settings, ASSUMED tables, labels and records. Owner: aryan.

Every setting below was fixed before any validate run (devtune.py shows the sweep on development seeds that
validate never uses). Every unmeasured number is ASSUMED and is printed with that word beside it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

REPORT_ONLY = True
REPORT_ONLY_LINE = ("Report only: nothing in the coach, the trials, the measuring code, the model or the web app "
                    "reads this, and it never changes a ghost or a fix.")
MOCK, PREDICTED, MEASURED, ASSUMED = "MOCK", "PREDICTED", "MEASURED", "ASSUMED"
FEASIBLE, STRETCH, INFEASIBLE = "FEASIBLE", "STRETCH", "INFEASIBLE"
UNUSABLE = "UNUSABLE"  # every check that could decide was dropped (real data only): no verdict

# ---- settings fixed before any results (devtune.py, development seeds only) --------------------------------
FILTER_MS = 25.0  # Savitzky-Golay window, ms (an odd number of frames covering at least this long)
FILTER_ORDER = 3  # its polynomial order
WINDOW_MS = (150.0, 100.0)  # the analysis window around contact: the measuring step's full-rate run
QUANTILE = 0.95  # each limit is this quantile of the player's own swings ...
MARGIN = 0.15  # ... plus this share (of the limit, or of the range of motion's width)
STRETCH_SHARE = 0.10  # an excess up to this share of a limit is STRETCH; above it, INFEASIBLE
MIN_SWINGS = 10  # swings a player needs for a player envelope; fewer: the ASSUMED population ranges only
BONE_TOL = 0.02  # a bone may change length by this share of the base swing's median length (contact_shift's chord)
GAP_FRAMES = 3  # a missing run of at most this many frames is filled by straight lines; longer runs drop the joint

# devtune.py's sweep (development seeds only): the grid the filter and the margin were chosen from.
DEV_BASE = 900_000
DEV_FILTERS_MS = (25.0, 41.0, 61.0)
DEV_MARGINS = (0.05, 0.10, 0.15, 0.20)

# The joints, hips out to the hand. Each is a hinge angle the repo's own code computes (physics/metrics.py).
JOINTS = ("knee", "hip", "trunk", "shoulder_turn", "shoulder", "elbow", "wrist")
JOINT_WORDS = {
    "knee": "front knee inside angle (hip-knee-ankle)",
    "hip": "front hip inside angle (shoulder-hip-knee)",
    "trunk": "trunk lean from the vertical (hip centre to shoulder centre)",
    "shoulder_turn": "shoulder line heading from its heading at contact (physics.metrics.shoulder_yaw)",
    "shoulder": "hitting shoulder inside angle (hip-shoulder-elbow)",
    "elbow": "hitting elbow inside angle (physics.metrics.elbow_angle)",
    "wrist": "hitting wrist inside angle (physics.metrics.wrist_angle)",
}
CHAIN = ("shoulder_turn", "shoulder", "elbow", "wrist")  # the joints the inverse dynamics gives a power for
QUANTITIES = ("rom", "speed", "accel", "power")
UNITS = {"rom": "deg", "speed": "deg/s", "accel": "deg/s^2", "power": "W"}

# ---- ASSUMED tables ------------------------------------------------------------------------------------------
# de Leva P. (1996) Adjustments to Zatsiorsky-Seluyanov's segment inertia parameters. J Biomech 29(9):1223-1230,
# Table 4, male. mass = share of body mass; com = from the proximal end, share of segment length; r = radius of
# gyration about the axis the segment turns on here, share of segment length.
ANTHRO = {
    "trunk": {"mass": 0.4346, "com": None, "r": 0.171},  # r: longitudinal (the trunk turns about its length)
    "upper_arm": {"mass": 0.0271, "com": 0.5772, "r": 0.285},
    "forearm": {"mass": 0.0162, "com": 0.4574, "r": 0.276},
    "hand": {"mass": 0.0061, "com": 0.7900, "r": 0.628},
}
ANTHRO_SOURCE = "de Leva 1996 (J Biomech 29:1223), Table 4, male"
BODY_MASS_KG = 70.0  # ASSUMED unless the session's session.yaml gives body_mass_kg
TRUNK_LENGTH_SHARE = 1.0  # ASSUMED: the trunk's length is the measured spine (hip centre to shoulder centre)
RACKET = {"mass_kg": 0.150, "length_m": 0.686, "com_m": 0.36}  # ASSUMED: a squash racket, grip at the wrist

# ASSUMED population ranges of motion, inside angles in degrees (180 = straight), converted from the AAOS normal
# values (Greene WB, Heckman JD, eds. The Clinical Measurement of Joint Motion. AAOS 1994) and rounded:
# knee flexion 140, hip flexion 120, thoracolumbar flexion 90, elbow flexion 145, wrist flexion 80 and
# extension 70 (so the hand can sit 100 deg from the forearm line at most). Shoulder turn has no population range.
POP_ROM_REGISTERED = {
    "knee": (40.0, 180.0),
    "hip": (60.0, 180.0),
    "trunk": (0.0, 90.0),
    "shoulder": (0.0, 180.0),
    "elbow": (35.0, 180.0),
    "wrist": (100.0, 180.0),
}
# The wrist was taken out after the review saw the real output: the repo's wrist angle (physics.metrics wrist_angle,
# elbow-wrist-index from MediaPipe) is not the anatomical wrist angle, so a population range says nothing about it.
POP_ROM = {j: r for j, r in POP_ROM_REGISTERED.items() if j != "wrist"}
POP_ROM_LEFT_OUT = ("wrist", "the MediaPipe elbow-wrist-index angle is not anatomical; taken out after the review saw "
                    "the real output")
POP_ROM_SOURCE = "AAOS normal ranges (Greene and Heckman 1994), turned into inside angles and rounded"

# ASSUMED joint noise for F3: mechanics/chain.py ChainSettings, noise_m 0.005 m a coordinate a frame, three times
# larger along the camera's depth axis (z). The repo states it there as ASSUMED; nothing in the repo measures it.
NOISE_M = 0.005
NOISE_DEPTH_FACTOR = 3.0
NOISE_SOURCE = "mechanics/chain.py ChainSettings (noise_m 0.005, depth_factor 3.0), itself ASSUMED"


class FeasibleError(ValueError):
    """Something the feasible package can't do as asked; the message says what to do instead."""


class SwingInputError(FeasibleError):
    """A swing file or a session can't be read: missing, damaged, or the wrong shape."""


@dataclass(frozen=True)
class Signals:
    """One swing's joint signals inside the analysis window. Arrays are (frames,) in degrees and seconds."""

    angle: dict[str, object]  # joint -> np.ndarray of angles (deg), NaN-free, or None when not measurable
    speed: dict[str, object]  # joint -> np.ndarray (deg/s)
    accel: dict[str, object]  # joint -> np.ndarray (deg/s^2)
    power: dict[str, object]  # chain joint -> np.ndarray (W), or None
    fps: float
    hand: str
    bones: object  # (frames, bones) bone lengths of the whole even run (physics.skeleton.bone_lengths)
    peak_time: dict[str, float] = field(default_factory=dict)  # joint -> time of its peak speed (s from contact)
    win: tuple[int, int] | None = None  # (first, stop) frames of the analysis window inside `bones`

    def measurable(self) -> list[str]:
        return [j for j in JOINTS if self.angle.get(j) is not None]


@dataclass(frozen=True)
class Limit:
    """One limit of an envelope: a range (rom) or a peak (speed, accel, power)."""

    joint: str
    quantity: str
    low: float | None  # rom only
    high: float
    source: str  # "player" or "population (ASSUMED)"
    n: int  # swings it was built from (0 for the population table)


@dataclass(frozen=True)
class Excess:
    """How far one check is past its limit: share of the limit (peaks) or of the range's width (rom)."""

    joint: str
    quantity: str
    value: float  # the ghost's own number (its extreme angle, or its peak)
    limit: float  # the bound it is compared with
    share: float  # <= 0 inside; > 0 past the limit by that share


@dataclass(frozen=True)
class Verdict:
    """A ghost's verdict against one envelope."""

    verdict: str  # FEASIBLE, STRETCH or INFEASIBLE
    binding_joint: str | None
    binding_quantity: str | None
    excess_pct: float  # the binding check's excess in % (<= 0 when every check holds)
    checks: tuple[Excess, ...]
    bones_ok: bool | None  # None when no base swing was given
    bone_change: float | None  # the largest bone change, share of the base median
    order_kept: bool | None  # REPORT only: the proximal-to-distal order of peak speeds
    population_only: bool  # True when only the ASSUMED population ranges of motion were checked
    n_checks: int = 0  # limit checks that decided the verdict (bones not counted)
    dropped: tuple[Excess, ...] = ()  # checks left out because the base swing itself breaks them (real data)
    report_checks: tuple[Excess, ...] = ()  # checks printed beside the verdict as REPORT, not deciding it
    bone_rule: str = "fixed"  # "fixed" (the review's one-sided rule) or "registered" (frame by frame, window)


__all__ = ["ANTHRO", "ANTHRO_SOURCE", "ASSUMED", "BODY_MASS_KG", "BONE_TOL", "CHAIN", "DEV_BASE", "DEV_FILTERS_MS",
           "DEV_MARGINS", "Excess", "FEASIBLE",
           "FILTER_MS", "FILTER_ORDER", "FeasibleError", "GAP_FRAMES", "INFEASIBLE", "JOINTS", "JOINT_WORDS",
           "Limit", "MARGIN", "MEASURED", "MIN_SWINGS", "MOCK", "NOISE_DEPTH_FACTOR", "NOISE_M", "NOISE_SOURCE",
           "POP_ROM", "POP_ROM_LEFT_OUT", "POP_ROM_REGISTERED", "POP_ROM_SOURCE", "PREDICTED", "QUANTILE",
           "QUANTITIES", "RACKET", "REPORT_ONLY",
           "REPORT_ONLY_LINE", "STRETCH", "STRETCH_SHARE", "Signals", "SwingInputError", "TRUNK_LENGTH_SHARE",
           "UNITS", "UNUSABLE", "Verdict", "WINDOW_MS"]
