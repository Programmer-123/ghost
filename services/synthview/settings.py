"""Every render setting, look range, world and seed synthview uses, each with where it comes from. Owner: aryan.

Nothing in the repo measures how aryan's court looks on camera, so almost every level here is ASSUMED. Each
field's source is in SOURCES; `describe()` prints them all, and validate prints that table before any result.

    RenderSettings     fixed settings: frame size, frame rate, clip length, body, racket, court and ball sizes
    ColourDraws        the colour ranges drawn per clip that every look shares (wall hue, clothes, racket, ball)
    LookRanges         the range each per-clip look setting is drawn from (court and clothing colours,
                       lighting, camera, exposure, noise, compression)
    TRAIN, HELD_OUT, FIXED, MISMATCH   the four registered look ranges (see the doc, section 2)
    Seeds              development seeds kept apart from validate's train, calibration and test seeds

The held-out look (V4) and the mismatch world were registered here before any head was trained.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

from physics.ball import BALL_DIAMETER_M

# racket/model.py's ASSUMED racket sizes, written here as numbers (racket is a frontier package; not imported).
RACKET_LENGTH_M, HEAD_WIDTH_M, THROAT_M = 0.686, 0.200, 0.345

NO_SOURCE = "ASSUMED, no source"


@dataclass(frozen=True)
class RenderSettings:
    """Settings every clip shares."""

    width: int = 640  # the spec's render size; the V3 bar is in pixels at this size
    height: int = 360
    fps: float = 240.0  # the iPhone films at 240 fps (docs/showcase/SHOWCASE.md)
    n_frames: int = 32  # frames per clip
    contact_lo: int = 8  # the contact frame is drawn uniformly from [contact_lo, contact_hi) ...
    contact_hi: int = 24  # ... so a head can't learn one fixed place
    focal_ref_px: float = 1400.0  # pipeline/process.py: the repo's own focal guess at 1920 px wide (itself a guess)
    focal_ref_width: float = 1920.0
    # Body capsule radii in metres (ASSUMED, no source): what makes the stick figure a body.
    r_torso: float = 0.11
    r_shoulder_line: float = 0.07
    r_hip_line: float = 0.10
    r_upper_arm: float = 0.045
    r_forearm: float = 0.035
    r_hand: float = 0.045
    r_thigh: float = 0.075
    r_shank: float = 0.050
    r_foot: float = 0.045
    r_head: float = 0.105
    r_neck: float = 0.050
    # The racket and the ball.
    racket_length_m: float = RACKET_LENGTH_M  # racket/model.py (ASSUMED there: the 686 mm limit)
    head_width_m: float = HEAD_WIDTH_M  # racket/model.py (ASSUMED there)
    throat_m: float = THROAT_M  # racket/model.py (ASSUMED there): where the hoop starts, from the butt
    hand_from_butt_m: float = 0.10  # ASSUMED, no source: where the hand holds the grip
    hand_from_wrist_m: float = 0.07  # ASSUMED, no source: the hand's middle, past the wrist joint
    r_shaft_m: float = 0.012  # ASSUMED, no source
    ball_radius_m: float = BALL_DIAMETER_M / 2.0  # physics/ball.py: 40 mm ball
    ball_speed_ratio: float = 1.31  # physics/ball.py: ball speed is about 1.31 x racket-head speed (an estimate)
    ball_in_speed: tuple[float, float] = (8.0, 14.0)  # m/s, the ball coming to the player (ASSUMED, no source)
    # Moved here from render.py and scene.py after the review, so they print; every value is unchanged.
    r_torso_side: float = 0.08  # ASSUMED, no source: the capsules down each side of the torso
    hoop_thickness_m: float = 0.009  # ASSUMED, no source: the racket hoop's drawn thickness
    wall_height_m: float = 5.5  # ASSUMED, no source: how high the walls are drawn
    line_width_m: float = 0.05  # ASSUMED, no source: court line width
    ankle_above_floor_m: float = 0.08  # ASSUMED, no source: the lower ankle's height above the floor
    heel_toe_drop_m: float = 0.05  # ASSUMED, no source: heels and toes drawn this far below their joints
    aim_below_mid_body_m: float = 0.15  # ASSUMED, no source: the camera aims this far below the mid-body
    ball_out_aim_x: tuple[float, float] = (-0.08, 0.08)  # ASSUMED, no source: the ball's aim after contact ...
    ball_out_aim_y: tuple[float, float] = (0.02, 0.12)  # ... sideways and up, per unit towards the front wall
    ball_out_head_share: float = 0.3  # ASSUMED, no source: the outgoing direction is 0.3 head path, 0.7 aim
    ball_out_speed_clip: tuple[float, float] = (15.0, 60.0)  # ASSUMED, no source: m/s limits after contact
    ball_in_dir_x: tuple[float, float] = (-0.15, 0.15)  # ASSUMED, no source: the incoming ball's direction ...
    ball_in_dir_y: tuple[float, float] = (-0.25, 0.15)  # ... sideways and up, per unit towards the back wall


@dataclass(frozen=True)
class ColourDraws:
    """The per-clip colour draws that are the same for every look (scene.draw_look), HSV like LookRanges; moved
    here after the review so they print. Every value is unchanged, and so is the order they are drawn in."""

    wall_hue: tuple[float, float] = (0.0, 360.0)
    line_sat: tuple[float, float] = (0.65, 0.9)
    shirt_hue: tuple[float, float] = (0.0, 360.0)
    shirt_sat: tuple[float, float] = (0.0, 0.9)
    shorts_hue: tuple[float, float] = (0.0, 360.0)
    shorts_sat: tuple[float, float] = (0.0, 0.7)
    shorts_val: tuple[float, float] = (0.1, 0.8)
    shoe_hue: tuple[float, float] = (0.0, 360.0)
    shoe_sat: tuple[float, float] = (0.0, 0.3)
    shoe_val: tuple[float, float] = (0.7, 1.0)
    racket_hue: tuple[float, float] = (0.0, 360.0)
    racket_sat: tuple[float, float] = (0.3, 0.9)
    racket_val: tuple[float, float] = (0.2, 0.8)
    ball_val: tuple[float, float] = (0.04, 0.12)
    skin_light_bgr: tuple[float, float, float] = (170.0, 195.0, 235.0)  # skin_tone 0
    skin_dark_bgr: tuple[float, float, float] = (45.0, 70.0, 105.0)  # skin_tone 1


COLOURS = ColourDraws()


@dataclass(frozen=True)
class LookRanges:
    """The (low, high) range of each per-clip look setting. Colours are HSV: hue in degrees, sat and val 0 to 1."""

    name: str = "train"
    floor_hue: tuple[float, float] = (18.0, 38.0)  # wood
    floor_sat: tuple[float, float] = (0.30, 0.60)
    floor_val: tuple[float, float] = (0.55, 0.85)
    wall_sat: tuple[float, float] = (0.0, 0.08)
    wall_val: tuple[float, float] = (0.80, 0.97)
    line_hue: tuple[float, float] = (-8.0, 8.0)  # red lines
    line_val: tuple[float, float] = (0.55, 0.85)
    light_gain: tuple[float, float] = (0.80, 1.15)
    light_warmth: tuple[float, float] = (0.92, 1.08)  # red x w, blue / w
    vignette: tuple[float, float] = (0.0, 0.30)
    cam_height_m: tuple[float, float] = (1.0, 1.6)
    cam_from_front_m: tuple[float, float] = (8.9, 9.6)
    cam_from_fh_wall_m: tuple[float, float] = (2.4, 3.6)
    spot_from_front_m: tuple[float, float] = (4.5, 6.0)
    spot_from_fh_wall_m: tuple[float, float] = (0.7, 1.5)
    aim_jitter_deg: tuple[float, float] = (-3.0, 3.0)
    roll_deg: tuple[float, float] = (-2.0, 2.0)
    focal_scale: tuple[float, float] = (0.95, 1.05)
    k1: tuple[float, float] = (-0.04, 0.04)
    exposure_s: tuple[float, float] = (1.0 / 960.0, 1.0 / 480.0)
    noise_sd: tuple[float, float] = (1.5, 5.0)  # 8-bit levels
    jpeg_quality: tuple[float, float] = (70.0, 92.0)
    shirt_val: tuple[float, float] = (0.20, 0.95)
    skin_tone: tuple[float, float] = (0.0, 1.0)  # 0 light to 1 dark
    racket_tilt_deg: tuple[float, float] = (-25.0, 10.0)  # at contact: the head below (-) or above the hand
    racket_yaw_deg: tuple[float, float] = (-15.0, 20.0)  # at contact: turned from the side wall towards the front


SOURCES: dict[str, str] = {
    "width": "the spec (640x360)", "height": "the spec (640x360)",
    "fps": "docs/showcase/SHOWCASE.md: 240 fps",
    "n_frames": "a design choice (32 frames = 133 ms)",
    "contact_lo": "a design choice", "contact_hi": "a design choice",
    "focal_ref_px": "pipeline/process.py: 1400 px at 1920 wide, the repo's own guess (ASSUMED there)",
    "focal_ref_width": "pipeline/process.py",
    "racket_length_m": "racket/model.py's value (ASSUMED there: the 686 mm limit)",
    "head_width_m": "racket/model.py's value (ASSUMED there)",
    "throat_m": "racket/model.py's value (ASSUMED there)",
    "ball_radius_m": "physics/ball.py (40 mm ball)",
    "ball_speed_ratio": "physics/ball.py (an estimate there)",
    "cam_height_m": "acoustic/geometry.py ASSUMED geometry: 1.3 m; the range is ASSUMED, no source",
    "cam_from_front_m": "acoustic/geometry.py ASSUMED geometry: 9.5 m (spot A); the range is ASSUMED, no source",
    "cam_from_fh_wall_m": "acoustic/geometry.py ASSUMED geometry: 3.2 m (centre); the range is ASSUMED, no source",
    "spot_from_front_m": "acoustic/geometry.py ASSUMED geometry: 5.0 m; the range is ASSUMED, no source",
    "spot_from_fh_wall_m": "acoustic/geometry.py ASSUMED geometry: 1.0 m; the range is ASSUMED, no source",
    "focal_scale": "around pipeline/process.py's guess; the range is ASSUMED, no source",
}


def source(name: str) -> str:
    """Where one setting comes from."""
    return SOURCES.get(name, NO_SOURCE)


TRAIN = LookRanges()

# V4's held-out look: court colour, lighting and camera height, none of which TRAIN ever draws.
HELD_OUT = replace(TRAIN, name="held-out", floor_hue=(195.0, 225.0), floor_sat=(0.20, 0.40),
                   light_gain=(0.50, 0.62), light_warmth=(0.80, 0.86), cam_height_m=(1.9, 2.1))


def _mid(r: tuple[float, float]) -> tuple[float, float]:
    m = 0.5 * (r[0] + r[1])
    return (m, m)


# One fixed look (every look setting at the middle of TRAIN's range), for V4's REPORT row.
FIXED = replace(TRAIN, name="fixed", **{f.name: _mid(getattr(TRAIN, f.name)) for f in fields(TRAIN)
                                        if f.name != "name"})

# The mismatch world, registered before any result: exposure 1/240 s, twice the top of the ASSUMED range.
MISMATCH = replace(TRAIN, name="mismatch", exposure_s=(1.0 / 240.0, 1.0 / 240.0))

LOOKS: dict[str, LookRanges] = {r.name: r for r in (TRAIN, HELD_OUT, FIXED, MISMATCH)}


@dataclass(frozen=True)
class Plan:
    """How many clips each check renders. PLAN is the registered one; tests use a small one."""

    n_train: int = 150
    n_calib: int = 40
    n_test: int = 100  # V1 checks every frame of every test clip
    n_heldout: int = 60
    n_fixed_train: int = 150
    n_fixed_test: int = 50
    n_mismatch: int = 50


PLAN = Plan()

# Seed bases. Each group of a seed set k takes base + 10000 * k + i. Development seeds sit far apart.
SEED_BASE: dict[str, int] = {"train": 100000, "calib": 200000, "test": 300000, "heldout": 400000,
                             "fixed_train": 500000, "fixed_test": 600000, "mismatch": 700000}
DEV_BASE = 900000  # development seeds: 900000 to 900999, used only by devtune and tests
DEV_COUNT = 1000


@dataclass(frozen=True)
class Seeds:
    """The seeds of one seed set."""

    k: int
    groups: dict[str, tuple[int, ...]] = field(default_factory=dict)


def seeds(k: int, plan: Plan = PLAN) -> Seeds:
    """Seed set k: disjoint groups, never overlapping the development seeds."""
    if not 0 <= k <= 8:
        raise ValueError("--seed-set must be a whole number from 0 to 8")
    sizes = {"train": plan.n_train, "calib": plan.n_calib, "test": plan.n_test, "heldout": plan.n_heldout,
             "fixed_train": plan.n_fixed_train, "fixed_test": plan.n_fixed_test, "mismatch": plan.n_mismatch}
    groups = {g: tuple(SEED_BASE[g] + 10000 * k + i for i in range(n)) for g, n in sizes.items()}
    return Seeds(k=k, groups=groups)


def dev_seeds(n: int, offset: int = 0) -> tuple[int, ...]:
    """n development seeds starting at DEV_BASE + offset."""
    if offset < 0 or offset + n > DEV_COUNT:
        raise ValueError("development seeds run from 900000 to 900999")
    return tuple(DEV_BASE + offset + i for i in range(n))


def describe(render: RenderSettings = RenderSettings()) -> list[str]:
    """One line per setting: name, value, source. Every look range's TRAIN, HELD_OUT and MISMATCH values."""
    out = []
    for f in fields(render):
        out.append(f"{f.name} = {getattr(render, f.name)}  ({source(f.name)})")
    for f in fields(TRAIN):
        if f.name == "name":
            continue
        vals = {r.name: getattr(r, f.name) for r in (TRAIN, HELD_OUT, MISMATCH)}
        txt = f"train {_fmt(vals['train'])}"
        if vals["held-out"] != vals["train"]:
            txt += f", held-out {_fmt(vals['held-out'])}"
        if vals["mismatch"] != vals["train"]:
            txt += f", mismatch {_fmt(vals['mismatch'])}"
        out.append(f"{f.name}: {txt}  ({source(f.name)})")
    for f in fields(COLOURS):
        v = getattr(COLOURS, f.name)
        txt = _fmt(v) if len(v) == 2 else str(v)
        out.append(f"colour {f.name}: {txt}, every look  ({source('colour_' + f.name)})")
    return out


def _fmt(r: tuple[float, float]) -> str:
    return f"{r[0]:.4g} to {r[1]:.4g}" if r[0] != r[1] else f"{r[0]:.4g}"


__all__ = ["COLOURS", "ColourDraws", "DEV_BASE", "DEV_COUNT", "FIXED", "HELD_OUT", "LOOKS", "LookRanges",
           "MISMATCH", "NO_SOURCE", "PLAN", "Plan", "RenderSettings", "SEED_BASE", "SOURCES", "Seeds", "TRAIN",
           "describe", "dev_seeds", "seeds", "source"]
