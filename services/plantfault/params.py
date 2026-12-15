"""Every ASSUMED number behind the planted-fault test, in one place. Owner: aryan.

Nothing here is measured. The arm, the ball, the faults, the fixes, the deck's make-up and the scoring weights are
all ASSUMED (chosen by hand to be plausible for a club squash drive), and everything the simulation makes from them
is MOCK. Change a number here and every deck, key and score changes with it; the key's hash will no longer match.
"""

from __future__ import annotations

MOCK, PREDICTED, ASSUMED, MEASURED = "MOCK", "PREDICTED", "ASSUMED", "MEASURED"
REPORT_ONLY = True

# ---- the arm: a planar four-link chain on a turning pelvis (copied math, see arm.py) -------------------------------
# Each joint moves by a minimum-jerk curve q = -start + amount * (10 s^3 - 15 s^4 + 6 s^5), s = (t - t0) / duration,
# clipped to [0, 1]. (start deg, amount deg, t0 s from contact, duration s). "coil" is the shoulders' turn on the
# hips; pelvis + coil is the trunk link's heading.
MOTIONS = ("pelvis", "coil", "shoulder", "elbow", "wrist")
BASE_MOTION = {
    "pelvis": (50.0, 50.0, -0.25, 0.30),
    "coil": (40.0, 40.0, -0.19, 0.26),
    "shoulder": (60.0, 60.0, -0.14, 0.20),
    "elbow": (60.0, 60.0, -0.10, 0.16),
    "wrist": (40.0, 40.0, -0.065, 0.12),
}
LINK_M = (0.25, 0.29, 0.26, 0.50)  # trunk lever (spine to shoulder), upper arm, forearm, hand plus racket to the ball
CONTACT_HEIGHT_M = 0.80  # contact height above the floor for the usual drive
ELEVATION_DEG = 6.0  # launch elevation of the usual drive
PLAYER_SPREAD = {"start": 0.10, "t0_s": 0.008, "duration": 0.08, "height_m": 0.06, "elev_deg": 1.0,
                 "link": 0.05}  # one simulated player to the next (uniform, +- these shares or sizes)

# ---- the ball: a squash ball under gravity and quadratic air drag, no spin (copied math, see arm.py) ---------------
BALL_PER_RACKET = 1.15  # ball speed leaving the racket per unit racket speed
BALL_MASS_KG = 0.024
BALL_RADIUS_M = 0.020
DRAG_COEFFICIENT = 0.45
AIR_KG_M3 = 1.20
WALL_DISTANCE_M = 6.0  # from the contact point to the front wall
G = 9.81
DT_S = 0.0005  # RK4 step

# ---- the shot score a fix tries to raise (unit "pts") --------------------------------------------------------------
# score = ball speed (m/s) - MISS_PTS_PER_M * distance on the front wall from the player's usual target (m).
SCORE_UNIT = "pts"
MISS_PTS_PER_M = 10.0  # 10 cm off target costs as much as 1 m/s of ball speed

# ---- the faults: what one unit of severity does to the swing (severity drawn in SEVERITY) ------------------------
# kind "t0": shifts the motion's start time (s per unit); "amount": shrinks start and amount together (share per
# unit), so the joint turns through less; "end": shrinks amount only (share per unit), so the joint stops short;
# "height": moves contact height (m per unit); "sway": lateral sway (cm per unit) that leaks pelvis and coil turn
# (share per cm) and pulls the ball off line (deg per cm).
FAULTS = ("late_hip", "short_backswing", "collapsed_elbow", "early_wrist", "low_contact", "off_balance")
FAULT_EFFECT = {
    "late_hip": {"pelvis.t0": 0.050},
    "short_backswing": {"coil.amount": 0.40, "shoulder.amount": 0.15},
    "collapsed_elbow": {"elbow.end": 0.12, "height": -0.08},
    "early_wrist": {"wrist.t0": -0.020},
    "low_contact": {"height": -0.45},
    "off_balance": {"sway": 14.0},
}
SWAY_LEAK_PER_CM = {"pelvis": 0.015, "coil": 0.010}
SWAY_PULL_DEG_PER_CM = 0.35
SEVERITY = (0.4, 1.0)  # uniform
NO_FAULT = "none"

# ---- the fixes: one per fault, plus doing nothing -----------------------------------------------------------------
# A fix moves its fault's severity back by FIX_STEP. On a swing without that fault it overshoots by FIX_STEP: a timing
# fix makes the motion early instead of late, a height fix makes contact too high, and an amount or sway fix costs
# as much as the same severity would (|severity| is what hurts for those).
NO_CHANGE = "no_change"
FIXES = tuple(f"fix_{f}" for f in FAULTS) + (NO_CHANGE,)
FIX_FOR = {f: f"fix_{f}" for f in FAULTS} | {NO_FAULT: NO_CHANGE}
FIX_STEP = 0.7
SIGNED_FAULTS = ("late_hip", "early_wrist", "low_contact")  # overshooting these moves the other way

# ---- the deck -----------------------------------------------------------------------------------------------------
DECK_SEED = 20270212  # the public demo deck; the real test uses a private seed (see the doc)
DECK_SIZE = 200
CONTROL_SHARE = 0.075  # no fault: the right answer is "none" and "no_change"
DOUBLE_SHARE = 0.075  # two faults: the right answer is the one whose fix gains most
REFERENCE_SWINGS = 60  # fault-free swings of other simulated players, shown to coaches as the normal ranges
FEATURE_NOISE = {  # measuring noise on what a coach sees (sd)
    "pelvis_peak_ms": 8.0, "trunk_peak_ms": 8.0, "hip_shoulder_gap_ms": 8.0, "backswing_deg": 4.0,
    "elbow_at_contact_deg": 4.0, "wrist_peak_ms": 6.0, "wrist_lag_deg": 3.0, "contact_height_m": 0.03,
    "sway_cm": 1.5, "racket_speed_mps": 0.8, "ball_speed_mps": 1.0, "ball_dir_deg": 0.8, "wall_height_m": 0.08,
    "wall_side_m": 0.08,
}

# ---- scoring ------------------------------------------------------------------------------------------------------
PRED_SCALE_PTS = 4.0  # a predicted gain this far off the true gain scores 0 on prediction
HEADLINE_WEIGHTS = {"naming": 1 / 3, "fix": 1 / 3, "prediction": 1 / 3}
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 7
GAP_QUANTILE = 0.95  # the bootstrap retest gap: this quantile of |two resampled headlines' difference|

# ---- the scripted coaches (baselines.py) -------------------------------------------------------------------------
NOISY_PRED_SD_PTS = 3.0  # a noisy oracle of skill k predicts the true gain plus N(0, (1 - k) x this)
RANDOM_GAIN_PTS = (-2.0, 6.0)  # the random coach's predicted gain, uniform
RULES_Z = 2.0  # the rules coach names "none" unless some fault's signature is this many sd from normal
RULES_PTS_PER_Z = 0.8  # the rules coach predicts this many pts of gain per sd of signature

# ---- the human test -----------------------------------------------------------------------------------------------
SECONDS_PER_TRIAL_HUMAN = 45.0  # reading 14 numbers, naming, choosing, predicting and rating confidence

ASSUMED_TABLE = {
    "arm": "BASE_MOTION, LINK_M, CONTACT_HEIGHT_M, ELEVATION_DEG, PLAYER_SPREAD",
    "ball": "BALL_PER_RACKET, BALL_MASS_KG, BALL_RADIUS_M, DRAG_COEFFICIENT, AIR_KG_M3, WALL_DISTANCE_M",
    "score": "MISS_PTS_PER_M",
    "faults": "FAULT_EFFECT, SWAY_LEAK_PER_CM, SWAY_PULL_DEG_PER_CM, SEVERITY",
    "fixes": "FIX_STEP",
    "deck": "DECK_SIZE, CONTROL_SHARE, DOUBLE_SHARE, REFERENCE_SWINGS, FEATURE_NOISE",
    "scoring": "PRED_SCALE_PTS, HEADLINE_WEIGHTS, GAP_QUANTILE",
    "coaches": "NOISY_PRED_SD_PTS, RANDOM_GAIN_PTS, RULES_Z, RULES_PTS_PER_Z",
    "human": "SECONDS_PER_TRIAL_HUMAN",
}


class PlantError(ValueError):
    """A deck, an answer file or a request this package can't work with. The message says what to change."""
