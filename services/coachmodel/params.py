"""Every ASSUMED constant of the coach-model prototype (ChainSim, features, decision rule, bars, seeds) in one place.
Owner: aryan.

Nothing here is measured. The simulator's numbers, the decision rule's budgets and caps and the pass bars were all
written by hand before any result existed (spec v1, 15 Dec 2026), and they are FROZEN: change one and every table
changes with it. Everything the simulator makes from them is MOCK.
"""

from __future__ import annotations

MOCK, PREDICTED, ASSUMED, MEASURED = "MOCK", "PREDICTED", "ASSUMED", "MEASURED"
REPORT_ONLY = True

# ---- slots (2.1): eight movement measures per shot, in "nu" (1 nu is about one population SD of habitual means) ----
K = 8
SLOTS = ("hip_lead", "trunk_lag", "arm_lag", "wrist_release", "turn_size", "swing_effort", "contact_point",
         "face_roll")
G_ACC = 9.81  # m/s^2

# ---- the pack generator (2.2) ---------------------------------------------------------------------------------------
N_SHARED = 4  # shared-rule (stiff) slots; the other 4 are style (sloppy) slots
Q_SHARED = (0.04, 0.10)  # diagonal efficiency curvature, uniform, shared slots
Q_STYLE = (0.002, 0.012)  # the same for style slots
N_COUPLINGS = 2  # rank-one couplings c_r g_r g_r^T added to diag(q)
COUPLING_C = (0.01, 0.04)  # c_r, uniform
A_NONZERO = (4, 5)  # nonzero slots per row of the aim map A (deg per nu)
A_ELEV = (0.5, 2.0)  # |entry| of row a (elevation), uniform
A_DIR = (0.5, 2.5)  # |entry| of row b (direction), uniform
A_MAX_COS = 0.95  # resample A if its rows' |cosine| is above this
W_SD_STYLE = 0.35  # body map W (8x3): own optimum's dependence on the body covariates z, style rows
W_SD_SHARED = 0.12  # the same, shared rows
S_NONZERO = (1, 2)  # side-effect pattern S: nonzero entries per column
S_SIZE = (0.2, 0.6)  # |entry| of S, uniform
CHI_RANGE = (0.0, 0.8)  # incoming-ball strength chi, uniform
CHI_ZERO_P = 0.25  # chi is exactly 0 with this probability
M_S_NONZERO = 2  # slots that shift with incoming difficulty
M_S_SIZE = (0.2, 0.5)
N_V_RANGE = (0.01, 0.04)  # relative speed loss per unit of incoming difficulty (drawn negative)
N_AB_RANGE = (0.2, 0.8)  # deg per unit of incoming difficulty, random sign
BAND_NU = 1.0  # the shared-rule band (decision guard 4)
P_WALL = 0.6  # random packs: physics "wall" with this probability, else "box"
WALL_D = (5.0, 20.0)  # m
WALL_Y0 = (0.6, 2.0)  # m, contact height
WALL_YT = (0.6, 1.5)  # m, target height
WALL_PENALTY = (4.0, 12.0)  # pts per m of miss
WALL_V0 = (25.0, 45.0)  # m/s
BOX_SCALE = (0.85, 1.10)  # one factor for every length of the net_serve geometry
BOX_V0 = (36.0, 46.0)
BOX_C_OUT = (10.0, 20.0)  # pts per m outside the box
BOX_C_NET = (25.0, 50.0)  # pts per m under the net tape
NET_SERVE_GEOMETRY = {"y0": 2.9, "x_n": 11.89, "net_h": 0.95, "x_s": 18.29, "z_lo": -2.06, "z_hi": 2.06,
                      "x_t": 17.8, "z_t": 1.2}
RANDOM_PACK_SEED0 = 10000  # random pack i uses seed RANDOM_PACK_SEED0 + i (always >= 10000)
NAMED_PACK_SEED = {"wall_drive": 101, "net_serve": 202, "target_pitch": 303}
NAMED_PACKS = ("wall_drive", "net_serve", "target_pitch")
# structural settings written over the generator's draws for the three named toy sports (all ASSUMED)
NAMED_SETTINGS = {
    "wall_drive": {"physics": "wall", "geom": {"D": 6.0, "y0": 0.8, "y_t": 1.2, "x_t": 0.0, "tin": 0.43,
                                               "penalty": 10.0}, "V0": 32.0, "chi": 0.6},
    "net_serve": {"physics": "box", "geom": dict(NET_SERVE_GEOMETRY, c_out=15.0, c_net=40.0), "V0": 42.0,
                  "chi": 0.25},
    "target_pitch": {"physics": "wall", "geom": {"D": 18.4, "y0": 1.8, "y_t": 0.9, "x_t": 0.0, "tin": None,
                                                 "penalty": 5.0}, "V0": 36.0, "chi": 0.0},
}
WARP_BILINEAR = 0.4  # warp world (ii): a += 0.4 w_j1 w_j2, b += 0.4 w_j3 w_j4
WARP_DEADZONE = 0.3  # warp (i): no efficiency cost within 0.3 nu of the own optimum
WARP_Q_UP, WARP_Q_DOWN = 1.8, 0.5  # warp (i): q_j x 1.8 above the optimum, x 0.5 below
WARP_T_DOF = 4  # warp (iii): execution noise is Student t with 4 degrees of freedom, unit variance
WARP_SIDE_PER_DOSE = 0.3  # warp (v): side effects x (1 + 0.3 dose)
WARP_RHO = 0.6  # warp (vi): re-aim strength x 0.6
WORLD_VARIANTS = ("nominal", "null", "warp")

# ---- the player (2.3) ------------------------------------------------------------------------------------------------
KAPPA_RANGE = (0.05, 1.0)
LEVELS = ("rec", "club", "elite")
LEVEL_KAPPA = {"rec": (0.05, 0.40), "club": (0.40, 0.75), "elite": (0.75, 1.0)}
U_SD_STYLE, U_SD_SHARED = 1.0, 0.25  # own optimum x* = W z + u
A_P_SD = 0.2  # personal aim map A_p = A (1 + N(0, 0.2^2)), zeros stay zero
O_P_SD = 2.0  # aim quirk o_p, deg
BETA_SD = 1.5  # aim bias beta_p ~ N(0, (1.5 (1 - kappa))^2) deg
HABIT_NOISE = 0.5  # e_j ~ N(0, (0.5 (1 - kappa))^2)
FAULT_COUNT_P = {"rec": ((1, 0.6), (2, 0.4)), "club": ((0, 0.5), (1, 0.5)), "elite": ((0, 0.65), (1, 0.35))}
FAULT_SIZE = (1.2, 3.0)  # rec and club: (1 - 0.6 kappa) x U(1.2, 3.0) nu
FAULT_SHRINK = 0.6
FAULT_SIZE_ELITE = (0.3, 1.0)  # elite: U(0.3, 1.0) nu, mild
SIGMA_BASE, SIGMA_SKILL, SIGMA_POW = 0.22, 0.7, 1.5  # sigma_p = 0.22 + 0.7 (1 - kappa)^1.5 nu
SIGMA_SLOT = (0.7, 1.3)  # per-slot scale s_j
GAMMA_BASE, GAMMA_SKILL = 0.15, 0.7  # synergy gamma_p = 0.15 + 0.7 kappa
V_Z1, V_KAPPA = 0.10, 0.35  # V_p = V0 exp(0.10 z_1 + 0.35 (kappa - 0.5))
LAM_BASE, LAM_SKILL, LAM_ZETA, LAM_LO, LAM_HI, LAM_SLOT_SD = 0.55, 0.35, 0.15, 0.1, 1.15, 0.15  # compliance
R_RANGE, R_Z3 = (0.8, 3.5), 0.25  # range of motion R = U(0.8, 3.5) exp(0.25 z_3) nu, per slot and side
S_P_SD = 0.3  # personal side effects S_p = S (1 + N(0, 0.3^2)) on nonzero entries
S_EXTRA_P, S_EXTRA_SIZE = 0.3, (0.1, 0.4)  # one extra off-diagonal entry with this probability
M_P_SD = 0.3  # incoming response m_p = m_s (1 + N(0, 0.3^2))
RHO_BASE, RHO_SKILL, RHO_SD = 0.2, 0.75, 0.1  # re-aim strength
IOTA_RANGE = (0.03, 0.12)  # spread inflation per unit dose
OMEGA_RANGE = (0.1, 0.5)  # synergy disruption
MAX_REDRAWS = 200  # a player whose target cannot be hit at their own speed is redrawn, at most this often

# ---- one shot (2.4) and what Ghost observes ------------------------------------------------------------------------
SPEED_NOISE = 0.015  # v x (1 + N(0, 0.015^2))
AIM_NOISE, AIM_NOISE_SKILL = 0.3, 1.3  # N(0, (0.3 (1.3 - kappa))^2) deg on a and on b
BOX_A_BRACKET = (-15.0, 30.0)  # deg, bisection bracket for the box tail's elevation solve
OBS_W_SD = 0.15  # nu, per slot
OBS_V_SD = 0.01  # relative
OBS_ANGLE_SD = 0.2  # deg
OBS_C_CORR = 0.7  # c_obs = 0.7 c + sqrt(1 - 0.49) N(0, 1)
WALL_IN_MISS_M = 1.0  # "in" needs a miss under 1 m (and above the tin, where there is one)
FLOOR_M = 0.0  # departure: a ball's height at the wall or over the net is never below the floor (tails.py)

# ---- instructions (2.5) and truth (2.7) ------------------------------------------------------------------------------
DOSES = (0.5, 1.0, 2.0, 3.0)  # in the player's own baseline SD of the cued slot
SIGNS = (-1, 1)
N_CAND = K * len(SIGNS) * len(DOSES)  # 64; candidate index = slot * 8 + sign index * 4 + dose index
N_MC_TRAIN = 200
N_MC_TEST = 1000
LAUNCH_NAMES = ("speed_rel", "elev_deg", "dir_deg", "log_sd_v", "log_sd_a", "log_sd_b")

# ---- what every method may see (3) -----------------------------------------------------------------------------------
N_OBS_SHOTS = 60
TEST_SHOTS = 30  # one test block: 30 instructed shots plus 30 fresh control shots
R_OBS_SD = 0.2  # envelope reading R_obs = R exp(N(0, 0.2^2))
RIDGE_LAMBDA = 3.0  # own-shot ridge regressions, penalty on standardised predictors (n = 60)
SENS_SPEED = 1.03
SENS_ANGLE_DEG = 0.5
SENS_SPREAD = 1.2
TRAIN_TESTED_K = (0, 1, 2, 3)  # training players: this many distinct tested candidates
TRAIN_BLOCKS = (1, 2, 4)  # each with this many pooled blocks
TAB_CANDIDATES = 24  # tabular methods train on this many random candidates per player
RIDGE_MAX_ROWS = 250_000  # B5: RidgeCV on at most this many rows (memory), drawn at random
SD_FLOOR = 1e-3  # smallest forecast SD any fitted method may give

# ---- the decision rule and the loop (6), all ASSUMED -----------------------------------------------------------------
BUDGET_OWN_SD = {"rec": {"shared": 3.0, "style": 1.0}, "club": {"shared": 2.0, "style": 1.0},
                 "elite": {"shared": 1.0, "style": 0.5}}
P_ADVISE = {"rec": 0.80, "club": 0.85, "elite": 0.90}
HARM_DELTA = 0.10  # own-score-SD
P_HARM_CAP = {"rec": 0.10, "club": 0.07, "elite": 0.05}
G_MIN = {"rec": 0.10, "club": 0.10, "elite": 0.05}
LAMBDA_CHANGE = {"rec": 0.02, "club": 0.05, "elite": 0.10}  # utility = E[G] - LAMBDA x dose
P_TRY = 0.55
OWN_Z_KEEP = 1.0
MAX_TESTS = {"rec": 2, "club": 3, "elite": 6}
MAX_BLOCKS_PER_CANDIDATE = 4
MAX_DISTINCT_TESTED = 3
FEASIBLE_SHARE = 0.9  # guard 3: dose x observed SD <= 0.9 R_obs
TEXTBOOK_MIN_NU = 1.0  # B1, B1N, M0: only a slot at least 1.0 nu from the norm 0 is a textbook pick
TEXTBOOK_DOSE = {"rec": 2.0, "club": 1.0, "elite": 0.5}
M0_Z_KEEP = 1.645  # M0 keeps on a one-sided z >= 1.645
M0_Z_RETEST = 0.5  # and tests the same pick again when 0.5 <= z < 1.645

# ---- sizes (7) ------------------------------------------------------------------------------------------------------
SIZES = {
    "full": {"gen_packs": 1500, "gen_per_pack": 16, "spec_players": 6000, "test_per_level": 400,
             "n_mc_train": N_MC_TRAIN, "n_mc_test": N_MC_TEST},
    "quick": {"gen_packs": 40, "gen_per_pack": 8, "spec_players": 300, "test_per_level": 30,
              "n_mc_train": 100, "n_mc_test": 200},
    "tiny": {"gen_packs": 6, "gen_per_pack": 5, "spec_players": 50, "test_per_level": 4,
             "n_mc_train": 40, "n_mc_test": 60},  # the package's own tests only
}
VAL_SHARE = 0.10  # validation split (whole packs for the generalist)
STAGE2_SHARE = 0.20  # a further 20% held out from stage 1 for the network's stage 2
TEST_WORLDS = ("wall_drive", "net_serve", "target_pitch", "wall_drive_warp", "wall_drive_null")
WORLD_PACK = {"wall_drive": ("wall_drive", "nominal"), "net_serve": ("net_serve", "nominal"),
              "target_pitch": ("target_pitch", "nominal"), "wall_drive_warp": ("wall_drive", "warp"),
              "wall_drive_null": ("wall_drive", "null")}
PRED_K = ("k0", "k1", "k3", "k1x4")  # contexts the prediction tables use; k1x4 is a REPORT row

# ---- seeds (all of them) ---------------------------------------------------------------------------------------------
SEED_DEFAULT = 20261215
# purpose codes: every random stream is np.random.default_rng([seed, purpose, ...]); the codes keep them disjoint
PURPOSE = {"gen": 1, "spec": 2, "test": 3, "loop": 4, "split": 5, "fit": 6, "boot": 7, "card": 8, "tab": 9,
           "net": 10, "simulate": 11, "validate": 12, "zoo_val": 13, "zoo": 14}  # 13 and 14: phase 2 (ZOO.md)
STREAM = {"params": 0, "mc": 1, "obs": 2, "context": 3, "loop": 4}

# ---- metrics (8) -----------------------------------------------------------------------------------------------------
Z80 = 1.2815515655446004  # the central 80% interval of a Gaussian is mean +- 1.2816 sd
BOOTSTRAP = 1000
B0_SD = 1e-6
ORACLE_SD = 1e-6

# ---- pass bars and kill rules (8), FROZEN ----------------------------------------------------------------------------
BAR_P1_CRPS_VS_B5 = 0.90
BAR_P2_COVER = (0.74, 0.86)
BAR_P2_COVER_LEVEL = (0.70, 0.90)
BAR_P3_GAIN_VS_M0 = 1.15
BAR_P4_SHIFT_RATIO = 1.0 / 3.0
BAR_P4_MIN_ELITE_KEEPS = 20
BAR_P5_FALSE_KEEP = 0.10
BAR_P6_SKILL_RATIO = 0.80
BAR_P6_MIN_SPORTS = 2
BAR_P7_TRAP_KEEP = 0.05
BAR_P8_COVER = (0.65, 0.92)
BAR_P8_HARM_FACTOR = 1.5
BAR_P9_BODY_RATIO = 0.85
BAR_P10_TESTED_RATIO = 0.80
KILL_K1_CRPS = 1.05
KILL_K1_GAIN = 0.95
VALIDATE_M0_NULL_FALSE_KEEP = 0.12

# ---- phase 2, the architecture zoo (ZOO.md, frozen 15 Dec 2026 before any result); nothing above changes ----------
ZOO_VAL_PER_LEVEL = {"full": 200, "quick": 20, "tiny": 4}  # wall_drive_val: player seeds (seed, 13, i)
ZOO_VAL_CTX = ("k0", "k1", "k3")  # the validation score V averages these three contexts
ZOO_SEEDS = 2  # every network variant and the NET reference: seeds seed and seed + 1
ZOO_MAX_EXTRA_PARAMS = 0.20  # a variant may add at most 20% parameters to NET
ZOO_PHI_GRID = (0.8, 1.0, 1.25, 1.5, 2.0)  # block-noise scale per level for the exact update
ZOO_EMP_SHRINK = 0.9  # emp: 0.9 R + 0.1 I
ZOO_KAL_RANK, ZOO_KAL_HIDDEN = 6, 64  # kal: loadings MLP (2 hidden layers of 64) with 6 outputs
ZOO_E_CLIP = 8.0  # standardised residuals are clipped to +-8 before a correlation is estimated (robustness)
ZOO_XPERT_N = (100, 300, 1000)
ZOO_XPERT_SPORTS = ("net_serve", "target_pitch")
ZOO_XPERT_LR = {"head": 1e-3, "full": 3e-4}
ZOO_XPERT_EPOCHS, ZOO_XPERT_PATIENCE, ZOO_XPERT_CAL_MAX = 30, 5, 300
ZOO_STRICT_Z_KEEP = 1.645  # REPORT rows "_strict": the phase-1 loop with OWN_Z_KEEP = 1.645 (M0's threshold)
BAR_ZB1_V_RATIO = 0.98
BAR_ZB1_COVER = (0.70, 0.90)
BAR_ZB2_CRPS_RATIO = 0.98
BAR_ZB3B_RATIO = 0.98
BAR_ZB3C_COVER = (0.74, 0.86)
BAR_ZB4_FALSE_KEEP = 0.10
BAR_ZB5_SKILL_RATIO = 0.95
BAR_ZB5_MARGIN = 0.05
KILL_ZK2_CRPS = 1.05
KILL_ZK2_GAIN = 0.95


class CoachModelError(ValueError):
    """A request this package cannot work with. The message says what went wrong and what to do about it."""
