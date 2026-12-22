"""What every method may see, and nothing else: features from observed shots and the pack's public prior.
Owner: aryan.

Every function here takes observed arrays (ObsShots, Observed, BlockRecord arrays) and a PackPrior only. This module
never imports the simulator, so no hidden player parameter (kappa, x*, h_opt, faults, compliance, re-aim, S_p, A_p)
can reach a feature. Layouts of the vectors are fixed by the *_NAMES tuples below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coachmodel import params as P
from coachmodel import tails
from coachmodel.packs import PackPrior

PLAYER_NAMES = ("rec", "club", "elite", "z1", "z2", "z3", "v_mean", "v_sd", "a_mean", "a_sd", "b_mean", "b_sd",
                "mu_mean", "mu_sd", "mv_mean", "mv_sd", "score_mean", "score_sd", "in_rate", "syn_a", "syn_b")
SENS_KINDS = ("speed_x1.03", "elev_+0.5", "elev_-0.5", "dir_+0.5", "dir_-0.5", "angle_spread_x1.2",
              "speed_spread_x1.2")
SENS_NAMES = tuple(f"{k}_{u}" for k in SENS_KINDS for u in ("pts", "sd"))
SLOT_NAMES = ("mean", "sd", "A_a", "A_b", "q", "shared", "opt", "dist_opt", "slope_v", "se_v", "slope_a", "se_a",
              "slope_b", "se_b", "slope_score", "se_score")
BLOCK_NAMES = ("sign", "dose", "n_blocks") + tuple(f"shift_{j}" for j in range(P.K)) + (
    "dv", "se_dv", "da", "se_da", "db", "se_db", "lsr_v", "lsr_a", "lsr_b", "dS_pts", "dS_sd", "se_sd", "z")
QUERY_NAMES = ("sign", "dose") + tuple(f"slot_{n}" for n in SLOT_NAMES) + tuple(f"S_{i}" for i in range(P.K)) + (
    "margin", "tested_same", "gain_per_dose", "se_per_dose", "tested_exact")
SUMMARY_NAMES = ("n_blocks", "achieved_ratio", "spread_ratio")
TAB_NAMES = PLAYER_NAMES + SENS_NAMES + QUERY_NAMES + tuple(f"is_slot_{j}" for j in range(P.K)) + SUMMARY_NAMES
NP_, NS_, NSL, NB, NQ, NT = (len(PLAYER_NAMES), len(SENS_NAMES), len(SLOT_NAMES), len(BLOCK_NAMES),
                             len(QUERY_NAMES), len(TAB_NAMES))
Q_SVEC = slice(2 + NSL, 2 + NSL + P.K)  # the S column inside a query vector (indexed by slot)
B_SHIFT = slice(3, 3 + P.K)  # the measured shift inside a block vector (indexed by slot)
LEVEL_INDEX = {lv: i for i, lv in enumerate(P.LEVELS)}
CAND_SLOT = np.repeat(np.arange(P.K), len(P.SIGNS) * len(P.DOSES))
CAND_SIGN = np.tile(np.repeat(np.array(P.SIGNS, float), len(P.DOSES)), P.K)
CAND_DOSE = np.tile(np.array(P.DOSES, float), P.K * len(P.SIGNS))
MAX_BLOCK_TOKENS = P.MAX_DISTINCT_TESTED


@dataclass
class ObsShots:
    """Shots as Ghost would see them: noisy movement (nu), speed (m/s), angles (deg); exact score and misses."""
    w: np.ndarray
    v: np.ndarray
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    score: np.ndarray
    miss_u: np.ndarray
    miss_v: np.ndarray
    inn: np.ndarray

    def __len__(self) -> int:
        return len(self.v)


def concat(parts: list[ObsShots]) -> ObsShots:
    return ObsShots(*(np.concatenate([getattr(p, f) for p in parts]) for f in ObsShots.__dataclass_fields__))


@dataclass
class Observed:
    """One player's context minus test blocks: 60 baseline shots, body covariates, level, envelope reading, pack."""
    shots: ObsShots
    z: np.ndarray
    level: str
    R_obs: np.ndarray  # (8, 2): negative side, positive side
    prior: PackPrior


@dataclass
class PlayerFeatures:
    level: int
    f_player: np.ndarray  # (21,)
    f_sens: np.ndarray  # (14,)
    f_slots: np.ndarray  # (8, 16)
    mean: np.ndarray
    sd: np.ndarray
    opt: np.ndarray
    R_obs: np.ndarray
    score_sd: float


@dataclass
class BlockRecord:
    """One tested candidate's pooled blocks (instructed minus control), as F_block."""
    cand: int
    n_blocks: int
    vec: np.ndarray  # (NB,)

    @property
    def z(self) -> float:
        return float(self.vec[-1])

    @property
    def gain_sd(self) -> float:
        return float(self.vec[BLOCK_NAMES.index("dS_sd")])


def _ridge(X: np.ndarray, Y: np.ndarray, lam: float = P.RIDGE_LAMBDA) -> tuple[np.ndarray, np.ndarray]:
    """Ridge slopes and their standard errors for several targets at once, predictors standardised inside."""
    n, p = X.shape
    Xc = X - X.mean(0)
    sc = Xc.std(0)
    sc[sc < 1e-12] = 1.0
    Z = Xc / sc
    Yc = Y - Y.mean(0)
    ZtZ = Z.T @ Z
    Ainv = np.linalg.inv(ZtZ + lam * np.eye(p))
    B = Ainv @ Z.T @ Yc
    resid = Yc - Z @ B
    s2 = (resid ** 2).sum(0) / max(n - p - 1, 1)
    cov = Ainv @ ZtZ @ Ainv
    se = np.sqrt(np.outer(np.diag(cov), s2))
    return B / sc[:, None], se / sc[:, None]


def sensitivities(sh: ObsShots, prior: PackPrior) -> np.ndarray:
    """F_sens: change of mean score (pts, own-SD) when the player's own shots are replayed with a small change."""
    v, a, b = sh.v, sh.a, sh.b
    vm, am, bm = v.mean(), a.mean(), b.mean()
    base = tails.score_only(prior.physics, prior.geom, v, a, b).mean()
    sd = max(float(sh.score.std()), 1e-9)
    s = P.SENS_SPREAD
    variants = [(v * P.SENS_SPEED, a, b), (v, a + P.SENS_ANGLE_DEG, b), (v, a - P.SENS_ANGLE_DEG, b),
                (v, a, b + P.SENS_ANGLE_DEG), (v, a, b - P.SENS_ANGLE_DEG),
                (v, am + s * (a - am), bm + s * (b - bm)), (vm + s * (v - vm), a, b)]
    out = []
    for vv, aa, bb in variants:
        d = float(tails.score_only(prior.physics, prior.geom, vv, aa, bb).mean() - base)
        out += [d, d / sd]
    return np.array(out)


def player_features(obs: Observed) -> PlayerFeatures:
    sh, pr = obs.shots, obs.prior
    lv = np.zeros(3)
    lv[LEVEL_INDEX[obs.level]] = 1.0
    vr = sh.v / pr.V0
    mean, sd = sh.w.mean(0), sh.w.std(0)
    var_w = sd ** 2
    syn = [float(np.var(x) / max(float((pr.A[r] ** 2) @ var_w), 1e-9)) for r, x in ((0, sh.a), (1, sh.b))]
    f_player = np.concatenate([lv, obs.z, [vr.mean(), vr.std(), sh.a.mean(), sh.a.std(), sh.b.mean(), sh.b.std(),
                                           sh.miss_u.mean(), sh.miss_u.std(), sh.miss_v.mean(), sh.miss_v.std(),
                                           sh.score.mean(), sh.score.std(), sh.inn.mean()], syn])
    X = np.column_stack([sh.w, sh.c])
    B, SE = _ridge(X, np.column_stack([vr, sh.a, sh.b, sh.score]))
    opt = pr.W @ obs.z
    f_slots = np.column_stack([mean, sd, pr.A[0], pr.A[1], pr.q, pr.shared.astype(float), opt, mean - opt,
                               B[:P.K, 0], SE[:P.K, 0], B[:P.K, 1], SE[:P.K, 1], B[:P.K, 2], SE[:P.K, 2],
                               B[:P.K, 3], SE[:P.K, 3]])
    return PlayerFeatures(LEVEL_INDEX[obs.level], f_player, sensitivities(sh, pr), f_slots, mean, sd, opt,
                          obs.R_obs, float(sh.score.std()))


def _diff(x_i: np.ndarray, x_c: np.ndarray) -> tuple[float, float]:
    return float(x_i.mean() - x_c.mean()), float(np.sqrt(x_i.var(ddof=1) / len(x_i) + x_c.var(ddof=1) / len(x_c)))


def block_record(pf: PlayerFeatures, prior: PackPrior, cand: int,
                 blocks: list[tuple[ObsShots, ObsShots]]) -> BlockRecord:
    """F_block of one candidate's pooled test blocks."""
    inst, ctrl = concat([b[0] for b in blocks]), concat([b[1] for b in blocks])
    shift = (inst.w.mean(0) - ctrl.w.mean(0)) / np.maximum(pf.sd, 1e-9)
    dv, se_v = _diff(inst.v / prior.V0, ctrl.v / prior.V0)
    da, se_a = _diff(inst.a, ctrl.a)
    db, se_b = _diff(inst.b, ctrl.b)
    lsr = [float(np.log(max(x.std(ddof=1), 1e-12) / max(y.std(ddof=1), 1e-12)))
           for x, y in ((inst.v, ctrl.v), (inst.a, ctrl.a), (inst.b, ctrl.b))]
    ds, se_s = _diff(inst.score, ctrl.score)
    ssd = max(pf.score_sd, 1e-9)
    se_sd = max(se_s / ssd, 1e-9)
    vec = np.concatenate([[CAND_SIGN[cand], CAND_DOSE[cand], len(blocks)], shift,
                          [dv, se_v, da, se_a, db, se_b], lsr, [ds, ds / ssd, se_sd, ds / ssd / se_sd]])
    return BlockRecord(int(cand), len(blocks), vec)


def stack_blocks(records: list[BlockRecord]) -> tuple[np.ndarray, np.ndarray]:
    """Block records of one player as fixed arrays: cand (3,) with -1 for none, vec (3, NB)."""
    cand = -np.ones(MAX_BLOCK_TOKENS, int)
    vec = np.zeros((MAX_BLOCK_TOKENS, NB))
    for i, rec in enumerate(records[:MAX_BLOCK_TOKENS]):
        cand[i], vec[i] = rec.cand, rec.vec
    return cand, vec


def query_features(f_slots: np.ndarray, S: np.ndarray, sd: np.ndarray, R_obs: np.ndarray, blk_cand: np.ndarray,
                   blk_vec: np.ndarray) -> np.ndarray:
    """F_query for every candidate of N players at once: (N, 64, NQ). S is (N, 8, 8), the pack prior's."""
    n = len(f_slots)
    j, s, d = CAND_SLOT, CAND_SIGN, CAND_DOSE
    out = np.zeros((n, len(j), NQ))
    out[:, :, 0], out[:, :, 1] = s, d
    out[:, :, 2:2 + NSL] = f_slots[:, j]
    out[:, :, Q_SVEC] = np.transpose(S[:, :, j], (0, 2, 1))
    side = (s > 0).astype(int)
    out[:, :, 26] = R_obs[:, j, side] / np.maximum(sd[:, j], 1e-9) - d
    i_dsd, i_se = BLOCK_NAMES.index("dS_sd"), BLOCK_NAMES.index("se_sd")
    num, den = np.zeros((n, len(j))), np.zeros((n, len(j)))
    exact = np.zeros((n, len(j)))
    for t in range(blk_cand.shape[1]):
        bc = blk_cand[:, t]
        has = bc >= 0
        bcs = np.where(has, bc, 0)
        same = has[:, None] & (CAND_SLOT[bcs][:, None] == j[None]) & (CAND_SIGN[bcs][:, None] == s[None])
        est = blk_vec[:, t, i_dsd] / CAND_DOSE[bcs]
        se = np.maximum(blk_vec[:, t, i_se] / CAND_DOSE[bcs], 1e-6)
        wgt = np.where(same, 1.0 / se[:, None] ** 2, 0.0)
        num += wgt * est[:, None]
        den += wgt
        exact = np.maximum(exact, (has[:, None] & (bc[:, None] == np.arange(len(j))[None])).astype(float))
    tested = den > 0
    out[:, :, 27] = tested
    out[:, :, 28] = np.where(tested, num / np.where(tested, den, 1.0), 0.0)
    out[:, :, 29] = np.where(tested, 1.0 / np.sqrt(np.where(tested, den, 1.0)), 0.0)
    out[:, :, 30] = exact
    return out


def block_summaries(blk_cand: np.ndarray, blk_vec: np.ndarray) -> np.ndarray:
    """Three summaries per player: number of blocks, mean achieved-to-target ratio on cued slots, spread ratio."""
    has = blk_cand >= 0
    nb = (blk_vec[:, :, 2] * has).sum(1)
    bcs = np.where(has, blk_cand, 0)
    cued = np.take_along_axis(blk_vec[:, :, B_SHIFT], CAND_SLOT[bcs][:, :, None], axis=2)[:, :, 0]
    ratio = cued / (CAND_SIGN[bcs] * CAND_DOSE[bcs])
    spread = np.exp(blk_vec[:, :, 17:20].mean(2))
    k = np.maximum(has.sum(1), 1)
    return np.column_stack([nb, np.where(has.any(1), (ratio * has).sum(1) / k, 0.0),
                            np.where(has.any(1), (spread * has).sum(1) / k, 1.0)])


def tabular(f_player: np.ndarray, f_sens: np.ndarray, query: np.ndarray, summaries: np.ndarray,
            cand: np.ndarray | None = None) -> np.ndarray:
    """One row per (player, candidate): (N, C, NT). `cand` (N, C) picks candidates; default all 64."""
    n = len(f_player)
    if cand is None:
        cand = np.broadcast_to(np.arange(query.shape[1]), (n, query.shape[1]))
    q = np.take_along_axis(query, cand[:, :, None], axis=1)
    c = cand.shape[1]
    onehot = np.eye(P.K)[CAND_SLOT[cand]]
    return np.concatenate([np.broadcast_to(f_player[:, None], (n, c, NP_)),
                           np.broadcast_to(f_sens[:, None], (n, c, NS_)), q, onehot,
                           np.broadcast_to(summaries[:, None], (n, c, 3))], axis=2)


_FD_STEP = np.array([0.002, 0.05, 0.05, 0.01, 0.01, 0.01])


def tail_replay(sh: ObsShots, prior: PackPrior, mean: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stage-2 code: replay the player's own baseline shots with predicted launch shifts (C, 6) and spread ratios.

    Returns the tail mean gain (C,) in own-score-SD and the tail SD (C,) by finite differences of the six launch
    quantities, each with its predicted SD, taken as independent.
    """
    v, a, b = sh.v, sh.a, sh.b
    vm, am, bm = v.mean(), a.mean(), b.mean()
    ssd = max(float(sh.score.std()), 1e-9)
    base = tails.score_only(prior.physics, prior.geom, v, a, b).mean()
    th = np.concatenate([mean[None], mean[None] + np.diag(_FD_STEP)[:, None, :]], axis=0)  # (7, C, 6)
    th = th[..., None]
    vv = vm * (1.0 + th[..., 0, :]) + (v - vm) * np.exp(th[..., 3, :])
    aa = am + th[..., 1, :] + (a - am) * np.exp(th[..., 4, :])
    bb = bm + th[..., 2, :] + (b - bm) * np.exp(th[..., 5, :])
    g = (tails.score_only(prior.physics, prior.geom, vv, aa, bb).mean(-1) - base) / ssd  # (7, C)
    grad = (g[1:] - g[0][None]) / _FD_STEP[:, None]
    return g[0], np.sqrt(((grad.T * sd) ** 2).sum(1))
