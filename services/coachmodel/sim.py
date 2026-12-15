"""ChainSim: simulated players, their shots, an instruction's effect, the Monte Carlo truth and test blocks.
Owner: aryan.

A player (section 2.3 of the spec) is a coupled, compensated body: a habit h that already aims at the target, noise
that partly cancels at the target, compliance, range of motion, side effects and re-aim. An instruction (cue j,
sign s, dose d) moves the habit (2.5); the truth (2.7) replays the same random draws with and without it. Worlds:
"nominal", "null" (cues do nothing) and "warp" (mechanisms unlike the training prior). Everything is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coachmodel import params as P
from coachmodel import tails
from coachmodel.features import CAND_DOSE, CAND_SIGN, CAND_SLOT, ObsShots
from coachmodel.packs import Pack


def cand_index(slot: int, sign: int, dose: float) -> int:
    return int(slot) * 8 + (1 if sign > 0 else 0) * 4 + P.DOSES.index(float(dose))


def cand_text(c: int) -> str:
    return f"{P.SLOTS[CAND_SLOT[c]]} {'+' if CAND_SIGN[c] > 0 else '-'}{CAND_DOSE[c]:g} sd"


@dataclass
class Player:
    """Every hidden parameter of one simulated player. No method ever sees this record."""
    seed: tuple
    world: str
    level: str
    kappa: float
    z: np.ndarray
    x_star: np.ndarray
    A_p: np.ndarray
    o_p: np.ndarray
    beta: np.ndarray
    h_opt: np.ndarray
    faults: np.ndarray
    h: np.ndarray
    d: np.ndarray
    gamma: float
    Pi: np.ndarray
    V_p: float
    lam: np.ndarray
    R: np.ndarray  # (8, 2): column 0 the negative side, column 1 the positive side
    S_p: np.ndarray
    m_p: np.ndarray
    rho: float
    iota: float
    omega: float
    tau: np.ndarray | None = None
    sd: np.ndarray | None = None  # true baseline SD of each slot (from the Monte Carlo pass)
    re_maps: np.ndarray | None = None  # (8, 8, 2): re-aim map for each cued slot


@dataclass
class Draws:
    xi: np.ndarray  # (n, 8)
    c: np.ndarray  # (n,)
    nv: np.ndarray  # (n,)
    na: np.ndarray  # (n, 2)


@dataclass
class Truth:
    G: np.ndarray  # (64,) gain in own-score-SD
    pts: np.ndarray  # (64,) gain in pts
    launch: np.ndarray  # (64, 6)
    body: np.ndarray  # (64, 8) planned shift / own SD
    din: np.ndarray  # (64,) change of in-rate
    g: np.ndarray  # (64,) achieved cued shift, nu
    shift: np.ndarray  # (64, 8) planned shift, nu
    sigma_s: float
    base_score: float
    base_speed: float
    base_in: float


def _projector(Ap: np.ndarray, Q: np.ndarray) -> np.ndarray:
    Qi = np.linalg.inv(Q)
    return Qi @ Ap.T @ np.linalg.inv(Ap @ Qi @ Ap.T)


def _faults(r: np.random.Generator, pack: Pack, level: str, kappa: float) -> np.ndarray:
    counts, probs = zip(*P.FAULT_COUNT_P[level])
    n = int(r.choice(np.array(counts), p=np.array(probs)))
    f = np.zeros(P.K)
    if n:
        slots = r.choice(np.flatnonzero(pack.shared), n, replace=False)
        for j in slots:
            sign = r.choice(np.array([-1.0, 1.0]))
            if level == "elite":
                size = r.uniform(*P.FAULT_SIZE_ELITE)
            else:
                size = (1.0 - P.FAULT_SHRINK * kappa) * r.uniform(*P.FAULT_SIZE)
            f[j] = sign * size
    return f


def level_of(kappa: float) -> str:
    return "rec" if kappa < P.LEVEL_KAPPA["rec"][1] else ("club" if kappa < P.LEVEL_KAPPA["club"][1] else "elite")


def draw_player(pack: Pack, r: np.random.Generator, seed: tuple, world: str, level: str | None = None) -> Player:
    """Section 2.3, in the spec's order. `level` given: kappa uniform inside that level (stratified test sets)."""
    kappa = float(r.uniform(*P.LEVEL_KAPPA[level])) if level else float(r.uniform(*P.KAPPA_RANGE))
    level = level or level_of(kappa)
    z = r.normal(0.0, 1.0, 3)
    u = np.where(pack.shared, r.normal(0.0, P.U_SD_SHARED, P.K), r.normal(0.0, P.U_SD_STYLE, P.K))
    x_star = pack.W @ z + u
    A_p = pack.A * (1.0 + r.normal(0.0, P.A_P_SD, pack.A.shape))
    o_p = r.normal(0.0, P.O_P_SD, 2)
    beta = r.normal(0.0, P.BETA_SD * (1.0 - kappa), 2)
    proj = _projector(A_p, pack.Q)
    h_opt = x_star + proj @ (-o_p - A_p @ x_star)
    e = r.normal(0.0, P.HABIT_NOISE * (1.0 - kappa), P.K)
    faults = _faults(r, pack, level, kappa)
    h_tilde = h_opt + e + faults
    h = h_tilde + proj @ (beta - o_p - A_p @ h_tilde)
    sigma = P.SIGMA_BASE + P.SIGMA_SKILL * (1.0 - kappa) ** P.SIGMA_POW
    d = sigma * r.uniform(*P.SIGMA_SLOT, P.K)
    gamma = P.GAMMA_BASE + P.GAMMA_SKILL * kappa
    AD = A_p * d
    Pi = AD.T @ np.linalg.inv(AD @ AD.T) @ AD
    V_p = pack.V0 * float(np.exp(P.V_Z1 * z[0] + P.V_KAPPA * (kappa - 0.5)))
    zeta = r.normal()
    lam = np.clip(P.LAM_BASE + P.LAM_SKILL * kappa + P.LAM_ZETA * zeta, P.LAM_LO, P.LAM_HI) \
        * (1.0 + r.normal(0.0, P.LAM_SLOT_SD, P.K))
    R = r.uniform(*P.R_RANGE, (P.K, 2)) * np.exp(P.R_Z3 * z[2])
    S_p = pack.S * (1.0 + r.normal(0.0, P.S_P_SD, (P.K, P.K)))
    S_p[pack.S == 0.0] = 0.0
    if r.random() < P.S_EXTRA_P:
        free = np.argwhere((pack.S == 0.0) & ~np.eye(P.K, dtype=bool))
        i, j = free[r.integers(len(free))]
        S_p[i, j] = r.choice(np.array([-1.0, 1.0])) * r.uniform(*P.S_EXTRA_SIZE)
    m_p = pack.m_s * (1.0 + r.normal(0.0, P.M_P_SD, P.K))
    rho = float(np.clip(P.RHO_BASE + P.RHO_SKILL * kappa + r.normal(0.0, P.RHO_SD), 0.0, 1.0))
    iota = float(r.uniform(*P.IOTA_RANGE))
    omega = float(r.uniform(*P.OMEGA_RANGE))
    return Player(seed, world, level, kappa, z, x_star, A_p, o_p, beta, h_opt, faults, h, d, gamma, Pi, V_p, lam, R,
                  S_p, m_p, rho, iota, omega)


def make_draws(r: np.random.Generator, n: int, world: str) -> Draws:
    if world == "warp":
        xi = r.standard_t(P.WARP_T_DOF, (n, P.K)) / np.sqrt(P.WARP_T_DOF / (P.WARP_T_DOF - 2.0))
    else:
        xi = r.normal(0.0, 1.0, (n, P.K))
    return Draws(xi, r.normal(0.0, 1.0, n), r.normal(0.0, 1.0, n), r.normal(0.0, 1.0, (n, 2)))


def _efficiency_quad(pack: Pack, dev: np.ndarray, world: str) -> np.ndarray:
    if world != "warp":
        return np.einsum("...i,...i->...", dev @ pack.Q, dev)
    dz = np.sign(dev) * np.maximum(np.abs(dev) - P.WARP_DEADZONE, 0.0)
    qq = np.where(dev > 0.0, pack.q * P.WARP_Q_UP, pack.q * P.WARP_Q_DOWN)
    proj = dev @ pack.coup_g.T
    return np.sum(qq * dz * dz, axis=-1) + np.sum(pack.coup_c * proj * proj, axis=-1)


def shots(pack: Pack, pl: Player, dr: Draws, shift: np.ndarray | None = None, dose: np.ndarray | None = None,
          tau: np.ndarray | None = None) -> dict:
    """True shots. shift (C, 8) and dose (C,) give C instructed conditions; None means one baseline condition.
    Returns w (C, n, 8), v, a, b (C, n). `tau` defaults to the player's solved aim angles."""
    shift = np.zeros((1, P.K)) if shift is None else np.atleast_2d(shift)
    dose = np.zeros(len(shift)) if dose is None else np.atleast_1d(np.asarray(dose, float))
    instructed = dose > 0.0
    iota = 0.0 if pl.world == "null" else pl.iota
    omega = 0.0 if pl.world == "null" else pl.omega
    scale = np.where(instructed, 1.0 + iota * dose, 1.0)
    gam = np.where(instructed, pl.gamma * (1.0 - omega * np.minimum(dose, 3.0) / 3.0), pl.gamma)
    x1 = dr.xi * pl.d
    x2 = (dr.xi @ pl.Pi) * pl.d
    eps = scale[:, None, None] * (x1[None] - gam[:, None, None] * x2[None])
    w = pl.h + shift[:, None, :] + pack.chi * dr.c[None, :, None] * pl.m_p + eps
    quad = _efficiency_quad(pack, w - pl.x_star, pl.world)
    v = pl.V_p * np.exp(-0.5 * quad) * (1.0 + pack.chi * dr.c * pack.n_s[0]) * (1.0 + P.SPEED_NOISE * dr.nv)
    tau = pl.tau if tau is None else tau
    tau = np.zeros(2) if tau is None else tau
    aim_sd = P.AIM_NOISE * (P.AIM_NOISE_SKILL - pl.kappa)
    ang = tau + pl.o_p + w @ pl.A_p.T + pack.chi * dr.c[:, None] * pack.n_s[1:] + aim_sd * dr.na
    if pl.world == "warp":
        j1, j2, j3, j4 = pack.warp_slots
        ang = ang.copy()
        ang[..., 0] += P.WARP_BILINEAR * w[..., j1] * w[..., j2]
        ang[..., 1] += P.WARP_BILINEAR * w[..., j3] * w[..., j4]
    return {"w": w, "v": v, "a": ang[..., 0], "b": ang[..., 1], "c": dr.c}


def _re_maps(pack: Pack, pl: Player) -> np.ndarray:
    maps = np.zeros((P.K, P.K, 2))
    for j in range(P.K):
        keep = [i for i in range(P.K) if i != j]
        Qm_inv = np.linalg.inv(pack.Q[np.ix_(keep, keep)])
        Am = pl.A_p[:, keep]
        maps[j][keep] = Qm_inv @ Am.T @ np.linalg.pinv(Am @ Qm_inv @ Am.T)
    return maps


def cue_shifts(pack: Pack, pl: Player, slot: np.ndarray = CAND_SLOT, sign: np.ndarray = CAND_SIGN,
               dose: np.ndarray = CAND_DOSE) -> tuple[np.ndarray, np.ndarray]:
    """Section 2.5: planned shift (C, 8) in nu and achieved cued shift g (C,) for each (slot, sign, dose)."""
    slot = np.asarray(slot, int)
    sign, dose = np.asarray(sign, float), np.asarray(dose, float)
    T = sign * dose * pl.sd[slot]
    R = pl.R[slot, (sign > 0).astype(int)]
    lam = pl.lam[slot]
    if pl.world == "null":
        g = np.zeros_like(T)
    elif pl.world == "warp":
        g = R * np.tanh(lam * T / (R * (1.0 + np.abs(T) / 2.0)))
    else:
        g = R * np.tanh(lam * T / R)
    side = pl.S_p[:, slot].T  # (C, 8)
    if pl.world == "warp":
        side = side * (1.0 + P.WARP_SIDE_PER_DOSE * dose)[:, None]
    raw = g[:, None] * (np.eye(P.K)[slot] + side)
    rho = pl.rho * (P.WARP_RHO if pl.world == "warp" else 1.0)
    aim = raw @ pl.A_p.T  # (C, 2)
    re = -rho * np.einsum("cik,ck->ci", pl.re_maps[slot], aim)
    return raw + re, g


def _settle(pack: Pack, pl: Player, dr: Draws) -> bool:
    """Solve tau at the player's own baseline mean speed, the warp aim offset, the true SDs and re-aim maps."""
    base = shots(pack, pl, dr, tau=np.zeros(2))
    vbar = float(base["v"].mean())
    ang = tails.aim_angles(pack.physics, pack.geom, vbar)
    if ang is None or not np.isfinite(vbar):
        return False
    pl.tau = np.array(ang)
    if pl.world == "warp":
        # shift o_p so the baseline mean aim is still tau + beta (E[w_i w_k] = h_i h_k + Cov_ik, exactly)
        M = pl.d[:, None] * (np.eye(P.K) - pl.gamma * pl.Pi)
        cov = M @ M.T + pack.chi ** 2 * np.outer(pl.m_p, pl.m_p)
        j1, j2, j3, j4 = pack.warp_slots
        pl.o_p = pl.o_p - P.WARP_BILINEAR * np.array([pl.h[j1] * pl.h[j2] + cov[j1, j2],
                                                      pl.h[j3] * pl.h[j4] + cov[j3, j4]])
    pl.sd = base["w"][0].std(axis=0)
    pl.re_maps = _re_maps(pack, pl)
    return True


def player_rng(seed: tuple, stream: str, *extra: int) -> np.random.Generator:
    return np.random.default_rng([*seed, P.STREAM[stream], *extra])


def make_player(pack: Pack, seed: tuple, world: str = "nominal", level: str | None = None,
                n_mc: int = P.N_MC_TRAIN) -> tuple[Player, Draws]:
    """A settled player and their Monte Carlo draws. Redraws (same stream) until the target can be hit."""
    if world not in P.WORLD_VARIANTS:
        raise P.CoachModelError(f"unknown world variant {world!r}; use one of {', '.join(P.WORLD_VARIANTS)}")
    r = player_rng(seed, "params")
    dr = make_draws(player_rng(seed, "mc"), n_mc, world)
    for _ in range(P.MAX_REDRAWS):
        pl = draw_player(pack, r, seed, world, level)
        if _settle(pack, pl, dr):
            return pl, dr
    raise P.CoachModelError(f"pack {pack.name}: no player of level {level} could reach the target in "
                            f"{P.MAX_REDRAWS} draws; the pack's geometry is out of reach for its speeds")


def truth(pack: Pack, pl: Player, dr: Draws) -> Truth:
    """Section 2.7: every candidate against the same baseline draws (common random numbers)."""
    base = shots(pack, pl, dr)
    tb = tails.run(pack.physics, pack.geom, base["v"][0], base["a"][0], base["b"][0])
    shift, g = cue_shifts(pack, pl)
    inst = shots(pack, pl, dr, shift, CAND_DOSE)
    ti = tails.run(pack.physics, pack.geom, inst["v"], inst["a"], inst["b"])
    s0, sig = float(tb.score.mean()), float(tb.score.std())
    pts = ti.score.mean(axis=1) - s0
    v0, a0, b0 = base["v"][0], base["a"][0], base["b"][0]
    launch = np.stack([inst["v"].mean(1) / v0.mean() - 1.0, inst["a"].mean(1) - a0.mean(),
                       inst["b"].mean(1) - b0.mean(), np.log(inst["v"].std(1) / v0.std()),
                       np.log(inst["a"].std(1) / a0.std()), np.log(inst["b"].std(1) / b0.std())], axis=1)
    return Truth(G=pts / sig, pts=pts, launch=launch, body=shift / pl.sd, din=ti.inn.mean(1) - tb.inn.mean(),
                 g=g, shift=shift, sigma_s=sig, base_score=s0, base_speed=float(v0.mean()),
                 base_in=float(tb.inn.mean()))


def observe(pack: Pack, pl: Player, sh: dict, r: np.random.Generator, cond: int = 0) -> ObsShots:
    """What Ghost would see of the shots of one condition: noisy movement, speed and angles; exact outcome."""
    w, v, a, b = sh["w"][cond], sh["v"][cond], sh["a"][cond], sh["b"][cond]
    n = len(v)
    out = tails.run(pack.physics, pack.geom, v, a, b)
    c_obs = (P.OBS_C_CORR * sh["c"] + np.sqrt(1.0 - P.OBS_C_CORR ** 2) * r.normal(0.0, 1.0, n)) if pack.chi > 0 \
        else np.zeros(n)
    return ObsShots(w=w + r.normal(0.0, P.OBS_W_SD, w.shape), v=v * (1.0 + r.normal(0.0, P.OBS_V_SD, n)),
                    a=a + r.normal(0.0, P.OBS_ANGLE_SD, n), b=b + r.normal(0.0, P.OBS_ANGLE_SD, n), c=c_obs,
                    score=out.score.copy(), miss_u=out.miss_u.copy(), miss_v=out.miss_v.copy(), inn=out.inn.copy())


def observed_baseline(pack: Pack, pl: Player, n: int = P.N_OBS_SHOTS) -> ObsShots:
    r = player_rng(pl.seed, "obs")
    return observe(pack, pl, shots(pack, pl, make_draws(r, n, pl.world)), r)


def r_obs(pl: Player) -> np.ndarray:
    """The noisy envelope reading R_obs = R exp(N(0, 0.2^2)), drawn once per player."""
    return pl.R * np.exp(player_rng(pl.seed, "obs", 1).normal(0.0, P.R_OBS_SD, pl.R.shape))


def run_block(pack: Pack, pl: Player, cand: int, r: np.random.Generator,
              n: int = P.TEST_SHOTS) -> tuple[ObsShots, ObsShots]:
    """One test block: n instructed shots of candidate `cand` and n fresh control shots, as Ghost sees them."""
    shift, _ = cue_shifts(pack, pl, CAND_SLOT[[cand]], CAND_SIGN[[cand]], CAND_DOSE[[cand]])
    inst = shots(pack, pl, make_draws(r, n, pl.world), shift, CAND_DOSE[[cand]])
    ctrl = shots(pack, pl, make_draws(r, n, pl.world))
    return observe(pack, pl, inst, r), observe(pack, pl, ctrl, r)
