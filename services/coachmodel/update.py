"""Exact updating on a player's own test blocks (ZOO.md 4.5, Z-KAL): Gaussian conditioning of a prior forecast.
Owner: aryan.

Prior: (m, s), a base predictor's forecast of all 64 candidates for the context with its blocks removed. Joint
structure: N(m, diag(s) Rho diag(s)) with a correlation Rho (64 x 64, unit diagonal, positive definite) from one of
three rungs: `conj` (identity: each candidate updates alone), `emp` (the empirical correlation of standardised
residuals, one per level, shrunk 0.9 R + 0.1 I) and `kal` (player-specific, Rho = normalise(L L^T + I) with
loadings L from a small MLP of each candidate's tabular row; trained in zoo_net.py, run here in numpy).
Observation per tested candidate t (its pooled record): y_t = dS_sd with noise variance (phi se_sd)^2, phi one
scalar per level. Posterior: exact conditioning, mean and SD of all 64 candidates; no blocks returns the prior.
numpy only, and this module never imports the simulator: it reads observed block records and forecasts. MOCK.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from coachmodel import features as F
from coachmodel import params as P

I_DSD, I_SE = F.BLOCK_NAMES.index("dS_sd"), F.BLOCK_NAMES.index("se_sd")
RUNGS = ("conj", "emp", "kal")


def strip_blocks(x):
    """The same players' inputs with every test block removed (k = 0): queries and summaries rebuilt."""
    n = len(x)
    cand = -np.ones((n, F.MAX_BLOCK_TOKENS), int)
    vec = np.zeros((n, F.MAX_BLOCK_TOKENS, F.NB))
    query = F.query_features(x.f_slots, x.S, x.sd, x.R_obs, cand, vec)
    return replace(x, blk_cand=cand, blk_vec=vec, query=query, summaries=F.block_summaries(cand, vec))


def observations(blk_cand: np.ndarray, blk_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per player and block slot: tested candidate (-1 none), y = dS_sd, se = se_sd. Records fill slots from 0."""
    return blk_cand, blk_vec[:, :, I_DSD], np.maximum(blk_vec[:, :, I_SE], 1e-6)


def condition(m: np.ndarray, s: np.ndarray, cand: np.ndarray, y: np.ndarray, se: np.ndarray, phi: np.ndarray,
              rho: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and SD of N(m, diag(s) Rho diag(s)) given y_t ~ N(G_t, (phi se_t)^2) for t in cand.

    m, s (N, C); cand, y, se (N, T) with cand -1 for no observation; phi (N,); rho None (identity), (C, C) or
    (N, C, C). Exact for every player, grouped by the number of observations."""
    m, s = np.asarray(m, float), np.asarray(s, float)
    mu, sd = m.copy(), s.copy()
    k = (cand >= 0).sum(1)
    for kk in range(1, cand.shape[1] + 1):
        rows = np.flatnonzero(k == kk)
        if len(rows) == 0:
            continue
        t = cand[rows, :kk]  # (n, kk)
        noise = (phi[rows, None] * se[rows, :kk]) ** 2
        mr, sr = m[rows], s[rows]
        if rho is None:
            r_ct = (np.arange(m.shape[1])[None, :, None] == t[:, None, :]).astype(float)  # (n, C, kk)
        elif rho.ndim == 2:
            r_ct = rho[:, t].transpose(1, 0, 2)
        else:
            r_ct = np.take_along_axis(rho[rows], t[:, None, :].repeat(m.shape[1], 1), axis=2)
        s_t = np.take_along_axis(sr, t, axis=1)
        cov_ct = sr[:, :, None] * r_ct * s_t[:, None, :]  # Sigma[:, T]
        cov_tt = np.take_along_axis(cov_ct, t[:, :, None].repeat(kk, 2), axis=1)  # Sigma[T, T]
        a = cov_tt + noise[:, :, None] * np.eye(kk)[None]
        innov = y[rows, :kk] - np.take_along_axis(mr, t, axis=1)
        gain = np.linalg.solve(a, np.transpose(cov_ct, (0, 2, 1)))  # (n, kk, C) = A^-1 Sigma[T, :]
        mu[rows] = mr + np.einsum("nkc,nk->nc", gain, innov)
        var = sr ** 2 - np.einsum("nck,nkc->nc", cov_ct, gain)
        sd[rows] = np.sqrt(np.maximum(var, 0.0))
    return mu, sd


def conditioning_reference(m: np.ndarray, s: np.ndarray, rho: np.ndarray, t: list[int], y: np.ndarray,
                           noise_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brute force for one player: the joint Gaussian of (G, y) built in full and conditioned with inverses."""
    c = len(m)
    sig = np.diag(s) @ rho @ np.diag(s)
    h = np.zeros((len(t), c))
    h[np.arange(len(t)), t] = 1.0
    joint = np.block([[sig, sig @ h.T], [h @ sig, h @ sig @ h.T + np.diag(noise_var)]])
    s_yy_inv = np.linalg.inv(joint[c:, c:])
    mean = m + joint[:c, c:] @ s_yy_inv @ (y - h @ m)
    cov = joint[:c, :c] - joint[:c, c:] @ s_yy_inv @ joint[c:, :c]
    return mean, np.sqrt(np.diag(cov))


def precision_weight(m: float, s: float, y: float, se: float) -> tuple[float, float]:
    """One candidate, one observation: the textbook precision-weighted mean and SD."""
    w0, w1 = 1.0 / s ** 2, 1.0 / se ** 2
    return (w0 * m + w1 * y) / (w0 + w1), math.sqrt(1.0 / (w0 + w1))


def residuals(G: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Standardised prior residuals e = (G - m) / s, clipped to +-ZOO_E_CLIP (robust correlation estimates)."""
    return np.clip((G - m) / np.maximum(s, P.SD_FLOOR), -P.ZOO_E_CLIP, P.ZOO_E_CLIP)


def emp_rho(e: np.ndarray, shrink: float = P.ZOO_EMP_SHRINK) -> np.ndarray:
    """`emp`: the empirical correlation of the residual rows e (n, C), shrunk as 0.9 R + 0.1 I."""
    r = np.corrcoef(e, rowvar=False)
    r = np.nan_to_num(r, nan=0.0)
    np.fill_diagonal(r, 1.0)
    return shrink * r + (1.0 - shrink) * np.eye(e.shape[1])


def emp_rho_by_class(e: np.ndarray, shrink: float = P.ZOO_EMP_SHRINK) -> np.ndarray:
    """`emp` for the generalist regime: slot numbers mean nothing across packs, so R is averaged over three relation
    classes (same slot and sign; same slot, opposite sign; different slot) by dose pair, and the 64 x 64 matrix is
    built from those three 4 x 4 tables, then shrunk."""
    r = np.nan_to_num(np.corrcoef(e, rowvar=False), nan=0.0)
    j, s = F.CAND_SLOT, F.CAND_SIGN
    di = np.searchsorted(np.array(P.DOSES), F.CAND_DOSE)
    cls = np.where(j[:, None] != j[None], 2, np.where(s[:, None] == s[None], 0, 1))
    tab = np.zeros((3, 4, 4))
    for c in range(3):
        for a in range(4):
            for b in range(4):
                sel = (cls == c) & (di[:, None] == a) & (di[None] == b) & ~np.eye(len(j), dtype=bool)
                tab[c, a, b] = r[sel].mean() if sel.any() else 0.0
    out = tab[cls, di[:, None], di[None]]
    np.fill_diagonal(out, 1.0)
    out = 0.5 * (out + out.T)
    lo = np.linalg.eigvalsh(out).min()
    if lo < 1e-6:  # class averages need not be positive definite: lift the spectrum minimally, keep unit diagonal
        out = (out + (1e-6 - lo) * np.eye(len(j))) / (1.0 + 1e-6 - lo)
    return shrink * out + (1.0 - shrink) * np.eye(len(j))


def normalise(sig: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.einsum("...ii->...i", sig))
    return sig / d[..., :, None] / d[..., None, :]


def _gelu(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


@dataclass
class KalLoadings:
    """The `kal` loadings MLP as numpy arrays (trained in zoo_net.py): tabular row at k0 -> 6 loadings."""
    mu: np.ndarray
    sd: np.ndarray
    layers: list  # [(W, b)] of the three Linear layers, torch layout (out, in)

    def loadings(self, rows: np.ndarray) -> np.ndarray:
        h = np.clip((rows - self.mu) / self.sd, -8.0, 8.0)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w.T + b
            if i < len(self.layers) - 1:
                h = _gelu(h)
        return h

    def rho(self, rows: np.ndarray) -> np.ndarray:
        """rows (N, C, NT) -> Rho (N, C, C) = normalise(L L^T + I)."""
        lo = self.loadings(rows)
        return normalise(np.einsum("nck,ndk->ncd", lo, lo) + np.eye(rows.shape[1])[None])


def phi_by_level(m: np.ndarray, s: np.ndarray, G: np.ndarray, level: np.ndarray, cand: np.ndarray, y: np.ndarray,
                 se: np.ndarray, grid: tuple = P.ZOO_PHI_GRID) -> tuple[np.ndarray, dict]:
    """phi per level from the grid, minimising the Gaussian NLL of the true G of the tested candidates under the
    `conj` posterior, on held-out training players that have tested candidates. Returns (phi (3,), table)."""
    has = cand >= 0
    cc = np.where(has, cand, 0)
    mt, st = np.take_along_axis(m, cc, 1), np.maximum(np.take_along_axis(s, cc, 1), P.SD_FLOOR)
    gt = np.take_along_axis(G, cc, 1)
    phi = np.ones(3)
    table = {}
    for lv in range(3):
        sel = has & (level == lv)[:, None]
        if not sel.any():
            continue
        nll = []
        for f in grid:
            w0, w1 = 1.0 / st[sel] ** 2, 1.0 / (f * se[sel]) ** 2
            pm, pv = (w0 * mt[sel] + w1 * y[sel]) / (w0 + w1), 1.0 / (w0 + w1)
            nll.append(float(np.mean(0.5 * np.log(2 * math.pi * pv) + 0.5 * (gt[sel] - pm) ** 2 / pv)))
        phi[lv] = grid[int(np.argmin(nll))]
        table[P.LEVELS[lv]] = {"n": int(sel.sum()), "nll": dict(zip([str(g) for g in grid], nll)),
                               "phi": phi[lv]}
    return phi, table


def posterior(prior_m: np.ndarray, prior_s: np.ndarray, x, rung: str, phi: np.ndarray, emp: np.ndarray | None = None,
              kal: KalLoadings | None = None, rows_k0: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The wrapper's forecast for inputs x (with their blocks) given the prior of the same players at k = 0.

    emp: (3, C, C) one matrix per level. kal: the loadings MLP and rows_k0 the tabular rows (N, C, NT) at k = 0."""
    cand, y, se = observations(x.blk_cand, x.blk_vec)
    if not (cand >= 0).any():
        return prior_m.copy(), prior_s.copy()
    ph = phi[x.level]
    if rung == "conj":
        rho = None
    elif rung == "emp":
        rho = emp[x.level]
    elif rung == "kal":
        rho = kal.rho(rows_k0)
    else:
        raise P.CoachModelError(f"unknown update rung {rung!r}; use one of {', '.join(RUNGS)}")
    return condition(prior_m, prior_s, cand, y, se, ph, rho)


__all__ = ["KalLoadings", "RUNGS", "condition", "conditioning_reference", "emp_rho", "emp_rho_by_class",
           "normalise", "observations", "phi_by_level", "posterior", "precision_weight", "residuals", "strip_blocks"]
