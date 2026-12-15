"""Synergy features (ZOO.md 3): which of a player's joints vary together, from observed shots and the pack prior.
Owner: aryan.

For one player, from the 60 observed baseline shots `raw_w` (60 x 8), the observed slot SDs `sd` and the pack
prior's aim map `A` (2 x 8) and side-effect pattern `S` (8 x 8):
- `C`: the Pearson correlation of the observed slots (a zero-variance slot gets zeros off the diagonal);
- `P_low = V2 V2^T`: the projector onto the two eigenvectors of `C` with the smallest eigenvalues, the directions
  the player varies least in (for a compensating player, the directions that move the ball);
- `At[k] = A[k] * sd`, each row scaled to unit length: the pack's aim rows per own-SD.
Slot extras (8 x 3), player extras (2), pair features (8 x 8 x 6) and the 7 `trees_syn` columns follow. numpy only:
this module never imports the simulator, so only observables and the public pack prior reach it. MOCK.
"""

from __future__ import annotations

import numpy as np

N_SLOT_EXTRA, N_PLAYER_EXTRA, N_PAIR, N_TREES_SYN = 3, 2, 6, 7
SLOT_EXTRA_NAMES = ("plow_diag", "plow_At_a", "plow_At_b")
PLAYER_EXTRA_NAMES = ("At_a_quiet", "At_b_quiet")
PAIR_NAMES = ("C", "P_low", "S_ij", "S_ji", "At_a_ij", "At_b_ij")
TREES_SYN_NAMES = SLOT_EXTRA_NAMES + PLAYER_EXTRA_NAMES + ("max_abs_C", "plow_row_off")


def correlation(raw_w: np.ndarray) -> np.ndarray:
    """(N, n, 8) shots -> (N, 8, 8) Pearson correlations; a zero-variance slot gets zeros off the diagonal."""
    x = np.asarray(raw_w, float)
    xc = x - x.mean(axis=1, keepdims=True)
    cov = np.einsum("nsi,nsj->nij", xc, xc) / x.shape[1]
    sd = np.sqrt(np.clip(np.einsum("nii->ni", cov), 0.0, None))
    ok = sd > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, sd, 1.0), 0.0)
    c = cov * inv[:, :, None] * inv[:, None, :]
    k = c.shape[-1]
    c[:, np.arange(k), np.arange(k)] = 1.0
    return np.clip(c, -1.0, 1.0)


def low_projector(c: np.ndarray, dim: int = 2) -> np.ndarray:
    """P_low = V2 V2^T onto the `dim` eigenvectors of C with the smallest eigenvalues, (N, 8, 8)."""
    _, vec = np.linalg.eigh(c)  # ascending eigenvalues
    v2 = vec[..., :dim]
    return np.einsum("nik,njk->nij", v2, v2)


def aim_rows(A: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """At[k] = A[k] * sd, each row scaled to unit length (a zero row stays zero). A (N, 2, 8), sd (N, 8)."""
    at = np.asarray(A, float) * np.asarray(sd, float)[:, None, :]
    nrm = np.linalg.norm(at, axis=2, keepdims=True)
    return np.where(nrm > 1e-12, at / np.where(nrm > 1e-12, nrm, 1.0), 0.0)


def features(raw_w: np.ndarray, sd: np.ndarray, A: np.ndarray, S: np.ndarray) -> dict:
    """Every synergy feature of N players: raw_w (N, n, 8), sd (N, 8), A (N, 2, 8), S (N, 8, 8).

    Returns C, P_low, At, slot (N, 8, 3), player (N, 2), pair (N, 8, 8, 6)."""
    c = correlation(raw_w)
    p = low_projector(c)
    at = aim_rows(A, sd)
    pat = np.einsum("nij,nkj->nik", p, at)  # (N, 8, 2): P_low @ At[k]
    slot = np.stack([np.einsum("nii->ni", p), pat[:, :, 0], pat[:, :, 1]], axis=2)
    player = np.einsum("nki,nik->nk", at, pat)  # At[k] @ P_low @ At[k]
    S = np.asarray(S, float)
    pair = np.stack([c, p, S, np.transpose(S, (0, 2, 1)), at[:, 0, :, None] * at[:, 0, None, :],
                     at[:, 1, :, None] * at[:, 1, None, :]], axis=3)
    return {"C": c, "P_low": p, "At": at, "slot": slot, "player": player, "pair": pair}


def trees_columns(feat: dict, cand_slot: np.ndarray) -> np.ndarray:
    """The 7 `trees_syn` columns per (player, candidate): the cued slot j's 3 slot extras, the 2 player extras,
    max over i != j of |C[i, j]| and the norm of row j of P_low without the diagonal. (N, C, 7)."""
    c, p = feat["C"], feat["P_low"]
    k = c.shape[-1]
    off = ~np.eye(k, dtype=bool)
    maxc = np.where(off[None], np.abs(c), 0.0).max(axis=2)  # (N, 8), symmetric so row j = column j
    rown = np.sqrt((np.where(off[None], p, 0.0) ** 2).sum(axis=2))
    per_slot = np.concatenate([feat["slot"], np.broadcast_to(feat["player"][:, None], (len(c), k, 2)),
                               maxc[..., None], rown[..., None]], axis=2)  # (N, 8, 7)
    j = np.asarray(cand_slot)
    return per_slot[:, j] if j.ndim == 1 else np.take_along_axis(per_slot, j[:, :, None], axis=1)


def principal_angles_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Principal angles (degrees) between the column spaces of u and v (orthonormal columns)."""
    s = np.linalg.svd(u.T @ v, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def planted_shots(r: np.random.Generator, n: int = 60, ratio: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Known answer: shots whose correlation has a planted 2-D quiet subspace with variance `ratio` of the rest.

    Two columns of an 8 x 8 Hadamard matrix (equal row norms, so every slot has the same variance and the
    correlation's quiet subspace is exactly theirs), random row signs and order, random per-slot scales (which a
    correlation ignores). Returns (shots (n, 8), the planted basis (8, 2))."""
    h = np.array([[1.0]])
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    cols = r.choice(np.arange(1, 8), 2, replace=False)
    u = h[:, cols] / np.sqrt(8.0)
    u = (r.choice(np.array([-1.0, 1.0]), 8)[:, None] * u)[r.permutation(8)]
    cov = np.eye(8) - (1.0 - ratio) * (u @ u.T)
    x = r.multivariate_normal(np.zeros(8), cov, n) * r.uniform(0.3, 3.0, 8)
    return x, u


__all__ = ["N_PAIR", "N_PLAYER_EXTRA", "N_SLOT_EXTRA", "N_TREES_SYN", "PAIR_NAMES", "PLAYER_EXTRA_NAMES",
           "SLOT_EXTRA_NAMES", "TREES_SYN_NAMES", "aim_rows", "correlation", "features", "low_projector",
           "planted_shots", "principal_angles_deg", "trees_columns"]
