"""Packs: one sport skill each (which slots are shared rules, efficiency, aim, body, side effects, physics tail).
Owner: aryan.

`make_random_pack(seed)` draws a made-up sport (seeds >= 10000). `make_named_pack(name)` runs the same generator from
a fixed seed (wall_drive 101, net_serve 202, target_pitch 303) and then writes the sport's structural settings over
the draws. `prior(pack)` is the public part every method may see: shared flags, diag(Q), A, W, S, guards, the tail.
Every number is ASSUMED (params.py) and everything made from it is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from coachmodel import params as P


@dataclass
class Pack:
    name: str
    seed: int
    shared: np.ndarray  # (8,) bool
    q: np.ndarray  # (8,) diagonal efficiency curvature
    coup_c: np.ndarray  # (2,) coupling strengths c_r
    coup_g: np.ndarray  # (2, 8) unit coupling vectors g_r
    A: np.ndarray  # (2, 8) aim map, deg per nu (row 0 elevation a, row 1 direction b)
    W: np.ndarray  # (8, 3) body map
    S: np.ndarray  # (8, 8) side-effect pattern, zero diagonal; column j moves when slot j is cued
    chi: float
    m_s: np.ndarray  # (8,)
    n_s: np.ndarray  # (3,) (n_v, n_a, n_b)
    physics: str
    geom: dict
    V0: float
    forbidden: tuple[int, int]  # (slot, sign) that may never be cued
    band: float
    warp_slots: tuple[int, int, int, int]  # warp world (ii): a += 0.4 w_j1 w_j2, b += 0.4 w_j3 w_j4
    Q: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.Q = np.diag(self.q) + np.einsum("r,ri,rj->ij", self.coup_c, self.coup_g, self.coup_g)


@dataclass(frozen=True)
class PackPrior:
    """What every method may know about a pack: nothing hidden about any player."""
    name: str
    shared: np.ndarray
    q: np.ndarray
    A: np.ndarray
    W: np.ndarray
    S: np.ndarray
    physics: str
    geom: dict
    V0: float
    forbidden: tuple[int, int]
    band: float


def prior(pack: Pack) -> PackPrior:
    return PackPrior(pack.name, pack.shared.copy(), pack.q.copy(), pack.A.copy(), pack.W.copy(), pack.S.copy(),
                     pack.physics, dict(pack.geom), pack.V0, pack.forbidden, pack.band)


def _signs(r: np.random.Generator, n: int) -> np.ndarray:
    return r.choice(np.array([-1.0, 1.0]), n)


def _draw(seed: int, name: str) -> Pack:
    r = np.random.default_rng(seed)
    shared = np.zeros(P.K, bool)
    shared[r.choice(P.K, P.N_SHARED, replace=False)] = True
    q = np.where(shared, r.uniform(*P.Q_SHARED, P.K), r.uniform(*P.Q_STYLE, P.K))
    coup_c, coup_g = np.zeros(P.N_COUPLINGS), np.zeros((P.N_COUPLINGS, P.K))
    shared_idx = np.flatnonzero(shared)
    for i in range(P.N_COUPLINGS):
        n = int(r.integers(2, 4))
        idx = list(r.choice(shared_idx, 2, replace=False))
        if n == 3:
            idx.append(int(r.choice([j for j in range(P.K) if j not in idx])))
        g = np.zeros(P.K)
        g[idx] = _signs(r, len(idx))
        coup_g[i] = g / np.linalg.norm(g)
        coup_c[i] = r.uniform(*P.COUPLING_C)
    while True:
        A = np.zeros((2, P.K))
        for row, rng_ in ((0, P.A_ELEV), (1, P.A_DIR)):
            idx = r.choice(P.K, int(r.integers(P.A_NONZERO[0], P.A_NONZERO[1] + 1)), replace=False)
            A[row, idx] = _signs(r, len(idx)) * r.uniform(*rng_, len(idx))
        cos = A[0] @ A[1] / (np.linalg.norm(A[0]) * np.linalg.norm(A[1]))
        if abs(cos) <= P.A_MAX_COS:
            break
    W = np.where(shared[:, None], r.normal(0.0, P.W_SD_SHARED, (P.K, 3)), r.normal(0.0, P.W_SD_STYLE, (P.K, 3)))
    S = np.zeros((P.K, P.K))
    for j in range(P.K):
        others = [i for i in range(P.K) if i != j]
        idx = r.choice(others, int(r.integers(P.S_NONZERO[0], P.S_NONZERO[1] + 1)), replace=False)
        S[idx, j] = _signs(r, len(idx)) * r.uniform(*P.S_SIZE, len(idx))
    chi = 0.0 if r.random() < P.CHI_ZERO_P else float(r.uniform(*P.CHI_RANGE))
    m_s = np.zeros(P.K)
    idx = r.choice(P.K, P.M_S_NONZERO, replace=False)
    m_s[idx] = _signs(r, P.M_S_NONZERO) * r.uniform(*P.M_S_SIZE, P.M_S_NONZERO)
    n_s = np.array([-r.uniform(*P.N_V_RANGE), _signs(r, 1)[0] * r.uniform(*P.N_AB_RANGE),
                    _signs(r, 1)[0] * r.uniform(*P.N_AB_RANGE)])
    if r.random() < P.P_WALL:
        physics = "wall"
        geom = {"D": r.uniform(*P.WALL_D), "y0": r.uniform(*P.WALL_Y0), "y_t": r.uniform(*P.WALL_YT), "x_t": 0.0,
                "tin": None, "penalty": r.uniform(*P.WALL_PENALTY)}
        V0 = float(r.uniform(*P.WALL_V0))
    else:
        physics = "box"
        s = float(r.uniform(*P.BOX_SCALE))
        geom = {k: v * s for k, v in P.NET_SERVE_GEOMETRY.items()}
        V0 = float(r.uniform(*P.BOX_V0))
        geom["c_out"], geom["c_net"] = float(r.uniform(*P.BOX_C_OUT)), float(r.uniform(*P.BOX_C_NET))
    forbidden = (int(r.integers(P.K)), int(_signs(r, 1)[0]))
    warp = tuple(int(j) for j in r.choice(P.K, 4, replace=False))
    return Pack(name, seed, shared, q, coup_c, coup_g, A, W, S, chi, m_s, n_s, physics,
                {k: (float(v) if v is not None else None) for k, v in geom.items()}, V0, forbidden, P.BAND_NU, warp)


def make_random_pack(seed: int) -> Pack:
    if seed < P.RANDOM_PACK_SEED0:
        raise P.CoachModelError(f"random packs use seeds >= {P.RANDOM_PACK_SEED0} (got {seed}); the named packs' "
                                "seeds are kept out of every random pack")
    return _draw(seed, f"random_{seed}")


def make_named_pack(name: str) -> Pack:
    if name not in P.NAMED_SETTINGS:
        raise P.CoachModelError(f"unknown pack {name!r}; choose one of {', '.join(P.NAMED_PACKS)}")
    pack = _draw(P.NAMED_PACK_SEED[name], name)
    s = P.NAMED_SETTINGS[name]
    pack.physics, pack.geom, pack.V0, pack.chi = s["physics"], dict(s["geom"]), float(s["V0"]), float(s["chi"])
    return pack


def random_pack_seeds(n: int) -> list[int]:
    return [P.RANDOM_PACK_SEED0 + i for i in range(n)]
