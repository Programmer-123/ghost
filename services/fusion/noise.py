"""The noise scales of one swing, estimated from the swing itself. Owner: aryan.

The estimator needs to know how noisy the pose model's joints are (sd_plane across the image, sd_depth along
the camera's depth axis) and how hard each group of joints is driven (q for the arm, the trunk and the legs).
They are found by maximum marginal likelihood: for each joint and axis on its own, the joints over time are a
chain with a known model (white noise on acceleration, seen through white measurement noise), and for such a
chain the probability of the data given (sd, q) has a closed form. With r = q / sd^2,

    -2 log p = (N - 2) log sd^2 + log|M(r)| + 2 (K - 1) log r + D(r) / sd^2 + constant

where M(r) is the chain's banded information matrix for unit noise and D(r) its smallest sum of squares. M and
D are tabulated once on a grid of r for all 36 chains at a time (one banded Cholesky over every chain and every
grid point laid end to end), and the five numbers are then found by a search on the tables. Bones and the gyro
are left out of this step: it only sets scales.

Gross outliers are kept out of the tables: a first, robust smoothing pass flags the joints more than 5
standard deviations out. The same smoother, run again with the fitted scales, gives the solver its start.

    estimate(times, z, seen, scale, config) -> NoiseScales, start positions, start velocities
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_solve_banded, cholesky_banded

from fusion.config import GROUP_OF, GROUPS, SOLVED, FusionConfig, FusionError

N_SOLVED = 12
GROUP_INDEX = np.array([GROUPS.index(GROUP_OF[j]) for j in SOLVED])  # (12,) each joint's group number
LOG_R = np.arange(-1.0, 10.51, 0.5)  # the grid of log10(q / sd^2) the tables are made on
PROVISIONAL_Q = {"arm": 300.0, "trunk": 50.0, "leg": 50.0}  # m^2/s^3, for the first pass only
FLAG_SD = 5.0  # a joint this many standard deviations out in the first pass is left out of the fit
MAD = 1.4826  # median absolute deviation -> standard deviation, for normal noise


@dataclass(frozen=True)
class NoiseScales:
    """The noise scales the estimator used for one swing, and where each came from."""

    sd_plane: float  # m
    sd_depth: float  # m (the white part, when the depth-bias model is on)
    q: dict[str, float]  # m^2/s^3 per joint group
    depth_bias_sd: float = 0.0  # m; 0 = the depth-bias model is off
    depth_bias_tau_s: float = 0.0  # s
    recentred: bool = False  # the joints came re-centred on their own hip centre, so the hips share one error
    source: dict[str, str] = field(default_factory=dict)  # name -> "estimated", "given" or "default"

    @property
    def kappa(self) -> float:
        return self.sd_depth / self.sd_plane

    def q_per_joint(self) -> np.ndarray:
        """(12,) q for each solved joint."""
        return np.array([self.q[GROUP_OF[j]] for j in SOLVED])

    def as_dict(self) -> dict[str, float | bool | str]:
        out: dict[str, float | bool | str] = {
            "sd_plane_m": self.sd_plane, "sd_depth_m": self.sd_depth, "kappa": self.kappa,
            **{f"q_{g}": self.q[g] for g in GROUPS}, "depth_bias_sd_m": self.depth_bias_sd,
            "depth_bias_tau_s": self.depth_bias_tau_s, "recentred": self.recentred}
        out.update({f"{k}_source": v for k, v in self.source.items()})
        return out


def chain_band(times: np.ndarray, weight: np.ndarray, inv_q: np.ndarray) -> np.ndarray:
    """The banded information matrices of many chains laid end to end: (4, n_chains * 2K), lower band.

    weight: (..., K) each frame's measurement weight (0 where missing). inv_q: (...,) 1 / q for each chain.
    A chain's unknowns are (p_0, v_0, p_1, v_1, ...)."""
    K = len(times)
    dt = np.diff(times)
    a, b, c, d = 12.0 / dt**3, 6.0 / dt**2, 4.0 / dt, 2.0 / dt
    zero = np.zeros(1)
    pp = np.concatenate([a, zero]) + np.concatenate([zero, a])  # each frame's own blocks, both gaps it touches
    vv = np.concatenate([c, zero]) + np.concatenate([zero, c])
    vp = np.concatenate([b, zero]) - np.concatenate([zero, b])
    s = np.asarray(inv_q, dtype=float)[..., None]
    ab = np.zeros((4,) + weight.shape[:-1] + (K, 2))
    ab[0, ..., 0] = weight + s * pp
    ab[0, ..., 1] = s * vv
    ab[1, ..., 0] = s * vp  # (v_k, p_k)
    ab[2, ..., :-1, 0] = -s * a  # (p_k+1, p_k)
    ab[3, ..., :-1, 0] = s * b  # (v_k+1, p_k)
    ab[1, ..., :-1, 1] = -s * b  # (p_k+1, v_k)
    ab[2, ..., :-1, 1] = s * d  # (v_k+1, v_k)
    return ab.reshape(4, -1)


def smooth_chains(times: np.ndarray, z: np.ndarray, weight: np.ndarray, q: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The most probable (positions, velocities), each (K, C), of C chains seen through noise.

    z: (K, C) measurements (anything where weight is 0). weight: (K, C) 1 / variance. q: (C,)."""
    K, C = z.shape
    w = np.ascontiguousarray(weight.T)
    cb = cholesky_banded(chain_band(times, w, 1.0 / q), lower=True, check_finite=False)
    rhs = np.zeros((C, K, 2))
    rhs[:, :, 0] = w * np.where(w > 0, z.T, 0.0)
    x = cho_solve_banded((cb, True), rhs.ravel(), check_finite=False).reshape(C, K, 2)
    return x[:, :, 0].T.copy(), x[:, :, 1].T.copy()


def likelihood_tables(times: np.ndarray, z: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each chain and each grid value of r: (log|M(r)| + 2 (K - 1) log r, D(r)), each (len(LOG_R), C).

    z: (K, C). weight: (K, C) relative weights (1 for a joint seen at full trust, 0 for missing)."""
    K, C = z.shape
    G = len(LOG_R)
    r = 10.0 ** LOG_R
    w = np.broadcast_to(weight.T, (G, C, K))
    # A straight line taken off each chain first: the prior cannot see one, and it keeps the sums well scaled.
    zc = np.where(weight > 0, z, 0.0)
    t = times - times.mean()
    for c in range(C):
        ok = weight[:, c] > 0
        if ok.sum() >= 2:
            zc[ok, c] -= np.polyval(np.polyfit(t[ok], zc[ok, c], 1), t[ok])
    cb = cholesky_banded(chain_band(times, w, np.broadcast_to((1.0 / r)[:, None], (G, C))), lower=True,
                         check_finite=False)
    log_det = 2.0 * np.sum(np.log(cb[0]).reshape(G, C, 2 * K), axis=2)
    rhs = np.zeros((G, C, K, 2))
    rhs[..., 0] = w * zc.T
    x = cho_solve_banded((cb, True), rhs.ravel(), check_finite=False).reshape(G, C, K, 2)
    D = np.sum(weight * zc * zc, axis=0)[None, :] - np.sum(rhs[..., 0] * x[..., 0], axis=2)
    return log_det + 2.0 * (K - 1) * np.log(r)[:, None], np.maximum(D, 1e-300)


def three_point_sd(times: np.ndarray, z: np.ndarray, seen: np.ndarray) -> tuple[float, float] | None:
    """A first, robust guess of (sd_plane, sd_depth) from how far each joint sits off the line between its two
    neighbours in time, where the frames are closest together. None when there are too few such frames."""
    gap = np.diff(times)
    span = gap[:-1] + gap[1:]
    use = span <= 2.2 * np.median(gap)
    if use.sum() < 5:
        return None
    a = (gap[1:] / span)[use, None, None]  # weight of the frame before
    mid = z[1:-1][use]
    off = mid - a * z[:-2][use] - (1.0 - a) * z[2:][use]
    off = off / np.sqrt(1.0 + a * a + (1.0 - a) ** 2)
    ok = (seen[1:-1] & seen[:-2] & seen[2:])[use]
    plane, depth = np.abs(off[..., :2][ok]).ravel(), np.abs(off[..., 2][ok]).ravel()
    if plane.size < 20 or depth.size < 10:
        return None
    return MAD * float(np.median(plane)), MAD * float(np.median(depth))


def _robust_smooth(times: np.ndarray, z: np.ndarray, seen: np.ndarray, sd: np.ndarray, q: np.ndarray,
                   huber: float, passes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth every joint's three chains with Huber weights shared by a joint's three axes in a frame.

    z: (K, 12, 3); seen: (K, 12); sd: (K, 12, 3); q: (12,). Returns (positions, velocities, whitened lengths)."""
    K = len(times)
    base = np.where(seen[..., None], 1.0 / (sd * sd), 0.0)
    w = np.ones((K, N_SOLVED))
    qc = np.repeat(q, 3)
    P = V = np.zeros((K, N_SOLVED, 3))
    length = np.zeros((K, N_SOLVED))
    for _ in range(passes):
        p, v = smooth_chains(times, z.reshape(K, -1), (base * w[..., None]).reshape(K, -1), qc)
        P, V = p.reshape(K, N_SOLVED, 3), v.reshape(K, N_SOLVED, 3)
        length = np.where(seen, np.linalg.norm(np.where(seen[..., None], (P - z) / sd, 0.0), axis=2), 0.0)
        w = np.where(length > huber, huber / np.maximum(length, 1e-300), 1.0)
    return P, V, length


def _fit(tables: tuple[np.ndarray, np.ndarray], count: np.ndarray, fixed: dict[str, float | None],
         guess: tuple[float, float], bounds: tuple[float, float], floor: float) -> tuple[float, float, np.ndarray]:
    """Search the tables for (sd_plane, sd_depth, q per group (3,)) by cycling through the unknowns.

    count: (36,) measurements in each chain. fixed: values not to search, by name ("sd_plane", "sd_depth",
    "arm", "trunk", "leg"); None = search it."""
    T, D = tables
    spline_T, spline_D = CubicSpline(LOG_R, T, axis=0), CubicSpline(LOG_R, np.log(D), axis=0)
    chain_axis = np.tile(np.array([0, 0, 1]), N_SOLVED)  # 0: across the image, 1: depth
    chain_group = np.repeat(GROUP_INDEX, 3)
    used = count > 2

    def cost(var: np.ndarray, q: np.ndarray, chains: np.ndarray) -> np.ndarray:
        """-2 log p summed over some chains, for arrays of trial values: var (..., 2), q (..., 3)."""
        v = var[..., chain_axis[chains]]
        lr = np.clip(np.log10(q[..., chain_group[chains]] / v), LOG_R[0], LOG_R[-1])
        idx = np.arange(len(chain_axis))[chains]
        t = np.stack([spline_T(lr[..., i])[..., c] for i, c in enumerate(idx)], axis=-1)
        d = np.stack([np.exp(spline_D(lr[..., i])[..., c]) for i, c in enumerate(idx)], axis=-1)
        return np.sum((count[chains] - 2) * np.log(v) + t + d / v, axis=-1)

    var = np.array([guess[0] ** 2, guess[1] ** 2])
    q = np.array([PROVISIONAL_Q[g] for g in GROUPS])
    for name, i in (("sd_plane", 0), ("sd_depth", 1)):
        if fixed.get(name) is not None:
            var[i] = float(fixed[name]) ** 2
    for g, name in enumerate(GROUPS):
        if fixed.get(name) is not None:
            q[g] = float(fixed[name])
    q_grid = 10.0 ** np.arange(np.log10(bounds[0]), np.log10(bounds[1]) + 1e-9, 0.05)
    for sweep in range(6):
        before = np.concatenate([var, q])
        for g, name in enumerate(GROUPS):
            chains = used & (chain_group == g)
            if fixed.get(name) is not None or not chains.any():
                continue
            trial = np.broadcast_to(q, (len(q_grid), 3)).copy()
            trial[:, g] = q_grid
            q[g] = q_grid[int(np.argmin(cost(np.broadcast_to(var, (len(q_grid), 2)), trial, chains)))]
        for i, name in enumerate(("sd_plane", "sd_depth")):
            chains = used & (chain_axis == i)
            if fixed.get(name) is not None or not chains.any():
                continue
            v_grid = var[i] * 10.0 ** np.arange(-1.0, 1.0001, 0.02)
            v_grid = v_grid[v_grid >= floor * floor] if np.any(v_grid >= floor * floor) else np.array([floor * floor])
            trial = np.broadcast_to(var, (len(v_grid), 2)).copy()
            trial[:, i] = v_grid
            var[i] = v_grid[int(np.argmin(cost(trial, np.broadcast_to(q, (len(v_grid), 3)), chains)))]
        if np.allclose(np.concatenate([var, q]), before, rtol=1e-3):
            break
    return float(np.sqrt(var[0])), float(np.sqrt(var[1])), q


def estimate(times: np.ndarray, z: np.ndarray, seen: np.ndarray, scale: np.ndarray, config: FusionConfig
             ) -> tuple[NoiseScales, np.ndarray, np.ndarray]:
    """The swing's noise scales, and smoothed (positions, velocities), each (K, 12, 3), to start the solver from.

    z: (K, 12, 3) joints (NaN where missing). seen: (K, 12). scale: (K, 12) how many times noisier than usual
    each joint is in each frame (from the pose model's visibility; 1 = as usual)."""
    K = len(times)
    if K < 4:
        raise FusionError(f"a swing needs at least 4 frames to estimate from, not {K}")
    z = np.where(seen[..., None], z, 0.0)
    source: dict[str, str] = {}
    given_q = dict(config.q or {})
    fixed: dict[str, float | None] = {"sd_plane": config.sd_plane, "sd_depth": None,
                                      **{g: given_q.get(g) for g in GROUPS}}
    if config.sd_plane is not None and config.kappa is not None:
        fixed["sd_depth"] = config.sd_plane * config.kappa
    guess = three_point_sd(times, z, seen)
    guessed = guess is not None
    if guess is None:
        guess = (0.02, 0.02 * config.kappa_default)
    guess = (max(guess[0], config.sd_floor), max(guess[1], config.sd_floor))
    if config.sd_plane is not None:
        guess = (config.sd_plane, fixed["sd_depth"] if fixed["sd_depth"] is not None else guess[1])
    q0 = np.array([given_q.get(GROUP_OF[j], PROVISIONAL_Q[GROUP_OF[j]]) for j in SOLVED])
    axis_sd = np.array([guess[0], guess[0], guess[1]])
    sd = scale[..., None] * axis_sd
    enough = seen.sum(axis=0) >= 4
    if not enough.all():
        missing = [SOLVED[j] for j in np.flatnonzero(~enough)]
        raise FusionError(f"joints {missing} are seen in fewer than 4 frames; the estimator needs every one of the "
                          "12 solved joints in at least 4 frames")
    # First pass: robust smoothing with provisional scales, to find the gross outliers.
    P, _, _ = _robust_smooth(times, z, seen, sd, q0, config.huber_k, passes=2)
    resid = np.where(seen[..., None], (P - z) / scale[..., None], np.nan)
    spread = np.array([MAD * np.nanmedian(np.abs(resid[..., :2])), MAD * np.nanmedian(np.abs(resid[..., :2])),
                       MAD * np.nanmedian(np.abs(resid[..., 2]))])
    spread = np.maximum(spread, config.sd_floor)
    flagged = seen & (np.linalg.norm(np.nan_to_num(resid / spread), axis=2) > FLAG_SD)
    keep = seen & ~flagged
    # The fit: every chain's likelihood tabulated once, then a search over the five scales.
    weight = np.repeat((keep / (scale * scale))[..., None], 3, axis=2).reshape(K, -1)
    free = [name for name, value in fixed.items() if value is None]
    if free and K >= 8:
        tables = likelihood_tables(times, z.reshape(K, -1), weight)
        sd_plane, sd_depth, q = _fit(tables, (weight > 0).sum(axis=0), fixed, guess, config.q_bounds,
                                     config.sd_floor)
        if config.sd_plane is None and config.kappa is not None:
            sd_depth = sd_plane * config.kappa
        for name in ("sd_plane", "sd_depth", *GROUPS):
            source[name] = "estimated" if name in free else "given"
        if config.kappa is not None:
            source["sd_depth"] = "given"
    else:
        sd_plane, sd_depth = guess
        q = np.array([given_q.get(g, PROVISIONAL_Q[g]) for g in GROUPS])
        for name in ("sd_plane", "sd_depth", *GROUPS):
            source[name] = "given" if name not in free else ("estimated" if guessed and name.startswith("sd") else
                                                             "default")
    sd_plane, sd_depth = max(sd_plane, config.sd_floor), max(sd_depth, config.sd_floor)
    scales = NoiseScales(sd_plane=sd_plane, sd_depth=sd_depth, q={g: float(q[i]) for i, g in enumerate(GROUPS)},
                         source=source)
    # Second pass: the same smoother with the fitted scales gives the solver its start.
    sd = scale[..., None] * np.array([sd_plane, sd_plane, sd_depth])
    P, V, _ = _robust_smooth(times, z, seen, sd, scales.q_per_joint(), config.huber_k, passes=3)
    return scales, P, V


__all__ = ["LOG_R", "NoiseScales", "chain_band", "estimate", "likelihood_tables", "smooth_chains", "three_point_sd"]
