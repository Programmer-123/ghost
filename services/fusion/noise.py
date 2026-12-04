"""The noise scales of one swing, estimated from the swing itself. Owner: aryan.

The estimator needs to know how noisy the pose model's joints are (sd_plane across the image, sd_depth along
the camera's depth axis) and how hard each group of joints is driven (q for the arm, the trunk and the legs).
They are found by maximum marginal likelihood: for each joint and axis on its own, the joints over time are a
chain with a known model (white noise on acceleration, seen through white measurement noise), and for such a
chain the probability of the data given (sd, q) has a closed form. With r = q / sd^2,

    -2 log p = (N - 2) log sd^2 + log|M(r)| + 2 (K - 1) log r + D(r) / sd^2 + constant

where M(r) is the chain's banded information matrix for unit noise and D(r) its smallest sum of squares. M and
D are tabulated once on a grid of r for all 36 chains at a time (one banded Cholesky over every chain and every
grid point laid end to end). The search then runs on the tables, in two steps: sd_plane and the three q from
the 24 chains across the image, then sd_depth from the 12 depth chains with q held. Bones and the gyro are
left out of this step: it only sets scales. The fit uses the stretch of frames a swing file keeps at the full
frame rate (config.q_frames = "dense"), the quarter second in which the swing happens: one q has to serve the
whole swing, and a q fitted over the quiet second around it is too stiff at contact.

With config.depth_bias the depth chains are also fitted with a wandering depth error on top of the white
noise (sources/camera.py), again by marginal likelihood, and that model is kept only when the swing's own data
prefer it by more than the Bayes information criterion asks for its two extra numbers (-2 log p lower by more
than 2 log N, N the number of depth measurements). Its three numbers (white sd, bias sd, correlation time) are
searched on a small grid, because each trial needs its own banded Cholesky.

Gross outliers are kept out of every fit: a first, robust smoothing pass flags the joints more than 5
standard deviations out. The same smoother, run again with the fitted scales, gives the solver its start.

    estimate(times, z, seen, scale, config) -> NoiseScales, start positions, start velocities
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cho_solve_banded, cholesky_banded

from fusion.config import GROUP_OF, GROUPS, SOLVED, FusionConfig, FusionError

N_SOLVED = 12
GROUP_INDEX = np.array([GROUPS.index(GROUP_OF[j]) for j in SOLVED])  # (12,) each joint's group number
CHAIN_AXIS = np.tile(np.array([0, 0, 1]), N_SOLVED)  # (36,) a chain is one joint along one axis; 1 = the depth axis
CHAIN_GROUP = np.repeat(GROUP_INDEX, 3)  # (36,) each chain's group number
FINE = 0.02  # the tables are interpolated to this step of log10(r) before a search
BIAS_NUMBERS = 2  # the wandering depth error has two numbers more than white noise: its size and its time
LOG_R = np.arange(-1.0, 10.51, 0.5)  # the grid of log10(q / sd^2) the tables are made on
PROVISIONAL_Q = {"arm": 300.0, "trunk": 50.0, "leg": 50.0}  # m^2/s^3, for the first pass only
FLAG_SD = 5.0  # a joint this many standard deviations out in the first pass is left out of the fit
MAD = 1.4826  # median absolute deviation -> standard deviation, for normal noise


@dataclass(frozen=True)
class NoiseScales:
    """The noise scales the estimator used for one swing, and where each came from."""

    sd_plane: float  # m
    sd_depth: float  # m (the white part, when the depth-bias model is on)
    q: dict[str, float]  # m^2/s^3 per joint group (with q fitted per joint: the geometric mean of the group's joints)
    q_joint: tuple[float, ...] = ()  # (12,) per solved joint; empty = every joint has its group's value
    depth_bias_sd: float = 0.0  # m; 0 = the depth-bias model is off
    depth_bias_tau_s: float = 0.0  # s
    depth_bias_gain: float = 0.0  # how much lower -2 log p is with the wandering depth error (0 = not tried)
    recentred: bool = False  # the joints came re-centred on their own hip centre, so the hips share one error
    source: dict[str, str] = field(default_factory=dict)  # name -> "estimated", "given" or "default"

    @property
    def kappa(self) -> float:
        return self.sd_depth / self.sd_plane

    def q_per_joint(self) -> np.ndarray:
        """(12,) q for each solved joint."""
        if len(self.q_joint) == N_SOLVED:
            return np.array(self.q_joint, dtype=float)
        return np.array([self.q[GROUP_OF[j]] for j in SOLVED])

    def as_dict(self) -> dict[str, float | bool | str]:
        out: dict[str, float | bool | str] = {
            "sd_plane_m": self.sd_plane, "sd_depth_m": self.sd_depth, "kappa": self.kappa,
            **{f"q_{g}": self.q[g] for g in GROUPS}, "depth_bias_sd_m": self.depth_bias_sd,
            "depth_bias_tau_s": self.depth_bias_tau_s, "depth_bias_gain": self.depth_bias_gain,
            "recentred": self.recentred}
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


def bias_chain_band(times: np.ndarray, weight: np.ndarray, inv_q: np.ndarray, inv_s2: np.ndarray, tau: np.ndarray
                    ) -> np.ndarray:
    """The same for chains that also carry a wandering error b: unknowns (p_0, v_0, b_0, p_1, ...), (5, n).

    weight: (..., K) each frame's measurement precision (the measurement is p + b). inv_s2: (...,) 1 / the
    error's long-run variance. tau: (...,) its correlation time in seconds."""
    K = len(times)
    dt = np.diff(times)
    a, b, c, d = 12.0 / dt**3, 6.0 / dt**2, 4.0 / dt, 2.0 / dt
    zero = np.zeros(1)
    pp = np.concatenate([a, zero]) + np.concatenate([zero, a])
    vv = np.concatenate([c, zero]) + np.concatenate([zero, c])
    vp = np.concatenate([b, zero]) - np.concatenate([zero, b])
    s = np.asarray(inv_q, dtype=float)[..., None]
    rho = np.exp(-dt / np.asarray(tau, dtype=float)[..., None])  # (..., K - 1)
    g = np.asarray(inv_s2, dtype=float)[..., None] / (1.0 - rho * rho)  # each step's precision
    ab = np.zeros((5,) + weight.shape[:-1] + (K, 3))
    ab[0, ..., 0] = weight + s * pp
    ab[0, ..., 1] = s * vv
    ab[0, ..., 2] = weight
    ab[0, ..., 0, 2] += np.asarray(inv_s2, dtype=float)  # the error starts from its long-run spread
    ab[0, ..., 1:, 2] += g
    ab[0, ..., :-1, 2] += g * rho * rho
    ab[1, ..., 0] = s * vp  # (v_k, p_k)
    ab[2, ..., 0] = weight  # (b_k, p_k)
    ab[3, ..., :-1, 0] = -s * a  # (p_k+1, p_k)
    ab[4, ..., :-1, 0] = s * b  # (v_k+1, p_k)
    ab[2, ..., :-1, 1] = -s * b  # (p_k+1, v_k)
    ab[3, ..., :-1, 1] = s * d  # (v_k+1, v_k)
    ab[3, ..., :-1, 2] = -g * rho  # (b_k+1, b_k)
    return ab.reshape(5, -1)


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


def detrend(times: np.ndarray, z: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """z (K, C) with each chain's own straight line taken off (zero where weight is 0). The prior cannot see a
    straight line, so no likelihood here changes, and the sums stay well scaled."""
    zc = np.where(weight > 0, z, 0.0)
    t = times - times.mean()
    for c in range(z.shape[1]):
        ok = weight[:, c] > 0
        if ok.sum() >= 2:
            zc[ok, c] -= np.polyval(np.polyfit(t[ok], zc[ok, c], 1), t[ok])
    return zc


def likelihood_tables(times: np.ndarray, z: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each chain and each grid value of r: (log|M(r)| + 2 (K - 1) log r, D(r)), each (len(LOG_R), C).

    z: (K, C). weight: (K, C) relative weights (1 for a joint seen at full trust, 0 for missing)."""
    K, C = z.shape
    G = len(LOG_R)
    r = 10.0 ** LOG_R
    w = np.broadcast_to(weight.T, (G, C, K))
    zc = detrend(times, z, weight)
    cb = cholesky_banded(chain_band(times, w, np.broadcast_to((1.0 / r)[:, None], (G, C))), lower=True,
                         check_finite=False)
    log_det = 2.0 * np.sum(np.log(cb[0]).reshape(G, C, 2 * K), axis=2)
    rhs = np.zeros((G, C, K, 2))
    rhs[..., 0] = w * zc.T
    x = cho_solve_banded((cb, True), rhs.ravel(), check_finite=False).reshape(G, C, K, 2)
    D = np.sum(weight * zc * zc, axis=0)[None, :] - np.sum(rhs[..., 0] * x[..., 0], axis=2)
    return log_det + 2.0 * (K - 1) * np.log(r)[:, None], np.maximum(D, 1e-300)


def bias_likelihood(times: np.ndarray, z: np.ndarray, weight: np.ndarray, q: np.ndarray, sd_w: np.ndarray,
                    sd_b: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """-2 log p (G,) of C chains under white noise sd_w plus a wandering error (sd_b, tau), for G trial triples.

    z: (K, C). weight: (K, C) relative weights. q: (C,). The constant left out is the one the tables leave out,
    so this can be set against Lookup.cost for the same chains."""
    K, C = z.shape
    sd_w, sd_b, tau = (np.asarray(v, dtype=float) for v in (sd_w, sd_b, tau))
    G = len(sd_w)
    zc = detrend(times, z, weight)
    w = weight.T[None] / (sd_w * sd_w)[:, None, None]  # (G, C, K)
    ab = bias_chain_band(times, w, np.broadcast_to(1.0 / q, (G, C)), np.broadcast_to((sd_b**-2)[:, None], (G, C)),
                         np.broadcast_to(tau[:, None], (G, C)))
    cb = cholesky_banded(ab, lower=True, check_finite=False)
    log_det = 2.0 * np.sum(np.log(cb[0]).reshape(G, -1), axis=1)
    rhs = np.zeros((G, C, K, 3))
    rhs[..., 0] = rhs[..., 2] = w * zc.T
    x = cho_solve_banded((cb, True), rhs.ravel(), check_finite=False).reshape(G, C, K, 3)
    D = np.sum(w * (zc * zc).T, axis=(1, 2)) - np.sum(rhs * x, axis=(1, 2, 3))
    rho2 = np.exp(-2.0 * np.diff(times)[None, :] / tau[:, None])
    wander = C * (K * np.log(sd_b * sd_b) + np.sum(np.log1p(-rho2), axis=1))
    return (log_det + D + float((weight > 0).sum()) * np.log(sd_w * sd_w) + wander
            + 2.0 * (K - 1) * float(np.sum(np.log(q))))


@dataclass(frozen=True)
class Lookup:
    """The likelihood tables on a fine grid of log10(r), so that a search is a matter of looking values up."""

    T: np.ndarray  # (F, C)
    log_D: np.ndarray  # (F, C)
    count: np.ndarray  # (C,) measurements in each chain

    @classmethod
    def build(cls, tables: tuple[np.ndarray, np.ndarray], count: np.ndarray) -> "Lookup":
        fine = np.arange(LOG_R[0], LOG_R[-1] + 1e-9, FINE)
        return cls(T=CubicSpline(LOG_R, tables[0], axis=0)(fine),
                   log_D=CubicSpline(LOG_R, np.log(tables[1]), axis=0)(fine), count=count)

    def cost(self, var: np.ndarray, q: np.ndarray, chains: np.ndarray) -> np.ndarray:
        """-2 log p summed over `chains` (their numbers), for trial values var and q, each (n, len(chains))."""
        f = (np.clip(np.log10(q / var), LOG_R[0], LOG_R[-1]) - LOG_R[0]) / FINE
        i = np.minimum(f.astype(np.int64), len(self.T) - 2)
        u = f - i
        t = (1.0 - u) * self.T[i, chains] + u * self.T[i + 1, chains]
        d = np.exp((1.0 - u) * self.log_D[i, chains] + u * self.log_D[i + 1, chains])
        return np.sum((self.count[chains] - 2) * np.log(var) + t + d / var, axis=-1)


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


def _search(cost: Any, start: float, lo: float, hi: float, span: float = 1.0, step: float = 0.02) -> float:
    """The value in [lo, hi] with the lowest cost, looked for a factor 10^span either side of `start`."""
    grid = start * 10.0 ** np.arange(-span, span + 1e-9, step)
    grid = grid[(grid >= lo) & (grid <= hi)]
    if grid.size == 0:
        return float(np.clip(start, lo, hi))
    return float(grid[int(np.argmin(cost(grid)))])


def _fit_plane(look: Lookup, used: np.ndarray, var: float, q: np.ndarray, free_var: bool, free_q: np.ndarray,
               unit: np.ndarray, bounds: tuple[float, float], floor: float) -> tuple[float, np.ndarray]:
    """(sd_plane^2, q per unit) from the chains across the image, cycling through the unknowns.

    unit: (36,) which q each chain uses (its joint group's, or its joint's own)."""
    q = q.copy()
    q_grid = 10.0 ** np.arange(np.log10(bounds[0]), np.log10(bounds[1]) + 1e-9, 0.05)
    plane = np.flatnonzero(used & (CHAIN_AXIS == 0))
    for _ in range(8):
        before = np.concatenate([[var], q])
        for g in range(len(q)):
            chains = np.flatnonzero(used & (CHAIN_AXIS == 0) & (unit == g))
            if free_q[g] and len(chains):
                trial = np.broadcast_to(q_grid[:, None], (len(q_grid), len(chains)))
                q[g] = q_grid[int(np.argmin(look.cost(np.full_like(trial, var), trial, chains)))]
        if free_var and len(plane):
            qc = q[unit[plane]][None, :]
            var = _search(lambda v: look.cost(np.broadcast_to(v[:, None], (len(v), len(plane))), qc, plane), var,
                          floor * floor, np.inf)
        if np.allclose(np.concatenate([[var], q]), before, rtol=1e-3):
            break
    return var, q


def _fit_bias(times: np.ndarray, z: np.ndarray, weight: np.ndarray, q: np.ndarray, sd0: float, plain: float,
              floor: float, given_sd: float | None, given_tau: float | None, keep_above: float
              ) -> tuple[float, float, float, float]:
    """(white sd, bias sd, correlation time, gain) for the depth chains z (K, 12), by a grid search.

    sd0: the depth noise the white-noise model found. plain: that model's -2 log p. gain is how much lower the
    wandering-error model's -2 log p is; the caller keeps the model when it is above keep_above. Three rounds:
    a coarse grid, then twice a finer one around the best."""
    def grid(sw: np.ndarray, sb: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b, c = np.meshgrid(np.unique(np.maximum(sw, floor)), np.unique(np.maximum(sb, floor)), np.unique(tau),
                              indexing="ij")
        return a.ravel(), b.ravel(), c.ravel()

    sw = sd0 * np.array([0.15, 0.5, 0.9])
    sb = sd0 * np.array([0.35, 0.6, 1.0]) if given_sd is None else np.array([given_sd])
    tau = np.array([0.02, 0.05, 0.125]) if given_tau is None else np.array([given_tau])
    best = (sd0, 0.0, 0.0, np.inf)
    for spread in (None, 1.6, 1.25):
        if spread is not None:
            if plain - best[3] < 0.5 * keep_above:  # nowhere near being kept: not worth a finer search
                break
            near = np.array([1.0 / spread, 1.0, spread])
            sw = best[0] * near
            sb = best[1] * near if given_sd is None else sb
            tau = np.clip(best[2] * near, 0.005, 1.0) if given_tau is None else tau
        a, b, c = grid(sw, sb, tau)
        cost = bias_likelihood(times, z, weight, q, a, b, c)
        i = int(np.argmin(cost))
        if cost[i] < best[3]:
            best = (float(a[i]), float(b[i]), float(c[i]), float(cost[i]))
    return best[0], best[1], best[2], plain - best[3]


def dense_run(times: np.ndarray) -> slice:
    """The longest stretch of frames at the swing's fastest frame rate (gaps within 1.5 times the smallest).

    A swing file keeps every frame around contact and every fourth one outside (measure/hit_files.py), so this
    is the quarter second in which the swing happens. With evenly spaced frames it is the whole swing."""
    gap = np.diff(times)
    close = np.concatenate([[False], gap <= 1.5 * gap.min(), [False]])
    edges = np.flatnonzero(close[1:] != close[:-1]).reshape(-1, 2)  # runs of close gaps: [first gap, one past last]
    first, stop = edges[int(np.argmax(edges[:, 1] - edges[:, 0]))]
    return slice(int(first), int(stop) + 1)


def estimate(times: np.ndarray, z: np.ndarray, seen: np.ndarray, scale: np.ndarray, config: FusionConfig
             ) -> tuple[NoiseScales, np.ndarray, np.ndarray]:
    """The swing's noise scales, and smoothed (positions, velocities), each (K, 12, 3), to start the solver from.

    z: (K, 12, 3) joints (NaN where missing). seen: (K, 12). scale: (K, 12) how many times noisier than usual
    each joint is in each frame (from the pose model's visibility; 1 = as usual)."""
    K = len(times)
    if K < 4:
        raise FusionError(f"a swing needs at least 4 frames to estimate from, not {K}")
    enough = seen.sum(axis=0) >= 4
    if not enough.all():
        missing = [SOLVED[j] for j in np.flatnonzero(~enough)]
        raise FusionError(f"joints {missing} are seen in fewer than 4 frames; the estimator needs every one of the "
                          "12 solved joints in at least 4 frames")
    if config.q_per not in ("group", "joint") or config.q_frames not in ("all", "dense"):
        raise FusionError("config.q_per must be 'group' or 'joint', and config.q_frames 'all' or 'dense'")
    z = np.where(seen[..., None], z, 0.0)
    given_q = dict(config.q or {})
    per_joint = config.q_per == "joint"
    joint_unit = np.arange(N_SOLVED) if per_joint else GROUP_INDEX  # (12,) which q each joint uses
    unit = np.repeat(joint_unit, 3)
    group_of_unit = GROUP_INDEX if per_joint else np.arange(len(GROUPS))
    free_q = np.array([GROUPS[g] not in given_q for g in group_of_unit])
    q = np.array([given_q.get(GROUPS[g], PROVISIONAL_Q[GROUPS[g]]) for g in group_of_unit], dtype=float)
    guess = three_point_sd(times, z, seen)
    guessed = guess is not None
    if guess is None:
        guess = (0.02, 0.02 * config.kappa_default)
    sd_plane = config.sd_plane if config.sd_plane is not None else max(guess[0], config.sd_floor)
    sd_depth = sd_plane * config.kappa if config.kappa is not None else max(guess[1], config.sd_floor)
    free_plane, free_depth = config.sd_plane is None, config.kappa is None
    # First pass: robust smoothing with provisional scales, to find the gross outliers.
    sd = scale[..., None] * np.array([sd_plane, sd_plane, sd_depth])
    P, _, _ = _robust_smooth(times, z, seen, sd, q[joint_unit], config.huber_k, passes=2)
    resid = np.where(seen[..., None], (P - z) / scale[..., None], np.nan)
    spread = np.array([MAD * np.nanmedian(np.abs(resid[..., :2])), MAD * np.nanmedian(np.abs(resid[..., :2])),
                       MAD * np.nanmedian(np.abs(resid[..., 2]))])
    spread = np.maximum(spread, config.sd_floor)
    keep = seen & ~(np.linalg.norm(np.nan_to_num(resid / spread), axis=2) > FLAG_SD)
    weight = np.repeat((keep / (scale * scale))[..., None], 3, axis=2).reshape(K, -1)
    source = {"sd_plane": "given", "sd_depth": "given", **{g: "given" for g in GROUPS}}
    bias_sd = bias_tau = gain = 0.0
    run = dense_run(times) if config.q_frames == "dense" else slice(0, K)
    if run.stop - run.start < 16:
        run = slice(0, K)
    fit = run.stop - run.start >= 8 and (free_plane or free_depth or free_q.any() or config.depth_bias)
    if fit:
        tr, zr, wr = times[run], z[run].reshape(run.stop - run.start, -1), weight[run]
        count = (wr > 0).sum(axis=0)
        used = count > 2
        look = Lookup.build(likelihood_tables(tr, zr, wr), count)
        var, q = _fit_plane(look, used, sd_plane**2, q, free_plane, free_q, unit, config.q_bounds, config.sd_floor)
        sd_plane = float(np.sqrt(var))
        depth = np.flatnonzero(used & (CHAIN_AXIS == 1))
        qc = q[unit[depth]][None, :]

        def depth_cost(v: np.ndarray) -> np.ndarray:
            return look.cost(np.broadcast_to(v[:, None], (len(v), len(depth))), qc, depth)

        if config.kappa is not None:
            sd_depth = sd_plane * config.kappa
        elif len(depth):
            sd_depth = float(np.sqrt(_search(depth_cost, sd_depth**2, config.sd_floor**2, np.inf)))
        source["sd_plane"] = "estimated" if free_plane else "given"
        source["sd_depth"] = "estimated" if free_depth else "given"
        for g in group_of_unit[free_q]:
            source[GROUPS[g]] = "estimated"
        if config.depth_bias and len(depth) == N_SOLVED:
            zd, wd = zr[:, 2::3], wr[:, 2::3]
            keep_above = BIAS_NUMBERS * float(np.log((wd > 0).sum()))  # the Bayes information criterion
            sw, sb, tau, gain = _fit_bias(tr, zd, wd, q[joint_unit], sd_depth, float(depth_cost(
                np.array([sd_depth**2]))[0]), config.sd_floor, config.depth_bias_sd, config.depth_bias_tau_s,
                keep_above)
            if gain > keep_above:
                sd_depth, bias_sd, bias_tau = sw, sb, tau
                source["sd_depth"] = "estimated"
    else:
        for name, free in (("sd_plane", free_plane), ("sd_depth", free_depth)):
            source[name] = "given" if not free else ("estimated" if guessed else "default")
        for g in group_of_unit[free_q]:
            source[GROUPS[g]] = "default"
    q_joint = q[joint_unit]
    by_group = {g: float(np.exp(np.mean(np.log(q_joint[GROUP_INDEX == i])))) for i, g in enumerate(GROUPS)}
    scales = NoiseScales(sd_plane=sd_plane, sd_depth=sd_depth, q=by_group, q_joint=tuple(float(v) for v in q_joint),
                         depth_bias_sd=bias_sd, depth_bias_tau_s=bias_tau, depth_bias_gain=gain, source=source)
    # Second pass: the same smoother with the fitted scales gives the solver its start.
    sd = scale[..., None] * np.array([sd_plane, sd_plane, float(np.hypot(sd_depth, bias_sd))])
    P, V, _ = _robust_smooth(times, z, seen, sd, q_joint, config.huber_k, passes=3)
    return scales, P, V


__all__ = ["BIAS_NUMBERS", "LOG_R", "Lookup", "NoiseScales", "bias_chain_band", "bias_likelihood", "chain_band",
           "dense_run", "detrend", "estimate", "likelihood_tables", "smooth_chains", "three_point_sd"]
