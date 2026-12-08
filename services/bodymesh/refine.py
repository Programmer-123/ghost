"""The least-squares smoother: mesh joints on some frames, 2D joints, fixed bones and the watch. Owner: aryan.

    refine(clip, settings) -> Refined      the whole clip at once (two passes, with the swap test between them)
    solve(problem, x0, ...)                one Gauss-Newton solve of the cost below

The unknowns are every refined joint's 3D position in the camera frame at every frame of the clip, X[t, j], and
one length per bone, L[b], for the whole clip (one set per player). The cost is a sum of squared residuals, each
divided by its noise size (Settings), with Huber's loss on the 2D and mesh terms:

    2D        (pi(X[t, j]) - uv[t, j]) / sd_2d                       every frame with a 2D joint, pi the pinhole camera
    mesh      ((X[t, j] - hip(X[t])) - (M[m, j] - hip(M[m]))) / sd    the frames where the mesh model ran, hip-centred
    root      (hip(X[t]) - hip(M[m])) / root_sd                      weak: the mesh's absolute place
    bones     (|X[t, a] - X[t, b]| - L[b]) / bone_sd                  every frame, every bone
    lengths   (L[b] - L0[b]) / length_sd                              L0 the median mesh bone (or the player's own)
    smooth    accel(X[., j])[t] / acc_sd * sqrt(h / h240)              second difference on the frames' own times,
                                                                       Huber's loss beyond smooth_huber sizes
    watch     (|u[k+1] - u[k]| / h - w_perp(t)) / watch_sd            u the forearm's direction, w_perp the gyro's
                                                                       turn rate across the forearm

Solved by Gauss-Newton with Levenberg-Marquardt damping on a sparse Jacobian (scipy.sparse), Huber by
reweighting. Pure numpy and scipy.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.linalg import cho_solve_banded, cholesky_banded

from bodymesh.core import (BONES, N_JOINTS, SLOT, BodymeshError, Intrinsics, swap_permutation)
from physics.skeleton import ARM, L_HIP, R_HIP

H240 = 1.0 / 240.0
ARM_SLOTS = {SLOT[ARM[h][k]] for h in ("L", "R") for k in ("el", "wr", "index")}
LH, RH = SLOT[L_HIP], SLOT[R_HIP]
BONE_SLOTS = np.array([(SLOT[a], SLOT[b]) for a, b in BONES])


@dataclass(frozen=True)
class Settings:
    """The smoother's noise sizes and the swap test's threshold. Chosen on development seeds (tune.py), never on
    the validate seeds; docs/frontier/BODYMESH.md section 2 gives the grid and the choice."""

    sd_2d_px: float = 3.0  # 2D joint noise, pixels (tuned; started at 5)
    mesh_sd_plane: float = 0.03  # m, mesh joint noise across the image (hip-centred)
    mesh_sd_depth: float = 0.10  # m, mesh joint noise along the lens axis (hip-centred; tuned, started at 0.06)
    root_sd: tuple[float, float, float] = (0.2, 0.2, 1.0)  # m, the mesh's absolute hip centre (weak)
    depth_scale_sd: float = 0.2  # prior on the mesh's depth scale (hip-centred depth offsets) around 1
    bone_sd: float = 0.002  # m: bones are held to about 2 mm
    length_sd: float = 0.03  # m, the prior on each bone length around L0
    acc_sd_arm: float = 600.0  # m/s^2, elbow, wrist and index (tuned; started at 150)
    acc_sd_body: float = 40.0  # m/s^2, every other joint
    watch_sd: float = 1.0  # rad/s, the forearm's turn rate across its axis
    huber: float = 2.5  # Huber's loss beyond this many noise sizes (2D and mesh terms)
    smooth_huber: float = 1.0  # Huber's loss on the smoothness term beyond this many sizes, 0 = plain squares (tuned;
    #                            started at 2): lets the arm take the large accelerations near contact
    pass1_huber: float = 1.5  # the first pass, before the swap test, trusts the mesh less
    swap_tau: float = 0.02  # m: a group is called swapped when swapping brings the mesh this much closer (tuned;
    #                         started at 0.05)
    iterations: int = 12
    pass1_iterations: int = 8
    lm_tries: int = 6  # damping tries (x4 each) per step; when none lowers the cost the solve stops, "stalled"
    use_watch: bool = True


SETTINGS = Settings()


@dataclass(frozen=True)
class WatchRates:
    """The gyro's turn rate across the hitting forearm at its own sample times, on the frames' clock (rad/s)."""

    t: np.ndarray  # (n,) s
    rate: np.ndarray  # (n,) rad/s, |w - (w . a) a|, a the forearm's axis in the watch's own axes
    sd: np.ndarray  # (n,) rad/s, the noise size of each sample
    hand: str  # "R" or "L": which forearm


@dataclass(frozen=True)
class Clip:
    """One hit's inputs. Frame times may be uneven (a swing file keeps every 4th frame outside contact)."""

    times: np.ndarray  # (T,) s
    uv: np.ndarray  # (T, N_JOINTS, 2) 2D joints, pixels; NaN where missing
    mesh_frames: np.ndarray  # (M,) frame numbers (into times) where the mesh model ran
    mesh: np.ndarray  # (M, N_JOINTS, 3) the mesh model's joints, camera frame, metres
    intrinsics: Intrinsics
    hand: str = "R"
    watch: Any = None  # a fusion.config.WatchWindow on the frames' clock, or None
    lengths: np.ndarray | None = None  # (len(BONES),) the player's own bone lengths, when known
    label: str = "MOCK"

    def __post_init__(self) -> None:
        T, M = len(self.times), len(self.mesh_frames)
        if np.shape(self.uv) != (T, N_JOINTS, 2) or np.shape(self.mesh) != (M, N_JOINTS, 3):
            raise BodymeshError(f"a clip needs uv ({T}, {N_JOINTS}, 2) and mesh ({M}, {N_JOINTS}, 3), not "
                                f"{np.shape(self.uv)} and {np.shape(self.mesh)}")
        if T < 4 or np.any(np.diff(self.times) <= 0) or not np.isfinite(self.times).all():
            raise BodymeshError("a clip needs at least 4 frames with finite, increasing times")
        if M < 2 or np.any(np.diff(self.mesh_frames) <= 0) or self.mesh_frames[0] < 0 or self.mesh_frames[-1] >= T:
            raise BodymeshError("a clip needs mesh joints on at least 2 distinct frames inside the clip, in order")
        if not np.isfinite(self.mesh).all():
            raise BodymeshError("every mesh joint must be 3 finite numbers (a mesh model gives the whole body)")
        if self.hand not in ("R", "L"):
            raise BodymeshError(f"hand must be 'R' or 'L', not {self.hand!r}")


@dataclass
class Refined:
    """The smoother's answer for one clip."""

    X: np.ndarray  # (T, N_JOINTS, 3) camera frame, metres
    lengths: np.ndarray  # (len(BONES),) m
    swaps: np.ndarray  # (M, 2) bool: arms, legs called swapped on each mesh frame
    scores: np.ndarray  # (M, 2) m: how much closer swapping brings the mesh (the swap test's statistic)
    pass1: np.ndarray  # (T, N_JOINTS, 3) the first pass, before the swap test
    info: dict[str, Any] = field(default_factory=dict)


# ---- the residual blocks ---------------------------------------------------------------------------------------------

def _xi(t: np.ndarray, j: np.ndarray, a: int | np.ndarray) -> np.ndarray:
    return (np.asarray(t) * N_JOINTS + np.asarray(j)) * 3 + a


def _huber_w(s: np.ndarray, c: float) -> np.ndarray:
    """Huber's reweighting: 1 inside c noise sizes, c / s beyond."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s <= c, 1.0, c / np.maximum(s, 1e-12))


def _huber_rho(s: np.ndarray, c: float) -> np.ndarray:
    return np.where(s <= c, 0.5 * s * s, c * s - 0.5 * c * c)


@dataclass
class Problem:
    """The cost for one clip, built once; residuals() evaluates it at any x."""

    clip: Clip
    settings: Settings
    mesh: np.ndarray  # (M, J, 3) after the swap fix
    L0: np.ndarray
    huber: float
    rates: WatchRates | None = None

    def __post_init__(self) -> None:
        c, s = self.clip, self.settings
        T = len(c.times)
        self.T = T
        self.nX = T * N_JOINTS * 3
        self.nB = len(BONES)
        self.n = self.nX + self.nB + 1  # joints, bone lengths, the mesh's depth scale
        ok = np.isfinite(c.uv).all(axis=2)
        self.obs_t, self.obs_j = np.nonzero(ok)
        self.obs_uv = c.uv[self.obs_t, self.obs_j]
        h = np.diff(c.times)
        self.h = h
        h1, h2 = h[:-1], h[1:]
        self.c1 = 2.0 / (h1 * (h1 + h2))
        self.c2 = -2.0 / (h1 * h2)
        self.c3 = 2.0 / (h2 * (h1 + h2))
        acc_sd = np.array([s.acc_sd_arm if j in ARM_SLOTS else s.acc_sd_body for j in range(N_JOINTS)])
        hbar = 0.5 * (h1 + h2)
        self.acc_scale = np.sqrt(hbar / H240)[:, None] / acc_sd[None, :]  # (T-2, J)
        self.mesh_sd = np.array([s.mesh_sd_plane, s.mesh_sd_plane, s.mesh_sd_depth])
        self.root_sd = np.asarray(s.root_sd, float)
        self.pairs = None
        if self.rates is not None:
            k = np.searchsorted(c.times, self.rates.t, side="right") - 1
            keep = (k >= 0) & (k < T - 1)
            self.pairs = (k[keep], self.rates.rate[keep], self.rates.sd[keep])
            hand = self.rates.hand
            self.el, self.wr = SLOT[ARM[hand]["el"]], SLOT[ARM[hand]["wr"]]

    # Each block returns (residual, weight-free Jacobian as rows, cols, vals, robust group or None).
    def blocks(self, x: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]]:
        c, s = self.clip, self.settings
        T, J = self.T, N_JOINTS
        X = x[: self.nX].reshape(T, J, 3)
        L = x[self.nX:self.nX + self.nB]
        gamma = x[-1]
        out = []
        # 2D
        t, j = self.obs_t, self.obs_j
        P = X[t, j]
        z = np.maximum(P[:, 2], 1e-3)
        K = c.intrinsics
        u = K.fx * P[:, 0] / z + K.cx
        v = K.fy * P[:, 1] / z + K.cy
        sd = s.sd_2d_px
        r = np.stack([(u - self.obs_uv[:, 0]) / sd, (v - self.obs_uv[:, 1]) / sd], axis=1).ravel()
        n = len(t)
        ru, rv = 2 * np.arange(n), 2 * np.arange(n) + 1
        rows = np.concatenate([ru, ru, rv, rv])
        cols = np.concatenate([_xi(t, j, 0), _xi(t, j, 2), _xi(t, j, 1), _xi(t, j, 2)])
        vals = np.concatenate([K.fx / z, -K.fx * P[:, 0] / z ** 2, K.fy / z, -K.fy * P[:, 1] / z ** 2]) / sd
        out.append(("2d", r, rows, cols, vals, (2, n, self.huber)))
        # mesh, hip-centred
        mf = c.mesh_frames
        M = len(mf)
        target = self.mesh - 0.5 * (self.mesh[:, LH] + self.mesh[:, RH])[:, None, :]
        rootX = 0.5 * (X[mf, LH] + X[mf, RH])
        rel = X[mf] - rootX[:, None, :]
        scale = np.array([1.0, 1.0, gamma])
        r = ((rel * scale - target) / self.mesh_sd).ravel()  # (M, J, 3)
        mm, jj, aa = np.meshgrid(np.arange(M), np.arange(J), np.arange(3), indexing="ij")
        mm, jj, aa = mm.ravel(), jj.ravel(), aa.ravel()
        rid = np.arange(M * J * 3)
        w = 1.0 / self.mesh_sd[aa]
        tt = mf[mm]
        rows = np.concatenate([rid, rid, rid])
        cols = np.concatenate([_xi(tt, jj, aa), _xi(tt, LH, aa), _xi(tt, RH, aa)])
        w = w * np.where(aa == 2, gamma, 1.0)
        zr = rid[aa == 2]
        rows = np.concatenate([rows, zr])
        cols = np.concatenate([cols, np.full(len(zr), self.n - 1)])
        vals = np.concatenate([w, -0.5 * w, -0.5 * w, rel[..., 2].ravel() / self.mesh_sd[2]])
        out.append(("mesh", r, rows, cols, vals, (3, M * J, self.huber)))
        # the mesh's depth scale: a monocular model squeezes or stretches depth; a weak prior around 1
        out.append(("depth_scale", np.array([(gamma - 1.0) / s.depth_scale_sd]), np.array([0]), np.array([self.n - 1]),
                    np.array([1.0 / s.depth_scale_sd]), None))
        # root, absolute (weak)
        mroot = 0.5 * (self.mesh[:, LH] + self.mesh[:, RH])
        r = ((rootX - mroot) / self.root_sd).ravel()
        mm, aa = np.meshgrid(np.arange(M), np.arange(3), indexing="ij")
        mm, aa = mm.ravel(), aa.ravel()
        rid = np.arange(M * 3)
        w = 0.5 / self.root_sd[aa]
        out.append(("root", r, np.concatenate([rid, rid]),
                    np.concatenate([_xi(mf[mm], LH, aa), _xi(mf[mm], RH, aa)]), np.concatenate([w, w]), None))
        # bones
        a, b = BONE_SLOTS[:, 0], BONE_SLOTS[:, 1]
        d = X[:, a] - X[:, b]  # (T, B, 3)
        ln = np.maximum(np.linalg.norm(d, axis=2), 1e-9)
        r = ((ln - L[None, :]) / s.bone_sd).ravel()
        B = len(BONES)
        tt, bb = np.meshgrid(np.arange(T), np.arange(B), indexing="ij")
        tt, bb = tt.ravel(), bb.ravel()
        rid = np.arange(T * B)
        unit = (d / ln[..., None]).reshape(-1, 3) / s.bone_sd
        rows = np.concatenate([np.repeat(rid, 3), np.repeat(rid, 3), rid])
        cols = np.concatenate([(_xi(tt, a[bb], 0)[:, None] + np.arange(3)).ravel(),
                               (_xi(tt, b[bb], 0)[:, None] + np.arange(3)).ravel(), self.nX + bb])
        vals = np.concatenate([unit.ravel(), -unit.ravel(), np.full(T * B, -1.0 / s.bone_sd)])
        out.append(("bones", r, rows, cols, vals, None))
        # bone length prior
        r = (L - self.L0) / s.length_sd
        out.append(("lengths", r, np.arange(B), self.nX + np.arange(B), np.full(B, 1.0 / s.length_sd), None))
        # smoothness
        acc = (self.c1[:, None, None] * X[:-2] + self.c2[:, None, None] * X[1:-1] + self.c3[:, None, None] * X[2:])
        r = (acc * self.acc_scale[..., None]).ravel()
        tt, jj, aa = np.meshgrid(np.arange(1, T - 1), np.arange(J), np.arange(3), indexing="ij")
        tt, jj, aa = tt.ravel(), jj.ravel(), aa.ravel()
        sc = self.acc_scale[tt - 1, jj]
        rid = np.arange(len(tt))
        rows = np.concatenate([rid, rid, rid])
        cols = np.concatenate([_xi(tt - 1, jj, aa), _xi(tt, jj, aa), _xi(tt + 1, jj, aa)])
        vals = np.concatenate([self.c1[tt - 1] * sc, self.c2[tt - 1] * sc, self.c3[tt - 1] * sc])
        out.append(("smooth", r, rows, cols, vals, (3, (T - 2) * J, s.smooth_huber) if s.smooth_huber > 0 else None))
        # watch
        if self.pairs is not None and len(self.pairs[0]):
            k, rate, wsd = self.pairs
            d0 = X[k, self.wr] - X[k, self.el]
            d1 = X[k + 1, self.wr] - X[k + 1, self.el]
            n0 = np.maximum(np.linalg.norm(d0, axis=1), 1e-9)
            n1 = np.maximum(np.linalg.norm(d1, axis=1), 1e-9)
            u0, u1 = d0 / n0[:, None], d1 / n1[:, None]
            diff = u1 - u0
            f = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
            hk = self.h[k]
            r = (f / hk - rate) / wsd
            g = diff / f[:, None]  # df/du1; df/du0 = -g
            # du/dd = (I - u u^T) / |d|
            g1 = (g - np.sum(g * u1, axis=1)[:, None] * u1) / n1[:, None]
            g0 = -(g - np.sum(g * u0, axis=1)[:, None] * u0) / n0[:, None]
            sc = 1.0 / (hk * wsd)
            nw = len(k)
            rid = np.repeat(np.arange(nw), 3)
            cols, vals = [], []
            for frame, grad in ((k, g0), (k + 1, g1)):
                cols += [(_xi(frame, self.wr, 0)[:, None] + np.arange(3)).ravel(),
                         (_xi(frame, self.el, 0)[:, None] + np.arange(3)).ravel()]
                vals += [(grad * sc[:, None]).ravel(), (-grad * sc[:, None]).ravel()]
            out.append(("watch", r, np.concatenate([rid] * 4), np.concatenate(cols), np.concatenate(vals), None))
        return out

    def evaluate(self, x: np.ndarray, jac: bool = True) -> tuple[float, dict[str, float], Any, Any]:
        """(robust cost, cost per term, weighted Jacobian, weighted residual)."""
        parts, rs, Js = {}, [], []
        total = 0.0
        for name, r, rows, cols, vals, robust in self.blocks(x):
            if robust is not None:
                dim, count, c_ = robust
                s_ = np.linalg.norm(r.reshape(count, dim), axis=1)
                cost = float(np.sum(_huber_rho(s_, c_)))
                w = np.repeat(np.sqrt(_huber_w(s_, c_)), dim)
            else:
                cost = float(0.5 * np.sum(r * r))
                w = None
            parts[name] = cost
            total += cost
            if jac:
                rw = r if w is None else r * w
                vw = vals if w is None else vals * w[rows]
                rs.append(rw)
                Js.append(sp.csr_matrix((vw, (rows, cols)), shape=(len(r), self.n)))
        if not jac:
            return total, parts, None, None
        return total, parts, sp.vstack(Js, format="csr"), np.concatenate(rs)


def solve_normal(H: sp.csr_matrix, g: np.ndarray, nX: int) -> np.ndarray:
    """Solve H step = g for the smoother's normal equations. The joint block is banded (frame-major order, so a
    frame only touches its neighbours); the bone lengths are a dense border, handled by the Schur complement."""
    A = H[:nX, :nX].tocoo()
    Bm = H[:nX, nX:].toarray()
    C = H[nX:, nX:].toarray()
    upper = A.row <= A.col
    r, c, v = A.row[upper], A.col[upper], A.data[upper]
    u = int(np.max(c - r)) if len(r) else 0
    ab = np.zeros((u + 1, nX))
    ab[u + r - c, c] = v
    cb = cholesky_banded(ab, lower=False, check_finite=False)
    sol = cho_solve_banded((cb, False), np.column_stack([g[:nX], Bm]), check_finite=False)
    ax, ab_ = sol[:, 0], sol[:, 1:]
    S = C - Bm.T @ ab_
    dl = np.linalg.solve(S, g[nX:] - Bm.T @ ax)
    return np.concatenate([ax - ab_ @ dl, dl])


def solve(problem: Problem, x0: np.ndarray, iterations: int, tries: int = 6) -> tuple[np.ndarray, dict[str, Any]]:
    """Gauss-Newton with Levenberg-Marquardt damping. Returns (x, info). info["stop"] says why it stopped:
    "converged" (a step cut the cost by under 1e-6 of itself), "stalled" (no step lowered the cost in `tries`
    tries, which is not a minimum: the damping may simply not have grown enough) or "step_limit"."""
    x = x0.copy()
    lam = 1e-3
    cost, parts, J, r = problem.evaluate(x)
    history = [cost]
    converged = False
    stop = "step_limit"
    for _ in range(iterations):
        H = (J.T @ J).tocsr()
        g = -(J.T @ r)
        diag = H.diagonal()
        accepted = False
        for _try in range(tries):
            A = H + sp.diags(lam * diag + 1e-9, format="csr")
            try:
                step = solve_normal(A, g, problem.nX)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if not np.isfinite(step).all():
                lam *= 10.0
                continue
            xn = x + step
            cn, pn, Jn, rn = problem.evaluate(xn)
            if cn < cost:
                accepted = True
                rel = (cost - cn) / max(cost, 1e-12)
                x, cost, parts, J, r = xn, cn, pn, Jn, rn
                lam = max(lam / 3.0, 1e-7)
                history.append(cost)
                if rel < 1e-6:
                    converged = True
                break
            lam *= 4.0
        if not accepted:
            stop = "stalled"
            break
        if converged:
            stop = "converged"
            break
    return x, {"cost": cost, "parts": parts, "steps": len(history) - 1, "converged": stop == "converged",
               "stop": stop, "history": history}


# ---- the watch ------------------------------------------------------------------------------------------------------

def forearm_rates(X: np.ndarray, times: np.ndarray, hand: str) -> tuple[np.ndarray, np.ndarray]:
    """(mid times, turn rate of the forearm's direction between neighbouring frames, rad/s) from joints X."""
    el, wr = SLOT[ARM[hand]["el"]], SLOT[ARM[hand]["wr"]]
    d = X[:, wr] - X[:, el]
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    cosang = np.clip(np.sum(u[1:] * u[:-1], axis=1), -1.0, 1.0)
    return 0.5 * (times[1:] + times[:-1]), np.arccos(cosang) / np.diff(times)


def watch_rates(watch: Any, X: np.ndarray, times: np.ndarray, hand: str, settings: Settings) -> WatchRates | None:
    """The gyro's turn rate across the forearm, with the forearm's axis in the watch's own axes fitted (two
    numbers) to the turn rates of the joints X (the first pass). The mounting's nominal axis starts the fit.
    Samples near the gyro's range are left out. None when fewer than 8 samples fall inside the clip."""
    from fusion.config import nominal_mounting

    t = np.asarray(watch.t, float)
    g = np.asarray(watch.gyro, float)
    limit = np.radians(watch.range_dps) * 0.98
    keep = (t > times[0]) & (t < times[-1]) & (np.abs(g) < limit).all(axis=1)
    if keep.sum() < 8:
        return None
    t, g = t[keep], g[keep]
    mount = watch.mounting if watch.mounting is not None else nominal_mounting(hand)
    a0 = np.asarray(mount, float)[0, :]  # the forearm's e1 in the watch's axes: w_forearm = R_m w_watch
    tm, rc = forearm_rates(X, times, hand)
    cam = np.interp(t, tm, rc)
    e_1 = np.cross(a0, [1.0, 0.0, 0.0] if abs(a0[0]) < 0.9 else [0.0, 1.0, 0.0])
    e_1 /= np.linalg.norm(e_1)
    e_2 = np.cross(a0, e_1)

    def axis(p: np.ndarray) -> np.ndarray:
        a = a0 + p[0] * e_1 + p[1] * e_2
        return a / np.linalg.norm(a)

    def perp(p: np.ndarray) -> np.ndarray:
        a = axis(p)
        return np.linalg.norm(g - np.outer(g @ a, a), axis=1)

    fit = least_squares(lambda p: perp(p) - cam, np.zeros(2), loss="soft_l1", f_scale=2.0)
    rate = perp(fit.x)
    dr = np.abs(np.gradient(rate, t))
    sd = np.sqrt(settings.watch_sd ** 2 + (dr * float(watch.sync_unc_s)) ** 2)
    return WatchRates(t=t, rate=rate, sd=sd, hand=hand)


# ---- the whole clip -------------------------------------------------------------------------------------------------

def median_lengths(mesh: np.ndarray) -> np.ndarray:
    """(len(BONES),) each bone's median length over the mesh frames."""
    d = mesh[:, BONE_SLOTS[:, 0]] - mesh[:, BONE_SLOTS[:, 1]]
    return np.median(np.linalg.norm(d, axis=2), axis=0)


def initial(clip: Clip, mesh: np.ndarray) -> np.ndarray:
    """A starting point: the mesh joints carried between its frames in time, moved onto the 2D joints' sight lines
    at that depth."""
    T = len(clip.times)
    tm = clip.times[clip.mesh_frames]
    X = np.empty((T, N_JOINTS, 3))
    for j in range(N_JOINTS):
        for a in range(3):
            X[:, j, a] = np.interp(clip.times, tm, mesh[:, j, a])
    ok = np.isfinite(clip.uv).all(axis=2)
    X[ok] = clip.intrinsics.back_project(clip.uv[ok], X[ok][:, 2])
    return X


def swap_scores(mesh: np.ndarray, X_at_mesh: np.ndarray) -> np.ndarray:
    """(M, 2) for arms and legs: RMS distance of the mesh group from X (hip-centred) less the same with the group's
    left and right swapped. Positive = swapping brings the mesh closer."""
    from bodymesh.core import GROUP_NAMES, SWAP_GROUPS

    rel_m = mesh - 0.5 * (mesh[:, LH] + mesh[:, RH])[:, None]
    rel_x = X_at_mesh - 0.5 * (X_at_mesh[:, LH] + X_at_mesh[:, RH])[:, None]
    out = np.zeros((len(mesh), len(GROUP_NAMES)))
    for gi, g in enumerate(GROUP_NAMES):
        idx = [SLOT[j] for pair in SWAP_GROUPS[g] for j in pair]
        perm = swap_permutation([g])
        same = np.sqrt(np.mean(np.sum((rel_m[:, idx] - rel_x[:, idx]) ** 2, axis=2), axis=1))
        swapped = np.sqrt(np.mean(np.sum((rel_m[:, perm][:, idx] - rel_x[:, idx]) ** 2, axis=2), axis=1))
        out[:, gi] = same - swapped
    return out


def fix_swaps(mesh: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """The mesh frames with the flagged groups' left and right swapped back."""
    from bodymesh.core import GROUP_NAMES

    out = mesh.copy()
    for m in range(len(mesh)):
        groups = [g for gi, g in enumerate(GROUP_NAMES) if flags[m, gi]]
        if groups:
            out[m] = mesh[m][swap_permutation(groups)]
    return out


def depth_ratio(clip: Clip, mesh: np.ndarray) -> float:
    """How much bigger the 2D joints look than the mesh joints projected (median over the mesh frames). A mesh
    body of the right size placed too far along its sight lines looks this much smaller, so its hip centre is
    moved to (its depth / this ratio) before the solve. Scale-free: centred spreads in pixels."""
    ratios = []
    for m, t in enumerate(clip.mesh_frames):
        uv = clip.uv[t]
        pr = clip.intrinsics.project(mesh[m])
        ok = np.isfinite(uv).all(axis=1) & np.isfinite(pr).all(axis=1)
        if ok.sum() < 6:
            continue
        a, b = uv[ok] - uv[ok].mean(axis=0), pr[ok] - pr[ok].mean(axis=0)
        nb = float(np.sum(b * b))
        if nb > 0:
            ratios.append(np.sqrt(float(np.sum(a * a)) / nb))
    return float(np.median(ratios)) if ratios else 1.0


def place(mesh: np.ndarray, ratio: float) -> np.ndarray:
    """The mesh joints with the hip centre moved along its sight line to depth / ratio (the shape unchanged)."""
    r = 0.5 * (mesh[:, LH] + mesh[:, RH])[:, None, :]
    return mesh - r + r / ratio


def refine(clip: Clip, settings: Settings = SETTINGS, detect: bool = True) -> Refined:
    """Refine one clip: a first robust pass without the watch, the swap test against it, then the final pass
    with the flagged groups swapped back, the watch term (when there is a watch and use_watch) and full weights."""
    lengths0 = clip.lengths if clip.lengths is not None else None
    ratio = depth_ratio(clip, clip.mesh)
    mesh = place(clip.mesh, ratio)
    nb = len(BONES)
    x0 = np.concatenate([initial(clip, mesh).ravel(),
                         median_lengths(mesh) if lengths0 is None else np.asarray(lengths0, float), [1.0]])
    p1 = Problem(clip, settings, mesh, x0[-nb - 1:-1].copy(), settings.pass1_huber)
    x1, info1 = solve(p1, x0, settings.pass1_iterations, settings.lm_tries)
    T = len(clip.times)
    X1 = x1[: T * N_JOINTS * 3].reshape(T, N_JOINTS, 3)
    scores = swap_scores(mesh, X1[clip.mesh_frames])
    flags = scores > settings.swap_tau if detect else np.zeros_like(scores, dtype=bool)
    fixed = fix_swaps(mesh, flags)
    L0 = median_lengths(fixed) if lengths0 is None else np.asarray(lengths0, float)
    rates = None
    if settings.use_watch and clip.watch is not None:
        rates = watch_rates(clip.watch, X1, clip.times, clip.hand, settings)
    p2 = Problem(clip, settings, fixed, L0, settings.huber, rates)
    x2 = x1.copy()
    if flags.any():
        x2[: T * N_JOINTS * 3] = initial(clip, fixed).ravel()
    x2[-nb - 1:-1] = L0
    x2, info2 = solve(p2, x2, settings.iterations, settings.lm_tries)
    X = x2[: T * N_JOINTS * 3].reshape(T, N_JOINTS, 3)
    info = {"pass1": info1, "pass2": info2, "watch_samples": 0 if rates is None else int(len(rates.t)),
            "depth_ratio": ratio}
    info["depth_scale"] = float(x2[-1])
    return Refined(X=X, lengths=x2[-nb - 1:-1].copy(), swaps=flags, scores=scores, pass1=X1, info=info)


def with_settings(settings: Settings, **changes: Any) -> Settings:
    return replace(settings, **changes)


__all__ = ["Clip", "Problem", "Refined", "SETTINGS", "Settings", "WatchRates", "fix_swaps", "forearm_rates",
           "initial", "median_lengths", "refine", "solve", "swap_scores", "watch_rates", "with_settings"]
