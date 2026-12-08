"""ghostgen v2's soft conditioning: the swing given its contact features, as noisy observations. Owner: aryan.

v1 forced a rebuilt swing to meet five contact features exactly. v2 treats them as noisy observations of the
swing drawn by the population basis, c being the swing's basis coordinates (prior.py):

    swing        w = origin + D x                      (prior.Personal.frame: the population basis and the
                                                        player's own directions; origin holds their own mean
                                                        outside them)
    prior        x ~ N(mu, C)                          (the player's predictive)
    observation  f_obs = f(w) + eps,  eps ~ N(0, R),  R diagonal

f is the hit table's own formulas (v1's features.py, measured on the model's own curve). R is each feature's
noise, estimated inside the training fold: how far each training swing's features move between its full curve
and the same swing drawn in its player's frame (v2.feature_noise), so it is the part of a feature the model's
directions cannot explain. The posterior mode is found by iterated linearisation (the iterated extended Kalman
filter, which is Gauss-Newton on the MAP objective with the prior as the penalty):

    x <- mu + C J^T (J C J^T + R)^-1 (f_obs - f(x) - J (mu - x)),     J = df/dx at x

with a backtracking line search on  (x - mu)^T C^-1 (x - mu) + (f(x) - f_obs)^T R^-1 (f(x) - f_obs).
It always returns an answer: if the features can't be measured at the prior mean, the prior mean itself (with
converged False). The posterior covariance is C - C J^T (J C J^T + R)^-1 J C at the answer.

For the hand's position at contact (features.LINEAR_FEATURES) f is linear in x, and one step is the exact
closed-form posterior.

band_cov() turns the posterior into each joint's 3 x 3 covariance at each frame, adding the part of the swing
left outside the basis and the frames' own noise: the ghost's band.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ghostgen import body
from ghostgen import features as ft

MAX_ITERS = 12
TOL = 1e-6  # stop when the objective improves by less than this share


@dataclass
class Posterior:
    c: np.ndarray  # posterior mode of the coordinates x
    cov: np.ndarray  # their posterior covariance
    converged: bool  # the iterations stopped before the step limit (False also when the features could not be
    # measured at all): either the objective improved by less than TOL, or no step of the line search improved it
    iters: int
    measured: bool  # the features could be measured at the prior mean
    stalled: bool = False  # it stopped because no step of the line search improved the objective (counted in
    # converged; reported apart, because it is a stall, not a proven mode)


def _feats(origin: np.ndarray, D: np.ndarray, rig: ft.Rig, x: np.ndarray,
           names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(features, slopes against x) of the swing origin + D x on this rig."""
    w = origin + D @ x
    P = rig.frames(w)
    ctx = ft.context(P, rig.tau, rig.hand, rig.height_m)
    return ft.quick(P, ctx, rig.hand, names), ft.slopes(rig, P, ctx, names) @ D


def wrap(r: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """Residuals, with an angle's wrapped into -180..180."""
    out = np.array(r, dtype=float)
    for i, n in enumerate(names):
        if ft.UNIT[n] == "deg":
            out[i] = (out[i] + 180.0) % 360.0 - 180.0
    return out


def posterior(origin: np.ndarray, D: np.ndarray, mu: np.ndarray, C: np.ndarray, rig: ft.Rig,
              names: tuple[str, ...], f_obs: np.ndarray, R: np.ndarray, max_iters: int = MAX_ITERS) -> Posterior:
    """The posterior over x, for the swing origin + D x with prior x ~ N(mu, C), given noisy contact features
    f_obs with noise variances R. Always returns an answer."""
    mu = np.asarray(mu, dtype=float)
    C = 0.5 * (np.asarray(C, dtype=float) + np.asarray(C, dtype=float).T)
    f_obs = np.asarray(f_obs, dtype=float)
    R = np.asarray(R, dtype=float)
    Ci = np.linalg.inv(C + 1e-12 * np.trace(C) / len(C) * np.eye(len(C)))

    def objective(x: np.ndarray, f: np.ndarray) -> float:
        d = x - mu
        r = wrap(f - f_obs, names)
        return float(d @ Ci @ d + np.sum(r * r / R))

    try:
        f, J = _feats(origin, D, rig, mu, names)
    except ft.FeatureError:
        return Posterior(mu.copy(), C.copy(), False, 0, False)
    x = mu.copy()
    obj = objective(x, f)
    converged, stalled, done = False, False, 0
    for done in range(1, max_iters + 1):
        S = J @ C @ J.T + np.diag(R)
        gain = np.linalg.solve(S, J @ C).T  # C J^T S^-1
        step = mu + gain @ (wrap(f_obs - f, names) - J @ (mu - x)) - x
        moved = False
        for part in (1.0, 0.5, 0.25, 0.125, 0.0625):
            trial = x + part * step
            try:
                f2, J2 = _feats(origin, D, rig, trial, names)
            except ft.FeatureError:
                continue
            o2 = objective(trial, f2)
            if o2 < obj:
                moved = True
                break
        if not moved:
            converged, stalled = True, True  # no step improves the objective: stopped, not a proven mode
            break
        gained = obj - o2
        x, f, J, obj = trial, f2, J2, o2
        if gained <= TOL * max(obj, 1.0):
            converged = True
            break
    S = J @ C @ J.T + np.diag(R)
    cov = C - C @ J.T @ np.linalg.solve(S, J @ C)
    return Posterior(x, 0.5 * (cov + cov.T), converged, done, True, stalled)


def tolerance_floor(names: tuple[str, ...]) -> np.ndarray:
    """The smallest feature noise allowed: v1's loose tolerance (0.5 deg, 5 mm, 0.05 m/s), squared."""
    tol = {"deg": 0.5, "m": 0.005, "m/s": 0.05}
    return np.array([tol[ft.UNIT[n]] ** 2 for n in names])


def band_cov(D: np.ndarray, cov_x: np.ndarray, basis_phi: np.ndarray, out_var: np.ndarray,
             frame_var: np.ndarray) -> np.ndarray:
    """(frames, 16 points, 3, 3): each model point's predictive covariance at each frame, in torso lengths
    squared: the posterior over x (directions D), the weights' variance outside D (out_var, (d,)), and the
    frames' own noise (frame_var, (16, 3))."""
    k = basis_phi.shape[1]
    D4 = D.reshape(body.N_PTS, 3, k, D.shape[1])
    G = np.einsum("tk,pakl->tpal", basis_phi, D4)  # (frames, points, axes, directions)
    cov = np.einsum("tpal,lm,tpbm->tpab", G, cov_x, G)
    var = np.einsum("tk,pak->tpa", basis_phi ** 2, np.asarray(out_var).reshape(body.N_PTS, 3, k)) + frame_var[None]
    idx = np.arange(3)
    cov[:, :, idx, idx] += var
    return cov
