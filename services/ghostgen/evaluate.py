"""Scoring: rebuild a held-out swing from its contact features, by the model and each baseline. Owner: aryan.

The task (the spec's): given ONLY a held-out swing's contact features, rebuild its whole trajectory. The
error is the mean distance between rebuilt and real joint positions (joints 11 to 16 and 23 to 28) over the
swing's own frames in the window, time-weighted so unevenly spaced frames count by the time they stand for,
in cm; and the same over the frames within AT_HALF_S of tau = AT_S, far from where the features pin the
swing down.

    model           the most likely swing under the factor model with those features (model.rebuild)
    mean swing      the training swings' mean curve
    averaged ghost  the mean curve of the K nearest training swings in feature space (the current method's
                    distance, coach.own_swing.scales and distance)
    current path    the current code itself on those neighbours: frames joined by straight lines on a
                    240-a-second grid, averaged, bones rescaled (coach.own_swing.align and rescale)
    rigid shift     for the edit task: a base swing with the hitting arm moved by one fixed vector

loo() leaves one swing out at a time within one player. across() scores swings with a model trained on
other swings (other players). A held-out swing never takes part in choosing its model's rank: the swings are
split into five outer folds, the rank for a fold is chosen on the other four only (factor.outer_ranks), and
each held-out swing's model is then fitted on every swing but itself.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from coach.own_swing import K_DEFAULT, align, bone_medians, distance, rescale, scales
from ghostgen import body, edit
from ghostgen import factor as fa
from ghostgen import features as ft
from ghostgen.basis import Basis
from physics.skeleton import ARM, BONES

AT_S, AT_HALF_S = -0.2, 0.03
NAMES = ft.BODY_FEATURES


@dataclass
class Item:
    """One swing to score."""

    id: str
    w: np.ndarray
    tau: np.ndarray
    points: np.ndarray  # (frames, 16, 3) torso lengths, NaN = missing
    torso_m: float
    feats: np.ndarray  # NAMES, on its own fitted curve
    swing: dict[str, Any] | None = None  # its file, for the current code path
    t_hit: float = 0.0


def item(prep: body.Prepared, feats: np.ndarray, swing: dict[str, Any] | None = None) -> Item:
    return Item(prep.id, prep.w, prep.tau, prep.points, prep.torso_m, np.asarray(feats, dtype=float)[: len(NAMES)],
                swing, prep.t_hit)


def frame_weights(tau: np.ndarray) -> np.ndarray:
    """The share of the window each frame stands for (half the gap to each neighbour)."""
    edges = np.concatenate([[tau[0]], (tau[1:] + tau[:-1]) / 2, [tau[-1]]])
    w = np.diff(edges)
    return w / w.sum() if w.sum() > 0 else np.full(len(tau), 1.0 / len(tau))


def error(points: np.ndarray, it: Item, scale_cm: float) -> tuple[float, float]:
    """(mean joint error over the window, the same near tau = AT_S), cm. points: (frames, 16, 3) at it.tau."""
    d = np.linalg.norm(points - it.points, axis=2)  # (frames, 16)
    ok = np.isfinite(d) & (body.BODY_WEIGHT > 0)
    wj = np.where(ok, body.BODY_WEIGHT, 0.0)
    per_frame = np.sum(np.where(ok, d, 0.0) * wj, axis=1) / np.maximum(wj.sum(axis=1), 1e-12)
    has = wj.sum(axis=1) > 0
    wf = frame_weights(it.tau) * has
    near = has & (np.abs(it.tau - AT_S) <= AT_HALF_S)
    return (float(per_frame @ wf / wf.sum()) * scale_cm if wf.sum() > 0 else float("nan"),
            float(per_frame[near].mean()) * scale_cm if near.any() else float("nan"))


def nearest(train: np.ndarray, target: np.ndarray, k: int = K_DEFAULT) -> np.ndarray:
    """The k training swings nearest the target in the current method's scaled feature distance."""
    rows = [dict(zip(NAMES, map(float, r))) for r in train]
    scale = scales(rows, NAMES)
    me = dict(zip(NAMES, map(float, target)))
    dist = np.array([np.inf if (v := distance(me, r, scale)) is None else v for r in rows])
    return np.argsort(dist, kind="stable")[: min(k, len(rows))]


def current_path(neigh: list[Item], it: Item, hand: str) -> np.ndarray | None:
    """The current code path on these neighbours, as (frames, 16, 3) points at it.tau in torso lengths."""
    from coach.own_swing import tau as grid_tau

    try:
        aligned = [align(n.swing, n.t_hit)[0] for n in neigh]
    except ValueError:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(np.stack(aligned), axis=0)
    mean = rescale(mean, bone_medians(aligned, list(BONES)), hand)
    pts = body.to_points(mean, float(np.median([n.torso_m for n in neigh])))
    g = grid_tau()
    out = np.full((len(it.tau), body.N_PTS, 3), np.nan)
    for p in range(body.N_PTS):
        ok = np.isfinite(pts[:, p]).all(axis=1)
        if ok.sum() >= 2:
            for c in range(3):
                out[:, p, c] = np.interp(it.tau, g[ok], pts[ok, p, c], left=np.nan, right=np.nan)
    return out


def loo(items: list[Item], basis: Basis, hand: str = "R", height_m: float | None = None, seed: int = 0,
        current: bool = False, edits: bool = False, max_rank: int = fa.MAX_RANK) -> dict[str, np.ndarray]:
    """Leave one swing out at a time within one player. Arrays of one value per swing, errors in cm."""
    n = len(items)
    x = np.stack([it.w for it in items])
    feats = np.stack([it.feats for it in items])
    scale_cm = 100.0 * float(np.median([it.torso_m for it in items]))  # a unit only: the same for every method
    outer = fa.folds_for(n, fa.FOLDS, seed)
    ranks = fa.outer_ranks(x, outer, seed=seed, max_rank=max_rank)  # chosen without the held-out swing
    keys = ["model", "knn", "mean", "model_at", "knn_at", "mean_at", "d2", "contour", "rank", "outside", "converged",
            "miss", "d2_train"]
    keys += ["current", "current_at", "model_same", "model_same_at"] if current else []
    keys += ["edit", "shift", "base", "edit_ok"] if edits else []
    out = {k: np.full(n, np.nan) for k in keys}
    for i, it in enumerate(items):
        tr = np.delete(np.arange(n), i)
        rank = ranks[int(outer[i])]
        model = fa.fit(x[tr], rank)
        torso = float(np.median([items[j].torso_m for j in tr]))
        rig = ft.canonical(basis, torso, hand, height_m)
        phi = basis.phi(it.tau)
        try:
            sol = edit.solve(model, rig, NAMES, it.feats, model.mu)
            w_model, out["converged"][i] = sol.w, float(sol.converged)
            out["miss"][i] = loose_miss(sol.targets - sol.values, NAMES)
        except (ft.FeatureError, edit.EditError):
            w_model, out["converged"][i], out["miss"][i] = model.mu, 0.0, np.inf
        nn = tr[nearest(feats[tr], it.feats)]
        m_pts = body.rebuild(basis, w_model, it.tau, phi)
        out["model"][i], out["model_at"][i] = error(m_pts, it, scale_cm)
        out["knn"][i], out["knn_at"][i] = error(body.rebuild(basis, x[nn].mean(axis=0), it.tau, phi), it, scale_cm)
        out["mean"][i], out["mean_at"][i] = error(body.rebuild(basis, model.mu, it.tau, phi), it, scale_cm)
        out["d2"][i], out["contour"][i], out["rank"][i] = model.distance2(it.w), fa.contour(rank, len(tr)), rank
        out["outside"][i] = float(out["d2"][i] > out["contour"][i])
        out["d2_train"][i] = float(np.mean(model.distance2(x[tr]))) if rank > 0 else 0.0
        if current:
            pts = current_path([items[j] for j in nn], it, hand)
            if pts is not None:
                out["current"][i], out["current_at"][i] = error(pts, it, scale_cm)
                same = Item(it.id, it.w, it.tau, np.where(np.isfinite(pts), it.points, np.nan), it.torso_m, it.feats)
                out["model_same"][i], out["model_same_at"][i] = error(m_pts, same, scale_cm)
        if edits:
            base = items[(i - 1) % n]  # the swing before this one (the last for the first): it is in the training set
            _edit_task(out, i, it, base, model, rig, basis, phi, hand, height_m, scale_cm)
    return out


def rank_floor(items: list[Item], outer: np.ndarray) -> tuple[float, float]:
    """Held-out log density per swing at rank 0 (no shared direction) and at rank 1 (the floor of the rank search),
    each fold's swings scored under a model fitted on the other folds: the same outer folds as `loo`."""
    x = np.stack([it.w for it in items])
    ll = [sum(float(fa.fit(x[outer != f], q).loglik(x[outer == f]).sum()) for f in np.unique(outer)) / len(x)
          for q in (0, 1)]
    return ll[0], ll[1]


def _edit_task(out: dict[str, np.ndarray], i: int, it: Item, base: Item, model: fa.Factor, rig: ft.Rig, basis: Basis,
               phi: np.ndarray, hand: str, height_m: float | None, scale_cm: float) -> None:
    """Turn the swing before into this one, knowing only this one's contact features: the model's edit, a rigid
    shift of the hitting arm that makes the same change in hand position, and the base left as it is."""
    base_pts = body.rebuild(basis, base.w, it.tau, phi)
    out["base"][i], _ = error(base_pts, it, scale_cm)
    try:
        sol = edit.solve(model, rig, NAMES, it.feats, base.w)
        out["edit"][i], _ = error(body.rebuild(basis, sol.w, it.tau, phi), it, scale_cm)
        out["edit_ok"][i] = float(sol.converged)
        P = rig.frames(base.w)
        k = ft.context(P, rig.tau, hand, height_m).k
    except (ft.FeatureError, edit.EditError):
        return
    change = it.feats - base.feats
    move = np.array([0.0, change[NAMES.index("contact_height_m")], change[NAMES.index("hand_vs_front_foot_m")]])
    shifted = base_pts.copy()
    for joint in (ARM[hand]["el"], ARM[hand]["wr"]):
        shifted[:, body.JOINT_POINT[joint][0]] += move / (k * rig.torso_m)
    out["shift"][i], _ = error(shifted, it, scale_cm)


def across(test: list[Item], model: fa.Factor, torso_m: float, basis: Basis, hand: str = "R",
           height_m: float | None = None, scale_cm: float | None = None) -> dict[str, np.ndarray]:
    """Score swings with a model fitted on other swings (other players). scale_cm: cm per torso length."""
    n = len(test)
    out = {k: np.full(n, np.nan) for k in ("model", "mean", "model_at", "mean_at", "converged")}
    rig = ft.canonical(basis, torso_m, hand, height_m)
    cm = 100.0 * float(np.median([it.torso_m for it in test])) if scale_cm is None else scale_cm
    for i, it in enumerate(test):
        phi = basis.phi(it.tau)
        try:
            sol = edit.solve(model, rig, NAMES, it.feats, model.mu)
            w, out["converged"][i] = sol.w, float(sol.converged)
        except (ft.FeatureError, edit.EditError):
            w, out["converged"][i] = model.mu, 0.0
        out["model"][i], out["model_at"][i] = error(body.rebuild(basis, w, it.tau, phi), it, cm)
        out["mean"][i], out["mean_at"][i] = error(body.rebuild(basis, model.mu, it.tau, phi), it, cm)
    return out


LOOSE_TOL = {"deg": 0.5, "m": 0.005, "m/s": 0.05}  # G5's 0.5 deg and 0.5 cm; 0.05 m/s chosen by hand (ASSUMED)


def loose_miss(r: np.ndarray, names: tuple[str, ...]) -> float:
    """The largest miss of a target, in units of LOOSE_TOL (1 = at the tolerance)."""
    return float(max(abs(float(v)) / LOOSE_TOL[ft.UNIT[n]] for v, n in zip(r, names))) if len(names) else 0.0


def paired_less(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    """(p of the one-sided paired Wilcoxon signed-rank test that a is below b, pairs used)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    diff = a[ok] - b[ok]
    if ok.sum() < 6 or not np.any(diff != 0):
        return float("nan"), int(ok.sum())
    return float(stats.wilcoxon(diff, alternative="less").pvalue), int(ok.sum())
