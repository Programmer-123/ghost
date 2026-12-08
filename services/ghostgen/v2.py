"""ghostgen v2's protocol: fit the population level, predict a held-out player's swing, score it. Owner: aryan.

The population level (prior.py, condition.py) is fitted on training clips only; the held-out player's whole clip
is left out. Then, for each held-out swing of a scored player:

    rebuild   the posterior mode of the swing given ONLY its five contact features, under the player's
              personal prior (their other swings pooled with the population), soft-conditioned (condition.py)
    blend     alpha * rebuild + (1 - alpha) * averaged ghost, alpha chosen by nested cross-validation inside
              the training clips (choose_alpha): the stack
    hand      the same posterior given only the hand's position at contact (closed form; a REPORT, because it
              is a different input from the five features)
    edit      the player's previous swing turned into this one from this one's five features: the prior is the
              player's personal prior moved towards the previous swing by rho (how much of a swing's departure
              from the player's own mean the next swing shares, learnt on the training clips), then
              soft-conditioned on the features
    band      the posterior predictive covariance of every joint at every frame (condition.band_cov), times a
              scale calibrated on the same nested inner rebuilds as the blend weight (split conformal)

The averaged ghost, the mean swing, the base swing and the error are v1's (evaluate.py), unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from ghostgen import body, evaluate
from ghostgen import condition as cond
from ghostgen import features as ft
from ghostgen import prior as pr
from ghostgen.basis import Basis
from ghostgen.prereg import BAND_LEVEL, MIN_UNIT

NAMES = ft.BODY_FEATURES
HAND = ft.LINEAR_FEATURES
ALPHAS = tuple(round(a, 2) for a in np.linspace(0.0, 1.0, 11))
INNER_FOLDS = 4
INNER_MIN = 8  # an inner player needs this many swings to help choose the blend weight
INNER_PER = 6  # held-out swings per inner player (a seeded draw), to keep the nested loop quick
NOISE_SWINGS = 150  # training swings (a seeded draw) the feature noise is estimated on
CHI2_BAND = float(stats.chi2.ppf(BAND_LEVEL, 3))


class V2Error(ValueError):
    """The v2 model can't be fitted or used on the swings given."""


@dataclass
class Swing:
    """One swing for v2: v1's scoring item plus who and where it is."""

    item: evaluate.Item
    unit: str
    clip: str
    feats: np.ndarray  # features.FEATURES (body then hand) on its own fitted curve


@dataclass
class Level:
    """Everything learnt at the population level, on training clips only."""

    pop: pr.Population
    R: np.ndarray  # noise variance of each of the five features
    R_hand: np.ndarray  # and of the hand's position at contact
    rho: float  # carry-over of a swing's departure into the next swing
    frame_var: np.ndarray  # (16, 3) the frames' own noise around a fitted curve, torso lengths squared
    noise_swings: int
    out_var: np.ndarray  # (d,) what a player's frame leaves out of a swing, per weight (for the band)
    alpha: float | None = None
    alpha_table: list[tuple[float, float]] = field(default_factory=list)
    inner_swings: int = 0
    band_scale: float = 1.0  # calibrates the band, chosen by the same nested CV as the blend weight


def frame_var_of(basis: Basis, it: evaluate.Item) -> np.ndarray:
    """(16, 3) mean squared distance of a swing's frames from its own fitted curve (NaN where never seen)."""
    d = it.points - body.rebuild(basis, it.w, it.tau)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(d)
        return np.where(ok.any(axis=0), np.nansum(np.where(ok, d * d, 0.0), axis=0) / np.maximum(ok.sum(axis=0), 1),
                        np.nan)


def fit_level(train: list[Swing], basis: Basis, seed: int = 0, blend: bool = True, hand: str = "R",
              height_m: float | None = None, rank: int | None = None) -> Level:
    """The population level from training swings. blend: also choose the blend weight by nested CV."""
    if len(train) < 8:
        raise V2Error(f"{len(train)} training swings are too few for the population prior (8 or more)")
    x = np.stack([s.item.w for s in train])
    groups = np.array([s.unit for s in train])
    clips = np.array([s.clip for s in train])
    pop = pr.fit(x, groups, clips, seed=seed, rank=rank)
    R, R_hand, used, out_var = feature_noise(pop, train, basis, seed, hand, height_m)
    rho = pr.carry_over(pop.coords(x), groups, pop.W)
    fv = np.stack([frame_var_of(basis, s.item) for s in train])
    frame_var = np.nanmean(fv, axis=0)
    frame_var = np.where(np.isfinite(frame_var), frame_var, np.nanmean(frame_var))
    level = Level(pop, R, R_hand, rho, frame_var, used, out_var)
    if blend:
        level.alpha, level.alpha_table, level.inner_swings, level.band_scale = choose_alpha(train, basis, seed, hand,
                                                                                            height_m, rank)
    return level


def project(pop: pr.Population, per: pr.Personal, w: np.ndarray) -> np.ndarray:
    """The swing w as the player's frame draws it: origin + directions @ (least-squares coordinates)."""
    origin, D, _, _ = per.frame(pop)
    x, *_ = np.linalg.lstsq(D, np.asarray(w, dtype=float) - origin, rcond=None)
    return origin + D @ x


def feature_noise(pop: pr.Population, train: list[Swing], basis: Basis, seed: int = 0, hand: str = "R",
                  height_m: float | None = None) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """(R for the five features, R for the hand's position, swings used, out_var): over a seeded draw of training
    swings, the mean square of (feature of the swing's own curve) - (feature of the same swing drawn in its
    player's frame, the player's frame worked out from their OTHER swings). The floor is v1's loose tolerance.
    out_var (d,): the mean square of each weight the player's frame leaves out, for the band."""
    x = np.stack([s.item.w for s in train])
    by_unit: dict[str, list[int]] = {}
    for i, s in enumerate(train):
        by_unit.setdefault(s.unit, []).append(i)
    names = NAMES + HAND
    diffs = []
    left = []
    for i in np.random.default_rng(seed + 7).permutation(len(train))[:NOISE_SWINGS]:
        s = train[i]
        others = [j for j in by_unit[s.unit] if j != i]
        per = pr.personal(pop, x[others], join=False)
        drawn = project(pop, per, s.item.w)
        left.append((s.item.w - drawn) ** 2)
        try:
            got = ft.measure(ft.canonical(basis, s.item.torso_m, hand, height_m), drawn, names)
        except ft.FeatureError:
            continue
        d = cond.wrap(np.asarray(s.feats, dtype=float) - got, names)
        if np.isfinite(d).all():
            diffs.append(d)
    R = np.mean(np.square(np.stack(diffs)), axis=0) if diffs else np.ones(len(names))
    R = np.maximum(R, cond.tolerance_floor(names))
    return R[: len(NAMES)], R[len(NAMES):], len(diffs), np.mean(np.stack(left), axis=0)


def rig_for(basis: Basis, own: list[evaluate.Item], hand: str = "R", height_m: float | None = None) -> ft.Rig:
    """v1's rig: the model's own curve at the median torso of the player's training swings."""
    return ft.canonical(basis, float(np.median([it.torso_m for it in own])), hand, height_m)


def ghost_frames(basis: Basis, w: np.ndarray, own: list[evaluate.Item], hand: str = "R",
                 height_m: float | None = None) -> tuple[np.ndarray, float]:
    """(frames, bone error in metres): a v2 ghost written as frames. The model's own curve at the player's median
    torso, then every bone set to the player's own length (the median over their other swings, v1's
    body.player_bones and body.project_bones), so the ghost's body never stretches."""
    bones = body.player_bones([body.to_joints(it.points, it.torso_m) for it in own], hand)
    rig = rig_for(basis, own, hand, height_m)
    P = ft.Rig(basis, rig.tau, rig.torso_m, hand, height_m, bones=bones).frames(w)
    return P, body.bone_error_m(P, bones)


def rebuild(level: Level, own_w: np.ndarray, feats: np.ndarray, rig: ft.Rig, names: tuple[str, ...] = NAMES,
            per: pr.Personal | None = None) -> tuple[np.ndarray, cond.Posterior, pr.Personal]:
    """(weights, posterior, personal prior): the swing given only its contact features. own_w: the player's own
    other swings' weights (n, d)."""
    per = pr.personal(level.pop, own_w) if per is None else per
    origin, D, mu, C = per.frame(level.pop)
    R = level.R if names == NAMES else level.R_hand
    post = cond.posterior(origin, D, mu, C, rig, names, feats, R)
    return origin + D @ post.c, post, per


def edit(level: Level, own_w: np.ndarray, base_w: np.ndarray, feats: np.ndarray, rig: ft.Rig,
         rho: float | None = None, per: pr.Personal | None = None) -> tuple[np.ndarray, cond.Posterior]:
    """(weights, posterior): the base swing turned into a swing with these features, keeping rho of the base's
    own departure from the player's mean (in every direction of their frame, and outside it)."""
    per = pr.personal(level.pop, own_w) if per is None else per
    r = level.rho if rho is None else float(rho)
    origin, D, mu, C = per.frame(level.pop)
    xb, *_ = np.linalg.lstsq(D, np.asarray(base_w, dtype=float) - origin, rcond=None)
    rest = np.asarray(base_w, dtype=float) - origin - D @ xb
    L = level.pop.L
    mu_e = mu + r * (xb - mu)
    C_e = (1.0 - r * r) * C
    C_e[:L, :L] = (1.0 - r * r) * per.W + (1.0 - r) ** 2 * per.Vmean
    origin_e = origin + r * rest
    post = cond.posterior(origin_e, D, mu_e, C_e, rig, NAMES, feats, level.R)
    return origin_e + D @ post.c, post


def band_d2(level: Level, post: cond.Posterior, per: pr.Personal, w: np.ndarray, it: evaluate.Item,
            basis: Basis, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(squared distances, weights): each of the held-out swing's body joint positions against the band (3-D
    Mahalanobis distance under the predictive covariance times scale), each joint counted as in v1's error (the
    hip point twice)."""
    phi = basis.phi(it.tau)
    _, D, _, _ = per.frame(level.pop)
    cov = cond.band_cov(D, post.cov, phi, level.out_var + per.offset_var, level.frame_var) * float(scale)
    e = it.points - body.rebuild(basis, w, it.tau, phi)
    ok = np.isfinite(e).all(axis=2) & (body.BODY_WEIGHT > 0)[None, :]
    if not ok.any():
        return np.zeros(0), np.zeros(0)
    sol = np.linalg.solve(cov[ok], e[ok][..., None])[..., 0]
    return np.sum(e[ok] * sol, axis=1), np.broadcast_to(body.BODY_WEIGHT[None, :], ok.shape)[ok]


def coverage(level: Level, post: cond.Posterior, per: pr.Personal, w: np.ndarray, it: evaluate.Item,
             basis: Basis) -> tuple[float, float]:
    """(covered weight, total weight): the held-out swing's body joint positions inside the band's 3-D ellipsoid
    at the chi-square(3) 80% point, the band's covariance times the in-fold calibration scale."""
    d2, wts = band_d2(level, post, per, w, it, basis, level.band_scale)
    return float(np.sum(wts * (d2 <= CHI2_BAND))), float(np.sum(wts))


def band_scale_of(d2: np.ndarray, wts: np.ndarray) -> float:
    """The factor on the band's covariance that puts BAND_LEVEL of these (inner, held-out) joint positions inside
    it: the weighted BAND_LEVEL quantile of their squared distances over the chi-square(3) point."""
    if len(d2) == 0:
        return 1.0
    order = np.argsort(d2)
    cum = np.cumsum(wts[order]) / np.sum(wts)
    return float(d2[order][min(int(np.searchsorted(cum, BAND_LEVEL)), len(d2) - 1)] / CHI2_BAND)


def knn_weights(own: list[evaluate.Item], feats5: np.ndarray) -> np.ndarray:
    """v1's averaged ghost: the mean weights of the 8 own swings nearest in the five contact features."""
    x = np.stack([it.w for it in own])
    f = np.stack([it.feats for it in own])
    return x[evaluate.nearest(f, feats5)].mean(axis=0)


def units_of(swings: list[Swing], at_least: int = MIN_UNIT) -> dict[str, list[int]]:
    """unit -> indices of its swings (in order), for units with at least this many swings."""
    out: dict[str, list[int]] = {}
    for i, s in enumerate(swings):
        out.setdefault(s.unit, []).append(i)
    return {u: v for u, v in out.items() if len(v) >= at_least}


def choose_alpha(train: list[Swing], basis: Basis, seed: int = 0, hand: str = "R", height_m: float | None = None,
                 rank: int | None = None) -> tuple[float, list[tuple[float, float]], int, float]:
    """The blend weight by nested CV inside the training clips: inner folds keep clips whole; for each inner
    fold the population level is refitted on the other inner folds and a seeded draw of each inner player's
    swings is rebuilt from their other swings. The same inner rebuilds calibrate the band (band_scale_of): split
    conformal calibration of its size, inside the training clips. Returns (alpha, [(alpha, mean error cm)], swings
    used, band scale)."""
    clips = np.array([s.clip for s in train])
    if len(np.unique(clips)) < 3:
        return 1.0, [], 0, 1.0
    fold = pr.group_folds(clips, INNER_FOLDS, seed + 11)
    rng = np.random.default_rng(seed + 13)
    errs = np.zeros(len(ALPHAS))
    used = 0
    d2s, wts = [], []
    for f in np.unique(fold):
        inner_train = [s for s, g in zip(train, fold) if g != f]
        inner_test = [s for s, g in zip(train, fold) if g == f]
        units = units_of(inner_test, INNER_MIN)
        if not units or len(inner_train) < 8 or len(set(s.unit for s in inner_train)) < 2:
            continue
        try:
            lev = fit_level(inner_train, basis, seed, blend=False, hand=hand, height_m=height_m, rank=rank)
        except (pr.PriorError, V2Error):
            continue
        for u, idx in units.items():
            items = [inner_test[i].item for i in idx]
            xs = np.stack([it.w for it in items])
            scale_cm = 100.0 * float(np.median([it.torso_m for it in items]))
            for i in rng.permutation(len(items))[:INNER_PER]:
                own = [items[j] for j in range(len(items)) if j != i]
                it = items[i]
                w2, post, per = rebuild(lev, np.delete(xs, i, axis=0), it.feats, rig_for(basis, own, hand, height_m))
                d2, wt = band_d2(lev, post, per, w2, it, basis)
                d2s.append(d2)
                wts.append(wt)
                wk = knn_weights(own, it.feats)
                phi = basis.phi(it.tau)
                for a, alpha in enumerate(ALPHAS):
                    errs[a] += evaluate.error(body.rebuild(basis, alpha * w2 + (1 - alpha) * wk, it.tau, phi), it,
                                              scale_cm)[0]
                used += 1
    if used == 0:
        return 1.0, [], 0, 1.0
    errs /= used
    scale = band_scale_of(np.concatenate(d2s), np.concatenate(wts))
    return float(ALPHAS[int(np.argmin(errs))]), [(float(a), float(e)) for a, e in zip(ALPHAS, errs)], used, scale


KEYS = ("v2", "blend", "hand", "knn", "mean", "prior", "edit", "base", "v2_at", "blend_at", "knn_at", "mean_at",
        "prior_at",
        "cov_in", "cov_all", "converged", "edit_converged", "measured", "mean_pooled", "dir_pooled", "own_q",
        "bone_err_m", "stalled", "bone_blend", "bone_knn", "bone_mean")


def predict(level: Level, items: list[evaluate.Item], feats_full: np.ndarray, i: int, basis: Basis,
            hand: str = "R", height_m: float | None = None) -> dict[str, Any]:
    """Every prediction for held-out swing i of one player: the weights of v2's posterior, the blend, the averaged
    ghost, the mean swing, the pooled prior, the hand-only posterior and the edit, with the posteriors and the
    personal prior. It reads only the player's OTHER swings and swing i's own contact features (items[i].feats
    and feats_full[i]); swing i's weights and frames are never read (a test perturbs them)."""
    n = len(items)
    own = [items[j] for j in range(n) if j != i]
    own_w = np.stack([o.w for o in own])
    rig = rig_for(basis, own, hand, height_m)
    feats5 = items[i].feats
    w2, post, per = rebuild(level, own_w, feats5, rig)
    alpha = 1.0 if level.alpha is None else level.alpha
    wk = knn_weights(own, feats5)
    wm = own_w.mean(axis=0)
    wb = alpha * w2 + (1.0 - alpha) * wk
    origin, D, mu, _ = per.frame(level.pop)
    wp = origin + D @ mu
    wh, _, _ = rebuild(level, own_w, feats_full[i, len(NAMES):], rig, HAND, per)
    b = (i - 1) % n  # v1's base: the swing before (the last for the first); it is among the player's own
    we, pe = edit(level, own_w, items[b].w, feats5, rig, per=per)
    return {"v2": w2, "blend": wb, "knn": wk, "mean": wm, "prior": wp, "hand": wh, "edit": we, "base": items[b].w,
            "post": post, "edit_post": pe, "per": per, "own": own, "rig": rig}


def bone_fixed_points(basis: Basis, w: np.ndarray, own: list[evaluate.Item], tau: np.ndarray, hand: str = "R",
                      height_m: float | None = None) -> np.ndarray:
    """(frames, 16, 3) the ghost w drawn at these times with every bone at the player's own length (as
    ghost_frames writes it), back in torso units at the player's median torso, so v1's error can score it."""
    bones = body.player_bones([body.to_joints(o.points, o.torso_m) for o in own], hand)
    torso = float(np.median([o.torso_m for o in own]))
    P = ft.Rig(basis, np.asarray(tau, dtype=float), torso, hand, height_m, bones=bones).frames(w)
    return body.to_points(P, torso)


def score_unit(level: Level, items: list[evaluate.Item], feats_full: np.ndarray, basis: Basis, hand: str = "R",
               height_m: float | None = None) -> dict[str, np.ndarray]:
    """Leave one swing out within one held-out player, under a population level fitted without them. Arrays of
    one value per swing; errors in cm (v1's error and unit). The errors are of each method's curve before any
    bone projection, as v1 scores; bone_blend, bone_knn and bone_mean are the blend, the averaged ghost and the
    mean swing written on the player's bones (ghost_frames), scored the same way, as REPORTs."""
    n = len(items)
    out = {k: np.full(n, np.nan) for k in KEYS}
    scale_cm = 100.0 * float(np.median([it.torso_m for it in items]))
    for i, it in enumerate(items):
        pr_ = predict(level, items, feats_full, i, basis, hand, height_m)
        post, per, own = pr_["post"], pr_["per"], pr_["own"]
        phi = basis.phi(it.tau)
        out["own_q"][i] = per.q
        for key in ("v2", "blend", "knn", "mean", "prior"):
            out[key][i], out[key + "_at"][i] = evaluate.error(body.rebuild(basis, pr_[key], it.tau, phi), it,
                                                              scale_cm)
        out["converged"][i], out["measured"][i] = float(post.converged), float(post.measured)
        out["stalled"][i] = float(post.stalled)
        out["mean_pooled"][i], out["dir_pooled"][i] = per.mean_pooled, per.dir_pooled
        out["cov_in"][i], out["cov_all"][i] = coverage(level, post, per, pr_["v2"], it, basis)
        for key in ("hand", "edit", "base"):
            out[key][i], _ = evaluate.error(body.rebuild(basis, pr_[key], it.tau, phi), it, scale_cm)
        out["edit_converged"][i] = float(pr_["edit_post"].converged)
        out["bone_err_m"][i] = ghost_frames(basis, pr_["blend"], own, hand, height_m)[1]
        for key in ("blend", "knn", "mean"):
            out["bone_" + key][i], _ = evaluate.error(bone_fixed_points(basis, pr_[key], own, it.tau, hand, height_m),
                                                      it, scale_cm)
    return out


def run_half(swings: list[Swing], basis: Basis, seed: int = 0, v1: bool = True, hand: str = "R",
             height_m: float | None = None, min_unit: int = MIN_UNIT, log: Any = None) -> dict[str, Any]:
    """Score every player with min_unit or more swings among these swings: for each such player's clip, the
    population level is fitted on the other clips (nested blend inside), then every swing of the player is held
    out in turn. v1: also run v1's own leave-one-out (evaluate.loo, edits included) on each scored player."""
    units = units_of(swings, min_unit)
    by_clip: dict[str, list[str]] = {}
    for u, idx in units.items():
        by_clip.setdefault(swings[idx[0]].clip, []).append(u)
    rows: dict[str, list[np.ndarray]] = {}
    levels: dict[str, dict[str, Any]] = {}
    unit_of: list[str] = []
    clip_of: list[str] = []
    for clip, us in by_clip.items():
        train = [s for s in swings if s.clip != clip]
        level = fit_level(train, basis, seed, True, hand, height_m)
        levels[clip] = {"rank": level.pop.L, "cap": level.pop.pick.cap, "cap_hit": level.pop.pick.cap_hit,
                        "nu": level.pop.nu, "lw_shrink": level.pop.lw_shrink, "rho": level.rho,
                        "alpha": level.alpha, "alpha_table": level.alpha_table, "inner_swings": level.inner_swings,
                        "band_scale": level.band_scale,
                        "R": level.R.tolist(), "R_hand": level.R_hand.tolist(), "train_swings": len(train),
                        "train_players": level.pop.players, "noise_swings": level.noise_swings,
                        "heldout_by_rank": level.pop.pick.heldout.tolist(), "nu_table": level.pop.nu_table}
        for u in us:
            idx = units[u]
            items = [swings[i].item for i in idx]
            feats = np.stack([swings[i].feats for i in idx])
            r = score_unit(level, items, feats, basis, hand, height_m)
            if v1:
                r1 = evaluate.loo(items, basis, hand, height_m, seed=seed, edits=True)
                r.update({"v1": r1["model"], "v1_at": r1["model_at"], "v1_edit": r1["edit"], "v1_knn": r1["knn"],
                          "v1_mean": r1["mean"], "v1_base": r1["base"]})
            for k, v in r.items():
                rows.setdefault(k, []).append(v)
            unit_of += [u] * len(items)
            clip_of += [clip] * len(items)
            if log is not None:
                log(f"  {u}: {len(items)} swings scored")
    out: dict[str, Any] = {k: np.concatenate(v) for k, v in rows.items()}
    out["unit"] = np.array(unit_of)
    out["clip"] = np.array(clip_of)
    out["levels"] = levels
    out["units"] = {u: len(v) for u, v in units.items()}
    return out
