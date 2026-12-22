"""The simple predictors the coach model must beat, and the oracle. Owner: aryan.

Every predictor returns, for each player context and each of the 64 candidates, a Gaussian forecast (mean, sd) of
G, the gain in own-score-SD. B0 no change; B2 population cells; B3 the player's own ridge slope; B4 the player's own
test blocks; B5 pooled ridge; B6 boosted trees with a variance model; ORACLE the truth. Inputs are observed features
only (features.py); only ORACLE reads the truth, by name.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from coachmodel import features as F
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel.data import TRAIN_CTX, World
from coachmodel.packs import PackPrior


@dataclass
class Inputs:
    level: np.ndarray
    f_player: np.ndarray
    f_sens: np.ndarray
    f_slots: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    opt: np.ndarray
    R_obs: np.ndarray
    score_sd: np.ndarray
    S: np.ndarray
    shared: np.ndarray
    blk_cand: np.ndarray
    blk_vec: np.ndarray
    query: np.ndarray
    summaries: np.ndarray
    shots: np.ndarray
    priors: list[PackPrior]
    truth_G: np.ndarray | None = None  # only the ORACLE reads this
    # phase 2 (additive): the observed baseline shots in full (World.raw_*), for the zoo's synergy and raw encoders
    raw_w: np.ndarray | None = None
    raw_c: np.ndarray | None = None
    raw_miss: np.ndarray | None = None
    raw_in: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.level)


def make_inputs(w: World, idx: np.ndarray | None = None, ctx: str | None = None,
                blk: tuple[np.ndarray, np.ndarray] | None = None, with_truth: bool = False) -> Inputs:
    idx = np.arange(len(w)) if idx is None else np.asarray(idx)
    if blk is None:
        cand, vec = w.ctx[ctx or TRAIN_CTX]
        cand, vec = cand[idx], vec[idx]
    else:
        cand, vec = blk
    S = w.S_of(idx)
    query = F.query_features(w.f_slots[idx], S, w.sd[idx], w.R_obs[idx], cand, vec)
    pri = w.priors()
    raw = {k: getattr(w, k)[idx] for k in ("raw_w", "raw_c", "raw_miss", "raw_in") if getattr(w, k, None) is not None}
    return Inputs(w.level[idx], w.f_player[idx], w.f_sens[idx], w.f_slots[idx], w.mean[idx], w.sd[idx], w.opt[idx],
                  w.R_obs[idx], w.score_sd[idx], S, np.stack([pri[i].shared for i in w.pack_idx[idx]]), cand, vec,
                  query, F.block_summaries(cand, vec), w.shots[idx], [pri[i] for i in w.pack_idx[idx]],
                  w.G[idx] if with_truth else None, **raw)


def tab_rows(x: Inputs, cand: np.ndarray | None = None) -> np.ndarray:
    t = F.tabular(x.f_player, x.f_sens, x.query, x.summaries, cand)
    return t.reshape(-1, t.shape[-1])


def train_rows(w: World, idx: np.ndarray, seed: int, per_player: int = P.TAB_CANDIDATES):
    """(X, y, cand, group) for tabular fitting: `per_player` random candidates of each training player."""
    x = make_inputs(w, idx)
    r = np.random.default_rng([seed, P.PURPOSE["tab"], len(idx)])
    cand = np.stack([r.choice(P.N_CAND, per_player, replace=False) for _ in idx])
    X = tab_rows(x, cand)
    y = np.take_along_axis(w.G[idx], cand, axis=1).reshape(-1)
    return X, y, cand, np.repeat(np.arange(len(idx)), per_player), x


def split_idx(w: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.flatnonzero(w.split == 0), np.flatnonzero(w.split == 1), np.flatnonzero(w.split == 2)


def compliance_by_level(w: World, idx: np.ndarray) -> np.ndarray:
    """The training mean achieved-to-target ratio on the cued slot, per level (truth of training players)."""
    cued = w.body[:, np.arange(P.N_CAND), F.CAND_SLOT]  # (N, 64)
    ratio = cued / (F.CAND_SIGN * F.CAND_DOSE)
    return np.array([ratio[idx][w.level[idx] == lv].mean() if np.any(w.level[idx] == lv) else 1.0
                     for lv in range(3)])


class Predictor:
    name = "base"
    needs_fit = True

    def fit(self, w: World, seed: int) -> "Predictor":
        return self

    def predict(self, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


class NoChange(Predictor):
    name, needs_fit = "B0_no_change", False

    def predict(self, x):
        shape = (len(x), P.N_CAND)
        return np.zeros(shape), np.full(shape, P.B0_SD)


class Oracle(Predictor):
    name, needs_fit = "ORACLE", False

    def predict(self, x):
        if x.truth_G is None:
            raise P.CoachModelError("the ORACLE needs the truth; build its inputs with with_truth=True")
        return x.truth_G.copy(), np.full(x.truth_G.shape, P.ORACLE_SD)


def _towards(x: Inputs) -> np.ndarray:
    return (F.CAND_SIGN[None] * (x.opt - x.mean)[:, F.CAND_SLOT]) > 0


class PopLevel(Predictor):
    """B2: mean and SD of G in training players by (level, shared or style, towards or away from W z, dose)."""
    name = "B2_pop_level"

    def _cells(self, x: Inputs) -> np.ndarray:
        dose_i = np.searchsorted(np.array(P.DOSES), F.CAND_DOSE)
        sh = x.shared[:, F.CAND_SLOT].astype(int)
        return ((x.level[:, None] * 2 + sh) * 2 + _towards(x).astype(int)) * 4 + dose_i[None]

    def fit(self, w, seed):
        idx = np.flatnonzero(w.split != 2)
        cells = self._cells(make_inputs(w, idx)).ravel()
        G = w.G[idx].ravel()
        self.mu, self.sd = np.zeros(48), np.ones(48)
        for c in range(48):
            sel = G[cells == c]
            if len(sel) > 1:
                self.mu[c], self.sd[c] = sel.mean(), max(sel.std(), P.SD_FLOOR)
        return self

    def predict(self, x):
        c = self._cells(x)
        return self.mu[c], self.sd[c]


class OwnRidge(Predictor):
    """B3: own partial score slope x expected achieved shift / score SD; sd from the slope's SE, scaled per level."""
    name = "B3_own_ridge"

    def _raw(self, x: Inputs) -> tuple[np.ndarray, np.ndarray]:
        j = F.CAND_SLOT
        c = self.comp[x.level][:, None]
        shift = F.CAND_SIGN[None] * F.CAND_DOSE[None] * x.sd[:, j] * c
        ssd = np.maximum(x.score_sd, 1e-9)[:, None]
        slope = x.f_slots[:, j, F.SLOT_NAMES.index("slope_score")]
        se = x.f_slots[:, j, F.SLOT_NAMES.index("se_score")]
        return slope * shift / ssd, np.abs(se * shift) / ssd

    def fit(self, w, seed):
        idx = np.flatnonzero(w.split != 2)
        self.comp = compliance_by_level(w, idx)
        x = make_inputs(w, idx)
        mu, sd0 = self._raw(x)
        grid = np.exp(np.linspace(np.log(0.05), np.log(50.0), 121))
        self.scale = np.ones(3)
        for lv in range(3):
            m = x.level == lv
            if m.any():
                y, a, b = w.G[idx][m], mu[m], np.maximum(sd0[m], P.SD_FLOOR)
                self.scale[lv] = grid[np.argmin([M.crps_gauss(a, b * s, y).mean() for s in grid])]
        return self

    def predict(self, x):
        mu, sd0 = self._raw(x)
        return mu, np.maximum(sd0 * self.scale[x.level][:, None], P.SD_FLOOR)


class OwnBlock(Predictor):
    """B4: the measured effect of a tested slot and sign, scaled linearly to the dose; else 0 and the level's SD."""
    name = "B4_own_block"

    def fit(self, w, seed):
        idx = np.flatnonzero(w.split != 2)
        self.sd_level = np.array([w.G[idx][w.level[idx] == lv].std() if np.any(w.level[idx] == lv) else 1.0
                                  for lv in range(3)])
        return self

    def predict(self, x):
        q = x.query
        tested = q[:, :, 27] > 0
        d = F.CAND_DOSE[None]
        mu = np.where(tested, q[:, :, 28] * d, 0.0)
        sd = np.where(tested, q[:, :, 29] * d, self.sd_level[x.level][:, None])
        return mu, np.maximum(sd, P.SD_FLOOR)


def _expand(Z: np.ndarray, sign: np.ndarray, dose: np.ndarray, level: np.ndarray) -> np.ndarray:
    """B5's design: features, dose, dose^2, every feature x signed dose and x each level one-hot."""
    sd = (sign * dose)[:, None]
    lv = np.eye(3)[level]
    return np.concatenate([Z, dose[:, None], dose[:, None] ** 2, Z * sd] + [Z * lv[:, k:k + 1] for k in range(3)],
                          axis=1).astype(np.float32)


class PooledRidge(Predictor):
    """B5: RidgeCV on the tabular row with dose, dose^2 and products with signed dose and the level one-hot;
    residual SD per (level, tested flag) cell, from the validation players."""
    name = "B5_pooled_ridge"

    def _design(self, X: np.ndarray, lev: np.ndarray) -> np.ndarray:
        Z = np.clip((X - self.mu_x) / self.sd_x, -8.0, 8.0)
        return _expand(Z, X[:, self.i_sign], X[:, self.i_dose], lev)

    def fit(self, w, seed):
        from sklearn.linear_model import RidgeCV
        tr, s2, va = split_idx(w)
        tr = np.concatenate([tr, s2])
        X, y, _, _, xt = train_rows(w, tr, seed)
        lev = np.repeat(xt.level, P.TAB_CANDIDATES)
        self.i_sign = F.TAB_NAMES.index("sign")
        self.i_dose = F.TAB_NAMES.index("dose")
        self.i_tested = F.TAB_NAMES.index("tested_same")
        self.mu_x, self.sd_x = X.mean(0), X.std(0)
        self.sd_x[self.sd_x < 1e-9] = 1.0
        r = np.random.default_rng([seed, P.PURPOSE["fit"], 5])
        keep = r.choice(len(y), min(len(y), P.RIDGE_MAX_ROWS), replace=False)
        self.model = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(self._design(X[keep], lev[keep]), y[keep])
        Xv, yv, _, _, xv = train_rows(w, va, seed + 1)
        lv_v = np.repeat(xv.level, P.TAB_CANDIDATES)
        res = yv - self.model.predict(self._design(Xv, lv_v))
        self.res_sd = np.ones((3, 2))
        for lv in range(3):
            for t in range(2):
                m = (lv_v == lv) & ((Xv[:, self.i_tested] > 0) == bool(t))
                self.res_sd[lv, t] = max(res[m].std(), P.SD_FLOOR) if m.sum() > 5 else max(res.std(), P.SD_FLOOR)
        return self

    def predict(self, x):
        X = tab_rows(x)
        lev = np.repeat(x.level, P.N_CAND)
        mu = self.model.predict(self._design(X, lev)).reshape(len(x), P.N_CAND)
        sd = self.res_sd[lev, (X[:, self.i_tested] > 0).astype(int)].reshape(len(x), P.N_CAND)
        return mu, sd


# Chosen on the validation players of a development seed (wall_drive specialist, seed 1), never on a test world:
# 31 leaves and 600 iterations hit the cap (validation CRPS 0.1078); 31 leaves, 2500 iterations 0.1031 (still at the
# cap); 63 leaves, min 20 per leaf, best at 2112 of 2500 iterations 0.1027; learning rate 0.15 was worse (0.1064).
HGB_PARAMS = {"learning_rate": 0.06, "max_leaf_nodes": 63, "min_samples_leaf": 20, "l2_regularization": 1.0,
              "max_bins": 255}
HGB_MAX_ITER = 3000


class Trees(Predictor):
    """B6: HistGradientBoosting for the mean, and a second one fitted on squared out-of-fold residuals (3 folds
    grouped by player) for the variance. Iteration counts chosen on the validation players only."""
    name = "B6_trees"

    def __init__(self, max_iter: int = HGB_MAX_ITER):
        self.max_iter = max_iter

    def fit(self, w, seed):
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        tr, s2, va = split_idx(w)
        tr = np.concatenate([tr, s2])
        X, y, _, grp, _ = train_rows(w, tr, seed)
        Xv, yv, _, _, _ = train_rows(w, va, seed + 1)
        X, Xv = X.astype(np.float32), Xv.astype(np.float32)
        rs = int(np.random.default_rng([seed, P.PURPOSE["fit"], 6]).integers(2 ** 31))
        full = HGB(max_iter=self.max_iter, early_stopping=False, random_state=rs, **HGB_PARAMS).fit(X, y)
        losses = [np.mean((yv - p) ** 2) for p in full.staged_predict(Xv)]
        self.n_iter = int(np.argmin(losses)) + 1
        self.mean_model = HGB(max_iter=self.n_iter, early_stopping=False, random_state=rs, **HGB_PARAMS).fit(X, y)
        oof = np.zeros_like(y)
        fold = np.random.default_rng([seed, P.PURPOSE["fit"], 7]).permutation(len(tr))[grp] % 3
        for k in range(3):
            m = HGB(max_iter=self.n_iter, early_stopping=False, random_state=rs, **HGB_PARAMS).fit(X[fold != k],
                                                                                                   y[fold != k])
            oof[fold == k] = m.predict(X[fold == k])
        r2 = (y - oof) ** 2
        var_full = HGB(max_iter=self.max_iter, early_stopping=False, random_state=rs, **HGB_PARAMS).fit(X, r2)
        mv = self.mean_model.predict(Xv)
        nll = [M.gauss_nll(mv, np.sqrt(np.maximum(p, P.SD_FLOOR ** 2)), yv).mean() for p in var_full.staged_predict(Xv)]
        self.n_iter_var = int(np.argmin(nll)) + 1
        self.var_model = HGB(max_iter=self.n_iter_var, early_stopping=False, random_state=rs, **HGB_PARAMS).fit(X, r2)
        return self

    def predict(self, x):
        X = tab_rows(x).astype(np.float32)
        mu = self.mean_model.predict(X).reshape(len(x), P.N_CAND)
        var = self.var_model.predict(X).reshape(len(x), P.N_CAND)
        return mu, np.sqrt(np.maximum(var, P.SD_FLOOR ** 2))


def prior_body(x: Inputs, comp: np.ndarray) -> np.ndarray:
    """The pack-prior-only body shift (64, 8) per player in own-SD: pack S x the level's mean compliance (P9)."""
    j, s, d = F.CAND_SLOT, F.CAND_SIGN, F.CAND_DOSE
    c = comp[x.level][:, None, None]
    vec = np.eye(P.K)[j][None] + np.transpose(x.S[:, :, j], (0, 2, 1))  # (N, 64, 8)
    nu = c * (s * d)[None, :, None] * x.sd[:, j][:, :, None] * vec
    return nu / np.maximum(x.sd[:, None, :], 1e-9)
