"""The architecture zoo (ZOO.md): five ideas against phase 1's NET and boosted trees, under frozen bars.
Owner: aryan.

    python -m coachmodel zoo --quick|--full [--out DIR] [--json PATH] [--seed S] [--procs N] [--net-threads N]
                             [--resume DIR]
    python -m coachmodel zoo --add-transfer RUN_DIR [--json PATH] [--procs N] [--net-threads N]

Order: generate the worlds (phase 1's, regenerated from the same seeds, plus the validation world wall_drive_val);
reuse phase 1's NET weights as the seed-0 NET; train every network variant with 2 seeds and the trees controls; fit
the exact update (conj, emp, kal) on NET and on trees; choose everything on the validation players; then evaluate
the test worlds once per method, run the loops, the expert-head regime, and judge the frozen bars and kill rules.
Rows marked "added_after_phase1" are REPORT rows the lead added once phase-1 results existed (no bar). MOCK.
"""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path

import numpy as np

from coachmodel import bakeoff as BK
from coachmodel import baselines as B
from coachmodel import data
from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import io
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import protocol as L
from coachmodel import synergy as Y
from coachmodel import update as U

VARIANTS = {"SYN": {"syn": True}, "TWIN": {"twin": True}, "RAW": {"raw": True}}
ENCODER_VARIANTS = ("SYN", "RAW")  # variants in the encoder: also trained with the direct head if they validate
LEAD_CUTS = ("Z-EKG (ZQ7)", "RAW-only and SYN-feat rows", "obs = replay")
OWN_CUTS = ("generalist transfer rows of validated variants",)
CUT_WHY = {
    "Z-EKG (ZQ7)": "cut from the start by the lead (ZOO.md 8, first in the cut order): time",
    "RAW-only and SYN-feat rows": "cut from the start by the lead (ZOO.md 8, second in the cut order): time",
    "obs = replay": "cut from the start by the lead (ZOO.md 8, third in the cut order): time",
    "generalist transfer rows of validated variants": (
        "next in ZOO.md 8's cut order. One generalist training is about 500 s per seed, so these rows cost about "
        "25 to 30 minutes per validated variant (2 generalist seeds plus specialists on two more sports); with two "
        "or more validated variants the run would pass the 150-minute budget"),
}
ADDED = "added after phase-1 results (REPORT, no bar)"
DEPARTURES = (
    "branch: the work sits on feat/coachmodel-zoo (the branch the lead checked out), not feat/coachmodel",
    "phase-1 files: tests/test_isolation.py's torch allowlist gains zoo_net.py and test_zoo_net.py (needed so that "
    "the one torch file of phase 2 may import torch); net.train_stage2 gains an optional heads_fn; World, Inputs "
    "and make_inputs gain optional raw arrays; params gains new names only",
    "seeds: a 2-seed method is scored on the test worlds by the mean of its two seeds' CRPS (ZB2, ZB3, ZK2); trees "
    "and the trees rungs have one seed (phase 1's trees seed); every loop row uses the seed-0 model of its method",
    "ZB3a and ZB3b ('validation, then test') are judged twice, on wall_drive_val and on the wall_drive test, as two "
    "rows each",
    "'best KAL rung' (ZB3c, ZB4, COMBO, ZK2) means the rung with the lowest V on wall_drive_val, per base",
    "standardised residuals e are clipped to [-8, 8] before emp's correlation and kal's likelihood (one heavy-tailed "
    "player cannot dominate a 64 x 64 estimate); not in ZOO.md",
    "trees out-of-fold priors (lead's item 5): B6's own 3 player-grouped folds over stage 1 and stage 2, each fold "
    "refitted with the full fit's n_iter (mean) and n_iter_var (variance, on the squared out-of-fold residuals of "
    "the 3 fold means); no new early-stopping search; these priors feed phi, emp and kal for trees",
    "the generalist relation-class version of emp is implemented (update.emp_rho_by_class) but not used: no zoo row "
    "wraps a generalist model once the generalist transfer rows are cut",
    "Z-SYN's pair-bias MLP (6 -> 16 -> heads) is a separate MLP in each encoder layer",
    "Z-TWIN's physical units are NET's launch units; the composed means and variances are standardised with NET's "
    "launch scaler as ZOO.md says",
    "NETD seed 0 is retrained (lead's item 1) and checked against phase 1's validation-loss history; NET seed 0 is "
    "phase 1's saved weights",
)


# ---- the exact-update wrapper (ZOO.md 4.5) --------------------------------------------------------------------------
class PriorCache:
    """The base predictor's forecast with every block removed, cached per player (the loop asks again each round;
    the prior of a player never changes). Keyed by the player's observed rows, so it is exact."""

    def __init__(self, base: B.Predictor):
        self.base, self.store = base, {}

    def __call__(self, x0: B.Inputs) -> tuple[np.ndarray, np.ndarray]:
        keys = [hashlib.sha1(x0.f_player[i].tobytes() + x0.f_slots[i].tobytes() + x0.shots[i].tobytes()).digest()
                for i in range(len(x0))]
        miss = [i for i, k in enumerate(keys) if k not in self.store]
        if miss:
            sub = B.Inputs(**{k: (v[miss] if isinstance(v, np.ndarray) else [v[i] for i in miss]
                                  if isinstance(v, list) else v) for k, v in vars(x0).items()})
            m, s = self.base.predict(sub)
            for r, i in enumerate(miss):
                self.store[keys[i]] = (m[r], s[r])
        return np.stack([self.store[k][0] for k in keys]), np.stack([self.store[k][1] for k in keys])


class Kal(B.Predictor):
    """conj / emp / kal on a base predictor: prior at k = 0, exact Gaussian conditioning on the blocks."""

    def __init__(self, name: str, cache: PriorCache, rung: str, phi: np.ndarray, emp: np.ndarray | None = None,
                 kal: U.KalLoadings | None = None):
        self.name, self.cache, self.rung, self.phi, self.emp, self.kal = name, cache, rung, phi, emp, kal

    def predict(self, x: B.Inputs):
        x0 = U.strip_blocks(x)
        m, s = self.cache(x0)
        rows = B.tab_rows(x0).reshape(len(x), P.N_CAND, -1) if self.rung == "kal" else None
        mu, sd = U.posterior(m, s, x, self.rung, self.phi, self.emp, self.kal, rows)
        return mu, np.maximum(sd, P.SD_FLOOR)


# ---- trees control with synergy columns, and out-of-fold trees priors -----------------------------------------------
def _hgb(n_iter: int, rs: int):
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    return HGB(max_iter=n_iter, early_stopping=False, random_state=rs, **B.HGB_PARAMS)


def _syn_cols(x: B.Inputs, cand: np.ndarray | None = None) -> np.ndarray:
    f = Y.features(x.raw_w, x.sd, np.stack([p.A for p in x.priors]), x.S)
    j = F.CAND_SLOT if cand is None else F.CAND_SLOT[cand]
    return Y.trees_columns(f, j).reshape(-1, Y.N_TREES_SYN)


class TreesSyn(B.Trees):
    """`trees_syn` (ZOO.md 3): B6 with the 7 synergy columns of the cued slot appended; fitted exactly as B6."""
    name = "trees_syn"

    def fit(self, w, seed):
        tr, s2, va = B.split_idx(w)
        tr = np.concatenate([tr, s2])
        X, y, cand, grp, xt = B.train_rows(w, tr, seed)
        Xv, yv, cv, _, xv = B.train_rows(w, va, seed + 1)
        X = np.concatenate([X, _syn_cols(xt, cand)], 1).astype(np.float32)
        Xv = np.concatenate([Xv, _syn_cols(xv, cv)], 1).astype(np.float32)
        rs = int(np.random.default_rng([seed, P.PURPOSE["fit"], 6]).integers(2 ** 31))
        full = _hgb(self.max_iter, rs).fit(X, y)
        self.n_iter = int(np.argmin([np.mean((yv - p) ** 2) for p in full.staged_predict(Xv)])) + 1
        self.mean_model = _hgb(self.n_iter, rs).fit(X, y)
        oof = np.zeros_like(y)
        fold = np.random.default_rng([seed, P.PURPOSE["fit"], 7]).permutation(len(tr))[grp] % 3
        for k in range(3):
            oof[fold == k] = _hgb(self.n_iter, rs).fit(X[fold != k], y[fold != k]).predict(X[fold == k])
        r2 = (y - oof) ** 2
        var_full = _hgb(self.max_iter, rs).fit(X, r2)
        mv = self.mean_model.predict(Xv)
        nll = [M.gauss_nll(mv, np.sqrt(np.maximum(p, P.SD_FLOOR ** 2)), yv).mean() for p in var_full.staged_predict(Xv)]
        self.n_iter_var = int(np.argmin(nll)) + 1
        self.var_model = _hgb(self.n_iter_var, rs).fit(X, r2)
        return self

    def predict(self, x):
        X = np.concatenate([B.tab_rows(x), _syn_cols(x)], 1).astype(np.float32)
        mu = self.mean_model.predict(X).reshape(len(x), P.N_CAND)
        var = self.var_model.predict(X).reshape(len(x), P.N_CAND)
        return mu, np.sqrt(np.maximum(var, P.SD_FLOOR ** 2))


def trees_oof_prior(t: B.Trees, w, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Out-of-fold k = 0 forecasts of all 64 candidates for B6's training players (stage 1 and stage 2).

    The same rows and the same 3 player-grouped folds as B6's own variance step, each fold refitted with the full
    fit's chosen iteration counts (n_iter for the mean, n_iter_var for the variance on the squared out-of-fold
    residuals), no new early-stopping search. Returns (players, mean (n, 64), sd (n, 64))."""
    tr, s2, _ = B.split_idx(w)
    tr = np.concatenate([tr, s2])
    X, y, _, grp, _ = B.train_rows(w, tr, seed)
    X = X.astype(np.float32)
    rs = int(np.random.default_rng([seed, P.PURPOSE["fit"], 6]).integers(2 ** 31))
    pfold = np.random.default_rng([seed, P.PURPOSE["fit"], 7]).permutation(len(tr)) % 3
    fold = pfold[grp]
    means = [_hgb(t.n_iter, rs).fit(X[fold != k], y[fold != k]) for k in range(3)]
    oof = np.zeros_like(y)
    for k in range(3):
        oof[fold == k] = means[k].predict(X[fold == k])
    r2 = (y - oof) ** 2
    x0 = U.strip_blocks(B.make_inputs(w, tr))
    X0 = B.tab_rows(x0).astype(np.float32).reshape(len(tr), P.N_CAND, -1)
    m, s = np.zeros((len(tr), P.N_CAND)), np.zeros((len(tr), P.N_CAND))
    for k in range(3):
        var = _hgb(t.n_iter_var, rs).fit(X[fold != k], r2[fold != k])
        rows = X0[pfold == k].reshape(-1, X0.shape[-1])
        m[pfold == k] = means[k].predict(rows).reshape(-1, P.N_CAND)
        s[pfold == k] = np.sqrt(np.maximum(var.predict(rows), P.SD_FLOOR ** 2)).reshape(-1, P.N_CAND)
    return tr, m, s


def fit_updates(base_name: str, base: B.Predictor, w, seed: int, net_mod, log, oof=None) -> tuple[dict, dict]:
    """conj, emp and kal on one base. NET-like bases: residuals of stage-2 and validation-split players (held out
    from stage 1; the calibrator is small, so its in-sample residuals on stage-2 players are accepted), kal trained
    on stage 2 and early-stopped on the validation split. Trees: out-of-fold residuals of stage 1 and stage 2,
    kal early-stopped on the validation split (which B6 never trained on)."""
    tr, s2, va = B.split_idx(w)
    cache = PriorCache(base)
    if oof is None:
        held = np.concatenate([s2, va])
        m, s = cache(U.strip_blocks(B.make_inputs(w, held)))
        kal_tr, kal_va = np.arange(len(s2)), len(s2) + np.arange(len(va))
    else:
        tr_all, m_oof, s_oof = oof
        mv, sv = cache(U.strip_blocks(B.make_inputs(w, va)))
        held = np.concatenate([tr_all, va])
        m, s = np.concatenate([m_oof, mv]), np.concatenate([s_oof, sv])
        kal_tr, kal_va = np.arange(len(tr_all)), len(tr_all) + np.arange(len(va))
    G, lev = w.G[held], w.level[held]
    xh = B.make_inputs(w, held)
    cand, y, se = U.observations(xh.blk_cand, xh.blk_vec)
    phi_rows = kal_tr if oof is not None else np.arange(len(held))
    phi, phi_tab = U.phi_by_level(m[phi_rows], s[phi_rows], G[phi_rows], lev[phi_rows], cand[phi_rows],
                                  y[phi_rows], se[phi_rows])
    e = U.residuals(G, m, s)
    est = kal_tr if oof is not None else np.arange(len(held))
    emp = np.stack([U.emp_rho(e[est][lev[est] == lv]) for lv in range(3)])
    rows = B.tab_rows(U.strip_blocks(xh)).reshape(len(held), P.N_CAND, -1)
    kal, kinfo = net_mod.train_kal(rows[kal_tr], e[kal_tr], rows[kal_va], e[kal_va], seed, log)
    suffix = base_name
    preds = {f"conj_{suffix}": Kal(f"conj_{suffix}", cache, "conj", phi),
             f"emp_{suffix}": Kal(f"emp_{suffix}", cache, "emp", phi, emp=emp),
             f"kal_{suffix}": Kal(f"kal_{suffix}", cache, "kal", phi, kal=kal)}
    info = {"phi": phi.tolist(), "phi_table": phi_tab, "emp_min_eig": [float(np.linalg.eigvalsh(r).min()) for r in emp],
            "kal": kinfo, "residual_players": int(len(est)), "residual_sd": float(e.std())}
    return preds, info


def conj_only(base_name: str, base: B.Predictor, w) -> tuple[B.Predictor, dict]:
    """conj on a base (for conj_netd): phi on the stage-2 and validation-split players."""
    _, s2, va = B.split_idx(w)
    held = np.concatenate([s2, va])
    cache = PriorCache(base)
    m, s = cache(U.strip_blocks(B.make_inputs(w, held)))
    xh = B.make_inputs(w, held)
    cand, y, se = U.observations(xh.blk_cand, xh.blk_vec)
    phi, tab = U.phi_by_level(m, s, w.G[held], w.level[held], cand, y, se)
    return Kal(f"conj_{base_name}", cache, "conj", phi), {"phi": phi.tolist(), "phi_table": tab}


# ---- scoring helpers ------------------------------------------------------------------------------------------------
def _score(pred: B.Predictor, w, x: B.Inputs) -> dict:
    mu, sd = pred.predict(x)
    return {"mu": mu, "sd": sd, "crps": M.crps_gauss(mu, sd, w.G), "cov": M.covered(mu, sd, w.G)}


def _rows(wn: str, method: str, seed, k: str, sc: dict, w, x: B.Inputs, added: bool) -> list[dict]:
    rows = BK._pred_rows(wn, "specialist", method, k, sc["mu"], sc["sd"], w, x)
    for r in rows:
        r["seed"] = seed
        if added:
            r["added_after_phase1"] = True
    return rows


def _mean_rows(rows: list[dict]) -> list[dict]:
    """Seed-mean rows: the numeric fields averaged over the seeds of each (world, method, k, subset)."""
    groups = {}
    for r in rows:
        if r.get("seed") == "mean":
            continue
        groups.setdefault((r["world"], r["method"], r["k"], r["subset"]), []).append(r)
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        m = dict(g[0])
        for key, v in g[0].items():
            if isinstance(v, float):
                m[key] = float(np.mean([r[key] for r in g]))
        m["seed"] = "mean"
        out.append(m)
    return out


def _find(rows: list, **kw) -> dict | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b != 0 else float("nan")


def _ps(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def _bar(bid: str, what: str, where: str, value: str, bar: str, status: str, added: bool = False) -> dict:
    out = {"id": bid, "what": what, "where": where, "value": value, "bar": bar, "status": status}
    if added:
        out["added_after_phase1"] = True
    return out


# ---- the run ---------------------------------------------------------------------------------------------------------
class Zoo:
    def __init__(self, mode: str, seed: int, out_dir: Path, procs: int, log, resume: Path | None,
                 net_threads: int | None = None):
        from coachmodel import net as N
        from coachmodel import zoo_net as Z
        self.N, self.Z = N, Z
        self.mode, self.seed, self.out, self.procs, self.log = mode, seed, out_dir, procs, log
        # torch threads while TRAINING networks (default procs); trees, scoring and loops always use procs threads,
        # so that phase 1's trees and NET predictions repeat bit for bit
        self.net_threads = int(net_threads or procs)
        self.resume = Path(resume) if resume else None
        self.sizes = P.SIZES[mode]
        self.cfg = N.NET_DEFAULT if mode == "full" else N.NET_QUICK
        self.fit_info, self.timing, self.checks, self.departures = {}, {}, [], list(DEPARTURES)
        self.cuts = list(LEAD_CUTS) + list(OWN_CUTS)
        self.models = {}  # (name, seed) -> predictor
        self.loaded = []  # model keys read from a cache (--resume) instead of fitted in this run
        self.val_sc, self.test_sc = {}, {}  # (name, seed, k) -> score dict
        self.inputs = {}

    # -- model cache: every trained model is written under <out>/models; --resume DIR reads DIR/models first --
    def _net(self, fn):
        """Run fn (a network or kal training) with net_threads torch threads, then go back to procs threads."""
        self.Z.set_threads(self.net_threads)
        try:
            return fn()
        finally:
            self.Z.set_threads(self.procs)

    def _cached(self, key: str, build, net: bool = False):
        for d in ([self.resume / "models"] if self.resume else []) + [self.out / "models"]:
            f = d / f"{key}.pkl"
            if f.is_file():
                obj = pickle.loads(f.read_bytes())
                if hasattr(obj, "log"):
                    obj.log = self.log
                self.log(f"  loaded {key} from {f}")
                meta = f.with_suffix(".json")
                if meta.is_file():
                    self.timing[key] = io.read_json(meta).get("seconds")
                self.loaded.append(key)
                if not (self.out / "models" / f"{key}.pkl").exists():
                    io.write_bytes(self.out / "models" / f"{key}.pkl", f.read_bytes())
                    if meta.is_file():
                        io.write_bytes(self.out / "models" / f"{key}.json", meta.read_bytes())
                return obj, True
        t0 = time.time()
        obj = self._net(build) if net else build()
        self.timing[key] = round(time.time() - t0, 1)
        self.log(f"  fitted {key} in {self.timing[key]:.0f} s")
        log, has = getattr(obj, "log", None), hasattr(obj, "log")
        if has:
            obj.log = None
        io.write_bytes(self.out / "models" / f"{key}.pkl", pickle.dumps(obj))
        io.write_json(self.out / "models" / f"{key}.json", {"label": P.MOCK, "report_only": True, "key": key,
                                                            "seconds": self.timing[key],
                                                            "torch_threads": self.net_threads if net else self.procs})
        if has:
            obj.log = log
        return obj, False

    def phase1_dir(self) -> Path | None:
        if self.mode != "full":
            return None
        runs = sorted(io.REPORT_DIR.glob(f"bakeoff-full-seed{self.seed}-*"), key=lambda p: p.stat().st_mtime,
                      reverse=True)
        for r in runs:
            if (r / "results.json").is_file() and (r / "weights" / "specialist_wall_drive.pt").is_file():
                return r
        return None

    def data(self) -> None:
        t0 = time.time()
        s, sz, pr = self.seed, self.sizes, self.procs
        self.spec = data.specialist("wall_drive", sz, s, pr)
        self.val = data.validation_world(P.ZOO_VAL_PER_LEVEL[self.mode], sz["n_mc_test"], s, pr)
        self.tests = {wn: data.test_world(wn, sz, s, pr) for wn in ("wall_drive", "wall_drive_warp", "wall_drive_null")}
        self.timing["data_wall_drive"] = round(time.time() - t0, 1)
        self.log(f"data: wall_drive specialist {len(self.spec)}, validation {len(self.val)}, test worlds "
                 f"{', '.join(f'{k} {len(v)}' for k, v in self.tests.items())} ({time.time() - t0:.0f} s)")

    def fit_networks(self) -> None:
        N, Z, s = self.N, self.Z, self.seed
        p1 = self.phase1_dir()
        self.p1 = io.read_json(p1 / "results.json") if p1 else None
        for k in range(P.ZOO_SEEDS):
            if k == 0 and p1 is not None:
                net0 = N.NetPredictor.from_bytes(io.read_bytes(p1 / "weights" / "specialist_wall_drive.pt"))
                net0.log = self.log
                self.models[("NET", 0)] = net0
                self.log(f"  NET seed 0: phase 1's weights from {p1}")
            else:
                self.models[("NET", k)] = self._cached(f"NET_s{k}", lambda k=k: N.NetPredictor(self.cfg, self.log)
                                                       .fit(self.spec, s + k), net=True)[0]
            self.models[("NETD", k)] = self._cached(f"NETD_s{k}", lambda k=k: N.NetDirect(self.cfg, self.log)
                                                    .fit(self.spec, s + k), net=True)[0]
        for name, o in VARIANTS.items():
            for k in range(P.ZOO_SEEDS):
                self.models[(name, k)] = self._cached(f"{name}_s{k}", lambda k=k, name=name, o=o: Z.ZooPredictor(
                    name, Z.ZooOpts(**o), self.cfg, self.log).fit(self.spec, s + k), net=True)[0]

    def fit_trees(self) -> None:
        it = B.HGB_MAX_ITER if self.mode == "full" else 120
        self.models[("trees", 0)] = self._cached("trees", lambda: B.Trees(max_iter=it).fit(self.spec, self.seed))[0]
        self.models[("trees_syn", 0)] = self._cached("trees_syn",
                                                     lambda: TreesSyn(max_iter=it).fit(self.spec, self.seed))[0]
        self.models[("B5_pooled_ridge", 0)] = self._cached("B5", lambda: B.PooledRidge().fit(self.spec, self.seed))[0]

    def fit_kal(self) -> None:
        self.update_info = {}
        for k in range(P.ZOO_SEEDS):
            t0 = time.time()
            preds, info = self._net(lambda k=k: fit_updates("net", self.models[("NET", k)], self.spec, self.seed + k,
                                                            self.Z, self.log))
            for n, p in preds.items():
                self.models[(n, k)] = p
            self.update_info[f"net_s{k}"] = info
            p, inf = conj_only("netd", self.models[("NETD", k)], self.spec)
            self.models[("conj_netd", k)] = p
            self.update_info[f"netd_s{k}"] = inf
            self.timing[f"kal_net_s{k}"] = round(time.time() - t0, 1)
        t0 = time.time()
        oof, _ = self._cached("trees_oof", lambda: trees_oof_prior(self.models[("trees", 0)], self.spec, self.seed))
        preds, info = self._net(lambda: fit_updates("trees", self.models[("trees", 0)], self.spec, self.seed, self.Z,
                                                    self.log, oof=oof))
        for n, p in preds.items():
            self.models[(n, 0)] = p
        self.update_info["trees"] = info
        self.timing["kal_trees"] = round(time.time() - t0, 1)

    def xin(self, wn: str, c: str) -> B.Inputs:
        """Inputs of one world and context, built once and shared by every method."""
        if (wn, c) not in self.inputs:
            self.inputs[(wn, c)] = B.make_inputs(self.val if wn == "val" else self.tests[wn], ctx=c)
        return self.inputs[(wn, c)]

    def seeds_of(self, name: str) -> list:
        return sorted(k for (n, k) in self.models if n == name)

    def score_val(self, names: list[str]) -> None:
        for name in names:
            for k in self.seeds_of(name):
                for c in ("k0", "k1", "k3", "k1x4"):
                    if (name, k, c) not in self.val_sc:
                        self.val_sc[(name, k, c)] = _score(self.models[(name, k)], self.val, self.xin("val", c))

    def V(self, name: str) -> float:
        return float(np.mean([np.mean([self.val_sc[(name, k, c)]["crps"].mean() for c in P.ZOO_VAL_CTX])
                              for k in self.seeds_of(name)]))

    def V_seed(self, name: str, k: int) -> float:
        return float(np.mean([self.val_sc[(name, k, c)]["crps"].mean() for c in P.ZOO_VAL_CTX]))

    def player_crps(self, name: str) -> np.ndarray:
        """Per validation player: mean CRPS over 64 candidates and k0, k1, k3, averaged over the seeds."""
        return np.mean([np.mean([self.val_sc[(name, k, c)]["crps"].mean(1) for c in P.ZOO_VAL_CTX], axis=0)
                        for k in self.seeds_of(name)], axis=0)

    def val_cover(self, name: str) -> float:
        return float(np.mean([self.val_sc[(name, k, c)]["cov"].mean() for k in self.seeds_of(name)
                              for c in P.ZOO_VAL_CTX]))

    def zb1(self, name: str) -> dict:
        v, vn = self.V(name), self.V("NET")
        spread = abs(self.V_seed("NET", 0) - self.V_seed("NET", 1)) if len(self.seeds_of("NET")) > 1 else 0.0
        a, b = self.player_crps(name), self.player_crps("NET")
        r = np.random.default_rng([self.seed, P.PURPOSE["zoo"], 1])
        idx = r.integers(0, len(a), (P.BOOTSTRAP, len(a)))
        ratios = a[idx].mean(1) / b[idx].mean(1)
        lo, hi = float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))
        cov = self.val_cover(name)
        ok = (v <= P.BAR_ZB1_V_RATIO * vn and hi < 1.0 and P.BAR_ZB1_COVER[0] <= cov <= P.BAR_ZB1_COVER[1]
              and (vn - v) > spread)
        return {"method": name, "V": v, "V_NET": vn, "ratio": v / vn, "boot_lo": lo, "boot_hi": hi, "coverage": cov,
                "gain": vn - v, "net_seed_spread": spread, "pass": bool(ok)}

    def run(self) -> dict:
        t_start = time.time()
        self.data()
        t0 = time.time()
        self.Z.set_threads(self.procs)
        self.fit_networks()
        self.fit_trees()
        self.fit_kal()
        self.timing["fit_wall_drive"] = round(time.time() - t0, 1)
        # -- selection on the validation players only --
        t0 = time.time()
        base_names = ["NET", "NETD", "SYN", "TWIN", "RAW", "trees", "trees_syn", "conj_net", "emp_net", "kal_net",
                      "conj_trees", "emp_trees", "kal_trees", "conj_netd"]
        self.score_val(base_names)
        zb1 = {n: self.zb1(n) for n in VARIANTS}
        validated = [n for n, r in zb1.items() if r["pass"]]
        self.log(f"validated by ZB1: {validated or 'none'}")
        Z = self.Z
        direct_names = []
        for n in validated:
            if n in ENCODER_VARIANTS:
                for k in range(P.ZOO_SEEDS):
                    self.models[(f"{n}_direct", k)] = self._cached(f"{n}_direct_s{k}", lambda k=k, n=n: Z.ZooPredictor(
                        f"{n}_direct", Z.ZooOpts(**VARIANTS[n], direct=True), self.cfg, self.log).fit(
                        self.spec, self.seed + k), net=True)[0]
                direct_names.append(f"{n}_direct")
        combo = None
        if len(validated) >= 2:
            o = {k: v for n in validated for k, v in VARIANTS[n].items()}
            for k in range(P.ZOO_SEEDS):
                self.models[("COMBO", k)] = self._cached(f"COMBO_s{k}", lambda k=k: Z.ZooPredictor(
                    "COMBO", Z.ZooOpts(**o), self.cfg, self.log).fit(self.spec, self.seed + k), net=True)[0]
            combo = "COMBO"
        self.score_val(direct_names + ([combo] if combo else []))
        if combo:
            zb1["COMBO"] = self.zb1("COMBO")
        rung_v = {b: {f"{r}_{b}": self.V(f"{r}_{b}") for r in U.RUNGS} for b in ("net", "trees")}
        best_rung = {b: min(v, key=v.get) for b, v in rung_v.items()}
        zb3a_val = self._zb3(self.val_sc, "conj_net", "NET", 1.0)
        combo_kal = None
        if combo and zb3a_val["pass"]:  # COMBO wrapped by the best KAL rung, refitted on COMBO's own residuals
            rung = best_rung["net"].split("_")[0]
            for k in range(P.ZOO_SEEDS):
                preds, self.update_info[f"combo_s{k}"] = self._net(lambda k=k: fit_updates(
                    "COMBO", self.models[("COMBO", k)], self.spec, self.seed + k, self.Z, self.log))
                self.models[("COMBO_kal", k)] = preds[f"{rung}_COMBO"]
            combo_kal = "COMBO_kal"
            self.score_val([combo_kal])
        best_variant = min(validated, key=self.V) if validated else None
        net_methods = ["NET", "SYN", "TWIN", "RAW", "conj_net", "emp_net", "kal_net"] + (
            [combo] if combo else []) + ([combo_kal] if combo_kal else [])
        best_net = min(net_methods, key=self.V)
        best_net_d = min(net_methods + ["NETD", "conj_netd"] + direct_names, key=self.V)
        self.timing["selection"] = round(time.time() - t0, 1)
        sel = {"validated": validated, "best_variant": best_variant, "best_rung": best_rung, "rung_V": rung_v,
               "combo": combo, "combo_kal": combo_kal, "best_network_method": best_net,
               "best_network_method_with_netd": best_net_d, "direct_variants": direct_names}
        self.log(f"selection: {sel}")
        # -- the test worlds, once per method --
        t0 = time.time()
        all_names = base_names + direct_names + ([combo] if combo else []) + ([combo_kal] if combo_kal else []) + [
            "B5_pooled_ridge"]
        tw = self.tests["wall_drive"]
        for name in all_names:
            for k in self.seeds_of(name):
                for c in ("k0", "k1", "k3", "k1x4"):
                    if name == "B5_pooled_ridge" and c != "k0":
                        continue
                    self.test_sc[(name, k, "wall_drive", c)] = _score(self.models[(name, k)], tw,
                                                                      self.xin("wall_drive", c))
                self.test_sc[(name, k, "wall_drive_warp", "k0")] = _score(
                    self.models[(name, k)], self.tests["wall_drive_warp"], self.xin("wall_drive_warp", "k0"))
        self.timing["test_predictions"] = round(time.time() - t0, 1)
        # -- the loops (seed-0 models) --
        t0 = time.time()
        loop_rows = self.loops(sel)
        self.timing["loops"] = round(time.time() - t0, 1)
        # -- Z-XPERT --
        t0 = time.time()
        xrows = self.xpert()
        self.timing["xpert"] = round(time.time() - t0, 1)
        # -- tables, bars, kill rules --
        val_rows, test_rows = self.tables(all_names)
        bars, kills = self.judge(zb1, sel, val_rows, test_rows, loop_rows, xrows)
        self.timing["total"] = round(time.time() - t_start, 1)
        upd = [r for r in val_rows + test_rows if r["k"] in ("k1", "k3", "k1x4") and r["subset"] in (
            "all", "tested", "untested") and (r["method"].split("_")[0] in U.RUNGS or r["method"] in (
                "NET", "trees", "NETD"))]
        return {"label": P.MOCK, "report_only": True, "seed": self.seed, "mode": self.mode,
                "sizes": dict(self.sizes, val_per_level=P.ZOO_VAL_PER_LEVEL[self.mode]),
                "validation": val_rows, "test": test_rows, "updating": upd, "loop": loop_rows, "xpert": xrows,
                "transfer": [], "bars": bars, "kill_rules": kills, "validated": validated, "selection": sel,
                "zb1": list(zb1.values()), "runtime_s": self.timing["total"], "timing_s": self.timing,
                "fit_info": self.collect_info(), "update_info": self.update_info,
                "cuts": [{"cut": c, "why": CUT_WHY[c]} for c in self.cuts], "checks": self.checks,
                "departures": self.departures, "phase1_dir": str(self.phase1_dir()) if self.phase1_dir() else None,
                "threads": {"procs": self.procs, "net_threads": self.net_threads}, "models_loaded": self.loaded}

    def collect_info(self) -> dict:
        out = {}
        for (n, k), p in self.models.items():
            info = getattr(p, "info", None)
            if info:
                out[f"{n}_s{k}"] = info
            if isinstance(p, B.Trees):
                out[f"{n}_s{k}"] = {"n_iter": p.n_iter, "n_iter_var": p.n_iter_var}
        return out

    def _zb3(self, sc: dict, a: str, b: str, ratio: float, world: str | None = None) -> dict:
        vals = {}
        for c in ("k1", "k3"):
            key = (lambda n, k: (n, k, c)) if world is None else (lambda n, k: (n, k, world, c))
            va = np.mean([sc[key(a, k)]["crps"].mean() for k in self.seeds_of(a)])
            vb = np.mean([sc[key(b, k)]["crps"].mean() for k in self.seeds_of(b)])
            vals[c] = (float(va), float(vb))
        ok = all(va <= ratio * vb for va, vb in vals.values())
        return {"pass": bool(ok), "values": vals}

    def tables(self, names: list[str]) -> tuple[list, list]:
        added = {"NETD", "conj_netd"} | {n for n in names if n.endswith("_direct")}
        val_rows, test_rows = [], []
        for (name, k, c), sc in self.val_sc.items():
            val_rows += _rows("wall_drive_val", name, k, c, sc, self.val, self.xin("val", c), name in added)
        for (name, k, wn, c), sc in self.test_sc.items():
            test_rows += _rows(wn, name, k, c, sc, self.tests[wn], self.xin(wn, c), name in added)
        val_rows += _mean_rows(val_rows)
        test_rows += _mean_rows(test_rows)
        for name in {n for (n, _, _) in self.val_sc}:
            r = {"world": "wall_drive_val", "method": name, "k": "V", "subset": "all", "seed": "mean",
                 "V": self.V(name), "coverage80": self.val_cover(name),
                 "V_per_seed": [self.V_seed(name, k) for k in self.seeds_of(name)]}
            if name in added:
                r["added_after_phase1"] = True
            val_rows.append(r)
        return val_rows, test_rows

    def loops(self, sel: dict) -> list[dict]:
        strict = D.Rules(own_z_keep=P.ZOO_STRICT_Z_KEEP)
        main = ["NET", "trees", "kal_net", "kal_trees", sel["best_rung"]["net"], sel["best_rung"]["trees"]]
        for n in (sel["best_variant"], sel["combo"], sel["combo_kal"], sel["best_network_method"],
                  sel["best_network_method_with_netd"]):
            if n:
                main.append(n)
        added = ["NETD", "conj_netd"]
        main = [n for n in dict.fromkeys(main) if n not in added]
        strict_names = list(dict.fromkeys(["NET", "NETD", "trees", sel["best_rung"]["net"],
                                           sel["best_rung"]["trees"]]))
        rows = []
        for wn, w in self.tests.items():
            trap, b1n = BK.trap_mask(w)
            t0 = time.time()
            orc = L.run_loop(B.Oracle(), w)
            og = L.kept_gain(orc, w)
            runs = [("ORACLE", orc, False), ("M0_textbook_tested", L.run_m0(w), False)]
            for n in main:
                t1 = time.time()
                runs.append((n, L.run_loop(self.models[(n, 0)], w), False))
                self.log(f"  loop: {wn} {n} in {time.time() - t1:.0f} s")
            for n in added:
                runs.append((n, L.run_loop(self.models[(n, 0)], w), True))
            for n in strict_names:
                runs.append((f"{n}_strict", L.run_loop(self.models[(n, 0)], w, rules=strict), True))
            for name, recs, add in runs:
                ks = np.array([r.kept for r in recs])
                trap_keep = BK._same_slot_sign(ks, b1n) & trap
                for r in L.summarise(recs, w, self.seed, og):
                    m = trap if r["level"] == "all" else trap & (w.level == P.LEVELS.index(r["level"]))
                    r |= {"world": wn, "regime": "specialist" if name not in ("ORACLE", "M0_textbook_tested")
                          else "none", "method": name, "seed": 0, "trap_players": int(m.sum()),
                          "trap_keep_rate": float(trap_keep[m].mean()) if m.any() else float("nan")}
                    if add:
                        r["added_after_phase1"] = True
                    rows.append(r)
            self.log(f"  loop table: {wn} done in {time.time() - t0:.0f} s")
        return rows

    def xpert(self) -> list[dict]:
        N, Z = self.N, self.Z
        rows = []
        p1 = self.phase1_dir()
        if p1 is not None:
            gen = N.NetPredictor.from_bytes(io.read_bytes(p1 / "weights" / "generalist.pt"))
        else:
            gen = self._cached("generalist_NET", lambda: N.NetPredictor(self.cfg, self.log).fit(
                data.generalist(self.sizes, self.seed, self.procs), self.seed), net=True)[0]
        gen.log = self.log
        for sport in P.ZOO_XPERT_SPORTS:
            t0 = time.time()
            w = data.specialist(sport, self.sizes, self.seed, self.procs)
            tw = data.test_world(sport, self.sizes, self.seed, self.procs)
            self.timing[f"data_{sport}"] = round(time.time() - t0, 1)
            if p1 is not None:
                spec = N.NetPredictor.from_bytes(io.read_bytes(p1 / "weights" / f"specialist_{sport}.pt"))
            else:
                spec = self._cached(f"specialist_{sport}_NET", lambda w=w: N.NetPredictor(self.cfg, self.log).fit(
                    w, self.seed), net=True)[0]
            tr, s2, va = B.split_idx(w)
            x = B.make_inputs(tw, ctx="k0")
            b0 = float(np.abs(tw.G).mean())

            def row(kind, n, p, secs=None):
                mu, sd = p.predict(x)
                crps = float(M.crps_gauss(mu, sd, tw.G).mean())
                return {"sport": sport, "kind": kind, "n": n, "crps": crps, "crps_b0": b0, "skill": 1.0 - crps / b0,
                        "coverage80": float(M.covered(mu, sd, tw.G).mean()), "seconds": secs}

            rows.append(row("generalist_zero_shot", 0, gen))
            rows.append(row("specialist", len(tr), spec))
            for n in P.ZOO_XPERT_N:
                n_tr, n_s2 = tr[:n], s2[:min(n, P.ZOO_XPERT_CAL_MAX)]
                for mode in ("head", "full", "scratch"):
                    t1 = time.time()
                    p, _ = self._cached(f"xpert_{sport}_{mode}_n{n}", lambda mode=mode, n_tr=n_tr, n_s2=n_s2: Z.xpert(
                        gen, w, n_tr, n_s2, va, mode, self.cfg, self.seed, self.log), net=True)
                    rows.append(row(mode, n, p, round(time.time() - t1, 1)))
                    self.log(f"  XPERT {sport} {mode} n={n}: skill {rows[-1]['skill']:.3f}")
        return rows

    # -- bars and kill rules --
    def judge(self, zb1: dict, sel: dict, val_rows: list, test_rows: list, loop: list, xrows: list):
        bars = []
        wd, warp, null = "wall_drive", "wall_drive_warp", "wall_drive_null"

        def te(method, k, world=wd, subset="all"):
            seeds = self.seeds_of(method)
            return _find(test_rows, world=world, method=method, k=k, subset=subset,
                         seed="mean" if len(seeds) > 1 else 0)

        def te0(method, k, world=wd):
            return _find(test_rows, world=world, method=method, k=k, subset="all", seed=0)

        def lp(world, method, level="all"):
            return _find(loop, world=world, method=method, level=level)

        for n, r in zb1.items():
            bars.append(_bar("ZB1", f"{n} validated", "wall_drive_val, specialist",
                             f"V {r['V']:.4f} against NET {r['V_NET']:.4f} (ratio {r['ratio']:.3f}); bootstrap 95% "
                             f"[{r['boot_lo']:.3f}, {r['boot_hi']:.3f}]; coverage {r['coverage']:.3f}; gain "
                             f"{r['gain']:.4f} against NET seed spread {r['net_seed_spread']:.4f}",
                             "V ratio <= 0.98, interval below 1, coverage in [0.70, 0.90], gain > seed spread",
                             _ps(r["pass"])))
        p2 = []
        tw = self.tests[wd]
        for n in list(VARIANTS) + ([sel["combo"]] if sel["combo"] else []):
            v0, n0, v3, n3 = te(n, "k0"), te("NET", "k0"), te(n, "k3"), te("NET", "k3")
            covs = np.concatenate([np.concatenate([self.test_sc[(n, k, wd, c)]["cov"] for c in ("k0", "k3")])
                                   for k in self.seeds_of(n)])
            lvl = np.tile(tw.level, 2 * len(self.seeds_of(n)))
            ov = float(covs.mean())
            per = {lv: float(covs[lvl == i].mean()) for i, lv in enumerate(P.LEVELS)}
            cov_ok = P.BAR_P2_COVER[0] <= ov <= P.BAR_P2_COVER[1] and all(
                P.BAR_P2_COVER_LEVEL[0] <= v <= P.BAR_P2_COVER_LEVEL[1] for v in per.values())
            ok = (v0["crps"] <= P.BAR_ZB2_CRPS_RATIO * n0["crps"] and v3["crps"] <= P.BAR_ZB2_CRPS_RATIO * n3["crps"]
                  and cov_ok)
            p2.append((n, ok))
            judged = n in sel["validated"] or n == sel["combo"]
            bars.append(_bar("ZB2", f"{n} confirmed{'' if judged else ' (not validated: REPORT)'}",
                             "wall_drive test, specialist, seed means",
                             f"CRPS k0 {v0['crps']:.4f} against NET {n0['crps']:.4f} "
                             f"({_ratio(v0['crps'], n0['crps']):.3f}); k3 {v3['crps']:.4f} against {n3['crps']:.4f} "
                             f"({_ratio(v3['crps'], n3['crps']):.3f}); coverage {ov:.3f}; "
                             + ", ".join(f"{k} {v:.3f}" for k, v in per.items()),
                             "<= 0.98 x NET at k0 and k3, coverage in P2's bands",
                             _ps(ok) if judged else "REPORT"))
        for tag, sc, world in (("validation", self.val_sc, None), ("test", self.test_sc, wd)):
            a = self._zb3(sc, "conj_net", "NET", 1.0, world)
            bars.append(_bar("ZB3a", f"exact update at least as good as learned ({tag})",
                             "wall_drive_val" if world is None else "wall_drive test",
                             "; ".join(f"{c}: conj_net {x:.4f}, NET {y:.4f}" for c, (x, y) in a["values"].items()),
                             "conj_net <= NET at k1 and k3", _ps(a["pass"])))
            b = self._zb3(sc, "kal_net", "conj_net", P.BAR_ZB3B_RATIO, world)
            bars.append(_bar("ZB3b", f"joint structure adds ({tag})",
                             "wall_drive_val" if world is None else "wall_drive test",
                             "; ".join(f"{c}: kal_net {x:.4f}, conj_net {y:.4f} ({_ratio(x, y):.3f})"
                                       for c, (x, y) in b["values"].items()),
                             "kal_net <= 0.98 x conj_net at k1 and k3", _ps(b["pass"])))
        br = sel["best_rung"]["net"]
        cv = {c: float(np.mean([self.test_sc[(br, k, wd, c)]["cov"].mean() for k in self.seeds_of(br)]))
              for c in ("k1", "k3", "k1x4")}
        ok = all(P.BAR_ZB3C_COVER[0] <= v <= P.BAR_ZB3C_COVER[1] for v in cv.values())
        bars.append(_bar("ZB3c", f"calibrated after updating ({br}, the best rung on NET by V)", "wall_drive test",
                         ", ".join(f"{c} {v:.3f}" for c, v in cv.items()), "coverage in [0.74, 0.86] at each",
                         _ps(ok)))
        nl = lp(wd, "NET")
        b5w = te0("B5_pooled_ridge", "k0", warp)
        for n in [br, sel["best_variant"], sel["combo"]]:
            if not n:
                continue
            ml = lp(wd, n)
            harm = {lv: lp(wd, n, lv)["harm_rate"] for lv in P.LEVELS}
            nul = lp(null, n)
            wr = te0(n, "k0", warp)
            wharm = {lv: lp(warp, n, lv)["harm_rate"] for lv in P.LEVELS}
            p8 = (P.BAR_P8_COVER[0] <= wr["coverage80"] <= P.BAR_P8_COVER[1] and wr["crps"] <= b5w["crps"]
                  and all(wharm[lv] <= P.BAR_P8_HARM_FACTOR * P.P_HARM_CAP[lv] for lv in P.LEVELS))
            ok = (ml["mean_G"] >= nl["mean_G"] and all(harm[lv] <= P.P_HARM_CAP[lv] for lv in P.LEVELS)
                  and nul["keep_rate"] <= P.BAR_ZB4_FALSE_KEEP and p8)
            bars.append(_bar("ZB4", f"loop: {n}", "test worlds, specialist, seed-0 models",
                             f"mean G {ml['mean_G']:.4f} against NET {nl['mean_G']:.4f}; harm " + ", ".join(
                                 f"{lv} {v:.3f}" for lv, v in harm.items()) + f"; null false-keep "
                             f"{nul['keep_rate']:.3f}; P8: warp coverage {wr['coverage80']:.3f}, CRPS {wr['crps']:.4f}"
                             f" against B5 {b5w['crps']:.4f}, warp harm " + ", ".join(
                                 f"{lv} {v:.3f}" for lv, v in wharm.items()),
                             "mean G >= NET, harm <= caps, null false-keep <= 0.10, P8 on warp", _ps(ok)))
        xs = {(r["sport"], r["kind"], r["n"]): r for r in xrows}
        ok5, parts = True, []
        for sport in P.ZOO_XPERT_SPORTS:
            h, sp = xs[(sport, "head", 300)], [r for r in xrows if r["sport"] == sport and r["kind"] == "specialist"][0]
            sc = xs[(sport, "scratch", 300)]
            good = h["skill"] >= P.BAR_ZB5_SKILL_RATIO * sp["skill"] and h["skill"] >= sc["skill"] + P.BAR_ZB5_MARGIN
            ok5 &= good
            parts.append(f"{sport}: head n=300 {h['skill']:.3f}, specialist {sp['skill']:.3f} (ratio "
                         f"{_ratio(h['skill'], sp['skill']):.3f}), scratch n=300 {sc['skill']:.3f}")
        bars.append(_bar("ZB5", "expert head", "net_serve and target_pitch tests, k0", "; ".join(parts),
                         ">= 0.95 x specialist skill and >= scratch + 0.05 on both", _ps(ok5)))
        # -- REPORT rows added after phase 1 --
        for n in ("NETD", "conj_netd"):
            r0, r3 = te(n, "k0"), te(n, "k3")
            bars.append(_bar("R-" + n, f"{n} against NET", "wall_drive_val and wall_drive test",
                             f"V {self.V(n):.4f} (NET {self.V('NET'):.4f}), validation coverage "
                             f"{self.val_cover(n):.3f}; test CRPS k0 {r0['crps']:.4f}, k3 {r3['crps']:.4f}; loop mean "
                             f"G {lp(wd, n)['mean_G']:.4f}, null false-keep {lp(null, n)['keep_rate']:.3f}", "-",
                             "REPORT", added=True))
        for n in sel["direct_variants"]:
            bars.append(_bar("R-" + n, f"{n}: direct-head version of a validated encoder variant", "wall_drive_val",
                             f"V {self.V(n):.4f} per seed " + ", ".join(f"{self.V_seed(n, k):.4f}"
                                                                         for k in self.seeds_of(n)), "-", "REPORT",
                             added=True))
        # -- kill rules --
        zk1 = not any(r["pass"] for r in zb1.values())
        tr_r = min([f"{r}_trees" for r in U.RUNGS], key=self.V)

        def zk2(net_m):
            t0r, t3r = te(tr_r, "k0"), te(tr_r, "k3")
            n0r, n3r = te(net_m, "k0"), te(net_m, "k3")
            tl, nlr = lp(wd, tr_r), lp(wd, net_m)
            fired = (t0r["crps"] <= P.KILL_ZK2_CRPS * n0r["crps"] and t3r["crps"] <= P.KILL_ZK2_CRPS * n3r["crps"]
                     and tl["mean_G"] >= P.KILL_ZK2_GAIN * nlr["mean_G"])
            val = (f"best trees rung {tr_r} against {net_m}: CRPS ratio k0 {_ratio(t0r['crps'], n0r['crps']):.3f}, k3 "
                   f"{_ratio(t3r['crps'], n3r['crps']):.3f} (fires at <= 1.05); loop mean G {tl['mean_G']:.4f} against "
                   f"{nlr['mean_G']:.4f} (ratio {_ratio(tl['mean_G'], nlr['mean_G']):.3f}, fires at >= 0.95)")
            return fired, val

        f2, v2 = zk2(sel["best_network_method"])
        raw_ok = zb1["RAW"]["pass"]
        kills = [{"id": "ZK1", "what": "architecture is not the lever (no variant passes ZB1)",
                  "status": "FIRED" if zk1 else "NOT FIRED",
                  "value": ", ".join(f"{n} {'PASS' if r['pass'] else 'FAIL'}" for n, r in zb1.items())},
                 {"id": "ZK2", "what": "trees plus exact updating is enough", "status": "FIRED" if f2 else "NOT FIRED",
                  "value": v2}]
        if sel["best_network_method_with_netd"] != sel["best_network_method"]:
            f2d, v2d = zk2(sel["best_network_method_with_netd"])
        else:
            f2d, v2d = f2, v2 + " (the best network method is the same when NETD rows count)"
        kills.append({"id": "ZK2-NETD", "what": "ZK2 read against the best network method when NETD rows count",
                      "status": "REPORT (would be " + ("FIRED" if f2d else "NOT FIRED") + ")", "value": v2d,
                      "added_after_phase1": True})
        kills += [{"id": "ZK3", "what": "no case for a bigger raw-shot network (RAW fails ZB1)",
                   "status": "FIRED" if not raw_ok else "NOT FIRED",
                   "value": f"RAW ZB1 {'PASS' if raw_ok else 'FAIL'}"},
                  {"id": "ZK4", "what": "a sport needs its own full training (ZB5 fails)",
                   "status": "FIRED" if not ok5 else "NOT FIRED", "value": bars[[b["id"] for b in bars].index(
                       "ZB5")]["value"]}]
        self.reproduction_checks(test_rows, loop)
        return bars, kills

    def reproduction_checks(self, test_rows: list, loop: list) -> None:
        """The seed-0 NET, NETD and trees must be phase 1's (bit-reproducible training): compare with its file."""
        if not self.p1:
            self.checks.append({"id": "C0", "what": "phase-1 reference", "status": "REPORT",
                                "value": "no phase-1 full run for this seed and mode; nothing to compare"})
            return
        p1 = self.p1
        for name, p1name in (("NET", "NET"), ("trees", "B6_trees"), ("NETD", "NETD")):
            for k in ("k0", "k3"):
                a = _find(test_rows, world="wall_drive", method=name, k=k, subset="all", seed=0)
                b = _find(p1["prediction"], world="wall_drive", regime="specialist", method=p1name, k=k, subset="all")
                same = a is not None and b is not None and a["crps"] == b["crps"] and a["coverage80"] == b["coverage80"]
                self.checks.append({"id": f"C-{name}-{k}", "what": f"seed-0 {name} reproduces phase 1's test CRPS",
                                    "value": f"zoo {a['crps'] if a else None}, phase 1 {b['crps'] if b else None}",
                                    "status": "PASS" if same else "FAIL"})
            a = _find(loop, world="wall_drive", method=name, level="all")
            b = _find(p1["loop"], world="wall_drive", regime="specialist", method=p1name, level="all")
            if a and b:
                same = a["mean_G"] == b["mean_G"] and a["keeps"] == b["keeps"]
                self.checks.append({"id": f"C-{name}-loop", "what": f"seed-0 {name} reproduces phase 1's loop",
                                    "value": f"mean G zoo {a['mean_G']}, phase 1 {b['mean_G']}",
                                    "status": "PASS" if same else "FAIL"})
        h0 = (self.models[("NETD", 0)].info or {}).get("val_loss")
        h1 = p1["fit_info"]["specialist_wall_drive"]["NETD"]["val_loss"]
        self.checks.append({"id": "C-NETD-history", "what": "retrained seed-0 NETD repeats phase 1's validation-loss "
                            "history", "value": f"{len(h0 or [])} and {len(h1)} epochs",
                            "status": "PASS" if h0 == h1 else "FAIL"})


def print_report(res: dict, log=print) -> None:
    log("")
    log("validation (wall_drive_val, MOCK): method, V (mean CRPS over 64 cues, k0 k1 k3, seeds averaged), per seed, "
        "coverage")
    for r in sorted([r for r in res["validation"] if r["k"] == "V"], key=lambda r: r["V"]):
        log(f"  {r['method']:16s} {r['V']:.4f}  [{', '.join(f'{v:.4f}' for v in r['V_per_seed'])}]  "
            f"{r['coverage80']:.3f}{'  (' + ADDED + ')' if r.get('added_after_phase1') else ''}")
    log("")
    log(f"{'id':8s} {'status':8s} what / where / value / bar   (every number MOCK)")
    for b in res["bars"]:
        tag = f"  ({ADDED})" if b.get("added_after_phase1") else ""
        log(f"{b['id']:8s} {b['status']:8s} {b['what']} [{b['where']}]{tag}")
        log(f"{'':17s}value: {b['value']}")
        log(f"{'':17s}bar:   {b['bar']}")
    log("")
    for k in res["kill_rules"]:
        log(f"{k['id']:8s} {k['status']:10s} {k['what']}: {k['value']}")
    log("")
    for c in res["checks"]:
        log(f"{c['id']:16s} {c['status']:6s} {c['what']}: {c['value']}")
    log("cuts: " + "; ".join(c["cut"] for c in res["cuts"]))


def run(mode: str, seed: int = P.SEED_DEFAULT, out: Path | str | None = None, json_path: str | None = None,
        procs: int = 4, log=print, resume: str | None = None, net_threads: int | None = None) -> dict:
    if mode not in ("quick", "full", "tiny"):
        raise P.CoachModelError(f"unknown mode {mode!r}; use --quick or --full")
    try:
        from coachmodel import zoo_net  # noqa: F401
    except ImportError:
        raise P.CoachModelError("the zoo trains networks and needs torch, which is not installed here") from None
    root = Path(out) if out else io.REPORT_DIR
    n = 1
    while (root / f"zoo-{mode}-seed{seed}-{n}").exists():
        n += 1
    out_dir = io.out_path(root / f"zoo-{mode}-seed{seed}-{n}")
    log(f"coachmodel zoo ({mode}, seed {seed}); every number is MOCK; output {out_dir}")
    res = Zoo(mode, seed, out_dir, procs, log, resume, net_threads).run()
    print_report(res, log)
    path = io.write_json(out_dir / "zoo_results.json", res)
    log(f"results: {path} (runtime {res['runtime_s']:.0f} s)")
    if json_path:
        log(f"results copy: {io.write_json(json_path, res)}")
    return res


TRANSFER_CUT = "generalist transfer rows of validated variants"


def add_transfer(run_dir: Path | str, names: list[str] | None = None, procs: int = 4, net_threads: int | None = None,
                 log=print, json_path: str | None = None) -> dict:
    """ZOO.md 5's REPORT rows "the generalist transfer skill (P6 table) of each validated variant", added to a
    finished zoo run. Each variant is trained on phase 1's generalist world (random packs) and on the specialist
    worlds of the three named sports, both seeds, and scored once at k = 0 on each sport's test world; the
    wall_drive specialists are the run's own (cached) models. The run's zoo_results.json is left as it is (nothing
    under data/processed is overwritten); the result with the rows goes to zoo_results_with_transfer.json beside it.
    timing_s gets "transfer_fits" (the new trainings, from their sidecars when loaded) and "transfer" (this call)."""
    run_dir = Path(run_dir)
    res = io.read_json(run_dir / "zoo_results.json")
    names = list(res["validated"] if names is None else names)
    z = Zoo(res["mode"], res["seed"], run_dir, procs, log, None, net_threads)
    Z = z.Z
    Z.set_threads(procs)
    t0 = time.time()
    rows = []
    opts = {n: VARIANTS.get(n) or {k: v for m in res["validated"] for k, v in VARIANTS[m].items()} for n in names}
    gen_w = data.generalist(z.sizes, z.seed, procs) if names else None
    tests, specs = {}, {}
    for n in names:
        for k in range(P.ZOO_SEEDS):
            gen = z._cached(f"{n}_generalist_s{k}", lambda n=n, k=k: Z.ZooPredictor(
                f"{n}_generalist", Z.ZooOpts(**opts[n]), z.cfg, log).fit(gen_w, z.seed + k), net=True)[0]
            for sport in P.NAMED_PACKS:
                if sport not in tests:
                    tests[sport] = data.test_world(sport, z.sizes, z.seed, procs)
                key = f"{n}_s{k}" if sport == "wall_drive" else f"{n}_{sport}_s{k}"
                if sport not in specs and sport != "wall_drive":
                    specs[sport] = data.specialist(sport, z.sizes, z.seed, procs)
                w = specs.get(sport)
                spec = z._cached(key, lambda n=n, k=k, w=w: Z.ZooPredictor(
                    n, Z.ZooOpts(**opts[n]), z.cfg, log).fit(w, z.seed + k), net=True)[0]
                tw = tests[sport]
                x = B.make_inputs(tw, ctx="k0")
                out = {}
                for regime, pred in (("specialist", spec), ("generalist", gen)):
                    mu, sd = pred.predict(x)
                    out[regime] = _find(BK._pred_rows(sport, regime, n, "k0", mu, sd, tw, x), subset="all")
                sk_s, sk_g = out["specialist"]["skill"], out["generalist"]["skill"]
                rows.append({"sport": sport, "method": n, "seed": k, "skill_specialist": sk_s, "skill_generalist": sk_g,
                             "crps_specialist": out["specialist"]["crps"], "crps_generalist": out["generalist"]["crps"],
                             "coverage80_generalist": out["generalist"]["coverage80"], "ratio": _ratio(sk_g, sk_s)})
                log(f"  transfer {n} seed {k} {sport}: generalist skill {sk_g:.3f}, specialist {sk_s:.3f}")
    res["bars"] = [b for b in res["bars"] if not b["id"].startswith("R-P6-")]  # a second call replaces, not adds
    for n in names:
        for sport in P.NAMED_PACKS:
            g = [r for r in rows if r["method"] == n and r["sport"] == sport and r["seed"] != "mean"]
            m = {key: float(np.mean([r[key] for r in g])) for key in g[0] if isinstance(g[0][key], float)}
            m["ratio"] = _ratio(m["skill_generalist"], m["skill_specialist"])
            rows.append(dict(g[0], **m, seed="mean"))
        tr = {r["sport"]: r for r in rows if r["method"] == n and r["seed"] == "mean"}
        good = [sp for sp, r in tr.items() if r["skill_generalist"] >= P.BAR_P6_SKILL_RATIO * r["skill_specialist"]]
        res["bars"].append(_bar(f"R-P6-{n}", f"{n}: generalist skill against specialist skill (P6 table)",
                                "three named sports, k=0, seed means",
                                "; ".join(f"{sp} gen {r['skill_generalist']:.3f} spec {r['skill_specialist']:.3f}"
                                          for sp, r in tr.items()) + f"; P6's reading would be "
                                f"{_ps(len(good) >= P.BAR_P6_MIN_SPORTS)} ({len(good)} of 3 at >= 0.80)",
                                "- (REPORT; P6 is a phase-1 bar for NET)", "REPORT"))
    if res.get("phase1_dir"):
        p1 = io.read_json(Path(res["phase1_dir"]) / "results.json")
        rows += [dict(r, method="NET (phase 1)", seed=0) for r in p1["transfer"] if r["method"] == "NET"]
    secs = round(time.time() - t0, 1)
    new = [f"{n}_{part}_s{s}" for n in names for s in range(P.ZOO_SEEDS)
           for part in ["generalist"] + [sp for sp in P.NAMED_PACKS if sp != "wall_drive"]]
    fits = round(sum(z.timing.get(key) or 0.0 for key in new), 1)
    loaded_fits = sum(z.timing.get(key) or 0.0 for key in new if key in z.loaded)  # not inside this call's secs
    res["transfer"] = rows
    res["cuts"] = [c for c in res["cuts"] if c["cut"] != TRANSFER_CUT]
    note = ("the generalist transfer rows were listed as cut before the full run (with two or more validated "
            "variants they would have passed the time budget); once the run showed one validated variant they were "
            "restored by `zoo --add-transfer`, after the main run and with its cached models")
    res["departures"] = [d for d in res["departures"] if d != note] + [note]
    res["timing_s"]["transfer_fits"] = fits
    res["timing_s"]["transfer"] = secs
    res["transfer_models_loaded"] = list(z.loaded)
    res["runtime_s_with_transfer"] = round(res["runtime_s"] + secs + loaded_fits, 1)
    path = io.write_json(run_dir / "zoo_results_with_transfer.json", res)
    log(f"transfer rows added to {path} ({secs:.0f} s)")
    if json_path:
        log(f"results copy: {io.write_json(json_path, res)}")
    return res


__all__ = ["Kal", "PriorCache", "TRANSFER_CUT", "TreesSyn", "Zoo", "add_transfer", "conj_only", "fit_updates",
           "print_report", "run", "trees_oof_prior"]
