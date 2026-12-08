"""Check the population package's pass bars U1 to U9 on MOCK populations, or run it on real players. Owner: aryan.

    python -m population.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m population.validate --real [--players PLAYER:SESSION[,SESSION] ...] [--json [PATH]]

One line per check: id, what it checks, the value measured, the bar, and PASS, FAIL, REPORT or NOT RUN.
--synthetic exits 1 if any check fails. Every number it prints is MOCK (simulated players). The plan below
(worlds, sizes, seeds) is fixed in PLAN; U9's 100% world (set after the 80% world missed) and the U1s and U1c
rows were added after results were seen, and are REPORT rows only. --real runs the whole pipeline on the
players it finds (or is given) and exits 3 with NOT RUN, "N usable of M loaded" players and the hits in R,
whenever fewer than fit.MIN_PLAYERS_FOR_CLAIM players are usable: it never exits 0 after comparing nothing.
Report only.
"""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np

from coach.hits import OWN_RANGE_PCT
from model.data import FEATURES, dataset
from model.store import FIX_OUTCOMES
from population import body, curves, fit, fixdir, model, own, power, study
from population import io as pio
from population import simulate as sim

LABEL = "MOCK"


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the pre-registered one; tests use a small one."""

    seed: int = 1000
    hits: int = 120  # per simulated player: the last `test` are test hits
    test: int = 40
    grid: tuple[int, ...] = (0, 3, 5, 10, 20, 40, 80)
    u1_players: int = 200
    u1_hits: int = 60
    u1_reps: int = 3
    u1_spread_reps: int = 12  # U1s: more seeds, to show how often a run at u1_hits passes at all
    u2_players: int = 10
    u2_reps: int = 30
    u3_players: int = 40
    u3_reps: int = 3
    u4_players: int = 20
    u4_reps: int = 4
    u5_players: int = 30
    u5_hits: int = 8
    u9_players: int = 20
    u9_reps: int = 4
    # the share of the coefficients' spread that body metrics drive in each U9 world, in the order they are drawn
    # (kept, so every world's numbers are the ones first printed). 0.8 was the world tried first, so it carries
    # the verdict; 1.0 was set after 0.8 missed, and there the planted Sigma_u is 0, so it passes by construction
    u9_shares: tuple[float, ...] = (1.0, 0.5, 0.8)
    u9_verdict: float = 0.8
    bootstraps: int = 400
    chooser_tables: int = 3  # F1: mock players whose fixes both choosers pick
    chooser_draws: int = 3  # baseline draws per fault per player
    u6_reps: int = 4


PLAN = Plan()


def seed_set(k: int) -> Plan:
    """PLAN with fresh seeds: set 0 is the pre-registered run, set 1 and up re-run every check on other draws."""
    if k < 0:
        raise ValueError("--seed-set must be 0 or more")
    return replace(PLAN, seed=PLAN.seed + 100 * k)


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, FAIL, REPORT or NOT RUN
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        """One row, at most 120 characters: a long value or result takes room from the padding after `what`."""
        over = max(0, len(self.value) - 32) + max(0, len(self.result) - 7)
        width = max(len(self.what), 58 - over)
        return f"{self.id:<4} {self.what:<{width}} {self.value:>32}  {self.bar:>12}  {self.result}"


class Tracker:
    """Collects the largest EM log-likelihood drop over every fit this run makes (U8)."""

    def __init__(self) -> None:
        self.worst = 0.0
        self.fits = 0

    def add(self, max_decrease: float, fits: int = 1) -> None:
        self.worst = max(self.worst, float(max_decrease))
        self.fits += fits


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _pooled_curves(runs: list[curves.Curves]) -> curves.Curves:
    """Several replicate populations' curves as one set of held-out players."""
    fits = sum(r.alpha_edge.get("fits", 0) for r in runs)
    edge = {k: sum(r.alpha_edge.get(k, 0.0) * r.alpha_edge.get("fits", 0) for r in runs) / max(fits, 1)
            for k in ("low", "high")}
    return curves.Curves(grid=runs[0].grid, err={a: np.concatenate([r.err[a] for r in runs]) for a in curves.ARMS},
                         coverage=np.concatenate([r.coverage for r in runs]),
                         tau2=np.concatenate([r.tau2 for r in runs]), W=np.concatenate([r.W for r in runs]),
                         max_decrease=max(r.max_decrease for r in runs), steps=sum(r.steps for r in runs),
                         alpha_edge={**edge, "fits": fits})


def _run(world: sim.World, P: int, plan: Plan, rng: np.random.Generator, tr: Tracker, metrics: bool,
         shrink: bool = True) -> tuple[curves.Curves, sim.Population]:
    pop = sim.draw(world, P, plan.hits, rng)
    cv = curves.lopo_arrays(pop.X, pop.y, pop.Z[:, 1:] if metrics else None, plan.grid, plan.test, shrink=shrink)
    tr.add(cv.max_decrease, P)
    return cv, pop


def _noise_world(base: sim.World, metrics: int = 6) -> sim.World:
    """base with `metrics` body metrics that drive nothing (their columns of W are zero)."""
    return replace(base, W=np.concatenate([base.W, np.zeros((base.W.shape[0], metrics))], axis=1))


def _ratio_by_n(cv: curves.Curves) -> np.ndarray:
    return curves.nanmedian(cv.err["prior_own"] / cv.err["own"], axis=0)


def check_u1(plan: Plan, tr: Tracker) -> list[Check]:
    world = sim.body_world(0.5, seed=plan.seed)
    ew, es, ow, os_ = [], [], [], []
    for r in range(plan.u1_reps):
        rng = np.random.default_rng([plan.seed, 1, r])
        pop = sim.draw(world, plan.u1_players, plan.u1_hits, rng)
        f = model.fit(sim.stats_of(pop), pop.Z, shrink=False, accelerate=True, tol=1e-10, max_steps=4000)
        tr.add(f.max_decrease)
        Sig = np.diag(world.tau ** 2)
        ew.append(_rel(f.W, world.W))
        es.append(_rel(f.Sigma_u, Sig))
        # the floor: what an oracle that saw every player's true coefficients would get (plain least squares)
        Wo = np.linalg.lstsq(pop.Z, pop.theta, rcond=None)[0].T
        ow.append(_rel(Wo, world.W))
        os_.append(_rel(np.diag(((pop.theta - pop.Z @ Wo.T) ** 2).mean(axis=0)), Sig))
    # U1s: how U1's Sigma_u error spreads over more seeds (the 60 hits per player are this build's choice; the
    # spec names no hit count), and U1c: the floor for an estimator that sees the true coefficients, by simulation
    # (each of the d variances ~ tau2 chi2(P - q) / P, all equal)
    sp_em, sp_or = [], []
    for r in range(plan.u1_spread_reps):
        rng = np.random.default_rng([plan.seed, 1, 100 + r])
        pop = sim.draw(world, plan.u1_players, plan.u1_hits, rng)
        f = model.fit(sim.stats_of(pop), pop.Z, shrink=False, accelerate=True, tol=1e-10, max_steps=4000)
        tr.add(f.max_decrease)
        Sig = np.diag(world.tau ** 2)
        sp_em.append(_rel(f.Sigma_u, Sig))
        Wo = np.linalg.lstsq(pop.Z, pop.theta, rcond=None)[0].T
        sp_or.append(_rel(np.diag(((pop.theta - pop.Z @ Wo.T) ** 2).mean(axis=0)), Sig))
    d, q = world.W.shape
    draws = np.random.default_rng([plan.seed, 1, 999]).chisquare(plan.u1_players - q, size=(20000, d))
    floor = np.sqrt(((draws / plan.u1_players - 1.0) ** 2).mean(axis=1))
    sp_em_a, sp_or_a = np.array(sp_em), np.array(sp_or)
    mw, ms = float(np.median(ew)), float(np.median(es))
    ok = mw <= 0.10 and ms <= 0.10
    margin = " (marginal)" if ok and max(mw, ms) > 0.09 else ""
    return [Check("U1", f"EM recovers W, Sigma_u at P = {plan.u1_players} (median, {plan.u1_reps} runs)",
                  f"W {mw:.3f}, Sigma_u {ms:.3f}{margin}", "<= 0.10 both", "PASS" if ok else "FAIL",
                  {"W_rel": ew, "Sigma_rel": es, "hits": plan.u1_hits, "world": "body_world(0.5), 6 metrics"}),
            Check("U1s", f"  Sigma_u over {plan.u1_spread_reps} seeds, {plan.u1_hits} hits: EM / oracle, median "
                  "(pass)", f"{np.median(sp_em_a):.3f} ({np.mean(sp_em_a <= 0.10):.0%}) / {np.median(sp_or_a):.3f} "
                  f"({np.mean(sp_or_a <= 0.10):.0%})", "", "REPORT", {"em": sp_em, "oracle": sp_or}),
            Check("U1c", f"  floor by simulation, chi2 with P - q = {plan.u1_players - q}: median (pass)",
                  f"{np.median(floor):.3f} ({np.mean(floor <= 0.10):.0%})", "", "REPORT",
                  {"median": float(np.median(floor)), "share_at_or_below_0.10": float(np.mean(floor <= 0.10))}),
            Check("U1f", f"  floor: oracle saw true coefficients; sqrt(2/P) = {math.sqrt(2 / plan.u1_players):.3f}",
                  f"W {np.median(ow):.3f}, Sigma_u {np.median(os_):.3f}", "",
                  "REPORT", {"W_rel": ow, "Sigma_rel": os_})]


def check_u2(plan: Plan, tr: Tracker) -> list[Check]:
    world = sim.related_world()
    rng = np.random.default_rng([plan.seed, 2])
    ratios, runs, oracle_levels = [], [], []
    for _ in range(plan.u2_reps):
        cv, pop = _run(world, plan.u2_players, plan, rng, tr, metrics=False)
        runs.append(cv)
        ratios.append(cv.tau2.sum(axis=-1) / (world.tau ** 2).sum())
        Xt, yt = pop.X[:, plan.hits - plan.test:], pop.y[:, plan.hits - plan.test:]
        oracle_levels.append(np.sqrt(np.mean((np.einsum("ptd,d->pt", Xt, world.W[:, 0]) - yt) ** 2, axis=-1)))
    bias = float(np.mean(np.concatenate(ratios)) - 1.0)
    cv = _pooled_curves(runs)
    w_fit = curves.worth(cv, np.random.default_rng([plan.seed, 22]), plan.bootstraps)
    level = float(np.median(np.concatenate(oracle_levels)))
    n_or, how_or = curves.crossing(cv.median("own"), cv.grid, level)
    return [Check("U2", f"P = {plan.u2_players}: bias of fitted Sigma_u (trace, {plan.u2_reps} pops)",
                  f"{bias:+.1%}", "", "REPORT", {"trace_ratio_mean": bias + 1.0}),
            Check("U2w", "  worth N hits: fitted prior at P = 10 / true prior",
                  f"{w_fit.n:.1f} / {n_or:.1f} hits", "", "REPORT",
                  {"fitted": w_fit.__dict__, "true_prior": {"n": n_or, "how": how_or, "level": level}})]


def check_u3(plan: Plan, tr: Tracker) -> list[Check]:
    world = sim.body_world(0.5, seed=plan.seed + 3)
    rng = np.random.default_rng([plan.seed, 3])
    cv = _pooled_curves([_run(world, plan.u3_players, plan, rng, tr, metrics=True)[0] for _ in range(plan.u3_reps)])
    cov = np.nanmean(cv.coverage, axis=0)
    ok = bool(np.all((cov >= 0.75) & (cov <= 0.85)))
    shown = ", ".join(f"{c:.3f}" for c in cov)
    margin = " (marginal)" if ok and (cov.min() < 0.76 or cov.max() > 0.84) else ""
    return [Check("U3", f"P = {plan.u3_players}: 80% predictive interval coverage, every n",
                  f"{cov.min():.3f} to {cov.max():.3f}{margin}", "0.75 to 0.85", "PASS" if ok else "FAIL",
                  {"coverage_by_n": cov.tolist(), "grid": list(cv.grid), "shown": shown})]


def check_u4(plan: Plan, tr: Tracker) -> tuple[list[Check], curves.Curves]:
    rng = np.random.default_rng([plan.seed, 4])
    un = _pooled_curves([_run(sim.unrelated_world(), plan.u4_players, plan, rng, tr, metrics=False)[0]
                         for _ in range(plan.u4_reps)])
    rel = _pooled_curves([_run(sim.related_world(), plan.u4_players, plan, rng, tr, metrics=False)[0]
                          for _ in range(plan.u4_reps)])
    ratio = _ratio_by_n(un)
    finite = ratio[np.isfinite(ratio)]
    worst = float(finite.max())
    margin = " (marginal, > 1)" if 1.0 < worst <= 1.02 else ""
    t_un, t_rel = float(np.mean(un.tau2.sum(-1))), float(np.mean(rel.tau2.sum(-1)))
    return [Check("U4", "unrelated: median error ratio prior+own / own, worst n",
                  f"{worst:.3f}{margin}", "<= 1.02", "PASS" if worst <= 1.02 else "FAIL",
                  {"ratio_by_n": ratio.tolist(), "grid": list(un.grid)}),
            Check("U4s", "  safety: fitted trace Sigma_u, unrelated / related",
                  f"{t_un:.3f} / {t_rel:.3f}", "", "REPORT", {"true": [float((sim.unrelated_world().tau ** 2).sum()),
                                                                     float((sim.related_world().tau ** 2).sum())]}),
            Check("A1", "  own ridge penalty at the grid's low / high end (C1, C2)",
                  f"{rel.alpha_edge['low']:.0%} / {rel.alpha_edge['high']:.0%}; "
                  f"{un.alpha_edge['low']:.0%} / {un.alpha_edge['high']:.0%}", "", "REPORT",
                  {"related": rel.alpha_edge, "unrelated": un.alpha_edge,
                   "note": "the repo's Ridge picks its penalty from model.learners.Ridge.ALPHAS times n"}),
            Check("C0", "learning curves below: n (own hits) =", " ".join(str(g) for g in rel.grid), "", "REPORT"),
            *curve_rows("C1", "related", rel), *curve_rows("C2", "unrelated", un)], un


def curve_rows(cid: str, name: str, cv: curves.Curves) -> list[Check]:
    """The four learning curves (median test error over held-out players) at every n, one row per learner."""
    rows = []
    for arm in curves.ARMS:
        med = cv.median(arm)
        value = " ".join("-" if not math.isfinite(v) else f"{v:.2f}" for v in med)
        rows.append(Check(cid, f"  {name}: {arm} median test error at each n",
                          value, "", "REPORT", {"median": med.tolist(), "grid": list(cv.grid)}))
    return rows


def check_u5(plan: Plan, tr: Tracker) -> list[Check]:
    rng = np.random.default_rng([plan.seed, 5])
    P, n = plan.u5_players, plan.u5_hits
    worst, cases = 0.0, {}
    for name, tau in (("interior", 0.7), ("boundary", 0.0)):
        theta = 1.3 + tau * rng.normal(size=P)
        Y = theta[:, None] + 0.9 * rng.normal(size=(P, n))
        ref = model.oneway_ml(Y)
        st = model.Stats(n=np.full(P, float(n)), A=np.full((P, 1, 1), float(n)), b=Y.sum(1)[:, None],
                         c=(Y ** 2).sum(1))
        f = model.fit(st, shared_noise=True, accelerate=True, tol=0.0, max_steps=20000)
        tr.add(f.max_decrease)
        diff = {"w": abs(float(f.W[0, 0]) - ref["w"]), "tau2": abs(float(f.tau2[0]) - ref["tau2"]),
                "s2": abs(float(f.noise2[0]) - ref["s2"]), "loglik": abs(float(f.loglik) - ref["loglik"])}
        cases[name] = {"diff": diff, "closed_form": ref}
        if name == "interior":
            worst = max(diff.values())
    b = cases["boundary"]["diff"]
    return [Check("U5", "balanced scalar: EM vs closed-form ML (w exact by ECME)", f"{worst:.1e}",
                  "<= 1e-6", "PASS" if worst <= 1e-6 else "FAIL", cases),
            Check("U5b", "  boundary (no true spread): tau2 / loglik gaps",
                  f"{b['tau2']:.1e} / {b['loglik']:.1e}", "", "REPORT")]


def check_u6(plan: Plan, tr: Tracker) -> list[Check]:
    kw = dict(reps=plan.u6_reps, players=(6,), hits=(60,), targets=(0.5,), path=(0.5, 1.0, 1.25), cal_players=60)
    a = sim.anchor()
    tables = [power.build(a, seed=seed, **kw) for seed in (plan.seed, plan.seed, plan.seed + 1)]
    for tb in tables:  # every fold fit behind the table: studies x players x 2 outcomes
        tr.add(tb.max_decrease, sum(c.reps * c.players * 2 for c in tb.cells))
    t1, t2, t3 = (power.to_json(tb) for tb in tables)
    same, differs = t1 == t2, t1["calibration"] != t3["calibration"]
    return [Check("U6", "power table rebuilt from its seed (by construction)", f"{same}",
                  "True", "PASS" if same and differs else "FAIL",
                  {"another_seed_differs": differs, "note": "seeded code: passes by construction unless some "
                   "hidden state leaks in; a reduced table (one cell, 4 studies) to keep validate short"})]


S1_STEPS = 20000  # the long fits S1 compares the study's fold fits with
S1_H = (0.0, 0.3, 1.0)  # players alike (h 0, where EM creeps towards a zero spread), close, and differing


def check_s1(plan: Plan, tr: Tracker) -> list[Check]:
    """S1: the study's fold fits (study.fold_priors, run until a chunk moves the prior by less than FOLD_TOL)
    against fits run S1_STEPS steps each, on one MOCK study per world. The sd gap is signed: above 0 means the
    study's prior is wider than the long fit's (it gives less away)."""
    out = []
    for i, h in enumerate(S1_H):
        rng = np.random.default_rng([plan.seed, 11, i])
        d = sim.draw_study(power.world_at(h, sim.anchor()), 1, 10, 100, rng)
        sums = study.sums_of_stack(d.X, d.Y)
        fast = study.fold_priors(sums)
        slow = study.fold_priors(sums, tol=0.0, chunk=2000, max_steps=S1_STEPS)
        for f in (fast, slow):
            tr.add(f.max_decrease, 10 * 2)
        sd = np.sqrt(np.diagonal(slow.S0, axis1=-2, axis2=-1))
        gap = float(np.max(np.abs(fast.m0 - slow.m0) / sd))
        rel = np.sqrt(np.diagonal(fast.S0, axis1=-2, axis2=-1)) / sd - 1.0
        lo, hi = float(rel.min()), float(rel.max())
        out.append(Check("S1", f"study prior, h {h:g}: fold fits vs {S1_STEPS} steps (P 10, n 100)",
                         f"m {gap:.1e}; sd {lo:+.3f} to {hi:+.3f}", "", "REPORT",
                         {"h": h, "max_mean_gap_in_prior_sds": gap, "relative_sd_gap_min": lo,
                          "relative_sd_gap_max": hi, "fold_steps": fast.steps, "unconverged": fast.unconverged}))
    return out


MOCK_SIZES = (0.94, 1.00, 1.07)  # the three mock players' builds, times simulate.REF_BONES


def mock_players(seed: int) -> list[fit.Input]:
    """Three made-up players from model.synthetic.session with different planted launch rules and builds."""
    specs = (("mock-a", dict(roll=1.0, height=1.0, hand_foot=1.0, turn=1.0), MOCK_SIZES[0]),
             ("mock-b", dict(roll=1.5, height=0.5, hand_foot=0.7, turn=1.5), MOCK_SIZES[1]),
             ("mock-c", dict(roll=0.6, height=1.5, hand_foot=1.4, turn=0.5), MOCK_SIZES[2]))
    out = []
    for i, (name, rules, size) in enumerate(specs):
        table = sim.mock_table(seed + i, name, **rules)
        ds = dataset(table, FEATURES, FIX_OUTCOMES)
        swings = list(sim.mock_swings(table, size=size, seed=seed + i).values())
        bm = body.body_metrics(name, swings, {"hand": "right", "mock": True})
        out.append(fit.Input(name, ds.X, ds.Y, [str(r.get("block")) for r in ds.rows], bm, True))
    return out


def check_u7(plan: Plan, tr: Tracker) -> list[Check]:
    players = mock_players(plan.seed)
    res = fit.run(players, seed=plan.seed)
    for cv in res.curves.values():
        tr.add(cv.max_decrease, len(players))
    if res.study and "fold_fits" in res.study:  # the study's own leave-one-player-out fits
        tr.add(res.study["fold_max_decrease"], res.study["fold_fits"])
    finite = all(np.isfinite(cv.median(a)[1:]).all() for cv in res.curves.values() for a in curves.ARMS)
    ok = finite and res.label == "MOCK" and res.study is not None and "r" in res.study
    sizes = {p.name: round(p.metrics.value["arm_m"], 3) for p in players}
    planted = [MOCK_SIZES[i] * (sim.REF_BONES["upper_arm"] + sim.REF_BONES["forearm"]) for i in range(len(players))]
    gap = max(abs(p.metrics.value["arm_m"] - t) for p, t in zip(players, planted))
    sd = max(p.metrics.sd["arm_m"] for p in players)
    return [Check("U7", "whole pipeline on three mock players (planted rules)",
                  f"ran; {res.claim}" if finite else "curves not finite", "runs", "PASS" if ok else "FAIL",
                  {"arm_m": sizes, "study": res.study, "label": res.label}),
            Check("B1", "  body metrics: arm length from mock swings vs planted",
                  f"worst gap {gap * 1000:.1f} mm (sd {sd * 1000:.1f} mm)", "", "REPORT",
                  {"measured": sizes, "planted": planted})]


def _choosers_on_table(table: Any, rng: np.random.Generator, draws: int,
                       kind: Callable[[Any], str | None] = lambda b: str(b)) -> dict[str, int]:
    """Both choosers on one hit table, with linear models (the repo's Ridge) on its hits: for each fault block
    with five hits, `draws` random baselines. Counts: choices made, agreements, and how often each names the
    fault (picks one of that fault's fixes)."""
    cands = fixdir.candidates(FEATURES)
    ds = dataset(table, FEATURES, FIX_OUTCOMES)
    lo, hi = np.percentile(ds.X, OWN_RANGE_PCT, axis=0)
    normal = [i for i, r in enumerate(ds.rows) if fixdir.is_normal_block(r.get("block"))]
    target = ds.Y[normal].mean(axis=0) if normal else ds.Y.mean(axis=0)  # (wall_y, wall_x): the usual ball
    models, slopes, vars_ = {}, [], []
    for o, name in enumerate(FIX_OUTCOMES):
        fr = own.repo_ridge(ds.X, ds.Y[:, o])
        cov = own.bayes_cov(fr, ds.X)
        lin = fixdir.LinearLatent(fr.mu, fr.sd, 0.0, 1.0, np.concatenate([[fr.intercept], fr.coef]), cov)
        models[name] = lin
        s, v = lin.slopes()
        slopes.append(s)
        vars_.append(v)
    stored = fixdir.as_stored(models, FEATURES, {c: (float(a), float(b)) for c, a, b in zip(FEATURES, lo, hi)})
    out = {"choices": 0, "agree": 0, "search_named": 0, "standin_named": 0}
    for fault in fixdir.FAULT_CONDITIONS:
        idx = [i for i, r in enumerate(ds.rows) if kind(r.get("block")) == fault]
        if len(idx) < fixdir.BASELINE_BALLS:
            continue
        for _ in range(draws):
            pick = rng.choice(idx, size=fixdir.BASELINE_BALLS, replace=False)
            repo = fixdir.choose_on_table(stored, table, [ds.rows[i] for i in pick],
                                          target=(float(target[1]), float(target[0])))
            prep = fixdir.prepare(cands, ds.X[pick], ds.Y[pick] - target, lo, hi)
            k, _ = fixdir.choose(prep, np.array(slopes), np.array(vars_))
            mine = None if int(k) < 0 else cands.names[int(k)]
            out["choices"] += 1
            out["agree"] += int(mine == repo)
            out["search_named"] += int(repo is not None and repo in fixdir.FAULT_FIXES[fault])
            out["standin_named"] += int(mine is not None and mine in fixdir.FAULT_FIXES[fault])
    return out


def chooser_agreement(plan: Plan) -> Check:
    """F1: the stand-in chooser against the repo's own model.fix.search on mock tables and linear models."""
    rng = np.random.default_rng([plan.seed, 6])
    agree, total = 0, 0
    for t in range(plan.chooser_tables):
        got = _choosers_on_table(sim.mock_table(plan.seed + 50 + t, f"mock-f{t}"), rng, plan.chooser_draws)
        agree, total = agree + got["agree"], total + got["choices"]
    return Check("F1", "fix chooser: stand-in agrees with model.fix.search",
                 f"{agree} of {total}", "", "REPORT",
                 {"note": "the power simulation uses the stand-in; validate --real and fit use the stand-in too"})


REAL_CHOOSER_DRAWS = 3  # baselines per fault block per table in the real-path chooser row


def search_agreement(players: list[fit.Input], log: Callable[[str], None] = print) -> Check:
    """F2 (real path, REPORT): on the players' own hit tables, how often model.fix.search and the stand-in name
    the fault, and how often they agree. The study's R keeps the stand-in (pre-registered: the power table used
    it); this row shows what the repo's own chooser would have said on the same hits."""
    rng = np.random.default_rng(fit.SEED)
    tot = {"choices": 0, "agree": 0, "search_named": 0, "standin_named": 0}
    tables = [t for p in players for t in p.tables]
    for t in tables:
        try:
            got = _choosers_on_table(t, rng, REAL_CHOOSER_DRAWS, kind=fit.kind_of)
        except Exception as exc:  # a table the repo's own code can't model: say so, never stop the run
            log(f"F2: a table was skipped: {exc}")
            continue
        tot = {k: tot[k] + got[k] for k in tot}
    what = "chooser: search / stand-in name the fault; agree"
    if not tot["choices"]:
        return Check("F2", what, "no fault blocks in hit tables", "", "REPORT", {**tot, "tables": len(tables)})
    return Check("F2", what, f"{tot['search_named']} / {tot['standin_named']} of {tot['choices']}; agree "
                 f"{tot['agree']}", "", "REPORT", {**tot, "tables": len(tables), "draws": REAL_CHOOSER_DRAWS})


def check_u9(plan: Plan, tr: Tracker, un_cv: curves.Curves) -> list[Check]:
    rng = np.random.default_rng([plan.seed, 9])
    out = []
    for share in plan.u9_shares:
        world = sim.body_world(share, seed=plan.seed + 9)
        cv = _pooled_curves([_run(world, plan.u9_players, plan, rng, tr, metrics=True)[0]
                             for _ in range(plan.u9_reps)])
        w = curves.worth(cv, np.random.default_rng([plan.seed, 90]), plan.bootstraps)
        text = w.text()  # "> 80" means the own curve never came down to the prior's level in the grid
        if share == plan.u9_verdict:
            margin = " (marginal)" if math.isfinite(w.n) and 30.0 <= w.n < 33.0 else ""
            out.append(Check("U9a", f"metrics drive {share:.0%} of spread, P = {plan.u9_players}: prior worth",
                             text + margin, ">= 30 hits", "PASS" if w.n >= 30 else "FAIL", w.__dict__))
        elif share >= 1.0:
            out.append(Check("U9r", "  100%, set after 0.8 missed: Sigma_u = 0, by construction", text, "",
                             "REPORT", {**w.__dict__, "note": "chosen after the 0.8 world missed the bar; the planted "
                                        "Sigma_u is 0 here, so the own curve cannot reach the prior's level"}))
        else:
            out.append(Check("U9r", f"  metrics drive {share:.0%} of spread: prior worth", text, "", "REPORT",
                             w.__dict__))
    world = _noise_world(sim.unrelated_world())
    runs, shrunk, plain = [], [], []
    for _ in range(plan.u9_reps):
        cv, pop = _run(world, plan.u9_players, plan, rng, tr, metrics=True)
        runs.append(cv)
        zs = body.ZScaler.fit(pop.Z[:, 1:])
        st = sim.stats_of(pop, plan.hits - plan.test)
        for flag, store in ((True, shrunk), (False, plain)):
            f = model.fit(st, zs.z(pop.Z[:, 1:]), shrink=flag, accelerate=True, tol=1e-8, max_steps=2000)
            tr.add(f.max_decrease)
            store.append(float(np.linalg.norm(f.W[:, 1:])))
    cv = _pooled_curves(runs)
    ratio = _ratio_by_n(cv)
    worst = float(np.nanmax(ratio))
    s, p = float(np.mean(shrunk)), float(np.mean(plain))
    ok = worst <= 1.02 and s < p
    margin = " (marginal)" if 1.0 < worst <= 1.02 else ""
    out.append(Check("U9b", "noise metrics: |W body| shrunk / plain; U4 worst ratio",
                     f"{s:.3f} / {p:.3f}; {worst:.3f}{margin}", "shrinks; <= 1.02", "PASS" if ok else "FAIL",
                     {"ratio_by_n": ratio.tolist(), "grid": list(cv.grid), "W_body_norm_shrunk": shrunk,
                      "W_body_norm_plain": plain}))
    return out


def synthetic_checks(plan: Plan, log: Callable[[str], None] = print) -> list[Check]:
    tr = Tracker()
    checks: list[Check] = []
    steps: list[tuple[str, Callable[[], list[Check]]]] = [
        ("U1", lambda: check_u1(plan, tr)), ("U2", lambda: check_u2(plan, tr)), ("U3", lambda: check_u3(plan, tr))]
    for name, fn in steps:
        t0 = time.perf_counter()
        checks += fn()
        log(f"  {name} done in {time.perf_counter() - t0:.0f} s")
    t0 = time.perf_counter()
    u4, un_cv = check_u4(plan, tr)
    checks += u4
    log(f"  U4 done in {time.perf_counter() - t0:.0f} s")
    for name, fn in (("U5", lambda: check_u5(plan, tr)), ("U6", lambda: check_u6(plan, tr)),
                     ("S1", lambda: check_s1(plan, tr)),
                     ("U7", lambda: check_u7(plan, tr)), ("F1", lambda: [chooser_agreement(plan)]),
                     ("U9", lambda: check_u9(plan, tr, un_cv))):
        t0 = time.perf_counter()
        checks += fn()
        log(f"  {name} done in {time.perf_counter() - t0:.0f} s")
    checks.append(Check("U8", f"EM log-likelihood never drops ({tr.fits} fits this run)",
                        f"largest drop {tr.worst:.1e}", "<= 1e-9", "PASS" if tr.worst <= 1e-9 else "FAIL",
                        {"fits": tr.fits}))
    order = {c: i for i, c in enumerate(["U1", "U1f", "U1s", "U1c", "U2", "U2w", "U3", "U4", "U4s", "U5", "U5b", "U6",
                                         "U7", "B1", "U8", "U9a", "U9r", "U9b", "A1", "C0", "C1", "C2", "F1", "S1"])}
    return sorted(checks, key=lambda c: order.get(c.id, 99))


def real_checks(spec: dict[str, list[str]] | None, log: Callable[[str], None] = print) -> tuple[list[Check], int,
                                                                                                 dict[str, Any]]:
    """The real-data run. Exit 0 GO, 1 NO-GO, 3 NOT RUN, 4 inconclusive."""
    m = fit.MIN_PLAYERS_FOR_CLAIM
    what = "claim: does the prior make a new player cheaper (R)"
    bar = "rule 7 Dec"
    command = "python -m population.validate --real --players p1:SESSION p2:SESSION ... --json"

    def counted(u: int, P: int, h: int) -> str:  # every R1 row: usable of loaded players, and the hits in R
        return f"{u} usable of {P} loaded, {h} hits"

    try:
        spec = spec if spec is not None else pio.discover()
        players = fit.load(spec) if spec else []
    except (pio.PopulationIOError, body.BodyError) as exc:
        msg = f"NOT RUN: {exc}. 0 of {m} usable players needed for a claim were compared, so nothing passed."
        return [Check("R1", what, counted(0, 0, 0), bar, "NOT RUN", {"message": msg})], 3, {}
    use = fit.usable_of(players)
    u, hits_r, hits = len(use), sum(len(p.Y) for p in use), sum(len(p.Y) for p in players)
    if len(players) < 2:
        msg = (f"NOT RUN: {u} of {m} usable players needed for a claim ({len(players)} loaded, {hits} hits): "
               + ("one player, no claim" if players else "no session with a hit table exists yet")
               + f". The pipeline needs two players to run at all. Once more players exist, run: {command}")
        return [Check("R1", what, counted(u, len(players), hits_r), bar, "NOT RUN",
                      {"message": msg, "players": [p.name for p in players]})], 3, {}
    try:
        res = fit.run(players)
    except (fit.FitError, curves.CurvesError, study.StudyError, ValueError) as exc:
        msg = f"NOT RUN: the pipeline stopped: {exc}. Nothing was compared."
        return [Check("R1", what, counted(u, len(players), hits_r), bar, "NOT RUN", {"message": msg})], 3, {}
    for line in fit.summary_lines(res):
        log(line)
    payload = fit.to_json(res)
    rows = [Check("R1", what, counted(u, len(players), hits_r), bar, "NOT RUN")]
    if res.status == "NOT RUN":
        rows[0].details["message"] = (f"NOT RUN: {res.claim}: the pipeline ran end to end on {len(players)} loaded "
                                      f"players ({hits} hits); {u} of {m} usable players needed for a claim.")
        code = 3
    else:
        s = res.study or {}
        rows[0] = Check("R1", what, f"R {s['r']:.2f} ({s['lo']:.2f}-{s['hi']:.2f}), {u} of {len(players)} usable",
                        bar, res.status, {"message": f"{res.claim} ({res.label}; {u} usable of {len(players)} "
                                                     f"loaded players, {hits_r} hits in R; fix chooser: "
                                                     f"{fit.FIX_CHOOSER})"})
        code = fit.exit_code(res.status)
    rows.append(search_agreement(players, log))
    payload["fix_chooser"] = fit.FIX_CHOOSER
    payload["search_agreement"] = rows[-1].details
    return rows, code, payload


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the population package's pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK simulations (U1 to U9)")
    mode.add_argument("--real", action="store_true", help="the pipeline on real players")
    ap.add_argument("--seed-set", type=int, default=0,
                    help="--synthetic: 0 is the pre-registered seeds; 1 and up re-run every check on fresh seeds")
    ap.add_argument("--players", nargs="+", default=None, metavar="PLAYER:SESSION[,SESSION]",
                    help="--real: the players (default: every player in data/processed/sessions)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table here (default folder {pio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    payload: dict[str, Any] = {}
    if args.synthetic:
        plan = seed_set(args.seed_set)
        checks = synthetic_checks(plan, log=_progress)
        code = 1 if any(c.result == "FAIL" for c in checks) else 0
        label: str | None = LABEL
        head = f"every number is MOCK; seed set {args.seed_set}" + (" (pre-registered)" if args.seed_set == 0
                                                                    else " (a re-run on fresh seeds)")
    else:
        try:
            spec = pio.parse_players(args.players) if args.players else None
        except pio.PopulationIOError as exc:
            print(f"population validate --real: {exc}")
            return 3
        checks, code, payload = real_checks(spec, log=_progress)
        label = payload.get("label")
        head = "no claim was possible: nothing is a result" if code == 3 else f"outputs {label}"
    runtime = time.perf_counter() - started
    print(f"population validate --{'synthetic' if args.synthetic else 'real'}: {head}; report only")
    if args.synthetic:
        pl, w = seed_set(args.seed_set), sim.related_world()
        print("\n".join(textwrap.wrap(
            f"plan: seed {pl.seed}; {pl.hits} hits per simulated player, the last {pl.test} are test hits; n = "
            f"{' '.join(str(g) for g in pl.grid)}; {pl.bootstraps} bootstraps; U1 {pl.u1_reps} x P {pl.u1_players} "
            f"with {pl.u1_hits} hits; U2 {pl.u2_reps} x P {pl.u2_players}; U3 {pl.u3_reps} x P {pl.u3_players}; "
            f"U4 {pl.u4_reps} x P {pl.u4_players}; U5 P {pl.u5_players} with {pl.u5_hits} hits; "
            f"U9 {pl.u9_reps} x P {pl.u9_players}; F1 {pl.chooser_tables} tables x 4 faults x {pl.chooser_draws} "
            f"baselines; players (simulate.World, ASSUMED): {w.W.shape[0] - 1} features and a 1, between-player sd "
            f"{w.tau[0]:.2f} on each coefficient, one hit's noise sd {w.noise:.2f}, log-noise sd {w.noise_log_sd:.2f} "
            f"between players", 118)))
    print(f"{'id':<4} {'what':<58} {'value':>32}  {'bar':>12}  result")
    for c in checks:
        print(c.line())
    if args.real:
        for c in checks:
            if c.details.get("message"):
                print("\n".join(textwrap.wrap(c.details["message"], 118)))
    counts = {k: sum(c.result == k for c in checks) for k in ("PASS", "FAIL", "REPORT", "NOT RUN")}
    print(f"{counts['PASS']} PASS, {counts['FAIL']} FAIL, {counts['REPORT']} REPORT"
          + (f", {counts['NOT RUN']} NOT RUN" if counts["NOT RUN"] else "") + f" in {runtime:.0f} s; exit {code}")
    if args.json is not None:
        report = {"label": label, "report_only": True, "mode": "synthetic" if args.synthetic else "real",
                  "exit_code": code, "runtime_s": round(runtime, 1),
                  "plan": seed_set(args.seed_set).__dict__ if args.synthetic else None,
                  "checks": [{"id": c.id, "what": c.what.strip(), "value": c.value, "bar": c.bar, "result": c.result,
                              "label": label, "details": c.details} for c in checks], "pipeline": payload}
        name = f"validate-synthetic-set{args.seed_set}.json" if args.synthetic else "validate-real.json"
        path = pio.write_report(report, pio.DEFAULT_OUT / name if args.json == "" else args.json)
        print(f"wrote {path}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
