"""Check causal's pass bars C1 to C8 on MOCK sessions, or run the pre-registered court test. Owner: aryan.

    python -m causal.validate --synthetic [--seed-set K] [--json [PATH]]
    python -m causal.validate --real [--session NAME ...] [--plan plan.json] [--json [PATH]]

One line per check: id, what it checks, the value measured, the bar, and PASS, FAIL, REPORT or NOT RUN. Exits 1
if any check fails. --real exits 3 when the court test could not give a verdict (no data session, or too few
usable block instances, or a block named in no plan): it never exits 0 after comparing nothing. Everything
--synthetic prints is MOCK and report only. Seed set 0 is the pre-registered run and set 1 re-runs every
simulation on fresh seeds. Plan fields and rows marked "added after review" came after the first results were
seen; they add rows and never change a bar. docs/frontier/CAUSAL.md copies the numbers this prints.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as st

from causal import analysis as an
from causal import calib
from causal import io as cio
from causal import report as crep
from causal import sim
from causal import stats as cs
from causal.core import PRIMARY_OUTCOME, REPORT_ONLY, REPORT_ONLY_LINE, UNKNOWN, CausalError
from causal.plan import INSTRUCTIONS
from model.data import OUTCOMES

LABEL = "MOCK"
CONF_X, CONF_Y = "forearm_roll_deg", PRIMARY_OUTCOME  # the planted confounded pair (sim.World defaults)
CAUSAL = {"planted_bias": 0.0, "noise_sd": 0.0}  # "the model's world is causal": no mishit, no feature noise
MIN_REAL_INSTANCES = an.MIN_VERDICT_INSTANCES  # --real gives a verdict only with this many scored blocks (16 planned)
MIN_REAL_BLOCK_HITS = 5  # an instructed block with fewer usable hits is not scored on court data


@dataclass(frozen=True)
class Plan:
    """How much simulation each check gets. PLAN is the pre-registered one; tests use a small one."""

    seed0: int = 0  # every run's seed is seed0 + a check's own offset + the run's number
    c1_runs: int = 200  # confounded world (planted within bias +100%)
    c2_runs: int = 400  # causal world: the test that within = between
    c3_runs: int = 80  # sessions per world for the calibration slope (pairs of them give 16 blocks)
    c3_null_runs: int = 60  # the swing does nothing to the ball: the size of the refitted permutation test
    c3_range_runs: int = 30  # causal sessions whose stated ranges are computed (one GP fit per block)
    c3_extra_runs: int = 40  # sensitivity worlds: instructions at half strength; planted within bias +50%
    c3_null16_runs: int = 120  # added after review: more null sessions, pooled in pairs (the court test's 16 blocks)
    deals: int = 199  # re-deals per refitted permutation p (smallest p 1 in 200)
    c4_runs: int = 200  # weak instructions
    c4_sizes: tuple[float, ...] = (0.0, 0.1, 0.2)  # planted shift of the weak target, in its true spreads
    c4_more_sets: int = 20  # added after review: C4 again on this many further sets of c4_runs sessions
    c4_more_draws: int = 20  # bootstrap draws there: the gate uses no bootstrap, so this only saves time
    c4_strong_runs: int = 50  # default-world sessions for the share of strong instructed blocks (C4s)
    c5_runs: int = 400  # instructions that do nothing, drift of half a block-noise sd
    c6_runs: int = 200  # known feature noise
    c6_noise: float = 0.5  # feature noise sd in the feature's true spreads (reliability 0.8)
    c6_noise_big: float = 1.0  # a REPORT row at reliability 0.5
    c8_runs: int = 200
    fix_runs: int = 20  # sessions per world for the per-fix verdicts (one full analysis each)
    c8_draws: int = 1000  # bootstrap draws per interval
    c7_deals: int = 199


PLAN = Plan()


def seed_set(k: int, plan: Plan = PLAN) -> Plan:
    """The plan with fresh simulation seeds: set 0 is the pre-registered run, set 1 and up re-run every check on
    other draws, to show which results hold and which were one draw's luck."""
    if k < 0:
        raise CausalError("--seed-set must be 0 or more")
    return replace(plan, seed0=1_000_000 * k)


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    result: str  # PASS, FAIL, REPORT or NOT RUN
    details: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return f"{self.id:<5} {self.what:<74} {self.value:>24}  {self.bar:>14}  {self.result}"


def _pct(x: float) -> str:
    return f"{100.0 * x:.1f}%"


def _rel(est: np.ndarray, truth: float) -> np.ndarray:
    return np.asarray(est, float) / truth - 1.0


def _ci(k: int, n: int) -> str:
    """The exact (Clopper-Pearson) 95% interval of a rate of k in n, so a REPORT rate shows how little n can tell."""
    ci = st.binomtest(int(k), int(n)).proportion_ci(0.95)
    return f"{100.0 * ci.low:.1f} to {100.0 * ci.high:.1f}%"


@lru_cache(maxsize=2)
def _synthetic_table(seed: int) -> Any:
    """model.synthetic.session(seed), made once per run: C1m and C7 read it and neither changes it."""
    return cio.synthetic_table(seed)


def _seeds(plan: Plan, offset: int, n: int) -> range:
    return range(plan.seed0 + offset, plan.seed0 + offset + n)


# ---- C1: instruments against the within slope under planted confounding ---------------------------------------

def run_c1(plan: Plan) -> list[Check]:
    w = sim.world()
    tr = sim.truth(w)
    b = tr.slopes[CONF_Y][CONF_X]
    est: dict[str, list[float]] = {"2sls": [], "liml": [], "jive": []}
    within, covered, disagree, missing, spread = [], 0, 0, 0, []
    targets: tuple[str, ...] = ()
    for seed in _seeds(plan, 10_000, plan.c1_runs):
        hits, _ = sim.simulate(w, seed)
        stage = an.first_stage(hits)
        ins = an.instruments(hits, CONF_Y, stage)
        row = ins["features"].get(CONF_X, {})
        fit = cs.within_fit(hits.X, hits.y(CONF_Y), hits.block, hits.n_blocks)
        within.append(float(fit.coef[hits.features.index(CONF_X)]))
        spread.append(float(cs.within_sd(hits.y(CONF_Y), hits.block, hits.n_blocks)[0]))
        if not ins["available"] or row.get("liml") is None:
            missing += 1
            continue
        targets = tuple(f for f in ins["features"] if ins["features"][f].get("liml") is not None)
        for k in est:
            est[k].append(row[k]["estimate"])
        covered += row["liml"]["low"] <= b <= row["liml"]["high"]
        disagree += bool(row["estimators_disagree"])
    n_ok = len(est["liml"])
    med = {k: float(np.median(_rel(v, b))) if v else float("nan") for k, v in est.items()}
    w_err = float(np.median(_rel(within, b)))
    ok_iv = n_ok > 0 and abs(med["liml"]) <= 0.25
    ok_w = abs(w_err - w.planted_bias) <= 0.25 * w.planted_bias
    plim = float(sim.iv_plim(w, CONF_Y, targets)[targets.index(CONF_X)]) if CONF_X in targets else float("nan")
    out = [Check("C1", f"confounded world: LIML median error from the causal slope ({n_ok} of {plan.c1_runs} runs)",
                 f"{med['liml']:+.1%} (within {w_err:+.0%})", "|e|<=25%; w~+100%",
                 "PASS" if ok_iv and ok_w else "FAIL",
                 {"causal_slope": b, "planted_bias": w.planted_bias, "liml_rel_errors_median": med["liml"],
                  "within_rel_error_median": w_err, "runs_without_estimate": missing, "label": LABEL})]
    out.append(Check("C1w", "  same runs: within slope's median error; planted +100% (true by construction)",
                     f"{w_err:+.1%}", "", "REPORT", {"within_median": float(np.median(within))}))
    out.append(Check("C1s", "  planted spill-over breaks exclusion: IV limit's error, from the planted truth",
                     f"{plim / b - 1.0:+.1%}", "", "REPORT", {"iv_plim": plim, "targets": list(targets)}))
    out.append(Check("C1e", "  same runs: 2SLS and JIVE median errors", f"{med['2sls']:+.1%} / {med['jive']:+.1%}", "",
                     "REPORT", {"median_rel_error": med}))
    out.append(Check("C1c", "  same runs: LIML 80% interval holds the causal slope; estimators disagree",
                     f"{_pct(covered / max(n_ok, 1))}; {disagree} of {n_ok}", "", "REPORT"))
    gen, _ = cio.from_table(_synthetic_table(0))
    gen_sd = float(cs.within_sd(gen.y(CONF_Y), gen.block, gen.n_blocks)[0])
    out.append(Check("C1m", f"  size check: mishit's push on {CONF_Y} (m per sd, ASSUMED); within-block sd: here, "
                            "repo generator", f"{abs(tr.mishit_y):.2f}; {np.median(spread):.2f} vs {gen_sd:.2f}", "",
                     "REPORT", {"note": "a +100% within bias on a slope this small needs a mishit that moves the wall "
                                        "a lot: the confounded world is noisier than the repo's generator"}))
    return out


# ---- C2: the test that the two slopes are equal, causal world -------------------------------------------------

def run_c2(plan: Plan) -> list[Check]:
    w = sim.world(**CAUSAL)
    rej, rej_all, n_all, diffs, ses = 0, 0, 0, [], []
    pairs = [(f, o) for f in dict.fromkeys(i.target for i in INSTRUCTIONS.values()) for o in OUTCOMES]
    for seed in _seeds(plan, 20_000, plan.c2_runs):
        hits, _ = sim.simulate(w, seed)
        for o in OUTCOMES:
            s = an.slopes(hits, o, draws=400, seed=seed)
            for f in dict.fromkeys(i.target for i in INSTRUCTIONS.values()):
                p = s["features"][f].get("p_equal")
                if p is None:
                    continue
                n_all += 1
                rej_all += p < 0.05
                if f == CONF_X and o == CONF_Y:
                    rej += p < 0.05
                    diffs.append(s["features"][f]["difference"])
                    ses.append(s["features"][f]["se"])
    rate = rej / plan.c2_runs
    se_ratio = float(np.median(ses) / np.std(diffs, ddof=1))
    return [Check("C2", f"causal world: within = between rejected at 5% ({CONF_X} -> {CONF_Y})",
                  f"{_pct(rate)} of {plan.c2_runs}", "2% to 8%", "PASS" if 0.02 <= rate <= 0.08 else "FAIL",
                  {"rejections": rej, "runs": plan.c2_runs}),
            Check("C2i", "  same runs: exact 95% interval of that rate", _ci(rej, plan.c2_runs), "", "REPORT"),
            Check("C2s", "  same runs: median stated se of between - within over its sd across runs",
                  f"{se_ratio:.2f}", "", "REPORT", {"note": "above 1 means the test's se is too big: it rejects too "
                                                            "rarely"}),
            Check("C2a", f"  same runs, all {len(pairs)} targeted feature x outcome pairs",
                  f"{_pct(rej_all / n_all)} of {n_all}", "", "REPORT")]


# ---- C3: the model's interventional calibration -------------------------------------------------------------

@dataclass
class CalRun:
    slope: float | None
    p: float
    low: float | None
    high: float | None
    pred: np.ndarray
    obs: np.ndarray
    pred_deals: np.ndarray
    obs_deals: np.ndarray
    ratio_conf: list[float]  # predicted over planted shift, blocks that target CONF_X
    covered: int = 0
    covered_balls: int = 0
    signs: int = 0
    grid_edge: tuple[str, ...] = ()
    slope_full_bias: float | None = None  # roll blocks predicted at (1 + planted bias) x their planted shift


def _cal_run(w: sim.World, seed: int, deals: int, ranges: bool = False) -> CalRun:
    hits, tr = sim.simulate(w, seed)
    ms = calib.model_shifts(hits, CONF_Y, ranges=ranges, deals=deals, seed=seed)
    g = np.zeros(len(ms.blocks), dtype=int)
    line = calib.slope_line(ms.predicted, ms.observed, g)
    p = calib.refit_p(ms.predicted, ms.observed, g, ms.predicted_deals, ms.observed_deals)
    k = OUTCOMES.index(CONF_Y)
    ratio = [float(ms.predicted[i] / tr.outcome_shift[b, k]) for i, b in enumerate(ms.blocks)
             if INSTRUCTIONS[hits.kinds[b]].target == CONF_X and tr.outcome_shift[b, k] != 0]
    run = CalRun(line["slope"], p, line["low"], line["high"], ms.predicted, ms.observed, ms.predicted_deals,
                 ms.observed_deals, ratio, signs=int((np.sign(ms.predicted) == np.sign(ms.observed)).sum()))
    full = ms.predicted.copy()
    for i, b in enumerate(ms.blocks):
        if INSTRUCTIONS[hits.kinds[b]].target == CONF_X:
            full[i] = (1.0 + w.planted_bias) * tr.outcome_shift[b, k]
    run.slope_full_bias = calib.slope_line(full, ms.observed, g)["slope"]
    if ranges:
        run.covered = int(((ms.observed >= ms.low) & (ms.observed <= ms.high)).sum())
        run.covered_balls = int(((ms.observed >= ms.low_balls) & (ms.observed <= ms.high_balls)).sum())
        run.grid_edge = ms.grid_edge
    return run


def _pooled(a: CalRun, b: CalRun) -> tuple[float | None, float, float | None]:
    """(slope, refitted p, high end of the 80% interval) for two sessions pooled, each with its own intercept."""
    pred, obs = np.concatenate([a.pred, b.pred]), np.concatenate([a.obs, b.obs])
    g = np.repeat([0, 1], [len(a.pred), len(b.pred)])
    line = calib.slope_line(pred, obs, g)
    p = calib.refit_p(pred, obs, g, np.hstack([a.pred_deals, b.pred_deals]), np.hstack([a.obs_deals, b.obs_deals]))
    return line["slope"], p, line["high"]


def run_c3(plan: Plan, log: Any) -> list[Check]:
    worlds = {"causal": sim.world(**CAUSAL), "confounded": sim.world()}
    runs: dict[str, list[CalRun]] = {}
    for i, (name, w) in enumerate(worlds.items()):
        t0 = time.perf_counter()
        runs[name] = [_cal_run(w, s, plan.deals) for s in _seeds(plan, 30_000 + 100_000 * i, plan.c3_runs)]
        log(f"  C3 {name}: {plan.c3_runs} sessions ({time.perf_counter() - t0:.0f} s)")
    null = [_cal_run(sim.world(**CAUSAL, effects=0.0), s, plan.deals)
            for s in _seeds(plan, 230_000, plan.c3_null_runs)]
    ranged = [_cal_run(worlds["causal"], s, 0, ranges=True) for s in _seeds(plan, 260_000, plan.c3_range_runs)]
    null16 = null + [_cal_run(sim.world(**CAUSAL, effects=0.0), s, plan.deals)
                     for s in _seeds(plan, 270_000, plan.c3_null16_runs)]
    out = []
    med = {}
    for name, rs in runs.items():
        slopes = np.array([r.slope for r in rs if r.slope is not None])
        med[name] = float(np.median(slopes))
    c_ok = 0.8 <= med["causal"] <= 1.2
    out.append(Check("C3", f"causal world: median slope of measured on predicted shift, {CONF_Y}, 8 blocks",
                     f"{med['causal']:.3f}", "0.8 to 1.2", "PASS" if c_ok else "FAIL",
                     {"slopes": [r.slope for r in runs["causal"]]}))
    k_ok = med["confounded"] < 0.6
    out.append(Check("C3c", "confounded world (planted within bias +100%): the same median slope",
                     f"{med['confounded']:.3f}", "< 0.6", "PASS" if k_ok else "FAIL",
                     {"slopes": [r.slope for r in runs["confounded"]]}))
    full = float(np.median([r.slope_full_bias for r in runs["confounded"] if r.slope_full_bias is not None]))
    out.append(Check("C3f", "  same sessions: slope if open and closed were predicted at 2x their planted shift",
                     f"{full:.3f}", "", "REPORT",
                     {"note": "a model carrying the whole +100% bias on the two roll blocks, the other six blocks as "
                              "fitted: the ceiling of what the < 0.6 bar can see with 8 blocks"}))
    ratio = np.concatenate([r.ratio_conf for r in runs["confounded"]])
    ratio_c = np.concatenate([r.ratio_conf for r in runs["causal"]])
    out.append(Check("C3g", "  model's predicted over planted shift, open and closed blocks: causal; confounded",
                     f"{np.median(ratio_c):.2f}; {np.median(ratio):.2f}", "", "REPORT",
                     {"note": "with confounding the model's roll slope sits between the within slope (2x) and the "
                              "causal one, because the other roll block, left in training, shows the causal slope"}))
    extra = {"half strength": sim.world(**CAUSAL, strength=0.5), "bias +50%": sim.world(planted_bias=0.5)}
    for i, (name, w) in enumerate(extra.items()):
        runs[name] = [_cal_run(w, s, plan.deals) for s in _seeds(plan, 330_000 + 100_000 * i, plan.c3_extra_runs)]
    ids = {"causal": ("C3p", "C3n"), "confounded": ("C3q", "C3m"), "half strength": ("C3h", "C3i"),
           "bias +50%": ("C3k", "C3l")}
    for name, rs in runs.items():
        p8 = float(np.mean([r.p < calib.ALPHA for r in rs]))
        pairs = [_pooled(rs[2 * i], rs[2 * i + 1]) for i in range(len(rs) // 2)]
        p16 = float(np.mean([p < calib.ALPHA for _, p, _ in pairs]))
        below8 = float(np.mean([r.high is not None and r.high < calib.NOT_SUPPORTED_BELOW for r in rs]))
        below16 = float(np.mean([h is not None and h < calib.NOT_SUPPORTED_BELOW for _, _, h in pairs]))
        slope = float(np.median([r.slope for r in rs if r.slope is not None]))
        lead = f"  {name}" + ("" if name in ("causal", "confounded") else f" (median slope {slope:.2f})")
        out.append(Check(ids[name][0], f"{lead}: power (refitted p < 0.05) at 8 blocks; 16 ({len(pairs)} pairs)",
                         f"{_pct(p8)}; {_pct(p16)}", "", "REPORT", {"median_slope": slope, "sessions": len(rs)}))
        out.append(Check(ids[name][1], f"  {name}: share 'not supported' (80% interval wholly below 0.5), 8; 16",
                         f"{_pct(below8)}; {_pct(below16)}", "", "REPORT"))
    k_null = int(sum(r.p < calib.ALPHA for r in null))
    out.append(Check("C3z", f"  swing does nothing to the ball: refitted p < 0.05 ({plan.c3_null_runs} runs, 8 blocks)",
                     f"{_pct(k_null / len(null))}", "", "REPORT"))
    out.append(Check("C3y", "  same runs: exact 95% interval of that rate", _ci(k_null, len(null)), "", "REPORT"))
    pairs16 = [_pooled(null16[2 * i], null16[2 * i + 1]) for i in range(len(null16) // 2)]
    k8 = int(sum(r.p < calib.ALPHA for r in null16))
    k16 = int(sum(p < calib.ALPHA for _, p, _ in pairs16))
    out.append(Check("C3w", f"  same world, {len(null16)} sessions: refitted p < 0.05 at 8 blocks; 16 pooled "
                            f"({len(pairs16)} pairs)", f"{_pct(k8 / len(null16))}; {_pct(k16 / len(pairs16))}", "",
                     "REPORT", {"added": "after review"}))
    out.append(Check("C3x", "  same runs: exact 95% intervals of those rates, 8; 16",
                     f"{_ci(k8, len(null16))}; {_ci(k16, len(pairs16))}", "", "REPORT"))
    ns8 = float(np.mean([r.high is not None and r.high < calib.NOT_SUPPORTED_BELOW for r in null16]))
    ns16 = float(np.mean([h is not None and h < calib.NOT_SUPPORTED_BELOW for _, _, h in pairs16]))
    out.append(Check("C3v", "  same runs: share 'not supported' (80% interval wholly below 0.5), 8; 16",
                     f"{_pct(ns8)}; {_pct(ns16)}", "", "REPORT"))
    blocks = sum(len(r.pred) for r in ranged)
    out.append(Check("C3r", f"  causal: stated 80% ranges hold measured shift; with ball noise ({blocks} blocks)",
                     f"{_pct(sum(r.covered for r in ranged) / blocks)}; "
                     f"{_pct(sum(r.covered_balls for r in ranged) / blocks)}", "", "REPORT"))
    edges = [e.split(" (", 1)[1].rstrip(")") for r in ranged for e in r.grid_edge]
    kinds = {k: edges.count(k) for k in dict.fromkeys(edges)}
    out.append(Check("C3e", "  same fits: GP settings at an end of the repo's search grid", f"{len(edges)} of {blocks}",
                     "", "REPORT", {"where": kinds}))
    for i, (k, n) in enumerate(kinds.items()):
        out.append(Check(f"C3e{i + 1}", f"    of which: {k}", f"{n}", "", "REPORT"))
    signs = sum(r.signs for r in runs["causal"]) / sum(len(r.pred) for r in runs["causal"])
    out.append(Check("C3s", "  causal: predicted and measured shifts point the same way", _pct(signs), "", "REPORT"))
    return out


# ---- C4: weak instructions ------------------------------------------------------------------------------------

def _c4_session(size: float, seed: int, draws: int = an.DRAWS) -> tuple[int, list[tuple[Any, ...]], list[str]]:
    """(weak blocks, block leaks, feature leaks) of one weak-instruction session under the report's own gate."""
    w = sim.world(weak={"open": size, "closed": size, "slow": size})
    hits, _ = sim.simulate(w, seed)
    stage = an.first_stage(hits, an.block_table(hits, draws))
    ins = an.instruments(hits, CONF_Y, stage)
    instances, leaks, feats = 0, [], []
    for r in stage:
        if r["instruction"] not in w.weak:
            continue
        instances += 1
        target = INSTRUCTIONS[r["instruction"]].target
        said = an.NOT_MOVED in r["verdict"] and r["block"] in ins["no_estimate"]
        if r["strong"] or not said or r["block"] in ins.get("instrument_blocks", []):
            leaks.append((seed, r["block"], size, r["features"][target]["spreads"], r.get("first_stage_F"),
                          r["verdict"]))
    all_weak = {i.target for k, i in INSTRUCTIONS.items() if k in w.weak} - {
        i.target for k, i in INSTRUCTIONS.items() if k not in w.weak}  # no strong block moves these
    for f in sorted(all_weak):
        row = ins["features"].get(f, {})
        if row.get("liml") is not None or an.NOT_MOVED not in str(row.get("why", "")):
            feats.append(f)
    return instances, leaks, feats


def run_c4(plan: Plan) -> list[Check]:
    leaks, feats, runs, instances = [], [], 0, 0
    for i, seed in enumerate(_seeds(plan, 40_000, plan.c4_runs)):
        size = plan.c4_sizes[i % len(plan.c4_sizes)]
        n, lk, ft = _c4_session(size, seed)
        runs += 1
        instances += n
        leaks += lk
        feats += [(seed, f, size) for f in ft]
    more_leaks = more_feats = more_blocks = failed = 0
    for j in range(plan.c4_more_sets):
        set_leaks = 0
        for i, seed in enumerate(_seeds(plan, 500_000 + 1000 * j, plan.c4_runs)):
            n, lk, ft = _c4_session(plan.c4_sizes[i % len(plan.c4_sizes)], seed, plan.c4_more_draws)
            more_blocks += n
            more_leaks += len(lk)
            more_feats += len(ft)
            set_leaks += len(lk) + len(ft)
        failed += set_leaks > 0
    strong = []
    for seed in _seeds(plan, 45_000, plan.c4_strong_runs):
        hits, _ = sim.simulate(sim.world(), seed)
        strong += [bool(r["strong"]) for r in an.first_stage(hits)]
    per = more_leaks / plan.c4_more_sets if plan.c4_more_sets else float("nan")
    out = [Check("C4", f"weak instructions (planted {', '.join(f'{s:g}' for s in plan.c4_sizes)} spreads): blocks "
                       f"given an estimate or no reason; features estimated",
                 f"{len(leaks)} of {instances}; {len(feats)}", "0, every run",
                 "PASS" if not leaks and not feats else "FAIL",
                 {"block_leaks": leaks[:20], "feature_leaks": feats[:20], "runs": runs}),
           Check("C4e", f"  same gate, {plan.c4_more_sets} more sets of {plan.c4_runs} runs: block leaks per set "
                        f"(Monte Carlo)", f"{per:.2f} ({more_leaks} of {more_blocks})", "",
                 "REPORT", {"feature_leaks": more_feats, "added": "after review",
                            "note": "Monte Carlo under the same studentised gate; it replaces a normal-tail sum "
                                    "that treated the estimated se as known and understated the leaks"}),
           Check("C4f", f"  those {plan.c4_more_sets} sets: how many would FAIL C4 (any block or feature leak)",
                 f"{failed} of {plan.c4_more_sets}", "", "REPORT"),
           Check("C4g", "  those sets: features given an estimate though no instruction moved them",
                 f"{more_feats}", "", "REPORT")]
    for seed, block, size, spreads, F, _ in leaks[:3]:
        out.append(Check("C4x", f"    leak: seed {seed}, block {block}, planted {size:g} spreads; measured, F",
                         f"{spreads:+.2f} sd; F {F:.0f}", "", "REPORT"))
    for seed, f, size in feats[:3]:
        out.append(Check("C4y", f"    leak: seed {seed}, feature {f} given an estimate, planted {size:g} spreads",
                         "-", "", "REPORT"))
    out.append(Check("C4s", "  default world: share of instructed blocks strong enough to be instruments",
                     f"{_pct(np.mean(strong))} of {len(strong)}", "", "REPORT"))
    return out


# ---- C5: drift creates no false instruction effect --------------------------------------------------------------

def run_c5(plan: Plan) -> list[Check]:
    base = sim.World()
    drift = {o: 0.5 * base.block_sd[o] for o in base.block_sd}
    w = sim.world(strength=0.0, spill=0.0, drift=drift)
    w0 = sim.world(strength=0.0, spill=0.0, drift=drift, block_sd={})
    b_rej = a_rej = a0_rej = tests = 0
    for seed in _seeds(plan, 50_000, plan.c5_runs):
        for world_, which in ((w, "both"), (w0, "a0")):
            hits, _ = sim.simulate(world_, seed)
            means, counts = cs.block_means(hits.Y, hits.block, hits.n_blocks)
            var = cs.block_vars(hits.Y, hits.block, hits.n_blocks)
            normal = hits.normal_blocks()
            C = cs.shift_contrasts(hits.times, counts, normal)
            shift, se = C @ means, cs.hit_noise_se(C, var, counts)
            nr = cs.block_noise_reading(means, counts, hits.times, normal)
            inst = hits.instructed_blocks()
            pa = np.array([[an.effect_p(shift[b, k], se[b, k]) for k in range(len(hits.outcomes))] for b in inst])
            if which == "both":
                tests += pa.size
                a_rej += int((pa < 0.05).sum())
                b_rej += int((nr.p[inst] < 0.05).sum())
            else:
                a0_rej += int((pa < 0.05).sum())
    rate = b_rej / tests
    return [Check("C5", "drift 0.5 block-noise sd, inert instructions: false effects at 5%, reading B only",
                  f"{_pct(rate)} of {tests}", "2% to 8%", "PASS" if 0.02 <= rate <= 0.08 else "FAIL",
                  {"note": "reading B is an exact t test (1 d.o.f.) when there is no drift: this checks that the "
                           "planted drift does not break it"}),
            Check("C5i", "  same tests: exact 95% interval of that rate (tests in one session are not independent)",
                  _ci(b_rej, tests), "", "REPORT"),
            Check("C5a", "  same sessions, reading A, which the first stage and per-fix verdicts use",
                  f"{_pct(a_rej / tests)}", "", "REPORT"),
            Check("C5b", "  same drift, no block noise planted: reading A", f"{_pct(a0_rej / tests)}", "", "REPORT")]


# ---- C6: noise correction -------------------------------------------------------------------------------------

def run_c6(plan: Plan) -> list[Check]:
    out = []
    for size, cid in ((plan.c6_noise, "C6"), (plan.c6_noise_big, "C6b")):
        w = sim.world(planted_bias=0.0, noise_sd=size)
        b = sim.truth(w).slopes[CONF_Y][CONF_X]
        raw, fixed = [], []
        for seed in _seeds(plan, 60_000 + int(size * 1000), plan.c6_runs):
            hits, _ = sim.simulate(w, seed)
            s = an.slopes(hits, CONF_Y, draws=50, seed=seed)["features"][CONF_X]
            raw.append(s["within"])
            fixed.append(s["within_noise_corrected"])
        e_fix, e_raw = float(np.median(_rel(fixed, b))), float(np.median(_rel(raw, b)))
        within15 = float(np.mean(np.abs(_rel(fixed, b)) <= 0.15))
        if cid == "C6":
            out.append(Check("C6", f"feature noise {size:g} spreads known: corrected within slope, median error",
                             f"{e_fix:+.1%} (raw {e_raw:+.0%})", "|e| <= 15%", "PASS" if abs(e_fix) <= 0.15 else "FAIL",
                             {"truth": b}))
            out.append(Check("C6r", "  same runs: share of single runs whose corrected slope is within 15%",
                             _pct(within15), "", "REPORT"))
        else:
            out.append(Check("C6b", f"  noise {size:g} spreads: corrected median error (raw)",
                             f"{e_fix:+.1%} ({e_raw:+.0%})", "", "REPORT"))
    return out


# ---- C7: end to end on model.synthetic.session() -----------------------------------------------------------------

def run_c7(plan: Plan) -> list[Check]:
    table = _synthetic_table(plan.seed0 % 1000)
    rep = crep.build([table], deals=plan.c7_deals, draws=500, seed=plan.seed0 % 1000)
    txt = crep.text(rep)
    heads = ["1. What each instruction did", "2. Drift across the session", "3. Two slopes", "4. Instructions as "
             "instruments", "5. Interventional calibration", "6. Per fix"]
    lines = txt.splitlines()
    present = [h for h in heads if any(ln.startswith(h) for ln in lines)]
    labelled = all("MOCK" in ln for ln in lines if any(ln.startswith(h) for h in heads))
    s = rep["sessions"][0]
    ok = (len(present) == len(heads) and labelled and rep["label"] == "MOCK" and s["labels"]["predicted"] == "MOCK"
          and "MEASURED" not in txt and rep["report_only"] is REPORT_ONLY and s["calibration"]["rules"]["available"])
    return [Check("C7", "end to end on model.synthetic.session(): six tables, all labelled MOCK, RULES flown",
                  f"{len(present)} of 6, {'MOCK' if labelled else 'UNLABELLED'}", "6 of 6, MOCK",
                  "PASS" if ok else "FAIL", {"rules_hits_flown": s["calibration"]["rules"].get("hits_flown")})]


# ---- F: per-fix verdicts against the planted truth ----------------------------------------------------------

def run_fixes(plan: Plan) -> list[Check]:
    """No spec bar: how often each per-fix verdict is given, and how often a firm one points the wrong way."""
    out = []
    for i, (name, w) in enumerate((("causal", sim.world(**CAUSAL)), ("confounded", sim.world()))):
        counts = {"supported": 0, "contradicted": 0, "not testable": 0}
        wrong = firm = 0
        for seed in _seeds(plan, 90_000 + 100_000 * i, plan.fix_runs):
            hits, tr = sim.simulate(w, seed)
            r = an.analyse(hits, deals=0, draws=200, seed=seed)
            for f in r["fixes"]:
                v = f["verdicts"]["model"]
                kind = next(k for k in counts if v.startswith(k))
                counts[kind] += 1
                ev = f.get("evidence", {}).get("model")
                if kind != "not testable" and ev is not None:
                    firm += 1
                    true = np.sign(tr.outcome_shift[hits.names.index(ev["block"]), OUTCOMES.index(ev["outcome"])])
                    agrees = np.sign(ev["predicted"]) == true
                    wrong += bool(agrees) != (kind == "supported")
        n = sum(counts.values())
        out.append(Check("F1" if name == "causal" else "F1c", f"per fix, {name}, {plan.fix_runs} sessions: supported / "
                         "contradicted / not testable", f"{counts['supported']} / {counts['contradicted']} / "
                         f"{counts['not testable']} of {n}", "", "REPORT", counts))
        out.append(Check("F2" if name == "causal" else "F2c", f"  {name}: firm verdicts against the planted direction",
                         f"{wrong} wrong of {firm}", "", "REPORT"))
    return out


# ---- C8: bootstrap interval coverage --------------------------------------------------------------------------

def run_c8(plan: Plan) -> list[Check]:
    w = sim.world()
    cover_f = cover_o = cover_ob = n_f = n_o = 0
    w_fb = sim.world(feature_block_sd=0.3)
    cover_fb = n_fb = 0
    for seed in _seeds(plan, 80_000, plan.c8_runs):
        for world_ in (w, w_fb):
            hits, tr = sim.simulate(world_, seed)
            t = an.block_table(hits, draws=plan.c8_draws, seed=seed)
            inst = hits.instructed_blocks()
            p = len(hits.features)
            truth = np.column_stack([tr.feature_shift, tr.outcome_shift])[inst]
            inside = (t["low"][inst] <= truth) & (truth <= t["high"][inst])
            if world_ is w:
                cover_f += int(inside[:, :p].sum())
                n_f += inside[:, :p].size
                cover_o += int(inside[:, p:].sum())
                n_o += inside[:, p:].size
                nr = t["noise"]
                lo, hi = nr.shift[inst] - nr.half_width[inst], nr.shift[inst] + nr.half_width[inst]
                cover_ob += int(((lo[:, p:] <= truth[:, p:]) & (truth[:, p:] <= hi[:, p:])).sum())
            else:
                cover_fb += int(inside[:, :p].sum())
                n_fb += inside[:, :p].size
    rf, ro = cover_f / n_f, cover_o / n_o
    return [Check("C8", "bootstrap 80% intervals of feature shifts hold the planted shift (no feature block noise)",
                  f"{_pct(rf)} of {n_f}", "72% to 88%", "PASS" if 0.72 <= rf <= 0.88 else "FAIL"),
            Check("C8o", "  the same bar on outcome shifts (outcomes carry planted block noise)",
                  f"{_pct(ro)} of {n_o}", "72% to 88%", "PASS" if 0.72 <= ro <= 0.88 else "FAIL",
                  {"note": "the block bootstrap resamples hits inside blocks, so it cannot hold block noise"}),
            Check("C8b", "  outcome shifts, reading B's 80% interval (block noise from the normal gap)",
                  f"{_pct(cover_ob / n_o)}", "", "REPORT"),
            Check("C8f", "  feature shifts with feature block noise 0.3 spreads planted", f"{_pct(cover_fb / n_fb)}",
                  "", "REPORT")]


def planted_settings() -> list[Check]:
    """S0: what the default MOCK world plants (ASSUMED sizes, sim.World), printed so the doc can quote it."""
    w = sim.World()
    tr = sim.truth(w)
    details = {"world": asdict(w), "mishit_y_m": tr.mishit_y, "causal_slope": tr.slopes[CONF_Y][CONF_X]}
    plan = PLAN
    settings = [Check("S1", "report settings: instrument gate (spreads; first-stage F); 'also moved' |z|",
                      f"{an.MIN_SHIFT_SD:g}; {an.MIN_F:g}; {an.ALSO_Z:g}", "", "REPORT"),
                Check("S1b", "  re-deals per refitted permutation p: validate; report", f"{plan.deals}; {an.DEALS}",
                      "", "REPORT"),
                Check("S1c", "  court test: blocks planned; scored blocks for a verdict; hits per block",
                      f"{an.PLANNED_INSTANCES}; {MIN_REAL_INSTANCES}; {MIN_REAL_BLOCK_HITS}", "", "REPORT")]
    return settings + [Check("S0", f"default MOCK world (ASSUMED): within bias; mishit push on {CONF_X} (sd)",
                  f"+{w.planted_bias:.0%}; {w.mishit_x:g}", "", "REPORT", details),
            Check("S0b", "  feature noise; spill-over on a second feature (both in spreads); hits per block",
                  f"{w.noise_sd:g}; {w.spill:g}; {w.per_block}", "", "REPORT"),
            Check("S0c", f"  {CONF_Y}: block noise sd; drift first hit to last; causal slope per degree",
                  f"{w.block_sd[CONF_Y]:g} m; {w.drift[CONF_Y]:g} m; {tr.slopes[CONF_Y][CONF_X]:g}", "", "REPORT")]


def synthetic_checks(plan: Plan = PLAN, log: Any = print) -> list[Check]:
    checks: list[Check] = planted_settings()
    steps = (("C1", lambda: run_c1(plan)), ("C2", lambda: run_c2(plan)), ("C3", lambda: run_c3(plan, log)),
             ("C4", lambda: run_c4(plan)), ("C5", lambda: run_c5(plan)), ("C6", lambda: run_c6(plan)),
             ("C7", lambda: run_c7(plan)), ("C8", lambda: run_c8(plan)), ("F", lambda: run_fixes(plan)))
    for name, step in steps:
        t0 = time.perf_counter()
        checks += step()
        log(f"  {name} done ({time.perf_counter() - t0:.0f} s)")
    return checks


# ---- --real: the pre-registered court test ------------------------------------------------------------------------

def court_result(res: dict[str, Any]) -> str:
    """PASS only when the slope is shown above 0 (p < ALPHA) AND its 80% interval is not wholly below
    NOT_SUPPORTED_BELOW. 'Not supported' is a FAIL even with a small p; so is a p that is not small."""
    shown = res["p_above_zero"] < calib.ALPHA
    falsified = res["high"] < calib.NOT_SUPPORTED_BELOW
    return "PASS" if shown and not falsified else "FAIL"


def real_checks(sessions: list[str] | None = None, sessions_dir: Path | None = None, deals: int = an.DEALS,
                draws: int = an.DRAWS, plan: dict[str, str] | None = None
                ) -> tuple[list[Check], int, dict[str, Any] | None]:
    """(checks, exit code, the report or None). Exit 0 PASS, 1 FAIL, 3 NOT RUN. The registered test is the
    default run, every data session; a --session subset is reported but is not the registered test."""
    what = f"court test: slope of measured on predicted block shift in {PRIMARY_OUTCOME}, pooled"
    bar = "> 0, p < 0.05"
    command = "python -m causal.validate --real --json"
    subset = bool(sessions)
    names = list(sessions) if sessions else cio.data_sessions(sessions_dir)
    if not names:
        msg = (f"NOT RUN: {cio.NO_SESSION} 0 of 0 hits were usable and 0 instructed blocks were compared, so nothing "
               f"passed. After the data sessions are built (python -m measure.build), run: {command}")
        return [Check("R1", what, "0 of 0 hits; 0 blocks", bar, "NOT RUN",
                      {"message": msg, "command": command})], 3, None
    tables, counts = [], {}
    try:
        for name in names:
            t = cio.load_session(name, sessions_dir)
            counts[name] = cio.usable_counts(t)
            tables.append(t)
        rep = crep.build(tables, plan, deals=deals, draws=draws)
    except CausalError as exc:
        said = "; ".join(f"{k}: {u} of {m} hits usable" for k, (u, m) in counts.items()) or "no table read"
        msg = f"NOT RUN: the court test could not run ({said}): {exc}. Nothing was compared, so nothing passed."
        return [Check("R1", what, f"{sum(u for u, _ in counts.values())} of {sum(m for _, m in counts.values())} hits",
                      bar, "NOT RUN", {"message": msg, "usable": counts})], 3, None
    used, rows = sum(u for u, _ in counts.values()), sum(m for _, m in counts.values())
    pre = rep["across_sessions"]["pre_registered"]
    res = pre["result"]
    small = [f"{s['session']}:{b['name']}" for s in rep["sessions"] for b in s["blocks"]
             if b["kind"] != "normal" and b["hits"] < MIN_REAL_BLOCK_HITS]
    unknown = [f"{s['session']}:{b['name']}" for s in rep["sessions"] for b in s["blocks"] if b["kind"] == UNKNOWN]
    k = int(res.get("blocks") or 0)
    hits_txt = f"{used} of {rows} hits; {k} blocks"
    if not res.get("available") or k < MIN_REAL_INSTANCES or small or unknown:
        why = (f"blocks whose names are in no plan, so they have no stated instruction: {', '.join(unknown)} "
               "(name each block by its instruction, or give --plan plan.json)" if unknown else
               f"{k} instructed blocks were scored and a verdict needs {MIN_REAL_INSTANCES} (16 planned)" if
               k < MIN_REAL_INSTANCES or not res.get("available") else
               f"blocks with under {MIN_REAL_BLOCK_HITS} usable hits: {', '.join(small)}")
        msg = (f"NOT RUN: {why}. No effect size or p value is a result here; the numbers stay in the JSON, marked "
               "not a result.")
        return [Check("R1", what, hits_txt, bar, "NOT RUN", {"message": msg, "not_a_result": res, "usable": counts})], \
            3, rep
    result = court_result(res)
    registered = bool(pre["counts_as_the_registered_test"]) and not subset
    reg_txt = ("yes: every data session" if registered else
               "NO: a --session subset" if subset else "NO: not real recordings")
    value = f"{res['slope']:.2f} ({res['low']:.2f} to {res['high']:.2f}), p {res['p_above_zero']:.3f}"
    lf, lp = rep["across_sessions"]["fitted_label"], rep["sessions"][0]["labels"]["predicted"]
    checks = [Check("R1", what + f" [{lf} / {lp}]", value, bar + "; high >= 0.5", result,
                    {"result": res, "verdict": pre["verdict"], "usable": counts, "registered": registered,
                     "message": f"{hits_txt}. Verdict: {pre['verdict']}." + (
                         "" if registered else " This run is NOT the registered test.")}),
              Check("R1n", "  usable hits and scored instructed blocks", hits_txt, "", "REPORT"),
              Check("R1r", "  the registered test (the default run: every data session, real recordings)", reg_txt,
                    "", "REPORT")]
    return checks, 0 if result == "PASS" else 1, rep


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m causal.validate",
                                 description="Check causal's pass bars (report only).")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="the MOCK simulations (C1 to C8)")
    mode.add_argument("--real", action="store_true", help="the pre-registered court test, once data sessions exist")
    ap.add_argument("--seed-set", type=int, default=0, help="--synthetic: 0 is the pre-registered seeds; 1 and up "
                    "re-run every check on fresh seeds")
    ap.add_argument("--session", action="append", default=[], help="--real: a data session (default: every one)")
    ap.add_argument("--sessions-dir", type=Path, help="--real: where the session folders are")
    ap.add_argument("--plan", type=Path, help='--real: JSON {"block name": "instruction or normal"} for blocks named '
                    "B01, B02, ...")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table here (default folder {cio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    plan: Plan | None = None
    try:
        if args.synthetic:
            plan = seed_set(args.seed_set)
            checks = synthetic_checks(plan, log=_progress)
            code = 1 if any(c.result == "FAIL" for c in checks) else 0
            label: str | None = LABEL
            labels = f"every number is MOCK; seed set {args.seed_set}" + (" (pre-registered)" if args.seed_set == 0
                                                                              else " (a re-run on fresh seeds)")
        else:
            checks, code, rep = real_checks(args.session, args.sessions_dir,
                                            plan=cio.read_plan(args.plan) if args.plan else None)
            label = None if rep is None else rep["label"]
            labels = ("court test NOT RUN: nothing was scored" if code == 3 else
                      f"block shifts {label}, slope {rep['across_sessions']['fitted_label']}, model "
                      f"{rep['sessions'][0]['labels']['predicted']}")
    except CausalError as exc:
        print(f"Can't validate: {exc}\n{REPORT_ONLY_LINE}", file=sys.stderr)
        return 2
    runtime = time.perf_counter() - started
    print(f"causal validate --{'synthetic' if args.synthetic else 'real'}: {labels}; report only")
    print(f"{'id':<5} {'what':<74} {'value':>24}  {'bar':>14}  result")
    for c in checks:
        print(c.line())
    if args.real:
        for c in checks:
            if c.details.get("message"):
                print(c.details["message"])
    n = {r: sum(c.result == r for c in checks) for r in ("PASS", "FAIL", "REPORT", "NOT RUN")}
    print(f"{n['PASS']} PASS, {n['FAIL']} FAIL, {n['REPORT']} REPORT" + (f", {n['NOT RUN']} NOT RUN" if n["NOT RUN"]
                                                                        else "") + f" in {runtime:.0f} s; exit {code}")
    if args.json is not None:
        payload = {"report": "causal validate", "label": label, "report_only": REPORT_ONLY,
                   "mode": "synthetic" if args.synthetic else "real", "exit_code": code, "runtime_s": round(runtime, 1),
                   "plan": None if plan is None else asdict(plan),
                   "checks": [{"id": c.id, "what": c.what.strip(), "value": c.value, "bar": c.bar, "result": c.result,
                               "label": label, "details": c.details} for c in checks]}
        name = f"validate-synthetic-set{args.seed_set}.json" if args.synthetic else "validate-real.json"
        print(f"wrote {cio.write_json(cio.DEFAULT_OUT / name if args.json == '' else Path(args.json), payload)}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
