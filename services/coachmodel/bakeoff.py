"""The bake-off: generate every world, fit every method in both regimes, run the prediction and loop tables, and
judge the frozen pass bars and kill rules. Owner: aryan.

Regimes: "specialist" (trained on that sport's own simulated players) and "generalist" (random packs only). B0 and
the ORACLE need no training; B3 and B4 take their few constants from the sport's specialist players. The warp and
null worlds are tested with the wall_drive specialists and the generalist. Every number is MOCK.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from coachmodel import baselines as B
from coachmodel import card as C
from coachmodel import data
from coachmodel import decide as D
from coachmodel import features as F
from coachmodel import io
from coachmodel import metrics as M
from coachmodel import params as P
from coachmodel import protocol as L

SPEC_METHODS = ("B2_pop_level", "B3_own_ridge", "B4_own_block", "B5_pooled_ridge", "B6_trees", "NET", "NETD")
GEN_METHODS = ("B2_pop_level", "B5_pooled_ridge", "B6_trees", "NET", "NETD")
FREE_METHODS = ("B0_no_change", "ORACLE")
POLICIES = ("B1_textbook_untested", "B1N_norm_untested", "M0_textbook_tested")
TORCH_METHODS = ("NET", "NETD")


def load_net():
    """The torch module, or None when torch is not installed (NET and NETD rows then say SKIPPED)."""
    try:
        from coachmodel import net
    except ImportError:
        return None
    return net


def make_predictor(name: str, mode: str, net, log) -> B.Predictor:
    if name in TORCH_METHODS:
        cfg = net.NET_DEFAULT if mode == "full" else net.NET_QUICK
        return net.NetPredictor(cfg, log) if name == "NET" else net.NetDirect(cfg, log)
    table = {"B0_no_change": B.NoChange, "ORACLE": B.Oracle, "B2_pop_level": B.PopLevel, "B3_own_ridge": B.OwnRidge,
             "B4_own_block": B.OwnBlock, "B5_pooled_ridge": B.PooledRidge}
    if name == "B6_trees":
        return B.Trees(max_iter=B.HGB_MAX_ITER if mode == "full" else 120)
    return table[name]()


def fit_regime(train: data.World, kind: str, seed: int, mode: str, net, log) -> tuple[dict, dict]:
    preds, info = {}, {}
    for name in SPEC_METHODS if kind == "specialist" else GEN_METHODS:
        if name in TORCH_METHODS and net is None:
            continue
        t0 = time.time()
        p = make_predictor(name, mode, net, log).fit(train, seed)
        info[name] = {"seconds": round(time.time() - t0, 1)} | getattr(p, "info", {}) | (
            {"n_iter": p.n_iter, "n_iter_var": p.n_iter_var} if name == "B6_trees" else {})
        log(f"  fitted {name} on {train.name} in {time.time() - t0:.0f} s")
        preds[name] = p
    return preds, info


def _pred_rows(wn: str, regime: str, name: str, k: str, mu, sd, tw: data.World, x: B.Inputs) -> list[dict]:
    y = tw.G
    crps, cov, ae = M.crps_gauss(mu, sd, y), M.covered(mu, sd, y), np.abs(mu - y)
    tested = x.query[:, :, F.QUERY_NAMES.index("tested_exact")] > 0
    rows = []
    for subset, m in (("all", np.ones_like(tested)), ("tested", tested), ("untested", ~tested)):
        if not m.any():
            continue
        b0 = float(np.abs(y)[m].mean())
        row = {"world": wn, "regime": regime, "method": name, "k": k, "subset": subset, "n": int(m.sum()),
               "crps": float(crps[m].mean()), "mae": float(ae[m].mean()), "coverage80": float(cov[m].mean()),
               "crps_b0": b0, "skill": 1.0 - float(crps[m].mean()) / b0 if b0 > 0 else float("nan")}
        for li, lv in enumerate(P.LEVELS):
            mm = m & (tw.level == li)[:, None]
            row[f"coverage80_{lv}"] = float(cov[mm].mean()) if mm.any() else float("nan")
            row[f"crps_{lv}"] = float(crps[mm].mean()) if mm.any() else float("nan")
        rows.append(row)
    return rows


def _regimes_for(wn: str, fitted: dict) -> list[tuple[str, str]]:
    pack = P.WORLD_PACK[wn][0]
    out = [("none", n) for n in FREE_METHODS]
    out += [("specialist", n) for n in fitted.get(f"specialist_{pack}", {})]
    out += [("generalist", n) for n in fitted.get("generalist", {})]
    return out


def _predictor(fitted: dict, wn: str, regime: str, name: str) -> B.Predictor:
    if regime == "none":
        return B.Oracle() if name == "ORACLE" else B.NoChange()
    key = "generalist" if regime == "generalist" else f"specialist_{P.WORLD_PACK[wn][0]}"
    return fitted[key][name]


def prediction_tables(tests: dict, fitted: dict, comp: dict, log) -> tuple[list, dict, dict]:
    rows, fc, extra = [], {}, {}
    for wn, tw in tests.items():
        for k in P.PRED_K:
            x = B.make_inputs(tw, ctx=k)
            xo = B.make_inputs(tw, ctx=k, with_truth=True)
            for regime, name in _regimes_for(wn, fitted):
                p = _predictor(fitted, wn, regime, name)
                if name == "NET":
                    h = p.forecast(x)
                    mu, sd = h["mu"], np.maximum(h["sd"], P.SD_FLOOR)
                    body_mae = float(np.abs(h["body_mu"] - tw.body).mean())
                    launch_mae = np.abs(h["launch_mu"] - tw.launch).mean(axis=(0, 1))
                    ckey = f"specialist_{P.WORLD_PACK[wn][0]}" if regime == "specialist" else "generalist"
                    prior_mae = float(np.abs(B.prior_body(x, comp[ckey]) - tw.body).mean())
                    extra[(wn, regime, k)] = {"body_mae": body_mae, "prior_body_mae": prior_mae,
                                              "launch_mae": dict(zip(P.LAUNCH_NAMES, launch_mae.tolist()))}
                else:
                    mu, sd = p.predict(xo if name == "ORACLE" else x)
                fc[(wn, regime, name, k)] = (mu, sd)
                rs = _pred_rows(wn, regime, name, k, mu, sd, tw, x)
                if name == "NET":
                    rs[0] |= extra[(wn, regime, k)]
                rows += rs
            log(f"  prediction table: {wn} {k} done")
    return rows, fc, extra


def trap_mask(tw: data.World) -> tuple[np.ndarray, np.ndarray]:
    """Trap players: those whose B1N (naive flaw fixer) pick has true G < -HARM_DELTA. Returns (mask, B1N pick)."""
    picks = np.array([r.kept for r in L.run_untested(tw, all_slots=True)])
    G = np.where(picks >= 0, tw.G[np.arange(len(tw)), np.where(picks >= 0, picks, 0)], 0.0)
    return (picks >= 0) & (G < -P.HARM_DELTA), picks


def _same_slot_sign(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = (a >= 0) & (b >= 0)
    sa, sb = np.where(a >= 0, a, 0), np.where(b >= 0, b, 0)
    return ok & (F.CAND_SLOT[sa] == F.CAND_SLOT[sb]) & (F.CAND_SIGN[sa] == F.CAND_SIGN[sb])


def loop_tables(tests: dict, fitted: dict, seed: int, log) -> tuple[list, dict]:
    rows, kept = [], {}
    for wn, tw in tests.items():
        trap, b1n = trap_mask(tw)
        t0 = time.time()
        orc = L.run_loop(B.Oracle(), tw)
        og = L.kept_gain(orc, tw)
        runs = [("none", "ORACLE", orc)]
        for regime, name in _regimes_for(wn, fitted):
            if name == "ORACLE":
                continue
            t1 = time.time()
            runs.append((regime, name, L.run_loop(_predictor(fitted, wn, regime, name), tw)))
            log(f"  loop: {wn} {regime} {name} in {time.time() - t1:.0f} s")
        runs += [("none", "B1_textbook_untested", L.run_untested(tw, all_slots=False)),
                 ("none", "B1N_norm_untested", L.run_untested(tw, all_slots=True)),
                 ("none", "M0_textbook_tested", L.run_m0(tw))]
        for regime, name, recs in runs:
            ks = np.array([r.kept for r in recs])
            kept[(wn, regime, name)] = ks
            trap_keep = _same_slot_sign(ks, b1n) & trap
            for r in L.summarise(recs, tw, seed, og):
                m = trap if r["level"] == "all" else trap & (tw.level == P.LEVELS.index(r["level"]))
                r |= {"world": wn, "regime": regime, "method": name, "trap_players": int(m.sum()),
                      "trap_keep_rate": float(trap_keep[m].mean()) if m.any() else float("nan")}
                rows.append(r)
        log(f"  loop table: {wn} done in {time.time() - t0:.0f} s")
    return rows, kept


def _find(rows: list, **kw) -> dict | None:
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def _bar(bid: str, what: str, where: str, value: str, bar: str, status: str) -> dict:
    return {"id": bid, "what": what, "where": where, "value": value, "bar": bar, "status": status}


def _ps(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def judge(pred: list, loop: list, fc: dict, extra: dict, tests: dict, have_net: bool) -> tuple[list, list, list]:
    """The frozen bars P1 to P10, kill rules K1 to K4, the transfer rows and the REPORT rows."""
    bars, transfer = [], []
    caps = P.P_HARM_CAP
    wd = "wall_drive"
    skip = "torch is not installed, so NET was not trained"

    def pr(world, regime, method, k, subset="all"):
        return _find(pred, world=world, regime=regime, method=method, k=k, subset=subset)

    def lp(world, regime, method, level="all"):
        return _find(loop, world=world, regime=regime, method=method, level=level)

    for sport in P.NAMED_PACKS:
        for m in GEN_METHODS:
            s, g = pr(sport, "specialist", m, "k0"), pr(sport, "generalist", m, "k0")
            if s and g:
                transfer.append({"sport": sport, "method": m, "skill_specialist": s["skill"],
                                 "skill_generalist": g["skill"], "crps_specialist": s["crps"],
                                 "crps_generalist": g["crps"],
                                 "ratio": g["skill"] / s["skill"] if s["skill"] not in (0, None) else float("nan")})
    if not have_net:
        for bid in [f"P{i}" for i in range(1, 11)]:
            bars.append(_bar(bid, "needs NET", "-", "-", "-", "SKIPPED"))
        kills = [{"id": k, "status": "NOT JUDGED", "why": skip} for k in ("K1", "K2", "K3", "K4")]
        return bars, kills, transfer

    n0, b5 = pr(wd, "specialist", "NET", "k0"), pr(wd, "specialist", "B5_pooled_ridge", "k0")
    p1 = n0["crps"] <= P.BAR_P1_CRPS_VS_B5 * b5["crps"]
    bars.append(_bar("P1", "NET CRPS against B5 pooled ridge", "wall_drive, specialist, k=0",
                     f"CRPS NET {n0['crps']:.4f}, B5 {b5['crps']:.4f}, ratio {n0['crps'] / b5['crps']:.3f}",
                     "ratio <= 0.90", _ps(p1)))

    tw = tests[wd]
    covs = [M.covered(*fc[(wd, "specialist", "NET", k)], tw.G) for k in ("k0", "k3")]
    pooled = np.concatenate(covs)
    lvl = np.concatenate([tw.level, tw.level])
    per = {lv: float(pooled[lvl == i].mean()) for i, lv in enumerate(P.LEVELS)}
    ov = float(pooled.mean())
    p2 = P.BAR_P2_COVER[0] <= ov <= P.BAR_P2_COVER[1] and all(
        P.BAR_P2_COVER_LEVEL[0] <= v <= P.BAR_P2_COVER_LEVEL[1] for v in per.values())
    sep = ", ".join(f"{k} {float(c.mean()):.3f}" for k, c in zip(("k0", "k3"), covs))
    bars.append(_bar("P2", "NET 80% interval coverage", "wall_drive, specialist, k=0 and k=3 pooled",
                     f"overall {ov:.3f}; " + ", ".join(f"{k} {v:.3f}" for k, v in per.items()) + f" (alone: {sep})",
                     "overall in [0.74, 0.86], each level in [0.70, 0.90]", _ps(p2)))

    nl, m0 = lp(wd, "specialist", "NET"), lp(wd, "none", "M0_textbook_tested")
    harm = {lv: lp(wd, "specialist", "NET", lv)["harm_rate"] for lv in P.LEVELS}
    p3 = nl["mean_G"] >= P.BAR_P3_GAIN_VS_M0 * m0["mean_G"] and all(harm[lv] <= caps[lv] for lv in P.LEVELS)
    bars.append(_bar("P3", "NET loop gain against M0, and harm inside the caps", "wall_drive, specialist",
                     f"mean G NET {nl['mean_G']:.4f} [{nl['mean_G_lo']:.4f}, {nl['mean_G_hi']:.4f}], M0 "
                     f"{m0['mean_G']:.4f}; harm " + ", ".join(f"{lv} {v:.3f}" for lv, v in harm.items()),
                     "NET >= 1.15 x M0 and harm <= 0.10 / 0.07 / 0.05", _ps(p3)))

    e, rr = lp(wd, "specialist", "NET", "elite"), lp(wd, "specialist", "NET", "rec")
    if e["keeps"] < P.BAR_P4_MIN_ELITE_KEEPS or rr["keeps"] == 0:
        st4 = "REPORT"
    else:
        st4 = _ps(e["mean_kept_shift_nu"] <= P.BAR_P4_SHIFT_RATIO * rr["mean_kept_shift_nu"])
    bars.append(_bar("P4", "kept change size: elite against rec (mean |kept cued shift|, nu)",
                     "wall_drive, specialist, NET loop",
                     f"elite {e['mean_kept_shift_nu']:.3f} ({e['keeps']} keeps), rec {rr['mean_kept_shift_nu']:.3f} "
                     f"({rr['keeps']} keeps)", "elite <= rec / 3 (REPORT if fewer than 20 elite keeps)", st4))

    nul = lp("wall_drive_null", "specialist", "NET")
    p5 = nul["keep_rate"] <= P.BAR_P5_FALSE_KEEP
    bars.append(_bar("P5", "NET loop false-keep rate in the null world", "wall_drive_null, specialist",
                     f"{nul['keep_rate']:.3f} ({nul['keeps']} of {nul['players']})", "<= 0.10", _ps(p5)))

    tr = {t["sport"]: t for t in transfer if t["method"] == "NET"}
    good = [s for s, t in tr.items() if t["skill_generalist"] >= P.BAR_P6_SKILL_RATIO * t["skill_specialist"]]
    p6 = len(good) >= P.BAR_P6_MIN_SPORTS
    bars.append(_bar("P6", "generalist NET skill against specialist NET skill", "three named sports, k=0",
                     "; ".join(f"{s} gen {t['skill_generalist']:.3f} spec {t['skill_specialist']:.3f}"
                               for s, t in tr.items()), ">= 0.80 x specialist on at least 2 of 3", _ps(p6)))

    trap = lp(wd, "specialist", "NET")
    p7 = trap["trap_keep_rate"] <= P.BAR_P7_TRAP_KEEP
    bars.append(_bar("P7", "NET loop keeps the naive flaw-fixer's harmful pick", "wall_drive, specialist",
                     f"{trap['trap_keep_rate']:.3f} of {trap['trap_players']} trap players", "<= 0.05", _ps(p7)))

    wn = "wall_drive_warp"
    wcov = pr(wn, "specialist", "NET", "k0")
    wb5 = pr(wn, "specialist", "B5_pooled_ridge", "k0")
    wharm = {lv: lp(wn, "specialist", "NET", lv)["harm_rate"] for lv in P.LEVELS}
    p8 = (P.BAR_P8_COVER[0] <= wcov["coverage80"] <= P.BAR_P8_COVER[1]
          and all(wharm[lv] <= P.BAR_P8_HARM_FACTOR * caps[lv] for lv in P.LEVELS) and wcov["crps"] <= wb5["crps"])
    bars.append(_bar("P8", "warp world: coverage, harm and CRPS against B5", "wall_drive_warp, specialist",
                     f"coverage {wcov['coverage80']:.3f}; harm " + ", ".join(f"{lv} {v:.3f}" for lv, v in wharm.items())
                     + f"; CRPS NET {wcov['crps']:.4f}, B5 {wb5['crps']:.4f}",
                     "coverage in [0.65, 0.92], harm <= 1.5 x caps, CRPS NET <= B5", _ps(p8)))

    ex = extra[(wd, "specialist", "k0")]
    p9 = ex["body_mae"] <= P.BAR_P9_BODY_RATIO * ex["prior_body_mae"]
    bars.append(_bar("P9", "NET body-shift MAE against the pack-prior-only body shift", "wall_drive, specialist, k=0",
                     f"NET {ex['body_mae']:.4f}, prior {ex['prior_body_mae']:.4f}, "
                     f"ratio {ex['body_mae'] / ex['prior_body_mae']:.3f}", "ratio <= 0.85", _ps(p9)))

    x1 = B.make_inputs(tw, ctx="k1")
    tmask = x1.query[:, :, F.QUERY_NAMES.index("tested_exact")] > 0
    c1 = M.crps_gauss(*fc[(wd, "specialist", "NET", "k1")], tw.G)[tmask].mean()
    c0 = M.crps_gauss(*fc[(wd, "specialist", "NET", "k0")], tw.G)[tmask].mean()
    p10 = c1 <= P.BAR_P10_TESTED_RATIO * c0
    bars.append(_bar("P10", "one own test block sharpens the forecast of the tested candidate",
                     "wall_drive, specialist", f"CRPS at k=1 {c1:.4f}, same candidates at k=0 {c0:.4f}, "
                     f"ratio {c1 / c0:.3f}", "ratio <= 0.80", _ps(p10)))

    t0, t3 = pr(wd, "specialist", "B6_trees", "k0"), pr(wd, "specialist", "B6_trees", "k3")
    n3 = pr(wd, "specialist", "NET", "k3")
    tl = lp(wd, "specialist", "B6_trees")
    k1 = (t0["crps"] <= P.KILL_K1_CRPS * n0["crps"] and t3["crps"] <= P.KILL_K1_CRPS * n3["crps"]
          and tl["mean_G"] >= P.KILL_K1_GAIN * nl["mean_G"])
    kills = [{"id": "K1", "what": "no custom network needed", "status": "FIRED" if k1 else "NOT FIRED",
              "value": f"CRPS trees/NET k=0 {t0['crps'] / n0['crps']:.3f}, k=3 {t3['crps'] / n3['crps']:.3f} (fires at "
                       f"<= 1.05); loop mean G trees {tl['mean_G']:.4f}, NET {nl['mean_G']:.4f} (fires at trees >= "
                       f"0.95 x NET)"},
             {"id": "K2", "what": "model may rank tests but not shorten them (P5 fails)",
              "status": "FIRED" if not p5 else "NOT FIRED", "value": f"null false-keep {nul['keep_rate']:.3f}"},
             {"id": "K3", "what": "no model-graded advice before real-data calibration (P8 fails)",
              "status": "FIRED" if not p8 else "NOT FIRED", "value": bars[7]["value"]},
             {"id": "K4", "what": "a pack alone is not enough (P6 fails)", "status": "FIRED" if not p6 else "NOT FIRED",
              "value": bars[5]["value"]}]

    nd = pr(wd, "specialist", "NETD", "k0")
    if nd:
        ndl = lp(wd, "specialist", "NETD")
        bars.append(_bar("R1", "NETD (direct head) against NET", "wall_drive, specialist, k=0",
                         f"CRPS NETD {nd['crps']:.4f}, NET {n0['crps']:.4f}; coverage NETD {nd['coverage80']:.3f}; "
                         f"loop mean G NETD {ndl['mean_G']:.4f}, NET {nl['mean_G']:.4f}", "-", "REPORT"))
    gh = []
    for sport in P.NAMED_PACKS:
        r = lp(sport, "generalist", "NET")
        if r:
            gh.append(f"{sport} {r['harm_rate']:.3f} (mean G {r['mean_G']:.4f})")
    bars.append(_bar("R2", "generalist NET loop harm rate per sport", "three named sports", "; ".join(gh), "-",
                     "REPORT"))
    bars.append(_bar("R3", "elite keep rate, NET loop", "wall_drive, specialist", f"{e['keep_rate']:.3f}", "-",
                     "REPORT"))
    bars.append(_bar("R4", "first picks graded confident, and their hit rate", "wall_drive, specialist, NET loop",
                     f"share {nl['confident_share']:.3f}, hit rate {nl['confident_hit']:.3f}; all first picks hit "
                     f"{nl['first_pick_hit']:.3f}", "-", "REPORT"))
    pol = []
    for name in POLICIES:
        r = lp(wd, "none", name)
        pol.append(f"{name} harm {r['harm_rate']:.3f} trap-keep {r['trap_keep_rate']:.3f} mean G {r['mean_G']:.4f}")
    bars.append(_bar("R5", "M0, B1 and B1N harm and trap rates", "wall_drive", "; ".join(pol), "-", "REPORT"))
    m0n = lp("wall_drive_null", "none", "M0_textbook_tested")
    bars.append(_bar("R6", "M0 false-keep rate in the null world", "wall_drive_null",
                     f"{m0n['keep_rate']:.3f} ({m0n['keeps']} of {m0n['players']})", "-", "REPORT"))
    return bars, kills, transfer


def example_cards(tw: data.World, net_pred) -> list[dict]:
    cards = []
    x = B.make_inputs(tw, ctx="k0")
    h = net_pred.forecast(x)
    g = D.guards(L.guard_inputs(tw, np.arange(len(tw))))
    for li in range(3):
        i = int(np.flatnonzero(tw.level == li)[0])
        cand, decision = C.first_decision(x, h, i, g)
        cards.append(C.make_card(x, h, i, cand, g, decision, truth_G=float(tw.G[i, cand])))
    return cards


def print_bars(bars: list, kills: list, log=print) -> None:
    log("")
    log(f"{'id':4s} {'status':8s} what / where / value / bar   (every number MOCK)")
    for b in bars:
        log(f"{b['id']:4s} {b['status']:8s} {b['what']} [{b['where']}]")
        log(f"{'':14s}value: {b['value']}")
        log(f"{'':14s}bar:   {b['bar']}")
    log("")
    for k in kills:
        log(f"{k['id']:4s} {k['status']:10s} {k.get('what', '')}: {k.get('value', k.get('why', ''))}")


def print_tables(pred: list, loop: list, log=print) -> None:
    log("")
    log("prediction, wall_drive (MOCK): method, regime, k, CRPS, MAE, coverage80, skill")
    for r in pred:
        if r["world"] == "wall_drive" and r["subset"] == "all" and r["k"] in ("k0", "k3"):
            log(f"  {r['method']:22s} {r['regime']:10s} {r['k']:4s} {r['crps']:.4f} {r['mae']:.4f} "
                f"{r['coverage80']:.3f} {r['skill']:.3f}")
    log("loop, wall_drive (MOCK): method, regime, mean G [95%], mean pts, harm, keep, tests, regret")
    for r in loop:
        if r["world"] == "wall_drive" and r["level"] == "all":
            log(f"  {r['method']:22s} {r['regime']:10s} {r['mean_G']:+.4f} [{r['mean_G_lo']:+.4f}, "
                f"{r['mean_G_hi']:+.4f}] {r['mean_pts']:+.3f} {r['harm_rate']:.3f} {r['keep_rate']:.3f} "
                f"{r['tests_used']:.2f} {r.get('regret', float('nan')):+.4f}")


def tabpfn_status() -> str:
    import importlib.util
    if importlib.util.find_spec("tabpfn") is None:
        return "NOT RUN: the tabpfn package is not installed here (and its weights' host is blocked)"
    return "NOT RUN: tabpfn is installed but the bake-off never loads it; use `python -m coachmodel tabpfn-check`"


def run(mode: str, seed: int = P.SEED_DEFAULT, out: Path | str | None = None, json_path: str | None = None,
        procs: int = 4, log=print, use_net: bool = True) -> dict:
    if mode not in P.SIZES:
        raise P.CoachModelError(f"unknown mode {mode!r}; use --quick or --full")
    t_start = time.time()
    sizes = P.SIZES[mode]
    out_dir = io.run_dir(mode, seed, out)
    log(f"coachmodel bake-off ({mode}, seed {seed}); every number is MOCK; output {out_dir}")
    t0 = time.time()
    train = {"generalist": data.generalist(sizes, seed, procs)}
    for name in P.NAMED_PACKS:
        train[f"specialist_{name}"] = data.specialist(name, sizes, seed, procs)
    tests = {wn: data.test_world(wn, sizes, seed, procs) for wn in P.TEST_WORLDS}
    t_data = time.time() - t0
    log(f"data: {sum(len(w) for w in train.values())} training and {sum(len(w) for w in tests.values())} test "
        f"players in {t_data:.0f} s")
    net = load_net() if use_net else None
    if net is not None:
        net.set_threads(procs)
    fitted, fit_info, comp = {}, {}, {}
    for key, w in train.items():
        log(f"fitting on {key} ({len(w)} players)")
        fitted[key], fit_info[key] = fit_regime(w, "generalist" if key == "generalist" else "specialist", seed,
                                                mode, net, log)
        comp[key] = B.compliance_by_level(w, np.flatnonzero(w.split != 2))
        if "NET" in fitted[key]:
            io.write_bytes(out_dir / "weights" / f"{key}.pt", fitted[key]["NET"].to_bytes())
    t_fit = time.time() - t0 - t_data
    log("prediction tables")
    pred, fc, extra = prediction_tables(tests, fitted, comp, log)
    log("loop tables")
    loop, _ = loop_tables(tests, fitted, seed, log)
    bars, kills, transfer = judge(pred, loop, fc, extra, tests, net is not None)
    cards = example_cards(tests["wall_drive"], fitted["specialist_wall_drive"]["NET"]) if net is not None else []
    runtime = time.time() - t_start
    result = {"label": P.MOCK, "report_only": True, "seed": seed, "mode": mode, "sizes": sizes, "bars": bars,
              "kill_rules": kills, "prediction": pred, "loop": loop, "transfer": transfer, "cards": cards,
              "runtime_s": round(runtime, 1), "timing_s": {"data": round(t_data, 1), "fit": round(t_fit, 1)},
              "fit_info": fit_info, "tabpfn": tabpfn_status(),
              "compliance_by_level": {k: v.tolist() for k, v in comp.items()},
              "training_players": {k: len(w) for k, w in train.items()}}
    print_tables(pred, loop, log)
    print_bars(bars, kills, log)
    log(f"TABPFN: {result['tabpfn']}")
    path = io.write_json(out_dir / "results.json", result)
    log(f"results: {path} (runtime {runtime:.0f} s)")
    if json_path:
        log(f"results copy: {io.write_json(json_path, result)}")
    return result
