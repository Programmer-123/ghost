"""Every onboarding check with a known answer (MOCK simulation), and the report on real sessions. Owner: aryan.

    python -m onboarding.validate --synthetic [--players 100] [--json PATH]
    python -m onboarding.validate --synthetic --part 1/3 --json PART1.json    (players 0, 3, 6, ...)
    python -m onboarding.validate --synthetic --merge PART1.json PART2.json PART3.json [--json PATH]
    python -m onboarding.validate --real [--session NAME --test-session NAME]

--synthetic prints one line per check (id, status, what it checks, the value measured, the bar) and exits 1 when
any check FAILs. The population checks (O1, O5, O7, O8) run on 100 simulated players by default and take about
ten minutes on one thread, so they can also run in parts (--part K/N, any order, any machine) that --merge
joins after checking every part ran the same code and settings on its own players. The other checks (O2, O3,
O4, O6 and the details) run in the merge, or in the one-process run.

--real reports the pre-registered court test when two real sessions exist (report only, labelled MEASURED for
one player); until then it says so and exits 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from model import synthetic
from model.data import FEATURE_SETS
from model.evaluate import SHUFFLES
from onboarding import known, simulate
from onboarding.bayes import MC, Posterior, decision_information, prior_precision, two_option_gain
from onboarding.boot import NEVER, Boot, count_interval, difference_interval, m2_draws, trial_draws
from onboarding.engine import Engine, Setup, make_setup
from onboarding.io import OnboardingIOError, default_report, real_sessions, write_json
from onboarding.metrics import (
    SENSORS, measure_orders, render as render_metrics, run_curve, session_setup, synthetic_setup,
)
from onboarding.plan import CONFOUND, DIRECTION_BAR, FAULTS, PlanError, trial_cap, wall_target
from onboarding.policies import POLICIES, Planner, cards_from, deal_all
from onboarding.replay import render as render_replay
from onboarding.replay import replay

PACKAGE = Path(__file__).resolve().parent
MIN_PLAYERS = 100
O1_RATIO, O1_NOT_WORSE = 0.75, 0.80
O2_TOLERANCE, O2_MIN_BITS, O2_CONFIGS = 0.05, 0.05, 20
O5_NEVER = 0.95
O6_SECONDS = 20.0
O8_POSITIVE, O8_INCLUDES_ZERO = 0.80, 0.90
FAULTS_FIRST = "faults first"  # a hand-written order for the REPORT only: warm-up, the four fault blocks, the rest
O8_WORLDS = {"standard": "watch-informative", "watch-noise": "watch pure noise"}
CONFIRM_PLAYERS = 2  # players whose camera-alone and watch-alone M2 the real chooser confirms (O8 detail)
PLAYER_BOOT = 2000  # resamples of the players for the population intervals


class ValidateError(ValueError):
    """The parts given to --merge don't belong together, or the arguments don't fit."""


# ---- one simulated player ----------------------------------------------------------------------------------

def m2_point(engine: Engine, order: list[str]) -> float:
    """M2 along an order, asking the chooser only until each block's verdict is certain. NEVER if not reached."""
    G = len(engine.setup.trials)
    for k in range(1, len(order) + 1):
        st = engine.step(order[:k], gate=False, trials="decide")
        if st.direction(G):
            return float(st.n)
    return NEVER


def m1_point(engine: Engine, order: list[str]) -> float:
    """M1 along an order: the repo's gate (1,000 shuffles) after each block until it passes."""
    for k in range(1, len(order) + 1):
        st = engine.step(order[:k], gate=True, trials="none")
        if st.gate is not None and st.gate.passes:
            return float(st.n)
    return NEVER


def faults_first(order: list[str]) -> list[str]:
    faults = [b for b in FAULTS if b in order[1:]]
    return [order[0], *faults, *(b for b in order[1:] if b not in faults)]


def watch_saving(setup: Setup, boot: Boot) -> dict[str, Any]:
    """O8 for one player and world: M2(camera) - M2(both) with its paired interval, or why none is computed.
    When the camera alone can't name the right fix on enough trials (plan.trial_cap), its M2 is never by
    construction and the chooser isn't run."""
    caps = {s: trial_cap(FEATURE_SETS[s], setup.trials) for s in SENSORS}
    out: dict[str, Any] = {"caps": caps, "trials": len(setup.trials)}
    if caps["camera"] < DIRECTION_BAR - 1e-12:
        out.update(computed=False, m2_camera="never by construction",
                   why=f"the camera alone can name the right fix on at most {caps['camera']:.0%} of the trials")
        return out
    G = len(setup.trials)
    curves = {s: run_curve(Engine(setup, FEATURE_SETS[s]), "as played", setup.blocks, gate=False)
              for s in ("camera", "both")}
    a, b = curves["camera"].m2(G), curves["both"].m2(G)
    out.update(m2_camera=a, m2_both=b)
    if math.isinf(a) or math.isinf(b):
        out.update(computed=False, why="M2 is never for " + " and ".join(
            s for s, v in (("camera", a), ("both", b)) if math.isinf(v)))
        return out
    idx = trial_draws(setup.trials, boot.trials, boot.seed)
    ns = curves["both"].ns
    lo, hi, _ = difference_interval(m2_draws(curves["camera"].right(), ns, idx),
                                    m2_draws(curves["both"].right(), ns, idx))
    out.update(computed=True, saving=a - b, interval=[lo, hi])
    return out


def player_record(index: int, seed: int, per_block: int, mc: MC, boot: Boot) -> dict[str, Any]:
    """Everything the population checks need from one simulated player (MOCK)."""
    t0 = time.perf_counter()
    _, d1, d2 = simulate.player_days(index, seed, "standard", per_block)
    setup = make_setup(d1, d2)
    engine = Engine(setup, FEATURE_SETS["both"])
    deals = deal_all(cards_from(setup.train), Planner(target=setup.target, mc=mc), seed=index)
    orders = {p: d.order for p, d in deals.items()}
    orders[FAULTS_FIRST] = faults_first(setup.blocks)
    m2 = {p: m2_point(engine, o) for p, o in orders.items()}
    m1 = m1_point(engine, setup.blocks)
    full = engine.step(setup.blocks, gate=False, trials="none")
    df = deals["decision-focused"].choices
    standard = {"m2": m2, "m1_fixed": m1, "orders": orders, "trials": len(setup.trials), "n_full": full.n,
                "mae_full": full.err.mean(axis=0).tolist(), "average_mae_full": full.avg_err.mean(axis=0).tolist(),
                "df_certain_after_warmup": bool(df and df[0].detail.get("certain")),
                "df_entropy_after_warmup": float(sum(df[0].detail["entropy_now_bits"].values())) if df else None,
                "o8": watch_saving(setup, boot)}
    _, n1, n2 = simulate.player_days(index, seed, "null", per_block)
    null = make_setup(n1, n2)
    _, w1, w2 = simulate.player_days(index, seed, "watch-noise", per_block)
    noise = make_setup(w1, w2)
    return {"index": int(index), "standard": standard,
            "null": {"m1_fixed": m1_point(Engine(null, FEATURE_SETS["both"]), null.blocks)},
            "watch-noise": {"o8": watch_saving(noise, boot)},
            "fits": engine.fits, "seconds": round(time.perf_counter() - t0, 2)}


# ---- the population ----------------------------------------------------------------------------------------

def config(players: int, seed: int, per_block: int, mc: MC, boot: Boot) -> dict[str, Any]:
    """What a part must share with the others to be merged: settings and a fingerprint of this package's code."""
    code = hashlib.sha256()
    for f in sorted(PACKAGE.glob("*.py")):
        code.update(f.name.encode() + b"\0" + f.read_bytes())
    return {"players": int(players), "seed": int(seed), "per_block": int(per_block), "mc": asdict(mc),
            "boot": asdict(boot), "shuffles": SHUFFLES, "population": dict(simulate.POPULATION),
            "code": code.hexdigest()[:16]}


def run_players(indices: list[int], seed: int, per_block: int, mc: MC, boot: Boot,
                progress: bool = True) -> list[dict[str, Any]]:
    records = []
    t0 = time.perf_counter()
    for k, i in enumerate(indices, start=1):
        records.append(player_record(i, seed, per_block, mc, boot))
        if progress and (k % 10 == 0 or k == len(indices)):
            print(f"  ... {k} of {len(indices)} players done ({time.perf_counter() - t0:.0f} s)", file=sys.stderr,
                  flush=True)
    return records


def _arr(records: list[dict[str, Any]], get) -> np.ndarray:
    return np.array([float(get(r)) for r in records], dtype=float)


def median_draws(values: dict[str, np.ndarray], draws: int, seed: int) -> dict[str, np.ndarray]:
    """Medians on resamples of the players, the same resamples for every array (paired)."""
    n = len(next(iter(values.values())))
    pick = np.random.default_rng([int(seed), 41]).integers(0, n, size=(draws, n))
    return {k: np.median(v[pick], axis=1) for k, v in values.items()}


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b for hit counts that may be NEVER: never / count = inf, count / never = 0, never / never = nan."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(np.isinf(b), np.where(np.isinf(a), np.nan, 0.0), a / b)
    return r


def _fmt(v: float, digits: int = 0) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "undefined"
    if math.isinf(v):
        return "never"
    return f"{v:.{digits}f}"


def population(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """The population numbers behind O1, O5, O7, O8 and the headline."""
    names = (*POLICIES, FAULTS_FIRST)
    m2 = {p: _arr(records, lambda r, p=p: r["standard"]["m2"][p]) for p in names}
    extra = {"m1_fixed": _arr(records, lambda r: r["standard"]["m1_fixed"]),
             "mae_height": _arr(records, lambda r: r["standard"]["mae_full"][0]),
             "mae_sideways": _arr(records, lambda r: r["standard"]["mae_full"][1])}
    draws = median_draws({**m2, **extra}, PLAYER_BOOT, seed)
    med = {k: float(np.median(v)) for k, v in {**m2, **extra}.items()}
    iv = {k: count_interval(d) for k, d in draws.items()}
    ratio = float(_ratio(np.array([med["decision-focused"]]), np.array([med["fixed"]]))[0])
    ratio_d = _ratio(draws["decision-focused"], draws["fixed"])
    ratio_iv = count_interval(ratio_d[~np.isnan(ratio_d)]) if np.any(~np.isnan(ratio_d)) else (math.nan, math.nan)
    df, rnd, dopt, fixed = m2["decision-focused"], m2["random"], m2["d-optimal"], m2["fixed"]
    o8 = {}
    for world in O8_WORLDS:
        rows = [r[world]["o8"] for r in records]
        computed = [w for w in rows if w["computed"]]
        o8[world] = {
            "players": len(rows), "computed": len(computed),
            "positive_excluding_zero": sum(1 for w in computed if w["interval"][0] > 0),
            "includes_zero": sum(1 for w in computed if w["interval"][0] <= 0 <= w["interval"][1]),
            "never_by_construction": sum(1 for w in rows if w.get("m2_camera") == "never by construction"),
            "camera_caps": sorted({round(w["caps"]["camera"], 3) for w in rows}),
            "watch_caps": sorted({round(w["caps"]["watch"], 3) for w in rows}),
            "both_caps": sorted({round(w["caps"]["both"], 3) for w in rows}),
        }
    return {
        "players": len(records), "median": med, "interval": iv, "ratio": ratio, "ratio_interval": ratio_iv,
        "df_not_worse_than_random": float(np.mean(df <= rnd)),
        "df_and_random_both_never": int(np.sum(np.isinf(df) & np.isinf(rnd))),
        "df_same_as_fixed": int(np.sum(df == fixed)),
        "df_order_same_as_fixed": sum(r["standard"]["orders"]["decision-focused"] == r["standard"]["orders"]["fixed"]
                                      for r in records),
        "df_certain_after_warmup": sum(r["standard"]["df_certain_after_warmup"] for r in records),
        "df_vs_dopt": {"better": int(np.sum(df < dopt)), "same": int(np.sum(df == dopt)),
                       "worse": int(np.sum(df > dopt))},
        "never": {p: int(np.sum(np.isinf(v))) for p, v in m2.items()},
        "null_m1_never": float(np.mean([math.isinf(r["null"]["m1_fixed"]) for r in records])),
        "null_m1_never_count": sum(math.isinf(r["null"]["m1_fixed"]) for r in records),
        "o8": o8,
        "seconds_per_player": float(np.mean([r["seconds"] for r in records])),
    }


# ---- checks ------------------------------------------------------------------------------------------------

def check(cid: str, what: str, value: str, bar: str, status: str, **data: Any) -> dict[str, Any]:
    return {"id": cid, "what": what, "value": value, "bar": bar, "status": status, "label": "MOCK",
            "report_only": True, **data}


def population_checks(pop: dict[str, Any]) -> list[dict[str, Any]]:
    P = pop["players"]
    med, iv = pop["median"], pop["interval"]
    enough = P >= MIN_PLAYERS
    short = "" if enough else f"; only {P} players, the bar needs at least {MIN_PLAYERS}"

    def m(p: str) -> str:
        return f"{_fmt(med[p], 1)} ({_fmt(iv[p][0], 1)} to {_fmt(iv[p][1], 1)})"

    r_ok = (not math.isnan(pop["ratio"])) and pop["ratio"] <= O1_RATIO
    o1 = r_ok and pop["df_not_worse_than_random"] >= O1_NOT_WORSE and enough
    rows = [check(
        "O1", "Decision-focused order reaches M2 in at most 0.75 x the fixed plan's hits (median over players) and "
              "is not worse than random in at least 80% of players",
        f"median M2 decision-focused {m('decision-focused')} vs fixed {m('fixed')} clean hits, ratio "
        f"{_fmt(pop['ratio'], 2)} (90% interval {_fmt(pop['ratio_interval'][0], 2)} to "
        f"{_fmt(pop['ratio_interval'][1], 2)}); not worse than random in {pop['df_not_worse_than_random']:.0%} of {P} "
        f"players{short}",
        f"ratio <= {O1_RATIO} and not worse than random in >= {O1_NOT_WORSE:.0%} of >= {MIN_PLAYERS} players",
        "PASS" if o1 else "FAIL")]
    o5 = pop["null_m1_never"] >= O5_NEVER and enough
    rows.append(check(
        "O5", "In a null world (balls shuffled between swings) M1 is never for nearly every player",
        f"M1 never for {pop['null_m1_never_count']} of {P} players ({pop['null_m1_never']:.0%}){short}",
        f">= {O5_NEVER:.0%} of >= {MIN_PLAYERS} players", "PASS" if o5 else "FAIL"))
    vs = pop["df_vs_dopt"]
    rows.append(check(
        "O7", "D-optimal against decision-focused (report)",
        f"median M2 d-optimal {m('d-optimal')} vs decision-focused {m('decision-focused')} clean hits; "
        f"decision-focused fewer hits for {vs['better']}, the same for {vs['same']}, more for {vs['worse']} of {P} "
        f"players; decision-focused is {'better' if med['decision-focused'] < med['d-optimal'] else 'not better'} "
        "on the median", "none (report)", "REPORT"))
    for world, words in O8_WORLDS.items():
        w = pop["o8"][world]
        if world == "standard":
            share = w["positive_excluding_zero"] / max(P, 1)
            ok = share >= O8_POSITIVE and enough
            value = (f"{w['positive_excluding_zero']} of {P} players have a saving above 0 with its interval "
                     f"excluding 0; a saving was computed for {w['computed']} of {P}")
            bar = f"positive saving, interval excluding 0, in >= {O8_POSITIVE:.0%} of players"
        else:
            share = w["includes_zero"] / max(P, 1)
            ok = share >= O8_INCLUDES_ZERO and enough
            value = (f"{w['includes_zero']} of {P} players have a saving interval that includes 0; a saving was "
                     f"computed for {w['computed']} of {P}")
            bar = f"interval includes 0 in >= {O8_INCLUDES_ZERO:.0%} of players"
        if w["never_by_construction"]:
            value += (f"; M2 for the camera alone is never by construction for {w['never_by_construction']} "
                      f"(it can name the fix on at most {max(w['camera_caps']):.0%} of the trials, the bar needs "
                      f"{DIRECTION_BAR:.0%}), so no difference is computed")
        rows.append(check(f"O8{'a' if world == 'standard' else 'b'}",
                          f"Hits saved by adding the watch, M2(camera) - M2(both), in the {words} world",
                          value, bar, "PASS" if ok else "FAIL"))
    return rows


def headline(pop: dict[str, Any]) -> dict[str, Any]:
    med, iv = pop["median"], pop["interval"]
    best = min(POLICIES, key=lambda p: (med[p], POLICIES.index(p)))

    def m(p: str) -> str:
        return f"{_fmt(med[p], 1)} (90% interval {_fmt(iv[p][0], 1)} to {_fmt(iv[p][1], 1)})"

    value = (f"median M2 over {pop['players']} players: fixed {m('fixed')}, random {m('random')}, d-optimal "
             f"{m('d-optimal')}, decision-focused {m('decision-focused')} clean hits; best policy {best}. "
             f"Hand-written '{FAULTS_FIRST}' order (not a policy): {m(FAULTS_FIRST)}. Median M1 (fixed order) "
             f"{m('m1_fixed')}. Median held-out MAE at the full session: wall height {med['mae_height']:.3f} m, wall "
             f"sideways {med['mae_sideways']:.3f} m. Never reached M2: " +
             ", ".join(f"{p} {n}" for p, n in pop["never"].items()) +
             f". Decision-focused already certain after the warm-up for {pop['df_certain_after_warmup']} players; "
             f"its order equals the fixed plan for {pop['df_order_same_as_fixed']}")
    return check("R1", "Headline: hits a new player needs before the advice can be trusted (report)", value,
                 "none (report)", "REPORT", best=best)


def o2_check(configs: int = O2_CONFIGS, seed: int = 0, outer: int = 8000, inner: int = 512,
             now: int = 400_000) -> dict[str, Any]:
    """The Monte Carlo decision information against the two-option closed form, on random linear-Gaussian
    configurations whose closed-form gain is at least O2_MIN_BITS."""
    rng = np.random.default_rng([int(seed), 31])
    rows, tries = [], 0
    while len(rows) < configs and tries < 50 * configs:
        tries += 1
        d, hits = 4, 19
        D0 = np.column_stack([np.ones(hits), rng.normal(0.0, 1.0, (hits, d - 1))])
        V = np.linalg.inv(prior_precision(d) + D0.T @ D0)
        s2 = float(rng.uniform(0.005, 0.05))
        c = np.concatenate([[0.0], rng.normal(0.0, 1.0, d - 1)])
        s_now = math.sqrt(s2 * float(c @ V @ c))
        m = rng.normal(0.0, 1.0, d)
        m += c * (rng.uniform(-1.5, 1.5) * s_now - float(c @ m)) / float(c @ c)  # c.m within 1.5 sd of zero
        shift = rng.normal(0.0, 1.5, d - 1)
        D = np.column_stack([np.ones(hits), shift + rng.normal(0.0, 0.5, (hits, d - 1))])
        cf = two_option_gain(m, s2 * V, c, D, s2)
        if cf < O2_MIN_BITS:
            continue
        post = Posterior(m=m, V=V, a=10.0, b=9.0 * s2)

        def decide(beta: np.ndarray, c: np.ndarray = c) -> np.ndarray:
            return (beta @ c > 0).astype(int)[..., None]

        mc = decision_information([post], D[None], decide, 2, np.random.default_rng([int(seed), 32, len(rows)]),
                                  outer=outer, inner=inner, now_draws=now)
        rows.append({"closed_form_bits": cf, "monte_carlo_bits": mc, "relative_error": abs(mc - cf) / cf})
    worst = max(r["relative_error"] for r in rows)
    ok = worst <= O2_TOLERANCE and len(rows) == configs
    return check("O2", "The closed-form information gain for two options agrees with the Monte Carlo estimate",
                 f"largest relative difference {worst:.1%} over {len(rows)} configurations (closed form "
                 f"{min(r['closed_form_bits'] for r in rows):.2f} to {max(r['closed_form_bits'] for r in rows):.2f} "
                 f"bits; Monte Carlo {outer} x {inner} draws)",
                 f"<= {O2_TOLERANCE:.0%} on {configs} configurations of at least {O2_MIN_BITS} bits",
                 "PASS" if ok else "FAIL", configs=rows)


def o3_check(shuffles: int = SHUFFLES, seed: int = 0) -> dict[str, Any]:
    """Known-answer tables through the real gate and chooser give exactly the answers they were built to give."""
    results, ok = [], True
    for case in known.CASES:
        tr, te = known.known_days(case, seed)
        setup = make_setup(tr, te, shuffles=shuffles)
        curve = run_curve(Engine(setup, FEATURE_SETS["both"]), "as played", setup.blocks, gate=True, trials="decide")
        got = (curve.m1(), curve.m2(len(setup.trials)))
        good = got == (case.m1, case.m2)
        ok &= good
        results.append({"case": case.name, "expected": [case.m1, case.m2], "got": list(got), "exact": good})
    value = "; ".join(f"{r['case']}: M1 {_fmt(r['got'][0])} (built {_fmt(r['expected'][0])}), M2 "
                      f"{_fmt(r['got'][1])} (built {_fmt(r['expected'][1])})" for r in results)
    return check("O3", "Tables built so that M1 and M2 are known give exactly those answers", value,
                 f"exact on all {len(known.CASES)} tables", "PASS" if ok else "FAIL", cases=results)


def o4_o6_checks(boot: Boot) -> tuple[list[dict[str, Any]], list[str]]:
    """O4: the replay on model.synthetic.session(), labelled MOCK, with all four policies. O6: one simulated
    player's full replay (both days made, four policies dealt, M1 to M3 with intervals after every block)."""
    t0 = time.perf_counter()
    setup = synthetic_setup()
    res = replay(setup, ("both",), boot)
    text = render_replay(res, setup.label)
    t_synth = time.perf_counter() - t0
    summaries = res["curves"]["both"]
    labels = {setup.label, res["notes"]["label"], *(s["label"] for s in summaries.values())}
    missing = [p for p in POLICIES if p not in summaries or f"   {p} " not in text]
    o4 = labels == {"MOCK"} and not missing and text.count(CONFOUND) >= 2
    rows = [check("O4", "The replay runs on model.synthetic.session(), labelled MOCK, and prints all four policies",
                  f"labels {sorted(labels)}; policies printed {len(POLICIES) - len(missing)} of {len(POLICIES)}; "
                  f"confound printed {text.count(CONFOUND)} times; took {t_synth:.1f} s",
                  "MOCK only, four policies, confound stated", "PASS" if o4 else "FAIL")]
    t0 = time.perf_counter()
    setup6 = synthetic_setup(sim_player=0)
    replay(setup6, ("both",), boot)
    t6 = time.perf_counter() - t0
    rows.append(check("O6", "One player's full replay (four policies, M1 to M3 with intervals after every block)",
                      f"{t6:.1f} s for simulated player 0 (standard world, {boot.gate} gate reruns for M1's "
                      f"interval); {t_synth:.1f} s for model.synthetic.session()", f"<= {O6_SECONDS:.0f} s",
                      "PASS" if t6 <= O6_SECONDS else "FAIL", seconds=t6))
    return rows, text.splitlines()


def synthetic_offset() -> dict[str, Any]:
    """Where model/synthetic.py's usual swing lands against its own target (why M2 there is never)."""
    table = synthetic.session()
    tx, ty = wall_target(table.geometry)
    normal = [r for r in table.rows if r["block"] == "normal" and r.get("clean")]
    wy = float(np.mean([r["wall_y_m"] for r in normal]))
    wx = float(np.mean([r["wall_x_m"] for r in normal]))
    return check("R2", "model/synthetic.py's usual swing against its own target (report)",
                 f"the normal block lands at {wx:.2f} m from the forehand wall and {wy:.2f} m high; the target is "
                 f"{tx:.2f} m and {ty:.2f} m, so the usual ball is {ty - wy:.2f} m low and a fix that raises the ball "
                 "wins for most faults: the repo's own synthetic session can't reach M2 (see the replay), which is "
                 "why the simulator aims each player at the target", "none (report)", "REPORT")


def o8_confirm(seed: int, boot: Boot, players: int = CONFIRM_PLAYERS) -> tuple[dict[str, Any], list[str]]:
    """The real chooser on the camera alone, the watch alone and both, along the plan, for a few players in each
    O8 world: the camera alone and the watch alone never reach M2, as plan.trial_cap says they can't."""
    lines, seen = [], []
    for world in O8_WORLDS:
        for i in range(players):
            setup = synthetic_setup(seed, sim_player=i, world=world)
            res = measure_orders(setup, SENSORS, {"as played": setup.blocks}, Boot(trials=boot.trials,
                                                                                   blocks=boot.blocks, gate=0))
            for s in SENSORS:
                c = res["curves"][s]["as played"]
                best = max(st["right"] for st in c["steps"])
                seen.append({"world": world, "player": i, "sensors": s, "m2": c["m2"]["value"],
                             "best_right": best, "trials": c["steps"][0]["trials"], "cap": c["m2"]["cap"]})
            if i == 0:
                lines.append(f"  O8 detail, simulated player 0, {O8_WORLDS[world]} world ({world}):")
                lines.extend("  " + ln for ln in render_metrics(res, "").splitlines()[1:] if "LADDER" in ln or
                             ln.startswith("   ") and not ln.startswith("     "))
    capped = [r for r in seen if r["cap"] < DIRECTION_BAR]
    ok = all(r["m2"] == "never" and r["best_right"] <= r["cap"] * r["trials"] for r in capped)
    value = "; ".join(f"{r['world']} p{r['player']} {r['sensors']}: best {r['best_right']}/{r['trials']} right, M2 "
                      f"{r['m2']}" for r in seen)
    return check("R3", "The real chooser confirms that the camera alone and the watch alone can't reach M2 "
                       "(report)", value + ("" if ok else "; NOT as plan.trial_cap says"), "none (report)",
                 "REPORT", confirmed=ok, runs=seen), lines


# ---- output ------------------------------------------------------------------------------------------------

def line(c: dict[str, Any]) -> str:
    return f"{c['id']:<4s} {c['status']:<6s} {c['what']}. Measured: {c['value']}. Bar: {c['bar']}."


def report(rows: list[dict[str, Any]], details: list[str], cfg: dict[str, Any], seconds: float) -> str:
    out = ["ONBOARDING VALIDATE --synthetic (MOCK: simulated players and made-up tables; report only)",
           f"  players {cfg['players']}, seed {cfg['seed']}, {cfg['per_block']} hits per block, gate shuffles "
           f"{cfg['shuffles']}, Monte Carlo {cfg['mc']['designs']} x {cfg['mc']['outer']} x {cfg['mc']['inner']}, "
           f"code {cfg['code']}", ""]
    out.extend(line(c) for c in rows)
    fails = [c["id"] for c in rows if c["status"] == "FAIL"]
    out.append("")
    out.append(f"  {len(fails)} FAILED: {', '.join(fails)}" if fails else "  every check passed")
    out.append(f"  took {seconds:.0f} s on one thread{'' if seconds <= 240 else ' (more than the 4-minute target)'}")
    if details:
        out.append("")
        out.append("DETAILS")
        out.extend(details)
    return "\n".join(out)


def parse_part(text: str) -> tuple[int, int]:
    try:
        k, n = (int(x) for x in text.split("/"))
    except ValueError as exc:
        raise ValidateError(f"--part takes K/N, for example 1/3, not {text!r}") from exc
    if not 1 <= k <= n:
        raise ValidateError(f"--part {text}: K must be between 1 and N")
    return k, n


def load_parts(paths: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg, records = None, []
    for p in paths:
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidateError(f"can't read part {p}: {exc}") from exc
        if cfg is None:
            cfg = data["config"]
        elif data["config"] != cfg:
            raise ValidateError(f"part {p} ran other code or settings than the first part; run every part again "
                                "with the same version")
        records.extend(data["records"])
    if cfg is None:
        raise ValidateError("--merge needs at least one part")
    if cfg != config(cfg["players"], cfg["seed"], cfg["per_block"], MC(**cfg["mc"]), Boot(**cfg["boot"])):
        raise ValidateError("the parts ran other code or settings than this version; run them again")
    got = sorted(r["index"] for r in records)
    if got != list(range(cfg["players"])):
        raise ValidateError(f"the parts hold {len(got)} players, expected each of 0 to {cfg['players'] - 1} once")
    for r in records:  # JSON wrote infinite counts as "never"
        _never_back(r)
    return cfg, sorted(records, key=lambda r: r["index"])


def _never_back(x: Any) -> Any:
    if isinstance(x, dict):
        for k, v in x.items():
            x[k] = NEVER if v == "never" else _never_back(v)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            x[i] = NEVER if v == "never" else _never_back(v)
    return x


def synthetic_main(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    mc, boot = MC(), Boot(gate=args.boot_gate)
    if args.merge:
        cfg, records = load_parts(args.merge)
    else:
        cfg = config(args.players, args.seed, args.per_block, mc, boot)
        indices = list(range(args.players))
        if args.part:
            k, n = parse_part(args.part)
            if not args.json:
                raise ValidateError("--part needs --json PATH to write its players to")
            indices = [i for i in indices if i % n == k - 1]
            records = run_players(indices, args.seed, args.per_block, mc, boot)
            write_json(Path(args.json), {"config": cfg, "part": args.part, "records": records, "label": "MOCK",
                                         "report_only": True})
            print(f"PART {args.part}: {len(records)} players ({indices[0]} to {indices[-1]}, every {n}th) in "
                  f"{time.perf_counter() - t0:.0f} s, written to {args.json}. Join the parts with --merge; a part "
                  "alone is no verdict (MOCK, report only).")
            return 0
        records = run_players(indices, args.seed, args.per_block, mc, boot)
    pop = population(records, cfg["seed"])
    rows = population_checks(pop)
    rows.insert(1, o2_check())
    rows.insert(2, o3_check())
    o46, replay_lines = o4_o6_checks(boot)
    rows[3:3] = o46
    rows.append(headline(pop))
    rows.append(synthetic_offset())
    r3, o8_lines = o8_confirm(cfg["seed"], boot)
    rows.append(r3)
    rows.sort(key=lambda c: (c["id"][0] != "O", c["id"]))
    details = [f"  population: {pop['players']} players, {pop['seconds_per_player']:.1f} s each on average; "
               f"decision-focused and random both never for {pop['df_and_random_both_never']} players (counted as "
               "not worse)",
               *o8_lines, "", "  O4 replay on model.synthetic.session():", *("  " + ln for ln in replay_lines)]
    seconds = time.perf_counter() - t0
    print(report(rows, details, cfg, seconds))
    if args.json:
        path = default_report("validate") if args.json == "" else Path(args.json)
        write_json(path, {"command": "validate --synthetic", "label": "MOCK", "report_only": True, "config": cfg,
                          "checks": rows, "population": pop, "seconds": seconds})
        print(f"\nJSON report: {path}")
    return 1 if any(c["status"] == "FAIL" for c in rows) else 0


def real_main(args: argparse.Namespace) -> int:
    sessions = real_sessions()
    if args.session and args.test_session:
        pair = (args.session, args.test_session)
    elif len(sessions) >= 2:
        pair = (sessions[0], sessions[1])
    else:
        found = ", ".join(sessions) if sessions else "none"
        print("ONBOARDING VALIDATE --real (report only): no court session with a hit table exists yet "
              f"(processed sessions with a hits.parquet: {found}). The court test needs two: Saturday's data day to "
              "train on and Sunday's session to score on. Nothing to check yet; see docs/frontier/ONBOARDING.md, "
              "section 4, for the command to run once they exist.")
        return 0
    setup = session_setup(*pair)
    res = replay(setup, SENSORS, Boot(gate=args.boot_gate))
    print(f"ONBOARDING VALIDATE --real (report only, {setup.label} for one player): the pre-registered court test "
          f"on {pair[0]} (training day) and {pair[1]} (held-out day).")
    print(render_replay(res, setup.label))
    both = res["curves"]["both"]
    df, fixed = both["decision-focused"]["m2"]["value"], both["fixed"]["m2"]["value"]
    verdict = ("not testable: M2 is never for both orders" if df == fixed == "never" else
               "supported" if (fixed == "never" and df != "never") or (df != "never" and fixed != "never" and
                                                                      df < fixed) else "not supported")
    print(f"\nPREDICTION (written down before the session): decision-focused ordering reaches M2 in fewer hits than "
          f"the order as played. Decision-focused {df}, as played {fixed}: {verdict}. {setup.label} for one player "
          f"and nothing more. {CONFOUND}")
    if args.json is not None:
        path = default_report("validate-real") if args.json == "" else Path(args.json)
        write_json(path, {"command": "validate --real", "label": setup.label, "report_only": True, **res})
        print(f"\nJSON report: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m onboarding.validate", description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--real", action="store_true", help="the court test, once two real sessions exist")
    ap.add_argument("--players", type=int, default=MIN_PLAYERS, help="simulated players (default 100)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-block", type=int, default=simulate.PER_BLOCK)
    ap.add_argument("--boot-gate", type=int, default=Boot.gate, help="gate reruns for M1's interval in replays")
    ap.add_argument("--part", help="K/N: run only every Nth player starting at K - 1, and write them to --json")
    ap.add_argument("--merge", nargs="+", metavar="PART", help="join parts written by --part")
    ap.add_argument("--session", help="with --real: the training day")
    ap.add_argument("--test-session", help="with --real: the held-out day")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH", help="also write the table as JSON")
    args = ap.parse_args(argv)
    try:
        if args.real:
            return real_main(args)
        if args.part and args.merge:
            raise ValidateError("give --part or --merge, not both")
        return synthetic_main(args)
    except (ValidateError, PlanError, OnboardingIOError) as exc:
        print(f"onboarding.validate: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
