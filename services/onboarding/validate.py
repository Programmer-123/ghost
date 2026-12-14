"""Every onboarding pass bar, measured and printed one line a check, and the pre-registered court test. Owner: aryan.

    python -m onboarding.validate --synthetic [--seed-set K] [--players 100] [--json [PATH]]
    python -m onboarding.validate --real [--session NAME --test-session NAME] [--json [PATH]]

A line reads: the check's id, PASS, FAIL, REPORT, NOT RUN or UNDECIDED, its label, what it checks, the value
measured and the bar. REPORT means there is no bar: the number is printed for the reader. A PASS within 10% of its
bar says MARGINAL. Everything --synthetic prints is MOCK (simulated players and made-up tables); the settings
nobody measured are printed first, marked ASSUMED.

Exit codes. --synthetic: 1 when any check FAILs, else 0. --real: 1 when the court test is falsified; 3 when it
gave no verdict (no pair of data sessions, too few usable hits, or both orders never reach M2), because nothing
was decided; 0 only when the prediction was supported. --real never exits 0 after comparing nothing. 2: bad
arguments, an input that can't be read, or an input the court path stops on (any ValueError, such as a warm-up
the scale can't be set from): an error, never a verdict.

Seed set 0 is the pre-registered run: the seeds of the snapshot 19d6735, kept as they were. --seed-set 1 and up
re-run every check on fresh seeds, to show which results hold.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from coach.hits import HitTable
from model import synthetic
from model.data import FEATURE_SETS, FEATURES, ModelDataError, dataset
from model.evaluate import SHUFFLES
from onboarding import bayes, known, simulate
from onboarding.bayes import MC, Posterior, decision_information_se, prior_precision, two_option_gain
from onboarding.boot import NEVER, Boot, count_interval
from onboarding.engine import CHOOSER, GATE_DECIDE, GATE_VERDICTS, OUTCOMES, Engine, make_setup
from onboarding.io import COURT_ROLE, REPORT_DIR, check_readable, load_session, real_sessions
from onboarding.io import write_json
from onboarding.metrics import ZERO_WIDTH, ZERO_WIDTH_NOTE, fmt_interval, run_curve, session_setup, synthetic_setup
from onboarding.plan import CONFOUND, FAULTS, TRIAL_BALLS, trials_from, wall_target
from onboarding.policies import POLICIES, Planner, cards_from, deal_all
from onboarding.replay import render as render_replay
from onboarding.replay import replay
from onboarding.text import wrap

PASS, FAIL, REPORT, NOT_RUN, UNDECIDED = "PASS", "FAIL", "REPORT", "NOT RUN", "UNDECIDED"
MOCK, MEASURED, ASSUMED = "MOCK", "MEASURED", "ASSUMED"
NO_NUMBERS = "no numbers"  # the label of a NOT RUN line that read nothing, so it carries no number to label
BASE_BOOT_SEED = Boot.seed  # seed set 0: the snapshot's bootstrap seed
MIN_PLAYERS = 100
O1_RATIO, O1_NOT_WORSE = 0.75, 0.80
O2_TOLERANCE, O2_MIN_BITS, O2_CONFIGS = 0.05, 0.05, 20
O2_OUTER, O2_INNER, O2_NOW = 8000, 512, 400_000  # the snapshot's Monte Carlo sizes for O2 (the verdict)
O2_LOOK_OUTER = 32000  # REPORT only: 4 x the outer draws, chosen after seeing set 0's O2 fail; never the verdict
O5_NEVER = 0.95
O6_SECONDS = 20.0
PLAYER_BOOT = 2000  # resamples of the players for the population intervals
# The court test's minimum for a verdict, fixed on Tue 8 Dec 2026 before any court session with this plan exists.
COURT_MIN_BLOCKS = 4  # training day: the warm-up plus at least three cards, so the orders can differ
COURT_MIN_BLOCK_HITS = 5  # a block counts as played only with at least this many usable hits
COURT_MIN_TRIALS_PER_FAULT = 2  # held-out day: at least two 5-ball trials of each of late, early, open, closed
COURT_MIN_WARMUP_HITS = 2  # training day: the warm-up (its first block with a usable hit) sets each feature's scale


class ValidateError(ValueError):
    """The arguments don't fit together, or a check can't be run as asked."""


@dataclass(frozen=True)
class Check:
    """One line of the table."""

    id: str
    what: str
    value: str
    bar: str  # "" for a REPORT
    status: str
    label: str = MOCK
    marginal: bool = False  # a PASS within 10% of its bar
    numbers: dict[str, Any] = field(default_factory=dict)
    lines: tuple[str, ...] = ()

    def text(self) -> list[str]:
        bar = f"   bar: {self.bar}" if self.bar else ""
        mark = "   MARGINAL: within 10% of the bar" if self.marginal and self.status == PASS else ""
        return wrap(f"{self.id:<4} {self.status:<6} [{self.label}] {self.what}: {self.value}{bar}{mark}", indent=12)


def _verdict(ok: bool) -> str:
    return PASS if ok else FAIL


def near_max(value: float, bar: float) -> bool:
    """A value that must stay at most `bar` and sits within 10% of it."""
    return 0.9 * bar < value <= bar


def near_min_share(value: float, bar: float) -> bool:
    """A share that must reach `bar` and sits within 10% of it, or within half the room left to 100%, whichever is
    nearer the bar."""
    return bar <= value < bar + min(0.1 * bar, 0.5 * (1.0 - bar))


def _fmt(v: Any, digits: int = 0) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "undefined"
    if isinstance(v, str):
        return v
    if math.isinf(v):
        return "never"
    return f"{v:.{digits}f}"


# ---- seeds ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Seeds:
    """Every seed one validate run uses. Set 0 is the snapshot's; set k moves every one of them."""

    k: int
    sim: int  # simulate.draw_player and play_day
    policy_offset: int  # the random policy and the Monte Carlo of player i use seed i + policy_offset
    o2: int
    o3: int
    synthetic: int  # model.synthetic.session(seed) and its held-out twin (seed + 1)
    boot: int  # bootstrap draws of the replays
    players: int  # resamples of the players

    @property
    def boot_sizes(self) -> Boot:
        return Boot(seed=self.boot)


def seed_set(k: int) -> Seeds:
    if k < 0:
        raise ValidateError("--seed-set must be 0 or more")
    return Seeds(k=k, sim=k, policy_offset=1000 * k, o2=k, o3=k, synthetic=2 * k, boot=BASE_BOOT_SEED + 101 * k,
                 players=k)


EASY = ("the simulated features carry no measurement error (the model sees the very values the ball rule uses) and "
        "the ball is linear in them, so this MOCK world is easy")


def planted() -> dict[str, Any]:
    """The planted numbers every simulated player's version is scaled from (model/synthetic.py), ASSUMED."""
    return {
        "launch_slopes": {"speed_m_s_per_m_s_hand_speed": simulate.SPEED_PER_HAND,
                          "elevation_deg_per_deg_forearm_roll": simulate.ELEV_PER_ROLL,
                          "elevation_deg_per_m_contact_height": simulate.ELEV_PER_HEIGHT,
                          "direction_deg_per_m_hand_vs_front_foot": simulate.DIR_PER_HAND_FOOT,
                          "direction_deg_per_deg_shoulder_turn": simulate.DIR_PER_TURN},
        "ball_noise_sd": {"speed_m_s": simulate.NOISE["speed"], "elevation_deg": simulate.NOISE["elev"],
                          "direction_deg": simulate.NOISE["dir"]},
        "block_shifts": {b: dict(v) for b, v in simulate.BLOCKS.items() if v},
        "feature_measurement_error": "none",
    }


def planted_text(pl: dict[str, Any] | None = None) -> str:
    pl = pl or planted()
    sl, nz = pl["launch_slopes"], pl["ball_noise_sd"]
    shifts = ", ".join(f"{b} " + " ".join(f"{k} {v:+g}" for k, v in sh.items())
                       for b, sh in pl["block_shifts"].items())
    return (f"planted numbers (ASSUMED, model/synthetic.py, each scaled per player): launch slopes "
            f"{sl['elevation_deg_per_deg_forearm_roll']:g} deg/deg roll, "
            f"{sl['direction_deg_per_m_hand_vs_front_foot']:g} deg/m hand vs front foot, "
            f"{sl['elevation_deg_per_m_contact_height']:g} deg/m contact height, "
            f"{sl['direction_deg_per_deg_shoulder_turn']:g} deg/deg shoulder turn, "
            f"{sl['speed_m_s_per_m_s_hand_speed']:g} (m/s)/(m/s) hand speed; ball noise sd {nz['speed_m_s']:g} m/s "
            f"speed, {nz['elevation_deg']:g} deg elevation, {nz['direction_deg']:g} deg direction; block shifts "
            f"{shifts}")


def assumed() -> dict[str, Any]:
    """The settings nobody measured, every one ASSUMED, printed before the checks and saved with them."""
    return {
        "label": ASSUMED,
        "population_spread": dict(simulate.POPULATION),
        "planted": planted(),
        "easy_world": EASY,
        "aim": "each simulated player's usual swing lands on the target give or take aim_sd_m (simulate.py)",
        "prior": {"slope_variance_in_noise_units": bayes.SLOPE_PRIOR, "intercept_variance": bayes.INTERCEPT_PRIOR,
                  "noise_prior_sd_m": bayes.NOISE_PRIOR_SD, "noise_prior_a": bayes.NOISE_PRIOR_A},
        "block_model": {"unplayed_shift_sd_share": bayes.SHIFT_SD_SHARE,
                        "unknown_block_shift_sd": bayes.UNKNOWN_SHIFT_SD,
                        "execution_ratio_clip": list(bayes.EXECUTION_CLIP), "min_scale_share": bayes.MIN_SCALE_SHARE},
        "hits_per_block": simulate.PER_BLOCK, "unclean_per_day": simulate.UNCLEAN,
    }


def assumed_lines(a: dict[str, Any]) -> list[str]:
    pop = ", ".join(f"{k} {v:g}" for k, v in a["population_spread"].items())
    pr = a["prior"]
    bm = a["block_model"]
    return wrap(f"ASSUMED: population spreads {pop}; {planted_text(a['planted'])}; {a['easy_world']}; {a['aim']}; "
                f"prior: slope variance {pr['slope_variance_in_noise_units']:g} x noise, intercept variance "
                f"{pr['intercept_variance']:g} x noise, noise sd {pr['noise_prior_sd_m']:g} m (a = "
                f"{pr['noise_prior_a']:g}); an unplayed block's shift is unsure by "
                f"{bm['unplayed_shift_sd_share']:g} of its size; {a['hits_per_block']} hits per block, "
                f"{a['unclean_per_day']} unclean per day")


# ---- one simulated player ------------------------------------------------------------------------------------

def m2_point(engine: Engine, order: list[str]) -> tuple[float, int | None]:
    """(M2, blocks played) along an order, asking the chooser only until each block's verdict is certain.
    (NEVER, None) when the bar is not reached."""
    G = len(engine.setup.trials)
    for k in range(1, len(order) + 1):
        st = engine.step(order[:k], gate=False, trials="decide")
        if st.direction(G):
            return float(st.n), k
    return NEVER, None


def m1_point(engine: Engine, order: list[str]) -> float:
    """M1 along an order: the repo's gate (1,000 shuffles) after each block until it passes."""
    for k in range(1, len(order) + 1):
        st = engine.step(order[:k], gate=True, trials="none")
        if st.gate is not None and st.gate.passes:
            return float(st.n)
    return NEVER


def player_record(index: int, seeds: Seeds, per_block: int, mc: MC) -> dict[str, Any]:
    """Everything the population checks need from one simulated player (MOCK)."""
    t0 = time.perf_counter()
    _, d1, d2 = simulate.player_days(index, seeds.sim, "standard", per_block)
    setup = make_setup(d1, d2)
    engine = Engine(setup, FEATURE_SETS["both"])
    deals = deal_all(cards_from(setup.train), Planner(target=setup.target, mc=mc), seed=index + seeds.policy_offset)
    orders = {p: d.order for p, d in deals.items()}
    m2, blocks = {}, {}
    for p, o in orders.items():
        m2[p], blocks[p] = m2_point(engine, o)
    n_after = [int(len(engine.rows_for(setup.blocks[:k]))) for k in range(1, len(setup.blocks) + 1)]
    m1 = m1_point(engine, setup.blocks)
    full = engine.step(setup.blocks, gate=False, trials="none")
    df = deals["decision-focused"].choices
    standard = {"m2": m2, "m2_blocks": blocks, "m1_fixed": m1, "orders": orders, "trials": len(setup.trials),
                "n_after_blocks_fixed": n_after, "n_full": full.n,
                "mae_full": full.err.mean(axis=0).tolist(), "average_mae_full": full.avg_err.mean(axis=0).tolist(),
                "gate_route": full.gate.route if full.gate else (GATE_DECIDE if setup.label == MEASURED
                                                                 else GATE_VERDICTS),
                "df_certain_after_warmup": bool(df and df[0].detail.get("certain"))}
    _, n1, n2 = simulate.player_days(index, seeds.sim, "null", per_block)
    null = make_setup(n1, n2)
    return {"index": int(index), "standard": standard,
            "null": {"m1_fixed": m1_point(Engine(null, FEATURE_SETS["both"]), null.blocks)},
            "fits": engine.fits, "seconds": round(time.perf_counter() - t0, 2)}


def run_players(players: int, seeds: Seeds, per_block: int, mc: MC, progress: bool = True) -> list[dict[str, Any]]:
    records = []
    t0 = time.perf_counter()
    for i in range(players):
        records.append(player_record(i, seeds, per_block, mc))
        if progress and ((i + 1) % 20 == 0 or i + 1 == players):
            print(f"  ... {i + 1} of {players} players done ({time.perf_counter() - t0:.0f} s)", file=sys.stderr,
                  flush=True)
    return records


# ---- the population ------------------------------------------------------------------------------------------

def _arr(records: list[dict[str, Any]], get) -> np.ndarray:
    return np.array([float(get(r)) for r in records], dtype=float)


def median_draws(values: dict[str, np.ndarray], draws: int, seed: int) -> dict[str, np.ndarray]:
    """Medians on resamples of the players, the same resamples for every array (paired). A "never" is counted as
    infinitely many hits. A median over an even number of players is the mean of the two middle counts (so it can
    be a half count), and it is never when either middle count is; the intervals are order statistics of these
    medians (count_interval, no interpolation). So a never is never averaged with a count into a finite number."""
    n = len(next(iter(values.values())))
    pick = np.random.default_rng([int(seed), 41]).integers(0, n, size=(draws, n))
    return {k: np.median(v[pick], axis=1) for k, v in values.items()}


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b for hit counts that may be NEVER: never / count = inf, count / never = 0, never / never = nan."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isinf(b), np.where(np.isinf(a), np.nan, 0.0), a / b)


def _blocks_histogram(records: list[dict[str, Any]], policy: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        k = r["standard"]["m2_blocks"][policy]
        key = "never" if k is None or (isinstance(k, float) and math.isinf(k)) else str(int(k))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (kv[0] == "never", int(kv[0]) if kv[0] != "never" else 0)))


def population(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    """The population numbers behind O1, O5, O7 and the reports."""
    m2 = {p: _arr(records, lambda r, p=p: r["standard"]["m2"][p]) for p in POLICIES}
    extra = {"m1_fixed": _arr(records, lambda r: r["standard"]["m1_fixed"]),
             "mae_height": _arr(records, lambda r: r["standard"]["mae_full"][0]),
             "mae_sideways": _arr(records, lambda r: r["standard"]["mae_full"][1]),
             "average_mae_height": _arr(records, lambda r: r["standard"]["average_mae_full"][0]),
             "average_mae_sideways": _arr(records, lambda r: r["standard"]["average_mae_full"][1]),
             "n_warmup": _arr(records, lambda r: r["standard"]["n_after_blocks_fixed"][0]),
             "n_two_blocks": _arr(records, lambda r: r["standard"]["n_after_blocks_fixed"][1])}
    draws = median_draws({**m2, **extra}, PLAYER_BOOT, seed)
    med = {k: float(np.median(v)) for k, v in {**m2, **extra}.items()}
    iv = {k: count_interval(d) for k, d in draws.items()}
    ratio = float(_ratio(np.array([med["decision-focused"]]), np.array([med["fixed"]]))[0])
    ratio_d = _ratio(draws["decision-focused"], draws["fixed"])
    ok_d = ~np.isnan(ratio_d)
    ratio_iv = count_interval(ratio_d[ok_d]) if ok_d.any() else (math.nan, math.nan)
    df, rnd, dopt, fixed = m2["decision-focused"], m2["random"], m2["d-optimal"], m2["fixed"]
    not_worse = df <= rnd
    nw_draws = np.random.default_rng([int(seed), 42]).integers(0, len(df), size=(PLAYER_BOOT, len(df)))
    nw_iv = tuple(float(x) for x in np.percentile(not_worse[nw_draws].mean(axis=1), [5, 95]))
    null_never = np.array([math.isinf(r["null"]["m1_fixed"]) for r in records])
    nn_iv = tuple(float(x) for x in np.percentile(null_never[nw_draws].mean(axis=1), [5, 95]))
    return {
        "players": len(records), "median": med, "interval": iv, "ratio": ratio, "ratio_interval": ratio_iv,
        "ratio_draws_undefined": int((~ok_d).sum()),
        "df_not_worse_than_random": float(np.mean(not_worse)), "df_not_worse_interval": nw_iv,
        "df_and_random_both_never": int(np.sum(np.isinf(df) & np.isinf(rnd))),
        "df_order_same_as_fixed": sum(r["standard"]["orders"]["decision-focused"] == r["standard"]["orders"]["fixed"]
                                      for r in records),
        "df_certain_after_warmup": sum(r["standard"]["df_certain_after_warmup"] for r in records),
        "df_vs_dopt": {"better": int(np.sum(df < dopt)), "same": int(np.sum(df == dopt)),
                       "worse": int(np.sum(df > dopt))},
        "df_vs_fixed": {"better": int(np.sum(df < fixed)), "same": int(np.sum(df == fixed)),
                        "worse": int(np.sum(df > fixed))},
        "never": {p: int(np.sum(np.isinf(v))) for p, v in m2.items()},
        "blocks_to_m2": {p: _blocks_histogram(records, p) for p in POLICIES},
        "null_m1_never": float(np.mean(null_never)), "null_m1_never_count": int(null_never.sum()),
        "null_m1_never_interval": nn_iv,
        "gate_routes": sorted({r["standard"]["gate_route"] for r in records}),
        "seconds_per_player": float(np.mean([r["seconds"] for r in records])),
    }


def _iv(lo: str, hi: str) -> str:
    """lo to hi as printed, marked when it has zero width (every resample agreed, which is not certainty)."""
    return f"{lo} to {hi}, {ZERO_WIDTH}" if lo == hi else f"{lo} to {hi}"


def _m(pop: dict[str, Any], key: str, digits: int = 1) -> str:
    med, iv = pop["median"][key], pop["interval"][key]
    return f"{_fmt(med, digits)} (90% interval {_iv(_fmt(iv[0], digits), _fmt(iv[1], digits))})"


def population_checks(pop: dict[str, Any]) -> list[Check]:
    """O1, O5, O7 and the reports that explain them, from the population numbers."""
    P = pop["players"]
    enough = P >= MIN_PLAYERS
    short = "" if enough else f"; only {P} players, the bar needs at least {MIN_PLAYERS}"
    r_ok = (not math.isnan(pop["ratio"])) and pop["ratio"] <= O1_RATIO
    nw = pop["df_not_worse_than_random"]
    o1 = r_ok and nw >= O1_NOT_WORSE and enough
    o1_marginal = o1 and (near_max(pop["ratio"], O1_RATIO) or near_min_share(nw, O1_NOT_WORSE))
    r_iv = _iv(_fmt(pop["ratio_interval"][0], 2), _fmt(pop["ratio_interval"][1], 2))
    nw_iv = _iv(f"{pop['df_not_worse_interval'][0]:.0%}", f"{pop['df_not_worse_interval'][1]:.0%}")
    rows = [Check(
        "O1", "decision-focused reaches M2 in at most 0.75 x the fixed plan order's hits (median over players) and is "
              "not worse than random in at least 80% of players",
        f"median M2 decision-focused {_m(pop, 'decision-focused')} vs fixed {_m(pop, 'fixed')} clean hits, ratio "
        f"{_fmt(pop['ratio'], 2)} (90% interval {r_iv}); not worse than random in {nw:.0%} (90% interval {nw_iv}) of "
        f"{P} players, both never "
        f"for {pop['df_and_random_both_never']} (counted as not worse){short}",
        f"ratio <= {O1_RATIO} and not worse than random in >= {O1_NOT_WORSE:.0%} of >= {MIN_PLAYERS} players",
        _verdict(o1), marginal=o1_marginal,
        numbers={"ratio": pop["ratio"], "ratio_interval": list(pop["ratio_interval"]), "not_worse": nw})]
    hist = pop["blocks_to_m2"]
    need = O1_RATIO * pop["median"]["fixed"]
    rows.append(Check(
        "R1", "why O1 comes out as it does: how many blocks each player played before M2 was reached (block 1 is "
              "the warm-up, the same block for every policy)",
        "fixed: " + ", ".join(f"{k}: {v}" for k, v in hist["fixed"].items()) +
        "; decision-focused: " + ", ".join(f"{k}: {v}" for k, v in hist["decision-focused"].items()) +
        f". Clean hits after the warm-up alone {_m(pop, 'n_warmup')}, after two blocks {_m(pop, 'n_two_blocks')}; "
        f"0.75 x the fixed median is {_fmt(need, 1)} hits. M2 at the warm-up alone (the same block, so the same "
        f"answer, for every order): {hist['fixed'].get('1', 0)} of {P} players. Decision-focused fewer hits than "
        f"fixed for "
        f"{pop['df_vs_fixed']['better']}, the same for {pop['df_vs_fixed']['same']}, more for "
        f"{pop['df_vs_fixed']['worse']} of {P} players. Every block is played whole and the warm-up comes first, so "
        "when the fixed order already reaches M2 at block 2 no order can reach it sooner except at the warm-up, "
        "where every order reaches it too", "", REPORT))
    o5v = pop["null_m1_never"]
    o5 = o5v >= O5_NEVER and enough
    rows.append(Check(
        "O5", "in a null world (each ball given to another drive of the same day) M1 is never for at least 95% of "
              "players",
        f"M1 never for {pop['null_m1_never_count']} of {P} players ({o5v:.0%}; 90% interval "
        f"{_iv(*(f'{x:.0%}' for x in pop['null_m1_never_interval']))}){short}",
        f">= {O5_NEVER:.0%} of >= {MIN_PLAYERS} players", _verdict(o5), marginal=o5 and near_min_share(o5v, O5_NEVER),
        numbers={"share": o5v}))
    vs = pop["df_vs_dopt"]
    better = pop["median"]["decision-focused"] < pop["median"]["d-optimal"]
    rows.append(Check(
        "O7", "D-optimal against decision-focused (report)",
        f"median M2 d-optimal {_m(pop, 'd-optimal')} vs decision-focused {_m(pop, 'decision-focused')} clean hits; "
        f"decision-focused fewer hits for {vs['better']}, the same for {vs['same']}, more for {vs['worse']} of {P} "
        f"players. Decision-focused is {'better' if better else 'NOT better'} on the median", "", REPORT,
        numbers=vs))
    rows.append(Check(
        "R2", "headline: hits a simulated new player needs (report; medians over players, a never counted as "
              "infinitely many hits, never averaged)",
        f"M1 (fixed order, the repo's gate route {', '.join(pop['gate_routes'])}) {_m(pop, 'm1_fixed')}; M2 fixed "
        f"{_m(pop, 'fixed')}, random {_m(pop, 'random')}, d-optimal {_m(pop, 'd-optimal')}, decision-focused "
        f"{_m(pop, 'decision-focused')} clean hits (chooser {CHOOSER} on the table alone); never reached M2: " +
        ", ".join(f"{p} {n}" for p, n in pop["never"].items()) +
        f". M3 at the full session, held-out MAE: wall height {_m(pop, 'mae_height', 3)} m, wall sideways "
        f"{_m(pop, 'mae_sideways', 3)} m; predict-the-average {_m(pop, 'average_mae_height', 3)} m and "
        f"{_m(pop, 'average_mae_sideways', 3)} m. Decision-focused already certain after the warm-up for "
        f"{pop['df_certain_after_warmup']} players; its order equals the fixed plan for "
        f"{pop['df_order_same_as_fixed']}. Read these counts in their world: {EASY}; {planted_text()}", "", REPORT))
    return rows


# ---- the other checks ----------------------------------------------------------------------------------------

def o2_configs(configs: int, seed: int) -> list[dict[str, Any]]:
    """Random linear-Gaussian set-ups with two options decided by the sign of c . b, each with a closed-form gain
    of at least O2_MIN_BITS."""
    rng = np.random.default_rng([int(seed), 31])
    out, tries = [], 0
    while len(out) < configs and tries < 50 * configs:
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
        if cf >= O2_MIN_BITS:
            out.append({"m": m, "V": V, "s2": s2, "c": c, "D": D, "closed_form_bits": cf})
    return out


def o2_runs(configs: list[dict[str, Any]], seed: int, outer: int, inner: int, now: int) -> list[dict[str, Any]]:
    rows = []
    for i, cfg in enumerate(configs):
        post = Posterior(m=cfg["m"], V=cfg["V"], a=10.0, b=9.0 * cfg["s2"])

        def decide(beta: np.ndarray, c: np.ndarray = cfg["c"]) -> np.ndarray:
            return (beta @ c > 0).astype(int)[..., None]

        mc, se = decision_information_se([post], cfg["D"][None], decide, 2, np.random.default_rng([int(seed), 32, i]),
                                         outer=outer, inner=inner, now_draws=now)
        cf = cfg["closed_form_bits"]
        rows.append({"closed_form_bits": cf, "monte_carlo_bits": mc, "relative_error": abs(mc - cf) / cf,
                     "monte_carlo_se_bits": se, "error_in_se": abs(mc - cf) / se if se > 0 else math.inf})
    return rows


def o2_check(configs: int = O2_CONFIGS, seed: int = 0, outer: int = O2_OUTER, inner: int = O2_INNER,
             now: int = O2_NOW, look_outer: int | None = None) -> list[Check]:
    """O2: the Monte Carlo decision information against the two-option closed form. With look_outer, also a REPORT
    row on the same set-ups with more outer draws (a look, never the verdict)."""
    cfgs = o2_configs(configs, seed)
    rows = o2_runs(cfgs, seed, outer, inner, now)
    worst = max(rows, key=lambda r: r["relative_error"])
    ok = worst["relative_error"] <= O2_TOLERANCE and len(rows) == configs
    over = sum(r["relative_error"] > O2_TOLERANCE for r in rows)
    out = [Check(
        "O2", "the closed-form information gain for two options agrees with the Monte Carlo estimate",
        f"largest relative difference {worst['relative_error']:.1%} over {len(rows)} set-ups ({over} above 5%; "
        f"closed form {min(r['closed_form_bits'] for r in rows):.2f} to {max(r['closed_form_bits'] for r in rows):.2f} "
        f"bits; Monte Carlo {outer} outer x {inner} inner draws). The worst set-up: closed form "
        f"{worst['closed_form_bits']:.4f} bits, Monte Carlo {worst['monte_carlo_bits']:.4f} bits, its Monte Carlo "
        f"standard error {worst['monte_carlo_se_bits']:.4f} bits, so the difference is "
        f"{worst['error_in_se']:.1f} standard errors; largest difference in standard errors over all set-ups "
        f"{max(r['error_in_se'] for r in rows):.1f}",
        f"<= {O2_TOLERANCE:.0%} on each of {configs} set-ups of at least {O2_MIN_BITS} bits", _verdict(ok),
        marginal=ok and near_max(worst["relative_error"], O2_TOLERANCE), numbers={"setups": rows})]
    if look_outer:
        look = o2_runs(cfgs, seed + 7919, look_outer, inner, now)
        lw = max(look, key=lambda r: r["relative_error"])
        n_over = sum(r["relative_error"] > O2_TOLERANCE for r in look)
        out.append(Check(
            "O2b", "LOOK, not the verdict: O2's set-ups again with 4 x the outer draws (chosen after seeing seed set "
                   "0's O2 fail, to test whether the gap is Monte Carlo noise)",
            f"largest relative difference {lw['relative_error']:.1%} ({n_over} above 5%; worst "
            f"{lw['error_in_se']:.1f} standard errors; Monte Carlo {look_outer} x {inner})", "",
            REPORT, numbers={"setups": look}))
    return out


def o3_check(shuffles: int = SHUFFLES, seed: int = 0) -> Check:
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
    return Check("O3", "tables built so that M1 and M2 are known give exactly those answers (the answers are known BY "
                       "CONSTRUCTION; the check is that the repo's gate, its fix chooser and the counting reproduce "
                       "them)", value, f"exact on all {len(known.CASES)} tables", _verdict(ok),
                 numbers={"cases": results})


def parts_text(notes: dict[str, Any]) -> str:
    """Where the scoring time went: the point fits with the gate's shuffle test, M1's gate reruns, the chooser."""
    parts, total = notes.get("parts", {}), notes.get("seconds") or 0.0
    names = {"fit_and_gate": "point fits with the gate's shuffle test", "m1_reruns": "M1's gate reruns",
             "chooser": "fix chooser searches"}
    bits = [f"{names[k]} {v['seconds']:.1f} s for {v['calls']} ({v['seconds'] / total:.0%})"
            for k, v in parts.items() if k in names and total]
    return "of the scoring: " + ", ".join(bits) if bits else "no split recorded"


def o4_o6_checks(seeds: Seeds) -> tuple[list[Check], list[str]]:
    """O4: the replay on model.synthetic.session(), labelled MOCK, with all four policies. O6: one player's full
    replay (both days made, four policies dealt, M1 to M3 with intervals after every block), timed on that session
    and on simulated player 0; the value is the slower of the two."""
    boot = seeds.boot_sizes
    t0, c0 = time.perf_counter(), time.process_time()
    setup = synthetic_setup(seeds.synthetic)
    res = replay(setup, ("both",), boot, seed=seeds.policy_offset)
    text = render_replay(res, setup.label)
    t_synth, c_synth = time.perf_counter() - t0, time.process_time() - c0
    summaries = res["curves"]["both"]
    labels = {setup.label, res["notes"]["label"], *(s["label"] for s in summaries.values())}
    missing = [p for p in POLICIES if p not in summaries or f"   {p} " not in text]
    n_confound = " ".join(text.split()).count(" ".join(CONFOUND.split()))
    o4 = labels == {MOCK} and not missing and n_confound >= 2
    rows = [Check("O4", "the replay runs on model.synthetic.session(), labelled MOCK, and prints all four policies",
                  f"session seed {seeds.synthetic} (held-out twin seed {seeds.synthetic + 1}); labels "
                  f"{sorted(labels)}; policies printed {len(POLICIES) - len(missing)} of {len(POLICIES)}; confound "
                  f"printed {n_confound} times", "MOCK only, four policies, confound stated", _verdict(o4))]
    t0, c0 = time.perf_counter(), time.process_time()
    setup6 = synthetic_setup(seeds.sim, sim_player=0)
    res6 = replay(setup6, ("both",), boot, seed=seeds.policy_offset)
    t6, c6 = time.perf_counter() - t0, time.process_time() - c0
    worst = max(t6, t_synth)
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else math.nan
    rows.append(Check("O6", "one player's full replay (four policies, M1 to M3 with intervals after every block, "
                            f"{boot.gate} gate reruns for M1's interval)",
                      f"{worst:.1f} s (the slower of model.synthetic.session() {t_synth:.1f} s and simulated player 0 "
                      f"{t6:.1f} s; CPU time {c_synth:.1f} s and {c6:.1f} s; machine load average {load:.1f} on "
                      f"{os.cpu_count()} CPUs shared with other jobs). Where the time goes, model.synthetic.session(): "
                      f"dealing the four orders {res['notes']['deal_seconds']} s, scoring M1 to M3 with the repo's "
                      f"gate and chooser {res['notes']['seconds']} s ({res['notes']['fits']} GP fits; "
                      f"{parts_text(res['notes'])}); player 0: {res6['notes']['deal_seconds']} s and "
                      f"{res6['notes']['seconds']} s ({res6['notes']['fits']} fits; {parts_text(res6['notes'])})",
                      f"<= {O6_SECONDS:.0f} s", _verdict(worst <= O6_SECONDS),
                      marginal=near_max(worst, O6_SECONDS),
                      numbers={"synthetic_s": t_synth, "player0_s": t6, "synthetic_cpu_s": c_synth,
                               "player0_cpu_s": c6}))
    return rows, text.splitlines()


def synthetic_offset(seed: int = 0) -> Check:
    """Where model/synthetic.py's usual swing lands against its own target (why M2 there is never)."""
    table = synthetic.session(seed=seed)
    tx, ty = wall_target(table.geometry)
    normal = [r for r in table.rows if r["block"] == "normal" and r.get("clean")]
    wy = float(np.mean([r["wall_y_m"] for r in normal]))
    wx = float(np.mean([r["wall_x_m"] for r in normal]))
    return Check("R3", "model/synthetic.py's usual swing against its own target (report: why the simulator aims each "
                       "player at the target)",
                 f"the normal block lands {wx:.2f} m from the forehand wall and {wy:.2f} m high; the target is "
                 f"{tx:.2f} m and {ty:.2f} m, so the usual ball is {ty - wy:.2f} m low and a fix that raises the ball "
                 "wins for most faults (the O4 replay shows M2 there)", "", REPORT)


# ---- the run -------------------------------------------------------------------------------------------------

def synthetic_checks(seeds: Seeds, players: int = MIN_PLAYERS, per_block: int = simulate.PER_BLOCK,
                     mc: MC = MC(), say: Any = None) -> tuple[list[Check], dict[str, Any], list[str]]:
    """(checks in order, population numbers, replay lines) for one seed set."""
    say = say or (lambda _c: None)
    checks: list[Check] = []

    def add(*new: Check) -> None:
        for c in new:
            checks.append(c)
            say(c)

    records = run_players(players, seeds, per_block, mc)
    pop = population(records, seeds.players)
    pop_rows = {c.id: c for c in population_checks(pop)}
    add(pop_rows["O1"], pop_rows["R1"])
    add(*o2_check(seed=seeds.o2, look_outer=O2_LOOK_OUTER))
    add(o3_check(seed=seeds.o3))
    o46, lines = o4_o6_checks(seeds)
    add(o46[0], pop_rows["O5"], o46[1], pop_rows["O7"], pop_rows["R2"], synthetic_offset(seeds.synthetic))
    pop["records"] = records
    return checks, pop, lines


def summary(checks: list[Check]) -> str:
    """One line: how many checks of each kind, and which failed or were marginal."""
    count = {k: sum(c.status == k for c in checks) for k in (PASS, FAIL, REPORT, NOT_RUN, UNDECIDED)}
    words = ", ".join(f"{n} {k}" for k, n in count.items() if n or k in (PASS, FAIL))
    failed = [c.id for c in checks if c.status == FAIL]
    marginal = [c.id for c in checks if c.marginal and c.status == PASS]
    return words + (f"; FAILED: {', '.join(failed)}" if failed else "") + (
        f"; MARGINAL: {', '.join(marginal)}" if marginal else "")


def exit_code(checks: list[Check], real: bool) -> int:
    """1 if anything FAILed; for --real, 3 if the court test gave no verdict; else 0."""
    if any(c.status == FAIL for c in checks):
        return 1
    if real and any(c.status in (NOT_RUN, UNDECIDED) for c in checks):
        return 3
    return 0


def as_report(checks: list[Check], mode: str, label: str | None, seconds: float, code: int,
              extra: dict[str, Any]) -> dict:
    return {"command": f"validate --{mode}", "mode": mode, "label": label, "report_only": True,
            "seconds": round(seconds, 1), "exit_code": code, "summary": summary(checks),
            "failed": [c.id for c in checks if c.status == FAIL],
            "marginal": [c.id for c in checks if c.marginal and c.status == PASS],
            "checks": [{"id": c.id, "what": c.what, "value": c.value, "bar": c.bar, "status": c.status,
                        "label": c.label, "marginal": c.marginal, "numbers": c.numbers, "lines": list(c.lines)}
                       for c in checks], **extra}


# ---- the court test ------------------------------------------------------------------------------------------

def usable_counts(table: HitTable) -> dict[str, Any]:
    """How much of a day the metrics can use: usable hits (clean drives with every feature and both wall points,
    model.data.dataset) of all rows, and blocks with at least COURT_MIN_BLOCK_HITS usable hits of all blocks."""
    rows = list(table.rows)
    blocks_all = list(dict.fromkeys(str(r.get("block")) for r in rows))
    try:
        usable = dataset(table, features=FEATURES, outcomes=OUTCOMES).rows
    except ModelDataError:
        usable = []
    per_block = {b: sum(str(r.get("block")) == b for r in usable) for b in blocks_all}
    trials = trials_from(usable)
    per_fault = {f: sum(t.condition == f for t in trials) for f in FAULTS}
    warmup = next((b for b, n in per_block.items() if n > 0), None)  # the planner's warm-up: first usable block
    return {"session": table.session, "hits": len(rows), "usable_hits": len(usable), "blocks": len(blocks_all),
            "usable_blocks": sum(n >= COURT_MIN_BLOCK_HITS for n in per_block.values()),
            "usable_per_block": per_block, "trials_per_fault": per_fault, "warmup": warmup,
            "warmup_usable_hits": per_block[warmup] if warmup else 0}


def court_ready(train: dict[str, Any], test: dict[str, Any]) -> tuple[bool, list[str]]:
    """(enough for a verdict?, what is missing), against the minimum fixed on 8 Dec."""
    missing = []
    if train["warmup_usable_hits"] < COURT_MIN_WARMUP_HITS:
        missing.append(f"the training day's warm-up ({train['warmup'] or 'none'}) has {train['warmup_usable_hits']} "
                       f"usable hits; at least {COURT_MIN_WARMUP_HITS} are needed to set each feature's scale")
    if train["usable_blocks"] < COURT_MIN_BLOCKS:
        missing.append(f"the training day has {train['usable_blocks']} of {train['blocks']} blocks with at least "
                       f"{COURT_MIN_BLOCK_HITS} usable hits; the minimum is {COURT_MIN_BLOCKS}")
    short = [f for f, n in test["trials_per_fault"].items() if n < COURT_MIN_TRIALS_PER_FAULT]
    if short:
        missing.append(f"the held-out day has fewer than {COURT_MIN_TRIALS_PER_FAULT} {TRIAL_BALLS}-ball trials of "
                       f"{', '.join(short)} (has {', '.join(f'{f} {n}' for f, n in test['trials_per_fault'].items())})")
    return not missing, missing


def counts_text(c: dict[str, Any] | None, role: str) -> str:
    if c is None:
        return f"{role}: none, so 0 of 0 usable hits and 0 of 0 blocks"
    return (f"{role} {c['session']}: {c['usable_hits']} of {c['hits']} hits usable, {c['usable_blocks']} of "
            f"{c['blocks']} blocks with at least {COURT_MIN_BLOCK_HITS} usable hits")


def court_verdict(m2_df: Any, m2_fixed: Any) -> str:
    """The pre-registered prediction: decision-focused reaches M2 in fewer hits than the order as played. A never
    counts as infinitely many hits; both never means nothing was compared."""
    a = math.inf if m2_df == "never" else float(m2_df)
    b = math.inf if m2_fixed == "never" else float(m2_fixed)
    if math.isinf(a) and math.isinf(b):
        return UNDECIDED
    return PASS if a < b else FAIL


def table_label(*tables: HitTable) -> str:
    """MEASURED for real recordings, MOCK when any table is simulated (as the tests' stand-in days are)."""
    return MOCK if any(t.mock for t in tables) else MEASURED


def court_check(pair: tuple[str, str] | None, found: list[str], boot: Boot,
                mc: MC = MC()) -> tuple[Check, dict[str, Any]]:
    """The court test on a training day and a held-out day, or NOT RUN with what is missing. The label comes
    from the days: MEASURED on real sessions, MOCK on simulated stand-ins, and no label when nothing was read."""
    what = ("court test: decision-focused ordering reaches M2 in fewer hits than the order as played (one real player, "
            "report only)")
    bar = "decision-focused M2 < as-played M2 (a never counts as infinitely many hits)"
    if pair is None and len(found) == 1:  # one data session: it is the training day, so "N of M" counts it
        one = load_session(found[0])
        tc = usable_counts(one)
        counts = {"training_day": tc, "held_out_day": None}
        value = (f"NOT RUN: one {COURT_ROLE} session with a hit table ({found[0]}), counted as the training day; the "
                 f"held-out day must be another session. {counts_text(tc, 'training day')}; "
                 f"{counts_text(None, 'held-out day')}. Nothing was compared")
        return Check("C1", what, value, bar, NOT_RUN, label=table_label(one), numbers=counts), {"counts": counts}
    if pair is None:
        value = (f"NOT RUN: no pair of {COURT_ROLE} sessions with a hit table (found: {', '.join(found) or 'none'}); "
                 f"{counts_text(None, 'training day')}; {counts_text(None, 'held-out day')}. Nothing was compared")
        return Check("C1", what, value, bar, NOT_RUN, label=NO_NUMBERS), {}
    train_t, test_t = load_session(pair[0]), load_session(pair[1])
    label = table_label(train_t, test_t)
    tc, hc = usable_counts(train_t), usable_counts(test_t)
    ready, missing = court_ready(tc, hc)
    counts = {"training_day": tc, "held_out_day": hc}
    if not ready:
        value = (f"NOT RUN: {'; '.join(missing)}. {counts_text(tc, 'training day')}; "
                 f"{counts_text(hc, 'held-out day')}. Nothing was compared")
        return Check("C1", what, value, bar, NOT_RUN, label=label, numbers=counts), {"counts": counts}
    setup = session_setup(*pair)
    label = setup.label
    res = replay(setup, ("both",), boot, mc=mc)
    both = res["curves"]["both"]
    df, fixed = both["decision-focused"]["m2"], both["fixed"]["m2"]
    status = court_verdict(df["value"], fixed["value"])
    G = len(setup.trials)
    ns_f = [s["n"] for s in both["fixed"]["steps"]]
    ns_d = [s["n"] for s in both["decision-focused"]["steps"]]
    numbers = {"counts": counts, "m2_decision_focused": df, "m2_as_played": fixed, "trials": G,
               "ns_as_played": ns_f, "ns_decision_focused": ns_d}
    value = (f"decision-focused M2 {_fmt(df['value'])} (90% interval {fmt_interval(df['interval'])}), as played "
             f"{_fmt(fixed['value'])} (90% interval {fmt_interval(fixed['interval'])}) clean hits; {ZERO_WIDTH_NOTE}. "
             f"{counts_text(tc, 'training day')}; {counts_text(hc, 'held-out day')}. {label} for one player and "
             f"nothing more. {CONFOUND}")
    if status == UNDECIDED:
        value = (f"UNDECIDED: M2 is never for both orders, so nothing was compared. {counts_text(tc, 'training day')}; "
                 f"{counts_text(hc, 'held-out day')}. {CONFOUND}")
        numbers = {"counts": counts, "not_a_result": numbers}
    return Check("C1", what, value, bar, status, label=label, numbers=numbers), {"replay": res}


def court_pair(args: argparse.Namespace) -> tuple[tuple[str, str] | None, list[str]]:
    """The pair to test: the two named sessions, or by default the first two data sessions, oldest first."""
    if bool(args.session) != bool(args.test_session):
        raise ValidateError("give both --session and --test-session, or neither (then the first two data sessions)")
    if args.session:
        check_readable(args.session)
        check_readable(args.test_session)
        if args.session == args.test_session:
            raise ValidateError("the held-out day must be another session")
        return (args.session, args.test_session), [args.session, args.test_session]
    found = real_sessions()
    return (tuple(found[:2]) if len(found) >= 2 else None), found  # type: ignore[return-value]


def real_main(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    pair, found = court_pair(args)
    for text in wrap("onboarding.validate --real: the pre-registered court test (docs/frontier/ONBOARDING.md, "
                     "section 4); on real sessions every number is MEASURED for one player and nothing more; report "
                     "only. " + CONFOUND):
        print(text)
    check, extra = court_check(pair, found, Boot())
    for text in check.text():
        print(text)
    if "replay" in extra:
        print(render_replay(extra["replay"], check.label))
    code = exit_code([check], real=True)
    seconds = time.perf_counter() - t0
    print(f"{summary([check])} in {seconds:.0f} s; exit {code}")
    if args.json is not None:
        path = Path(args.json) if args.json else REPORT_DIR / f"validate_real-{time.strftime('%Y%m%dT%H%M%S')}.json"
        extra_out = {"confound": CONFOUND, "minimum": {"blocks": COURT_MIN_BLOCKS, "block_hits": COURT_MIN_BLOCK_HITS,
                                                       "trials_per_fault": COURT_MIN_TRIALS_PER_FAULT},
                     "sessions_found": found, "pair": list(pair) if pair else None, **extra}
        top = None if check.label == NO_NUMBERS else check.label  # no top-level label on a report with no numbers
        print(f"table written to {write_json(path, as_report([check], 'real', top, seconds, code, extra_out))}")
    return code


def synthetic_main(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    seeds = seed_set(args.seed_set)
    if args.players < 1:
        raise ValidateError("--players must be at least 1")
    a = assumed()
    tag = " (pre-registered)" if seeds.k == 0 else " (fresh seeds)"
    for text in wrap(f"onboarding.validate --synthetic: every number is MOCK (simulated players and made-up tables); "
                     f"seed set {seeds.k}{tag}; {args.players} players; gate {SHUFFLES} shuffles; decision-focused "
                     f"Monte Carlo {MC().designs} x {MC().outer} x {MC().inner} draws with {MC().now} for the entropy "
                     f"now; D-optimal {Planner.d_draws} draws of a block's swings; closed form {bayes.GH_NODES} "
                     f"Gauss-Hermite nodes; population intervals from {PLAYER_BOOT} resamples of the players; "
                     "report only"):
        print(text)
    for text in assumed_lines(a):
        print(text)
    print("id   status [label] what: value   bar")

    def say(c: Check) -> None:
        for text in c.text():
            print(text, flush=True)

    checks, pop, lines = synthetic_checks(seeds, args.players, args.per_block, say=say)
    code = exit_code(checks, real=False)
    seconds = time.perf_counter() - t0
    print("")
    print("DETAILS: the O4 replay on model.synthetic.session() (MOCK)")
    for ln in lines:
        print(ln)
    print("")
    print(f"population: {pop['players']} players, {pop['seconds_per_player']:.1f} s each on average")
    print(f"{summary(checks)} in {seconds:.0f} s; exit {code}")
    if args.json is not None:
        path = (Path(args.json) if args.json else
                REPORT_DIR / f"validate_synthetic_seed{seeds.k}-{time.strftime('%Y%m%dT%H%M%S')}.json")
        extra = {"seed_set": seeds.k, "seeds": asdict(seeds), "assumed": a, "players": args.players,
                 "population": pop}
        print(f"table written to {write_json(path, as_report(checks, 'synthetic', MOCK, seconds, code, extra))}")
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m onboarding.validate", description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true", help="every check with a known answer (MOCK)")
    mode.add_argument("--real", action="store_true", help="the pre-registered court test (report only)")
    ap.add_argument("--seed-set", type=int, default=0,
                    help="--synthetic: 0 is the pre-registered seeds; 1 and up re-run every check on fresh seeds")
    ap.add_argument("--players", type=int, default=MIN_PLAYERS, help="--synthetic: simulated players (default 100)")
    ap.add_argument("--per-block", type=int, default=simulate.PER_BLOCK, help=argparse.SUPPRESS)
    ap.add_argument("--session", help="--real: the training day (a data or pilot session)")
    ap.add_argument("--test-session", help="--real: the held-out day (another data or pilot session)")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"also write the table as JSON (default folder {REPORT_DIR})")
    args = ap.parse_args(argv)
    try:
        return real_main(args) if args.real else synthetic_main(args)
    except ValueError as exc:  # ValidateError, PlanError, OnboardingIOError, BayesError, ModelDataError and the rest
        print(f"onboarding.validate: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


__all__ = ["ASSUMED", "COURT_MIN_BLOCKS", "COURT_MIN_BLOCK_HITS", "COURT_MIN_TRIALS_PER_FAULT", "COURT_MIN_WARMUP_HITS",
           "Check", "EASY", "MIN_PLAYERS", "NO_NUMBERS", "Seeds", "ValidateError", "assumed", "court_check",
           "court_pair", "court_ready", "court_verdict", "exit_code", "m1_point", "m2_point", "main", "o2_check",
           "o3_check", "o4_o6_checks", "parts_text", "planted", "planted_text", "player_record", "population",
           "population_checks", "seed_set", "summary", "synthetic_checks", "table_label", "usable_counts"]

if __name__ == "__main__":
    raise SystemExit(main())
