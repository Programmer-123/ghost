"""Made-up sessions with a known timing jitter, to check the scatter law and size its power. All MOCK. Owner: aryan.

Three kinds of made-up data, each with the answer planted:

1. A whole session (`design`, `planted_heights`): model.synthetic's ten blocks and its rules for the launch,
   with the roll rates redrawn at a chosen spread, fresh launch noise for every copy, and a timing slip dt
   for every hit that tilts the launch by share x rho x dt. The balls are flown (mechanics/flight.py), the
   ridge is fitted with each block held out, and the law is fitted to what is left. This is the path the
   court data will take.
2. Residuals alone (`power_cell`, `power_table`): e ~ N(0, s0^2 + (c rho)^2) on ten blocks. Fast, so it can
   fill the power table. `pipeline_power` checks it against kind 1.
3. A session where the WATCH sees the slip (`identification`): the true roll angle at contact moves by
   rho x dt, the ball follows the true angle, and the roll-angle feature is the true angle read with a
   clock error. It shows what the nine-feature residuals can and cannot tell about the player.

Every run is drawn from np.random.default_rng with a seed built from the arguments, so the same call gives
the same numbers whatever was run before it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from coach.hits import HitTable
from coach.rules_fix import contact_point
from mechanics import scatter as sc
from mechanics.flight import fly_many
from model import synthetic
from model.data import Dataset, dataset
from model.evaluate import MIN_TRAIN_ROWS
from model.learners import Ridge

RHO_MEAN_DPS = synthetic.BASE[sc.RHO_COLUMN][0]  # 1500 deg/s: the made-up session's mean roll rate
NORMAL_SPREAD = synthetic.BASE[sc.RHO_COLUMN][1] / synthetic.BASE[sc.RHO_COLUMN][0]  # its shot-to-shot spread
BLOCKS = len(synthetic.BLOCKS)
FLIGHT_DT_S = 0.002  # four times fly_to_front_wall's step; the wall point moves by microns (tests/test_flight.py)
JITTERS_MS = (0.5, 1.0, 2.0, 3.0)
SPREADS = (0.05, 0.15, 0.30)
SIZES = (190, 280)


def draw_rho_dps(n: int, spread: float, rng: np.random.Generator, mean_dps: float = RHO_MEAN_DPS) -> np.ndarray:
    """n roll rates in deg/s: normal about the mean with this spread (sd over mean), never under a fifth of it."""
    return np.maximum(mean_dps * (1.0 + spread * rng.normal(size=n)), 0.2 * mean_dps)


# ---- 1. a whole made-up session --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Design:
    """One made-up session's swings: the features, where each ball is struck and its noiseless launch."""

    table: HitTable
    ds: Dataset
    codes: np.ndarray  # (n,) block numbers
    rho_dps: np.ndarray  # (n,) roll rate at contact, deg/s
    launch: np.ndarray  # (n, 3) noiseless speed (m/s), launch angle and direction (deg)
    p0: np.ndarray  # (n, 3) contact points, court xyz
    k_launch: float  # metres of wall height per radian of launch angle, as the analysis works it out

    @property
    def n(self) -> int:
        return self.ds.n

    @property
    def rho(self) -> np.ndarray:
        return sc.dps_to_rad_s(self.rho_dps)


def design(seed: int, per_block: int = 19, spread: float | None = None) -> Design:
    """A made-up session of 10 blocks x per_block clean drives. spread: redraw the roll rates with this spread
    within every block (None keeps the session's own, about 7%)."""
    table = synthetic.session(seed=seed, per_block=per_block, unclean=0)
    if spread is not None:
        rng = np.random.default_rng([seed, 7919, int(round(1e4 * spread))])
        rows = [dict(r) for r in table.rows]
        for row, dps in zip(rows, draw_rho_dps(len(rows), spread, rng)):
            row[sc.RHO_COLUMN] = float(dps)
        table = replace(table, rows=rows)
    ds = dataset(table)
    world = SimpleNamespace(geometry=table.geometry)
    return Design(table=table, ds=ds, codes=sc.block_codes(ds.groups),
                  rho_dps=np.array([float(r[sc.RHO_COLUMN]) for r in ds.rows]),
                  launch=np.array([synthetic.launch_for(r) for r in ds.rows]),
                  p0=np.array([contact_point(world, r) for r in ds.rows]),
                  k_launch=sc.wall_height_per_launch_rad(table, ds.rows)["k_launch_m_per_rad"])


def planted_heights(d: Design, jitter_s: float, copies: int, rng: np.random.Generator,
                    share: float = sc.SHARES[1], rho_dps: np.ndarray | None = None) -> np.ndarray:
    """(n, copies) wall heights: each copy redraws the launch noise and gives every hit a timing slip
    dt ~ N(0, jitter^2) that tilts its launch by share x rho x dt (degrees of roll times the share).
    rho_dps: (n, copies) roll rates to use in place of the design's own, one set for each copy."""
    n = d.n
    rho = d.rho_dps[:, None] if rho_dps is None else rho_dps
    speed = d.launch[:, 0, None] + rng.normal(0.0, synthetic.NOISE["speed"], (n, copies))
    elev = d.launch[:, 1, None] + rng.normal(0.0, synthetic.NOISE["elev"], (n, copies))
    az = d.launch[:, 2, None] + rng.normal(0.0, synthetic.NOISE["dir"], (n, copies))
    elev = elev + share * rho * rng.normal(0.0, jitter_s, (n, copies))
    wall = fly_many(np.repeat(d.p0, copies, axis=0), speed.ravel(), elev.ravel(), az.ravel(), dt=FLIGHT_DT_S)
    return wall[:, 1].reshape(n, copies)


def held_out_residuals(X: np.ndarray, Y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """(n, copies) Y minus the ridge's prediction with the hit's own block held out, for many outcome columns
    at once. The same split and learner as scatter.out_of_fold_residuals (a test holds them equal)."""
    Y = np.asarray(Y, dtype=float).reshape(len(X), -1)
    out = np.full_like(Y, np.nan)
    ridge = Ridge()
    for g in dict.fromkeys(groups.tolist()):
        test, train = np.flatnonzero(groups == g), np.flatnonzero(groups != g)
        if len(train) >= MIN_TRAIN_ROWS:
            out[test] = Y[test] - ridge.predict_batch(X[train], Y[train], X[test])
    return out


def in_sample_residuals(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(n, copies) Y minus the ridge fitted on ALL the hits, the hit itself included. Only the out-of-fold
    proof uses this: it is the thing the analysis must not do."""
    Y = np.asarray(Y, dtype=float).reshape(len(X), -1)
    return Y - Ridge().predict_batch(X, Y, X)


def designs(count: int, spread: float | None, per_block: int = 19, seed: int = 1) -> list[Design]:
    """`count` made-up sessions that differ only by their seed. Making one takes a second or two (the made-up
    session flies its balls one at a time), so the checks make a few and reuse them."""
    return [design(seed * 1000 + k, per_block, spread) for k in range(count)]


def made_up_sessions(made: list[Design], jitter_ms: float, copies: int, seed: int,
                     spread: float | None = None) -> list[tuple[np.ndarray, np.ndarray, Design]]:
    """Whole made-up sessions with this jitter planted (0 = no law), as (residuals, rho in rad/s, design) each.

    spread: every session draws its OWN roll rates at this spread, so the sessions are independent draws of
    which roll rate goes with which swing: `copies` sessions on each design's swings. None keeps each design's
    roll rates and redraws only the noise and the slips (quicker, but then the sessions of one design share
    one pairing of roll rates with swings)."""
    out = []
    for k, d in enumerate(made):
        rng = np.random.default_rng([seed, k, int(round(1000 * jitter_ms)), int(round(1e4 * (spread or 0.0))), 11])
        if spread is None:
            E = held_out_residuals(d.ds.X, planted_heights(d, jitter_ms / 1000.0, copies, rng), d.ds.groups)
            out += [(E[:, j], d.rho, d) for j in range(copies)]
            continue
        column = d.ds.features.index(sc.RHO_COLUMN)
        drawn = draw_rho_dps(d.n * copies, spread, rng).reshape(d.n, copies)
        Y = planted_heights(d, jitter_ms / 1000.0, copies, rng, rho_dps=drawn)
        for j in range(copies):
            X = d.ds.X.copy()
            X[:, column] = drawn[:, j]
            out.append((held_out_residuals(X, Y[:, j], d.ds.groups)[:, 0], sc.dps_to_rad_s(drawn[:, j]), d))
    return out


def recover(jitter_ms: float, made: list[Design], copies: int = 30, seed: int = 1,
            spread: float | None = 0.30) -> dict[str, Any]:
    """Plant a jitter in made-up sessions and fit it back, start to finish. Returns the middle of the fitted
    jitters in ms (at the share the jitter was planted with) and how far the fits are from the truth."""
    fitted_ms = np.array([1000.0 * sc.c_to_jitter(sc.fit_law(e, rho).c, sc.SHARES[1], d.k_launch)
                          for e, rho, d in made_up_sessions(made, jitter_ms, copies, seed, spread)])
    rel = np.abs(fitted_ms - jitter_ms) / jitter_ms
    return {"planted_ms": jitter_ms, "runs": int(len(fitted_ms)), "median_ms": float(np.median(fitted_ms)),
            "median_abs_rel_error": float(np.median(rel)), "share_at_zero": float(np.mean(fitted_ms <= 1e-9)),
            "n": int(made[0].n)}


def pipeline_p_values(jitter_ms: float, made: list[Design], copies: int = 100, perms: int = 199, seed: int = 2,
                      spread: float | None = None) -> np.ndarray:
    """p values of the primary test on whole made-up sessions with this jitter planted (0 = no law)."""
    rng = np.random.default_rng([seed, int(round(1000 * jitter_ms)), 13])
    ps = []
    for e, rho, d in made_up_sessions(made, jitter_ms, copies, seed, spread):
        x = rho ** 2
        ps.append(sc.permutation_p(e * e, x / x.mean(), d.codes, perms, rng)[0])
    return np.array(ps)


# ---- 2. residuals alone: the power table -----------------------------------------------------------------------------

def reference_world(seed: int = 0) -> dict[str, float]:
    """The made-up session's own numbers that the power table stands on: its out-of-fold residual sd (s0), its
    mean roll rate and its k_launch. All MOCK."""
    data = sc.scatter_data(synthetic.session(seed=seed))
    return {"s0_m": float(np.sqrt(np.mean(data.e ** 2))), "rho_mean_rad_s": float(data.rho.mean()),
            "k_launch_m_per_rad": float(data.k_launch),
            "spread_within_blocks": float(np.sqrt(np.mean((data.rho - sc.block_means(data.rho, data.codes)) ** 2))
                                          / data.rho.mean())}


def power_cell(jitter_ms: float, spread: float, n: int, world: dict[str, float], runs: int = 300, perms: int = 199,
               seed: int = 3, extra_block: tuple[int, float] | None = None, alpha: float = sc.ALPHA) -> dict[str, Any]:
    """How often the primary test rejects when e ~ N(0, s0^2 + (c rho)^2) on ten equal blocks of n hits in all.

    c = middle share x k_launch x jitter. spread: sd over mean of the roll rate within every block.
    extra_block: (hits, spread) of one more block added to the session, a "roll-rate block" in which the
    player rolls the forearm slower and faster on purpose."""
    c = sc.jitter_to_c(jitter_ms / 1000.0, sc.SHARES[1], world["k_launch_m_per_rad"])
    codes = np.repeat(np.arange(BLOCKS), n // BLOCKS)
    extra_n, extra_spread = extra_block if extra_block else (0, 0.0)
    codes = np.concatenate([codes, np.full(extra_n, BLOCKS)])
    rng = np.random.default_rng([seed, int(round(1000 * jitter_ms)), int(round(1e4 * spread)), n, extra_n,
                                 int(round(1e4 * extra_spread))])
    mean_dps = math.degrees(world["rho_mean_rad_s"])
    rejected = 0
    for _ in range(runs):
        rho_dps = draw_rho_dps(len(codes) - extra_n, spread, rng, mean_dps)
        if extra_n:
            rho_dps = np.concatenate([rho_dps, draw_rho_dps(extra_n, extra_spread, rng, mean_dps)])
        x = sc.dps_to_rad_s(rho_dps) ** 2
        e2 = (world["s0_m"] ** 2 + c * c * x) * rng.normal(size=len(codes)) ** 2
        rejected += sc.permutation_p(e2, x / x.mean(), codes, perms, rng)[0] < alpha
    power = rejected / runs
    return {"jitter_ms": jitter_ms, "spread": spread, "n": int(len(codes)), "power": power, "runs": runs,
            "se": math.sqrt(max(power * (1 - power), 1e-12) / runs),
            "extra_block": {"hits": extra_n, "spread": extra_spread} if extra_n else None}


def power_table(world: dict[str, float], runs: int = 300, perms: int = 199, seed: int = 3,
                jitters_ms: tuple[float, ...] = JITTERS_MS, spreads: tuple[float, ...] = SPREADS,
                sizes: tuple[int, ...] = SIZES) -> list[dict[str, Any]]:
    """The power of the primary test for every jitter x spread x session size. The same seed gives the same table."""
    return [power_cell(j, s, n, world, runs, perms, seed) for n in sizes for s in spreads for j in jitters_ms]


def format_power_table(cells: list[dict[str, Any]]) -> list[str]:
    """The table as text: one row per (n, spread), one column per jitter."""
    jitters = sorted({c["jitter_ms"] for c in cells})
    lines = ["      n   spread of rho   " + "   ".join(f"{j:g} ms" for j in jitters)]
    for key in dict.fromkeys((c["n"], c["spread"]) for c in cells):
        row = {c["jitter_ms"]: c["power"] for c in cells if (c["n"], c["spread"]) == key}
        lines.append(f"    {key[0]:3d}        {100 * key[1]:4.1f}%      "
                     + "   ".join(f"{100 * row[j]:4.0f}%" for j in jitters))
    return lines


# ---- 3. a watch that sees the slip -----------------------------------------------------------------------------------

def identification(jitter_ms: float, clock_ms: float, made: list[Design], runs: int = 30,
                   seed: int = 4) -> dict[str, Any]:
    """What the law's fit says when the slip is in the roll ANGLE the watch reports.

    Every hit's true roll angle at contact is its planned angle plus rho x dt (dt ~ N(0, jitter^2), the
    player's slip). The ball follows the true angle by the made-up session's own rule (synthetic.ELEV_PER_ROLL
    degrees of launch per degree of roll). The roll-angle feature is the true angle read clock_ms early or
    late (rho x delta). Returns the median fitted jitter, at the session's true share, from the nine-feature
    residuals and from the model that is not shown the roll angle (centred within blocks)."""
    share = synthetic.ELEV_PER_ROLL
    nine, blind = [], []
    for k in range(runs):
        d = made[k % len(made)]
        rng = np.random.default_rng([seed, k, int(round(1000 * jitter_ms)), int(round(1000 * clock_ms)), 17])
        n = d.n
        slip_deg = d.rho_dps * rng.normal(0.0, jitter_ms / 1000.0, n)  # how far the true roll angle is off plan
        read_deg = d.rho_dps * rng.normal(0.0, clock_ms / 1000.0, n)  # how far the watch misreads it
        speed = d.launch[:, 0] + rng.normal(0.0, synthetic.NOISE["speed"], n)
        elev = d.launch[:, 1] - share * slip_deg + rng.normal(0.0, synthetic.NOISE["elev"], n)
        az = d.launch[:, 2] + rng.normal(0.0, synthetic.NOISE["dir"], n)
        y = fly_many(d.p0, speed, elev, az, dt=FLIGHT_DT_S)[:, 1]
        X = d.ds.X.copy()
        j = d.ds.features.index(sc.ROLL_COLUMN)
        X[:, j] = X[:, j] + slip_deg + read_deg
        e9 = held_out_residuals(X, y, d.ds.groups)[:, 0]
        e8 = held_out_residuals(np.delete(X, j, axis=1), y, d.ds.groups)[:, 0]
        e8 = e8 - sc.block_means(e8, d.codes)
        nine.append(1000.0 * sc.c_to_jitter(sc.fit_law(e9, d.rho).c, share, d.k_launch))
        blind.append(1000.0 * sc.c_to_jitter(sc.fit_law(e8, d.rho).c, share, d.k_launch))
    return {"player_jitter_ms": jitter_ms, "watch_clock_error_ms": clock_ms, "runs": runs,
            "nine_features_median_ms": float(np.median(nine)), "roll_blind_median_ms": float(np.median(blind)),
            "n": int(made[0].n)}


# ---- the out-of-fold proof -------------------------------------------------------------------------------------------

def in_sample_bias(n: int = 60, blocks: int = 6, copies: int = 400, seed: int = 5, u: float = 0.6,
                   spread: float = 0.30) -> dict[str, Any]:
    """Fit the law to in-sample and to out-of-fold residuals of the same made-up regressions, with b known.

    n hits in `blocks` blocks, nine standard-normal features, y = X beta + e with e ~ N(0, a + b rho^2) and
    rho set by the second feature (as roll_rate_dps is the second of the nine). u: the share of the variance
    the roll term carries at the mean rho^2. Returns the mean fitted b over the true b for both kinds of
    residual, with the standard error of each mean."""
    rng = np.random.default_rng([seed, n, blocks, copies])
    X = rng.normal(size=(n, 9))
    rho = math.radians(RHO_MEAN_DPS) * np.maximum(1.0 + spread * X[:, 1], 0.2)
    x = rho ** 2
    b = u / float(x.mean())
    a = 1.0 - u
    groups = np.repeat(np.arange(blocks), n // blocks).astype(str)
    Y = (X @ rng.normal(size=9))[:, None] + np.sqrt(a + b * x)[:, None] * rng.normal(size=(n, copies))
    held, inside = held_out_residuals(X, Y, groups), in_sample_residuals(X, Y)
    out: dict[str, Any] = {"n": n, "blocks": blocks, "copies": copies, "true_b": b}
    for name, E in (("out_of_fold", held), ("in_sample", inside)):
        ratio = np.array([sc.fit_law(E[:, j], rho).b for j in range(copies)]) / b
        out[name] = {"mean_b_over_true": float(ratio.mean()), "se": float(ratio.std(ddof=1) / math.sqrt(copies))}
    return out


# ---- watch windows for the direct check ------------------------------------------------------------------------------

def watch_windows(jitter_ms: float, hits: int = 120, blocks: int = 6, seed: int = 6, rate_hz: float = 100.0,
                  lead_ms: float = 12.0, width_ms: float = 30.0, noise_dps: float = 20.0) -> list[dict[str, Any]]:
    """Made-up watch windows, one per hit: the roll rate is a bell that peaks lead_ms before contact on average,
    each hit's own peak moved by a slip dt ~ N(0, jitter^2), sampled at rate_hz from a random start, with gyro
    noise. The direct check should give back the jitter (plus what the sampling adds)."""
    rng = np.random.default_rng([seed, int(round(1000 * jitter_ms)), hits])
    out = []
    for i in range(hits):
        peak_s = -lead_ms / 1000.0 + rng.normal(0.0, jitter_ms / 1000.0)
        t = np.arange(-0.300 + rng.uniform(0, 1 / rate_hz), 0.200, 1 / rate_hz)
        rate = RHO_MEAN_DPS * 1.2 * np.exp(-0.5 * ((t - peak_s) / (width_ms / 1000.0)) ** 2)
        out.append({"hit_id": f"mock-{i:03d}", "block": f"block-{i % blocks}", "t_s": t,
                    "roll_rate_dps": rate + rng.normal(0.0, noise_dps, len(t))})
    return out


__all__ = ["BLOCKS", "Design", "JITTERS_MS", "NORMAL_SPREAD", "RHO_MEAN_DPS", "SIZES", "SPREADS", "design",
           "designs", "draw_rho_dps", "format_power_table", "held_out_residuals", "identification", "in_sample_bias",
           "in_sample_residuals", "made_up_sessions", "pipeline_p_values", "planted_heights", "power_cell",
           "power_table", "recover",
           "reference_world", "watch_windows"]
