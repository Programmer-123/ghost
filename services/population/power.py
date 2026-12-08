"""The ten-player study's power table: P(GO), P(NO-GO), P(inconclusive) for each true R. Owner: aryan.

    python -m population.power [--from-session NAME] [--reps N] [--seed S] [--json [PATH]]

Every population here is simulated, so every number is MOCK. The study world (simulate.StudyWorld) takes its
swing features and its slopes from model.synthetic, and its noise from model.synthetic too unless
--from-session reads a real session's measured noise. How much players differ is ASSUMED: one dial h walks a
path of worlds. On the first stretch (h from 0 to 0.5) the share of players whose slope on a feature has the
opposite sign grows from 0 to one half (flip = h); on the second (h above 0.5) every player gets a further own
slope of sd (h - 0.5) times the anchor's typical slope (extra). Larger h, less that other players teach.

True R for a world is read with the oracle prior (the prior infinitely many other players would give) on
CAL_PLAYERS simulated new players with CAL_HITS hits each: study.accuracy_curves, then study.first_reach on
each arm's curve. The world for each target R is found by straight-line interpolation of true R along h, and
its true R is then read again on fresh draws (with its Monte Carlo sd from resampling the simulated
players), interpolating again up to REFINE_STEPS times while it misses the target by more than REFINE_TOL;
the reading closest to the target is kept and printed. When no world on the path reaches a target (true R
= 1.0: as players differ more, both arms' accuracy flattens below 7 in 10 before the prior stops helping), the
target's row is the exchangeable null instead: both arms are the own-data learner on independent shuffles of
the same hits, so R = 1 holds exactly and the row gives the rule's false GO rate.

Each cell simulates `reps` studies of P players with n hits each and runs the study's own analysis on each
(study.fold_priors, accuracy_curves, estimate, the rule). Each probability carries its Monte Carlo standard
error, sqrt(p (1 - p) / reps); a probability of 0 or 1 prints its count and an exact one-sided 95% bound
instead. REPS is 40, not 60: since each leave-one-player-out fit starts from the other players only and runs
until its prior settles, a table of 60 studies per cell took well over 10 minutes. The same seed gives the same
table.
"""

from __future__ import annotations

import argparse
import math
import sys
import textwrap
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from population import simulate as sim
from population import study

PLAYERS: tuple[int, ...] = (6, 10, 15, 20)
HITS: tuple[int, ...] = (60, 100, 150)
TRUE_R: tuple[float, ...] = (0.3, 0.5, 0.7, 1.0)
REPS = 40  # studies per cell (60 ran well over 10 minutes once the folds ran to convergence)
SEED = 20261207
PATH_H: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
CAL_PLAYERS = 600
CAL_HITS = 200
CAL_RESHUFFLES = 2
NULL_WORLD_R = 0.7  # the null's hits are drawn from this target's world
REFINE_TOL = 0.015  # a chosen world's true R may miss its target by this much
REFINE_STEPS = 2
REFINE_BOOTSTRAPS = 200
LABEL = "MOCK"
WIDTH = 118  # printed lines stay within 120 characters
NOISE_DEFAULT_LABEL = "MOCK, and ASSUMED for real players (no session anchors it)"
NOISE_SESSION_LABEL = "estimated from MEASURED hits (a least-squares residual)"
FIX_CHOOSER = "fixdir.choose, the feature-space stand-in for model.fix.search"


class PowerError(ValueError):
    """The power table can't be built as asked; the message says what to change."""


def world_at(h: float, a: sim.Anchor) -> sim.StudyWorld:
    """The study world at dial h (see the module docstring)."""
    if h < 0:
        raise PowerError("the dial h must be 0 or more")
    return sim.StudyWorld(a, flip=min(h, 0.5), extra=max(h - 0.5, 0.0))


@dataclass
class TrueR:
    h: float
    flip: float
    extra: float
    r: float  # nan when an arm never reaches 7 in 10
    n_with: float
    n_without: float
    cap: float  # the oracle arm's share right at the largest n


def true_r(world: sim.StudyWorld, seed: int, players: int = CAL_PLAYERS, hits: int = CAL_HITS,
           reshuffles: int = CAL_RESHUFFLES, bootstraps: int = 0) -> tuple[float, float, float, float, float]:
    """(true R, N with the oracle prior, N without, the oracle arm's last share right, the Monte Carlo sd of
    true R from resampling the simulated players `bootstraps` times, nan when bootstraps is 0) for one world."""
    rng = np.random.default_rng(seed)
    d = sim.draw_study(world, 1, players, hits, rng)
    pr = sim.oracle_prior(world)
    prior = study.Prior(*(np.broadcast_to(np.asarray(getattr(pr, f)), (1, players) + np.shape(getattr(pr, f)))
                          for f in pr.__dataclass_fields__))
    grid = study.grid_for(hits - 2 * study.fixdir.BASELINE_BALLS)
    aw, ao = study.accuracy_curves(d.X, d.Y, d.block, d.codes, prior, grid, rng, reshuffles=reshuffles)

    def read(rows: np.ndarray) -> tuple[float, float, float, float]:
        cw, co = aw[0][rows].mean(0), ao[0][rows].mean(0)
        nw = float(study.first_reach(study.isotonic(cw), grid))
        no = float(study.first_reach(study.isotonic(co), grid))
        r = nw / no if math.isfinite(nw) and math.isfinite(no) and no > 0 else math.nan
        return r, nw, no, float(cw[-1])

    r, nw, no, cap = read(np.arange(players))
    sd = math.nan
    if bootstraps:
        boots = np.array([read(rng.integers(0, players, size=players))[0] for _ in range(bootstraps)])
        sd = float(np.std(boots[np.isfinite(boots)], ddof=1)) if np.isfinite(boots).sum() > 1 else math.nan
    return r, nw, no, cap, sd


def calibrate(a: sim.Anchor, seed: int, path: tuple[float, ...] = PATH_H, players: int = CAL_PLAYERS,
              log: Callable[[str], None] | None = None) -> list[TrueR]:
    out = []
    for i, h in enumerate(path):
        w = world_at(h, a)
        r, nw, no, cap, _ = true_r(w, seed + 1000 * i, players=players)
        out.append(TrueR(h, w.flip, w.extra, r, nw, no, cap))
        if log:
            log(f"  calibration h={h:.2f}: true R {r:.3f} (N {nw:.1f} / {no:.1f}), oracle share right {cap:.2f}")
    return out


def h_for(target: float, cal: list[TrueR]) -> float | None:
    """The dial for a target true R by straight lines between calibration points (the first bracket along the
    path), or None when no stretch of the path brackets it."""
    for lo, hi in zip(cal[:-1], cal[1:]):
        if not (math.isfinite(lo.r) and math.isfinite(hi.r)):
            continue
        if min(lo.r, hi.r) <= target <= max(lo.r, hi.r) and lo.r != hi.r:
            return lo.h + (target - lo.r) / (hi.r - lo.r) * (hi.h - lo.h)
    return None


def refine(target: float, h: float, cal: list[TrueR], a: sim.Anchor, seed: int, players: int,
           log: Callable[[str], None] | None = None) -> tuple[float, float, float]:
    """(h, true R read there, its sd): read true R at h on fresh draws; while it misses the target by more than
    REFINE_TOL, add the reading to the path and interpolate again (at most REFINE_STEPS times). The reading
    closest to the target is returned."""
    points = list(cal)
    best = (h, math.nan, math.nan)
    for step in range(REFINE_STEPS + 1):
        w = world_at(h, a)
        r, nw, no, cap, sd = true_r(w, seed + 31 * step, players=players, bootstraps=REFINE_BOOTSTRAPS)
        if log:
            log(f"  target R {target:g}: h={h:.3f} reads true R {r:.3f} (sd {sd:.3f})")
        if math.isfinite(r) and not (math.isfinite(best[1]) and abs(best[1] - target) <= abs(r - target)):
            best = (h, r, sd)
        if not math.isfinite(r) or abs(r - target) <= REFINE_TOL or step == REFINE_STEPS:
            break
        points = sorted(points + [TrueR(h, w.flip, w.extra, r, nw, no, cap)], key=lambda c: c.h)
        nxt = h_for(target, points)
        if nxt is None:
            break
        h = nxt
    return best


@dataclass
class Cell:
    target_r: float
    kind: str  # "world" or "null"
    h: float | None
    true_r: float  # read again at the chosen world (exactly 1 for the null)
    true_r_sd: float  # its Monte Carlo sd (resampling the simulated new players); 0 for the null
    players: int
    hits: int
    reps: int
    p: dict[str, float]  # GO, NO-GO, INCONCLUSIVE
    mc_se: dict[str, float]
    r_median: float  # the median estimate of R over the simulated studies (no value counts as infinite)
    no_value: float  # the share of studies where R had no value
    counts: dict[str, int] = field(default_factory=dict)  # studies with each decision
    bound95: dict[str, float] = field(default_factory=dict)  # exact one-sided 95% bound where p is 0 or 1


@dataclass
class Table:
    cells: list[Cell]
    calibration: list[TrueR]
    seed: int
    reps: int
    noise_source: str
    noise_label: str
    label: str = LABEL
    notes: list[str] = field(default_factory=list)
    cal_players: int = CAL_PLAYERS
    max_decrease: float = 0.0  # the largest EM log-likelihood drop over every fold fit in the table (U8)
    fold_steps: int = 0  # the most EM steps any fold took
    unconverged: int = 0  # folds stopped by study.FOLD_MAX_STEPS


def _studies(world: sim.StudyWorld, P: int, n: int, reps: int, rng: np.random.Generator,
             null: bool) -> tuple[study.Estimate, study.Prior]:
    d = sim.draw_study(world, reps, P, n, rng)
    sums = study.sums_of_stack(d.X, d.Y)
    prior = study.fold_priors(sums)
    grid = study.grid_for(n - 2 * study.fixdir.BASELINE_BALLS)
    aw, ao = study.accuracy_curves(d.X, d.Y, d.block, d.codes, prior, grid, rng)
    if null:  # the exchangeable null: the "with" arm is the own learner again, on independent shuffles
        _, aw = study.accuracy_curves(d.X, d.Y, d.block, d.codes, prior, grid, rng)
    return study.estimate(aw, ao, grid, rng), prior


def bound95(count: int, reps: int) -> float:
    """The exact one-sided 95% bound on a probability seen count times in reps: the upper bound when count is 0,
    the lower bound when count is reps (Clopper and Pearson)."""
    if count == 0:
        return 1.0 - 0.05 ** (1.0 / reps)
    if count == reps:
        return 0.05 ** (1.0 / reps)
    return math.nan


def build(a: sim.Anchor | None = None, *, seed: int = SEED, reps: int = REPS, players: tuple[int, ...] = PLAYERS,
          hits: tuple[int, ...] = HITS, targets: tuple[float, ...] = TRUE_R, path: tuple[float, ...] = PATH_H,
          cal_players: int = CAL_PLAYERS, noise_source: str = "model.synthetic defaults",
          noise_label: str = NOISE_DEFAULT_LABEL, log: Callable[[str], None] | None = None) -> Table:
    """The power table. Deterministic in seed."""
    a = a if a is not None else sim.anchor()
    if reps < 2:
        raise PowerError("reps must be at least 2")
    cal = calibrate(a, seed, path, cal_players, log)
    chosen: dict[float, float | None] = {t: h_for(t, cal) for t in targets}
    null_h = chosen.get(NULL_WORLD_R) or h_for(NULL_WORLD_R, cal) or path[-1]
    cells, notes, worst, fold_steps, capped = [], [], 0.0, 0, 0
    for i, t in enumerate(targets):
        h = chosen[t]
        if h is None:
            kind, world, tr, tr_sd = "null", world_at(null_h, a), 1.0, 0.0
            reach = [c.r for c in cal if math.isfinite(c.r)]
            notes.append(f"true R {t:g} is not reached on the path (true R runs from {min(reach):.3f} to "
                         f"{max(reach):.3f}); its rows are the exchangeable null (R = 1 exactly), hits drawn from "
                         f"the world at h = {null_h:.3f}")
        else:
            kind, (h, tr, tr_sd) = "world", refine(t, h, cal, a, seed + 7919 * (i + 1), cal_players, log)
            world = world_at(h, a)
        for j, P in enumerate(players):
            for k, n in enumerate(hits):
                t0 = time.perf_counter()
                rng = np.random.default_rng([seed, i, j, k])
                est, prior = _studies(world, P, n, reps, rng, null=(kind == "null"))
                worst, fold_steps = max(worst, prior.max_decrease), max(fold_steps, prior.steps)
                capped += prior.unconverged
                dec = np.asarray(est.decision)
                counts = {name: int(np.sum(dec == code)) for code, name in enumerate(study.DECISIONS)}
                p = {name: k / reps for name, k in counts.items()}
                se = {name: math.sqrt(v * (1 - v) / reps) for name, v in p.items()}
                bounds = {name: bound95(k, reps) for name, k in counts.items() if k in (0, reps)}
                rv = np.where(np.isfinite(est.r), est.r, np.inf)
                cells.append(Cell(t, kind, h, float(tr), float(tr_sd), P, n, reps, p, se, float(np.median(rv)),
                                  float(np.mean(~np.isfinite(est.r))), counts, bounds))
                if log:
                    log(f"  R {t:g} P {P} n {n}: GO {p['GO']:.2f} NO-GO {p['NO-GO']:.2f} "
                        f"inconclusive {p['INCONCLUSIVE']:.2f} ({time.perf_counter() - t0:.1f} s)")
    return Table(cells, cal, seed, reps, noise_source, noise_label, notes=notes, cal_players=cal_players,
                 max_decrease=worst, fold_steps=fold_steps, unconverged=capped)


def table_lines(tb: Table) -> list[str]:
    lines = [*textwrap.wrap(f"power table (every number MOCK: simulated studies; noise from {tb.noise_source}, "
                            f"{tb.noise_label}; between-player spread ASSUMED: the dial h, a usual-ball sd of "
                            f"{sim.INTERCEPT_SD:.2f} outcome spreads and a log-noise sd of {sim.NOISE_LOG_SD:.2f}; "
                            f"fix chooser: {FIX_CHOOSER}; seed {tb.seed}, {tb.reps} studies per cell; a "
                            "probability of 0 or 1 shows its count and an exact one-sided 95% bound)", WIDTH),
             f"{'target':>6} {'kind':>5} {'true R (sd)':>13} {'P':>3} {'n':>4}  {'P(GO)':>13} {'P(NO-GO)':>13} "
             f"{'P(inconcl.)':>13}  {'median R est':>12} {'no value':>8}"]
    for c in tb.cells:
        def f(name: str) -> str:
            k = c.counts.get(name)
            if k == 0:
                return f"0/{c.reps} <={c.bound95[name]:.2f}"
            if k == c.reps:
                return f"{k}/{c.reps} >={c.bound95[name]:.2f}"
            return f"{c.p[name]:.2f} +- {c.mc_se[name]:.2f}"
        med = "inf" if not math.isfinite(c.r_median) else f"{c.r_median:.2f}"
        read = f"{c.true_r:.3f} ({c.true_r_sd:.3f})"
        lines.append(f"{c.target_r:>6.2f} {c.kind:>5} {read:>13} {c.players:>3} {c.hits:>4}  {f('GO'):>13} "
                     f"{f('NO-GO'):>13} {f('INCONCLUSIVE'):>13}  {med:>12} {c.no_value:>8.2f}")
    lines.extend(textwrap.wrap(f"calibration path (oracle prior on {tb.cal_players} simulated new players with "
                               f"{CAL_HITS} hits each, MOCK): h, flip, extra, true R, N with / N without, the "
                               "oracle arm's share right at the largest n", WIDTH))
    for c in tb.calibration:
        lines.append(f"  h {c.h:.2f}  flip {c.flip:.2f}  extra {c.extra:.2f}  true R {c.r:.3f}  N {c.n_with:.1f} / "
                     f"{c.n_without:.1f}  share {c.cap:.2f}")
    lines.extend(textwrap.wrap(
        f"fold fits (study.fold_priors): each fold from the other players only, until a chunk of {study.FOLD_CHUNK} "
        f"steps moves its prior by less than {study.FOLD_TOL:g}; most steps {tb.fold_steps}, stopped unconverged "
        f"by the {study.FOLD_MAX_STEPS}-step cap {tb.unconverged}; EM largest drop {tb.max_decrease:.1e}", WIDTH))
    for n in tb.notes:
        lines.extend(textwrap.wrap(f"note: {n}", WIDTH, subsequent_indent="  "))
    return lines


def to_json(tb: Table) -> dict[str, Any]:
    return {"label": tb.label, "report_only": True, "seed": tb.seed, "reps": tb.reps,
            "calibration_players": tb.cal_players, "calibration_hits": CAL_HITS,
            "noise_source": tb.noise_source, "noise_label": tb.noise_label,
            "between_player_spread": "ASSUMED", "rule": study.rule_text(), "fix_chooser": FIX_CHOOSER,
            "fold_fits": {"tol": study.FOLD_TOL, "chunk": study.FOLD_CHUNK, "max_steps": study.FOLD_MAX_STEPS,
                          "most_steps": tb.fold_steps, "unconverged": tb.unconverged,
                          "max_decrease": tb.max_decrease},
            "cells": [c.__dict__ for c in tb.cells], "calibration": [c.__dict__ for c in tb.calibration],
            "notes": tb.notes}


def main(argv: list[str] | None = None) -> int:
    from population import io as pio

    ap = argparse.ArgumentParser(description="The ten-player study's power table (MOCK, report only).")
    ap.add_argument("--from-session", default=None, metavar="NAME",
                    help="anchor the noise on this real session's measured noise")
    ap.add_argument("--reps", type=int, default=REPS, help=f"simulated studies per cell ({REPS})")
    ap.add_argument("--seed", type=int, default=SEED, help=f"the table's seed ({SEED})")
    ap.add_argument("--json", nargs="?", const="", default=None, metavar="PATH",
                    help=f"write the table here (default folder {pio.DEFAULT_OUT})")
    args = ap.parse_args(argv)
    started = time.perf_counter()
    a, source, nlabel = None, "model.synthetic defaults", NOISE_DEFAULT_LABEL
    if args.from_session:
        try:
            table = pio.session_table(args.from_session)
        except pio.PopulationIOError as exc:
            print(f"population power: NOT RUN: {exc}", file=sys.stderr)
            return 3
        a = sim.anchor(noise_sd=sim.session_noise(table), source=f"session {args.from_session}")
        source, nlabel = f"session {args.from_session}", NOISE_SESSION_LABEL
    tb = build(a, seed=args.seed, reps=args.reps, noise_source=source, noise_label=nlabel,
               log=lambda m: print(m, file=sys.stderr, flush=True))
    print("\n".join(textwrap.wrap(f"population power: report only; the rule ({study.rule_text()})", WIDTH)))
    for line in table_lines(tb):
        print(line)
    print(f"population power: {len(tb.cells)} cells in {time.perf_counter() - started:.0f} s; exit 0")
    if args.json is not None:
        path = pio.write_report(to_json(tb), pio.DEFAULT_OUT / "power.json" if args.json == "" else args.json)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
