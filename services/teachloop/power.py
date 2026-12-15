"""Power study: how often would a small real study see a true coaching effect, and with how many people? Owner: aryan.

Two stages.

1. Calibrate (slow, the full simulator): `pool` MOCK people each run three blocks of demos three ways with common
   random numbers: practice only; Ghost's cue before block 2; Ghost's cue before block 3. Each block trains a
   robot. This gives, per person, robot success s1, s2, s3 (practice), c22, c23 (cued before block 2: blocks 2 and
   3) and c33 (cued before block 3). The spread of these numbers (people differ, robots trained on 50 demos are
   noisy, a 100-start test is noisy) is what makes small studies unreliable.

2. Resample (fast): a simulated study draws its people from the pool with replacement. To set the true effect to
   delta points, every block after a cue is shifted by the same amount so the pool's mean effect in the block right
   after the cue (c22 - s2) equals delta. Designs:

   between     n practice-only people and n coached people (the planned 3 vs 3). Estimate: mean gain difference,
               gain = s2 - s1 or c22 - s1. 100 demos per person.
   crossover   2n people, everyone coached once, at a random time: half before block 2, half before block 3.
               Per person d = (block 1 to 2 gain) - (block 2 to 3 gain); estimate = (mean d early - mean d late)/2.
               Practice that slows down over time cancels, because both halves share it. 150 demos per person.
   within_aab  2n people, everyone practises a block, then is coached: estimate = mean of (gain 2 to 3) - (gain 1
               to 2). Not randomised: practice that slows down biases it downwards. Shown as the warning case.

   "detects" = one-sided Welch (or one-sample) t-test p < 0.05. "passes the bar" = estimate >= 10 points.
Every number is MOCK (simulated people) and depends on the ASSUMED settings in params.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from teachloop.demonstrators import draw_person
from teachloop.experiment import PASS_BAR, path, rng_for, scaled
from teachloop.learner import eval_starts
from teachloop.params import Params, as_report

MOCK = "MOCK"
ALPHA = 0.05
DESIGNS = ("between", "crossover", "within_aab")
POOL_SEED = 777_000


@dataclass
class Pool:
    """Per-person robot success (points) under the three paths; arrays of length pool."""

    s1: np.ndarray
    s2: np.ndarray
    s3: np.ndarray
    c22: np.ndarray
    c23: np.ndarray
    c33: np.ndarray

    @property
    def effect(self) -> np.ndarray:
        """Each person's effect of the cue on the next block (points), the simulator's own."""
        return self.c22 - self.s2


def calibrate(pool: int, demos: int = 50, params: Params | None = None, cue_scale: float = 1.0,
              seed: int = POOL_SEED) -> Pool:
    """Run the full simulator on `pool` people, three paths each (the slow stage)."""
    world = scaled(params or Params(), cue_scale)
    starts = eval_starts(world)
    rows = []
    for i in range(pool):
        key = (seed, i)
        person = draw_person(f"pool-{i}", rng_for(*key, 0), world.population)
        prac = path(person, key, None, 3, demos, world, starts)
        c2 = path(person, key, 2, 3, demos, world, starts)
        c3 = path(person, key, 3, 3, demos, world, starts)
        assert c3[:2] == prac[:2] and c2[0] == prac[0]  # common random numbers: shared blocks are identical
        rows.append((prac[0], prac[1], prac[2], c2[1], c2[2], c3[2]))
    a = np.asarray(rows, dtype=float)
    return Pool(*(a[:, j] for j in range(6)))


def _welch_p(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One-sided p-values that mean(x) > mean(y), row by row (studies x people)."""
    nx, ny = x.shape[1], y.shape[1]
    vx, vy = x.var(axis=1, ddof=1) / nx, y.var(axis=1, ddof=1) / ny
    se = np.sqrt(vx + vy)
    t = np.where(se > 0, (x.mean(1) - y.mean(1)) / np.maximum(se, 1e-12), np.sign(x.mean(1) - y.mean(1)) * 1e9)
    df = np.where(se > 0, (vx + vy) ** 2 / np.maximum(vx ** 2 / (nx - 1) + vy ** 2 / (ny - 1), 1e-24), nx + ny - 2)
    return stats.t.sf(t, df)


def _one_sample_p(d: np.ndarray) -> np.ndarray:
    n = d.shape[1]
    se = d.std(axis=1, ddof=1) / np.sqrt(n)
    t = np.where(se > 0, d.mean(1) / np.maximum(se, 1e-12), np.sign(d.mean(1)) * 1e9)
    return stats.t.sf(t, n - 1)


def simulate(pool: Pool, design: str, n: int, delta: float, studies: int, rng: np.random.Generator
             ) -> tuple[np.ndarray, np.ndarray]:
    """(estimates, one-sided p-values) of `studies` simulated studies. n is people per arm (between) or half the
    people (crossover, within_aab), so every design uses 2n people."""
    shift = delta - float(pool.effect.mean())
    m = len(pool.s1)
    if design == "between":
        a = rng.integers(0, m, (studies, n))
        b = rng.integers(0, m, (studies, n))
        g_prac = pool.s2[a] - pool.s1[a]
        g_coach = pool.c22[b] + shift - pool.s1[b]
        return g_coach.mean(1) - g_prac.mean(1), _welch_p(g_coach, g_prac)
    if design == "crossover":
        a = rng.integers(0, m, (studies, n))  # coached before block 2
        b = rng.integers(0, m, (studies, n))  # coached before block 3
        c22, c23 = pool.c22[a] + shift, pool.c23[a] + shift
        d_early = (c22 - pool.s1[a]) - (c23 - c22)
        d_late = (pool.s2[b] - pool.s1[b]) - (pool.c33[b] + shift - pool.s2[b])
        return (d_early.mean(1) - d_late.mean(1)) / 2.0, _welch_p(d_early, d_late)
    if design == "within_aab":
        a = rng.integers(0, m, (studies, 2 * n))
        d = (pool.c33[a] + shift - pool.s2[a]) - (pool.s2[a] - pool.s1[a])
        return d.mean(1), _one_sample_p(d)
    raise ValueError(f"unknown design {design!r}: use one of {', '.join(DESIGNS)}")


def power_table(pool: Pool, sizes: list[int], deltas: list[float], studies: int, seed: int = 1
                ) -> list[dict[str, Any]]:
    rows = []
    for design in DESIGNS:
        for n in sizes:
            for k, delta in enumerate(deltas):
                est, p = simulate(pool, design, n, delta, studies, rng_for(seed, DESIGNS.index(design), n, k))
                rows.append({"design": design, "n": n, "people": 2 * n, "true_effect": delta, "label": MOCK,
                             "detects": round(float((p < ALPHA).mean()), 3),
                             "passes_bar": round(float((est >= PASS_BAR).mean()), 3),
                             "kills": round(float((est <= 0).mean()), 3),
                             "mean_estimate": round(float(est.mean()), 2),
                             "bias": round(float(est.mean() - delta), 2)})
    return rows


def size_for_power(pool: Pool, design: str, delta: float, target: float, studies: int, max_n: int = 200,
                   seed: int = 2) -> int | None:
    """Smallest n (per arm, or half the people) whose detection rate at delta reaches target; None past max_n."""
    lo_hit = None
    n = 3
    while n <= max_n:  # coarse doubling, then a linear search below the first hit
        est, p = simulate(pool, design, n, delta, studies, rng_for(seed, n))
        if (p < ALPHA).mean() >= target:
            lo_hit = n
            break
        n = n * 2 if n < 48 else n + 32
    if lo_hit is None:
        return None
    start = max(3, lo_hit // 2)
    for m in range(start, lo_hit + 1):
        est, p = simulate(pool, design, m, delta, studies, rng_for(seed, m))
        if (p < ALPHA).mean() >= target:
            return m
    return lo_hit


def run_power(pool_size: int = 30, studies: int = 4000, sizes: list[int] | None = None,
              deltas: list[float] | None = None, demos: int = 50, params: Params | None = None,
              cue_scale: float = 1.0) -> dict[str, Any]:
    sizes = sizes or [3, 5, 10, 20, 40]
    deltas = deltas or [0.0, 5.0, 10.0, 15.0, 20.0]
    world = params or Params()
    pool = calibrate(pool_size, demos, world, cue_scale)
    rows = power_table(pool, sizes, deltas, studies)
    needed = {d: {str(int(delta)): size_for_power(pool, d, delta, 0.8, studies) for delta in deltas if delta > 0}
              for d in DESIGNS}
    g12, eff = pool.s2 - pool.s1, pool.effect
    return {
        "report_only": True, "label": MOCK, "schema": "teachloop-power-v1",
        "note": "Simulated studies drawn from a pool of simulated people. Every number is MOCK; settings ASSUMED.",
        "settings": {"pool": pool_size, "studies_per_cell": studies, "demos_per_block": demos, "alpha": ALPHA,
                     "pass_bar_points": PASS_BAR, "cue_scale": cue_scale, "label": "ASSUMED"},
        "calibration": {"label": MOCK,
                        "robot_success_block1_mean": round(float(pool.s1.mean()), 1),
                        "robot_success_block1_sd": round(float(pool.s1.std(ddof=1)), 1),
                        "practice_gain_mean": round(float(g12.mean()), 1),
                        "practice_gain_sd": round(float(g12.std(ddof=1)), 1),
                        "sim_cue_effect_mean": round(float(eff.mean()), 1),
                        "sim_cue_effect_sd": round(float(eff.std(ddof=1)), 1)},
        "table": rows,
        "n_for_80pct_power": {"label": MOCK, "unit": "people per arm (between) or half the people (others)",
                              **{d: {**v, "label": MOCK} for d, v in needed.items()}},
        "params": as_report(world),
    }


def table(report: dict[str, Any]) -> str:
    c = report["calibration"]
    out = ["teachloop power (every number MOCK: simulated people; settings ASSUMED)",
           f"calibration pool {report['settings']['pool']}: block-1 robot success {c['robot_success_block1_mean']:.1f}"
           f" (sd {c['robot_success_block1_sd']:.1f}), practice gain {c['practice_gain_mean']:+.1f} (sd "
           f"{c['practice_gain_sd']:.1f}), simulator's own cue effect {c['sim_cue_effect_mean']:+.1f} (sd "
           f"{c['sim_cue_effect_sd']:.1f}) points",
           "detects = one-sided t-test p < 0.05; passes = estimate >= 10 points",
           f"{'design':<11} {'people':>6} " + " ".join(f"{'d=' + str(int(d)):>13}" for d in
                                                    sorted({r['true_effect'] for r in report['table']})),
           f"{'':<11} {'':>6} " + " ".join(f"{'detect/pass':>13}" for _ in
                                           sorted({r['true_effect'] for r in report['table']}))]
    cells: dict[tuple[str, int], list[str]] = {}
    for r in report["table"]:
        cells.setdefault((r["design"], r["people"]), []).append(f"{r['detects']:.2f}/{r['passes_bar']:.2f}")
    for (design, people), vals in cells.items():
        out.append(f"{design:<11} {people:>6} " + " ".join(f"{v:>13}" for v in vals))
    need = report["n_for_80pct_power"]
    for d in DESIGNS:
        parts = ", ".join(f"effect {k}: {'>200' if v is None else v}" for k, v in need[d].items() if k != "label")
        out.append(f"n for 80% power, {d}: {parts}")
    return "\n".join(out)
