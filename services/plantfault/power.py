"""The self-test and power study: can the scorer tell coaches apart, and how many trials does it need? Owner: aryan.

Coaches here are noisy oracles (baselines.noisy_oracle): skill k is the chance of naming the right fault and picking
the best fix, so a skill gap of 0.2 means one coach is right 20 percentage points more often. Decks are drawn from a
pool of POOL_TRIALS simulated trials (its own seed, never the public deck's). One repetition:

    two coaches A (skill k0) and B (k0 + delta), each answering two decks of n trials (deck 1 and deck 2)
    spread = |mean of A's runs - mean of B's runs|, gap = the larger of |A1 - A2| and |B1 - B2|
    PASS if spread > gap (score.verdict's rule with observed repeat runs); "right" if B is also ranked above A

"parallel" draws deck 2 afresh (a second deck, as a human retest needs, since people remember answers); "same" reuses
deck 1 (the coach's answers are the only thing that changes). Power = the share of repetitions that PASS and are
right; at delta = 0 the PASS share is the false-pass rate. The stricter rule (REPORT, not the spec's verdict) also
asks that the paired 95% interval of the higher coach's deck-1 per-trial scores minus the other's lie above 0.
The one-run check treats two runs of one coach as two coaches with one run each, so the gap is
score.bootstrap_gap, as the scorer does when nobody repeats.

Checks S1 to S5 have bars fixed before any result was seen; R rows are REPORT. Every number is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from plantfault import baselines as B
from plantfault import deck as D
from plantfault import params as P
from plantfault import score as S

POOL_SEED = 31415
POOL_TRIALS = 1000
BASE_SKILL = 0.5
DELTAS = (0.0, 0.1, 0.2, 0.3)
SIZES = (20, 40, 60, 100, 200)
REPS = 400
BOOT_REPS = 300  # bootstrap resamples per repetition in the one-run check
POWER_BAR = 0.8
FALSE_PASS_BAR = 0.05


@dataclass
class Check:
    id: str
    what: str
    value: str
    bar: str
    status: str

    def line(self) -> str:
        return f"{self.id:4} {self.status:6} {self.what}: {self.value} (bar {self.bar})"

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__) | {"label": P.MOCK}


def pool(n: int = POOL_TRIALS, seed: int = POOL_SEED) -> tuple[np.ndarray, np.ndarray]:
    return D.build(n=n, seed=seed).arrays()


def _decks(rng: np.random.Generator, size: int, n: int, reps: int) -> np.ndarray:
    return np.argsort(rng.random((reps, size)), axis=1)[:, :n]


def _trials(prim: np.ndarray, gains: np.ndarray, skill: float, seed: int) -> np.ndarray:
    named, fix, pred, _ = B.noisy_oracle(prim, gains, skill, seed)
    return S.per_trial(S.trial_parts(prim, gains, named, fix, pred))


def _run(prim: np.ndarray, gains: np.ndarray, skill: float, seed: int) -> np.ndarray:
    return 100.0 * _trials(prim, gains, skill, seed).mean(axis=-1)


def paired_lower(sb: np.ndarray, sa: np.ndarray) -> np.ndarray:
    """Lower end of the normal 95% interval of the paired per-trial difference sb - sa (x 100), per row."""
    d = 100.0 * (sb - sa)
    return d.mean(axis=-1) - 1.96 * d.std(axis=-1, ddof=1) / np.sqrt(d.shape[-1])


def pair(prim: np.ndarray, gains: np.ndarray, n: int, delta: float, reps: int = REPS, mode: str = "parallel",
         seed: int = 0, base: float = BASE_SKILL) -> dict[str, float]:
    """PASS share and right-order share for coaches of skill base and base + delta, two runs each."""
    if mode not in ("parallel", "same"):
        raise P.PlantError(f"mode must be parallel or same, got {mode!r}")
    rng = np.random.default_rng([seed, n, int(round(delta * 1000)), 0 if mode == "same" else 1])
    i1 = _decks(rng, len(prim), n, reps)
    i2 = i1 if mode == "same" else _decks(rng, len(prim), n, reps)
    s = int(rng.integers(1 << 30))
    ta, tb = _trials(prim[i1], gains[i1], base, s), _trials(prim[i1], gains[i1], base + delta, s + 1)
    a1, b1 = 100.0 * ta.mean(axis=-1), 100.0 * tb.mean(axis=-1)
    a2, b2 = _run(prim[i2], gains[i2], base, s + 2), _run(prim[i2], gains[i2], base + delta, s + 3)
    spread = np.abs((a1 + a2) / 2 - (b1 + b2) / 2)
    gap = np.maximum(np.abs(a1 - a2), np.abs(b1 - b2))
    passed = spread > gap
    right = (b1 + b2) / 2 > (a1 + a2) / 2
    hi_first = np.where(right, 1.0, -1.0)[:, None]
    strict = passed & (paired_lower(hi_first * tb, hi_first * ta) > 0)  # the higher coach's deck-1 run minus the other
    return {"pass": float(passed.mean()), "power": float((passed & right).mean()),
            "strict_pass": float(strict.mean()), "strict_power": float((strict & right).mean()),
            "mean_spread": float(spread.mean()), "mean_gap": float(gap.mean())}


def one_run_same_coach(prim: np.ndarray, gains: np.ndarray, n: int, reps: int = REPS, seed: int = 0,
                       skill: float = BASE_SKILL, boot: int = BOOT_REPS) -> float:
    """PASS share when two runs of one coach on one deck are scored as two coaches with one run each."""
    rng = np.random.default_rng([seed, n, 7])
    idx = _decks(rng, len(prim), n, reps)
    p, g = prim[idx], gains[idx]
    s = int(rng.integers(1 << 30))
    per = []
    for k in (s, s + 1):
        named, fix, pred, _ = B.noisy_oracle(p, g, skill, k)
        per.append(S.per_trial(S.trial_parts(p, g, named, fix, pred)))
    h = [100 * x.mean(axis=1) for x in per]
    gaps = []
    for x in per:
        j1, j2 = rng.integers(0, n, (2, reps, boot, n))
        r = np.arange(reps)[:, None, None]
        d = np.abs(100 * x[r, j1].mean(-1) - 100 * x[r, j2].mean(-1))
        gaps.append(np.quantile(d, P.GAP_QUANTILE, axis=1))
    return float((np.abs(h[0] - h[1]) > np.maximum(*gaps)).mean())


def field(prim: np.ndarray, gains: np.ndarray, skills: tuple[float, ...], n: int, reps: int = REPS,
          seed: int = 0) -> float:
    """PASS share for a field of coaches with these skills, two runs each on parallel decks (score.verdict's rule)."""
    rng = np.random.default_rng([seed, n, len(skills), 11])
    i1, i2 = _decks(rng, len(prim), n, reps), _decks(rng, len(prim), n, reps)
    s = int(rng.integers(1 << 30))
    runs = np.array([[_run(prim[i], gains[i], k, s + 10 * c + r) for r, i in enumerate((i1, i2))]
                     for c, k in enumerate(skills)])  # (coaches, 2, reps)
    means = runs.mean(axis=1)
    spread = means.max(axis=0) - means.min(axis=0)
    gap = np.abs(runs[:, 0] - runs[:, 1]).max(axis=0)
    return float((spread > gap).mean())


def needed(table: dict[float, dict[int, float]], bar: float = POWER_BAR) -> dict[float, int | None]:
    """For each skill gap, the smallest deck size whose power reaches the bar (None if none does)."""
    return {d: next((n for n in sorted(row) if row[n] >= bar), None) for d, row in table.items()}


def selftest(quick: bool = False) -> dict[str, Any]:
    """Run the scripted coaches on the public deck and the power study on the pool. quick: fewer repetitions."""
    reps = 100 if quick else REPS
    sizes = (20, 60, 200) if quick else SIZES
    dk = D.build()
    prim, gains = dk.arrays()
    ids = dk.trial_ids
    runs = []
    for name, coach in B.coaches(dk.coach, prim, gains).items():
        for r in (1, 2):
            runs.append(S.score_run(B.to_sheet(name, str(r), dk.coach["deck_id"], ids, coach(r)), prim, gains, ids,
                                    b=500 if quick else P.BOOTSTRAP))
    v = S.verdict(runs)
    h = {c: v.coaches[c] for c in v.coaches}
    pp, pg = pool(400 if quick else POOL_TRIALS)
    pairs = {d: {n: pair(pp, pg, n, d, reps) for n in sizes} for d in DELTAS}
    power = {d: {n: r["power"] for n, r in row.items()} for d, row in pairs.items()}
    strict = {d: {n: r["strict_power"] for n, r in row.items()} for d, row in pairs.items()}
    false_pass = {n: pairs[0.0][n]["pass"] for n in sizes}
    strict_false = {n: pairs[0.0][n]["strict_pass"] for n in sizes}
    same_deck = {n: pair(pp, pg, n, 0.0, reps, mode="same")["pass"] for n in sizes}
    one_run = {n: one_run_same_coach(pp, pg, n, reps // 2 if quick else reps, boot=100 if quick else BOOT_REPS)
               for n in sizes}
    field_null = {n: field(pp, pg, (BASE_SKILL,) * 5, n, reps) for n in sizes}
    field_real = {n: field(pp, pg, (0.4, 0.45, 0.5, 0.55, 0.6), n, reps) for n in sizes}
    need = needed({d: power[d] for d in DELTAS if d > 0})
    need_strict = needed({d: strict[d] for d in DELTAS if d > 0})
    noisy = [h[f"noisy_{k:.1f}"] for k in (0.2, 0.4, 0.6, 0.8)]
    p200 = power[0.2][max(sizes)]
    checks = [
        Check("S1", "oracle above rules above random on the public deck (headline)",
              f"{h['oracle']:.1f} > {h['rules']:.1f} > {h['random']:.1f}", "strictly in that order",
              "PASS" if h["oracle"] > h["rules"] > h["random"] else "FAIL"),
        Check("S2", "noisy oracles rank by skill 0.2, 0.4, 0.6, 0.8", " < ".join(f"{x:.1f}" for x in noisy),
              "strictly increasing", "PASS" if all(a < b for a, b in zip(noisy, noisy[1:])) else "FAIL"),
        Check("S3", "the scripted field's verdict on the public deck", f"{v.verdict}: spread {v.spread:.1f} vs gap "
              f"{v.gap:.1f}", "PASS", "PASS" if v.verdict == "PASS" else "FAIL"),
        Check("S4", f"power, skill gap 0.2, {max(sizes)} trials, two runs each, parallel decks",
              f"{p200:.2f}", f">= {POWER_BAR}", "PASS" if p200 >= POWER_BAR else "FAIL"),
        Check("S5", f"two runs of one coach (skill {BASE_SKILL}) scored as two coaches, bootstrap gap, "
              f"{max(sizes)} trials: false PASS share", f"{one_run[max(sizes)]:.3f}", f"<= {FALSE_PASS_BAR}",
              "PASS" if one_run[max(sizes)] <= FALSE_PASS_BAR else "FAIL"),
        Check("R1", "trials needed for power 0.8, by skill gap",
              ", ".join(f"{d:.1f}: {need[d] if need[d] else f'> {max(sizes)}'}" for d in need), "-", "REPORT"),
        Check("R2", "stricter rule (spread > gap and the paired 95% interval of best minus worst above 0): false "
              "PASS share at skill gap 0 and power at 0.1 / 0.2 / 0.3, by trials",
              ", ".join(f"{n}: {strict_false[n]:.3f}; {strict[0.1][n]:.2f} / {strict[0.2][n]:.2f} / "
                        f"{strict[0.3][n]:.2f}" for n in sizes), "-", "REPORT"),
        Check("R3", "stricter rule: trials needed for power 0.8, by skill gap",
              ", ".join(f"{d:.1f}: {need_strict[d] if need_strict[d] else f'> {max(sizes)}'}" for d in need_strict),
              "-", "REPORT"),
        Check("R4", "false PASS share, two equal coaches, two runs each (parallel / same deck), by trials",
              ", ".join(f"{n}: {false_pass[n]:.2f} / {same_deck[n]:.2f}" for n in sizes), "-", "REPORT"),
        Check("R5", "PASS share, five equal coaches (null) and five spread 0.4 to 0.6, by trials",
              ", ".join(f"{n}: {field_null[n]:.2f} / {field_real[n]:.2f}" for n in sizes), "-", "REPORT"),
    ]
    return {"label": P.MOCK, "report_only": True, "quick": quick, "reps": reps, "sizes": list(sizes),
            "base_skill": BASE_SKILL, "checks": [c.to_json() for c in checks],
            "power": {f"{d:.1f}": {str(n): round(x, 3) for n, x in row.items()} for d, row in power.items()},
            "strict_power": {f"{d:.1f}": {str(n): round(x, 3) for n, x in row.items()} for d, row in strict.items()},
            "strict_false_pass": strict_false, "strict_trials_needed": {f"{d:.1f}": n for d, n in need_strict.items()},
            "false_pass_parallel": false_pass, "false_pass_same_deck": same_deck, "one_run_false_pass": one_run,
            "field_null_pass": field_null, "field_spread_pass": field_real,
            "trials_needed": {f"{d:.1f}": n for d, n in need.items()},
            "scripted": [r.to_json() for r in runs], "verdict": v.to_json(),
            "human_minutes": {str(n): round(n * P.SECONDS_PER_TRIAL_HUMAN / 60.0) for n in sizes},
            "_lines": [c.line() for c in checks], "_table": S.table(runs, v)}


__all__ = ["BASE_SKILL", "Check", "DELTAS", "POOL_SEED", "POOL_TRIALS", "SIZES", "field", "needed",
           "one_run_same_coach", "pair", "pool", "selftest"]
