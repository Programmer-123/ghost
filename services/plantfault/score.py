"""Scores coaches on a sealed deck, with bootstrap intervals, the test-retest gap and the PASS or KILL verdict.
Owner: aryan.

Per trial a coach earns three parts, each from 0 to 1 (ASSUMED weights params.HEADLINE_WEIGHTS, a third each):

    naming      1 if the named fault is the trial's primary fault ("none" on a control), else 0
    fix         (gain of the chosen fix - worst fix's gain) / (best fix's gain - worst fix's gain)
    prediction  max(0, 1 - |predicted gain - true gain of the chosen fix| / PRED_SCALE_PTS)

headline = 100 x the mean over trials of the weighted parts. Also reported: naming accuracy, mean regret (best gain
minus chosen gain, pts), the prediction's mean absolute error and its calibration slope (true gain regressed on
predicted gain; 1 is calibrated), and the Brier score of the confidence against naming being right. Intervals are
percentile bootstraps over trials (seeded).

Verdict. A coach's headline is the mean of their runs. spread = best coach's headline - worst coach's headline.
gap = the largest observed headline difference between two runs of the same coach, when any coach has two runs
("observed"); otherwise a bootstrap estimate: for each coach the GAP_QUANTILE quantile of |H1 - H2| for two
independent bootstrap resamples of their trials, the largest over coaches ("bootstrap"). PASS if spread > gap,
else KILL. A stricter rule is reported alongside (not the verdict): spread > gap and the paired bootstrap 95%
interval of best minus worst (first runs, same trials) above 0.
Scores are computed from MOCK swings and the coaches' PREDICTED gains: every number here is MOCK.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from plantfault import faults
from plantfault import params as P
from plantfault.answers import Sheet

PARTS = ("naming", "fix", "prediction")


def trial_parts(primary: np.ndarray, gains: np.ndarray, named: np.ndarray, fix: np.ndarray,
                predicted: np.ndarray) -> np.ndarray:
    """(..., n, 3) the three parts per trial. primary, named: indices into faults.NAMES; fix: into FIXES; gains
    (..., n, len(FIXES)). Leading axes are batches (several coaches, runs or decks at once)."""
    chosen = np.take_along_axis(np.broadcast_to(gains, named.shape + gains.shape[-1:]), fix[..., None], -1)[..., 0]
    lo, hi = gains.min(axis=-1), gains.max(axis=-1)
    naming = (named == primary).astype(float)
    fixq = (chosen - lo) / np.where(hi > lo, hi - lo, 1.0)
    pred = np.clip(1.0 - np.abs(predicted - chosen) / P.PRED_SCALE_PTS, 0.0, 1.0)
    return np.stack([naming, fixq, pred], axis=-1)


def per_trial(parts: np.ndarray) -> np.ndarray:
    w = np.array([P.HEADLINE_WEIGHTS[p] for p in PARTS])
    return parts @ w / w.sum()


def headline(parts: np.ndarray) -> np.ndarray:
    return 100.0 * per_trial(parts).mean(axis=-1)


def sheet_arrays(sheet: Sheet, trial_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    by = {a.trial_id: a for a in sheet.answers}
    a = [by[t] for t in trial_ids]
    return (np.array([faults.NAMES.index(x.fault) for x in a]), np.array([P.FIXES.index(x.fix) for x in a]),
            np.array([x.predicted_gain for x in a], dtype=float), np.array([x.confidence for x in a], dtype=float))


def _boot_index(n: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(b, n))


def _ci(values: np.ndarray) -> list[float]:
    return [round(float(np.percentile(values, 2.5)), 2), round(float(np.percentile(values, 97.5)), 2)]


def bootstrap_gap(scores: np.ndarray, b: int = P.BOOTSTRAP, seed: int = P.BOOTSTRAP_SEED) -> float:
    """GAP_QUANTILE quantile of |H1 - H2| for two independent resamples of one run's per-trial scores (0 to 1)."""
    n = len(scores)
    i1, i2 = _boot_index(n, b, seed), _boot_index(n, b, seed + 1)
    return float(np.quantile(np.abs(100 * scores[i1].mean(1) - 100 * scores[i2].mean(1)), P.GAP_QUANTILE))


@dataclass
class RunScore:
    coach: str
    run: str
    deck_id: str
    n: int
    headline: float
    headline_ci: list[float]
    naming_accuracy: float
    naming_ci: list[float]
    fix_quality: float
    mean_regret_pts: float
    prediction_mae_pts: float
    calibration_slope: float | None
    brier: float
    bootstrap_gap: float
    scores: np.ndarray = field(repr=False)

    def to_json(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "scores"}
        return d | {"label": P.MOCK, "unit": {"headline": "points out of 100", "mean_regret_pts": P.SCORE_UNIT,
                                              "prediction_mae_pts": P.SCORE_UNIT}}


def score_run(sheet: Sheet, primary: np.ndarray, gains: np.ndarray, trial_ids: list[str],
              b: int = P.BOOTSTRAP, seed: int = P.BOOTSTRAP_SEED) -> RunScore:
    named, fix, pred, conf = sheet_arrays(sheet, trial_ids)
    parts = trial_parts(primary, gains, named, fix, pred)
    s = per_trial(parts)
    n = len(s)
    idx = _boot_index(n, b, seed)
    chosen = gains[np.arange(n), fix]
    right = (named == primary).astype(float)
    slope = None
    if np.ptp(pred) > 1e-9:
        slope = round(float(np.polyfit(pred, chosen, 1)[0]), 3)
    return RunScore(coach=sheet.coach, run=sheet.run, deck_id=sheet.deck_id, n=n,
                    headline=round(100 * float(s.mean()), 2),
                    headline_ci=_ci(100 * s[idx].mean(1)), naming_accuracy=round(float(right.mean()), 3),
                    naming_ci=_ci(right[idx].mean(1)), fix_quality=round(float(parts[:, 1].mean()), 3),
                    mean_regret_pts=round(float(np.mean(gains.max(1) - chosen)), 3),
                    prediction_mae_pts=round(float(np.mean(np.abs(pred - chosen))), 3), calibration_slope=slope,
                    brier=round(float(np.mean((conf - right) ** 2)), 4),
                    bootstrap_gap=round(bootstrap_gap(s, b, seed), 2), scores=s)


@dataclass
class Verdict:
    verdict: str
    spread: float
    gap: float
    gap_method: str
    best: str
    worst: str
    coaches: dict[str, float]
    spread_ci: list[float] | None
    strict: str
    note: str

    def to_json(self) -> dict[str, Any]:
        return dict(self.__dict__) | {"label": P.MOCK, "report_only": True}


def verdict(runs: list[RunScore], b: int = P.BOOTSTRAP, seed: int = P.BOOTSTRAP_SEED) -> Verdict:
    """PASS if the best and worst coach are further apart than two runs of the same coach, else KILL."""
    by: dict[str, list[RunScore]] = {}
    for r in runs:
        by.setdefault(r.coach, []).append(r)
    if len(by) < 2:
        raise P.PlantError("a verdict needs answer files from at least two different coaches")
    means = {c: round(float(np.mean([r.headline for r in rs])), 2) for c, rs in by.items()}
    best, worst = max(means, key=means.get), min(means, key=means.get)
    spread = round(means[best] - means[worst], 2)
    pairs = [abs(a.headline - c.headline) for rs in by.values() for i, a in enumerate(rs) for c in rs[i + 1:]]
    if pairs:
        gap, method = round(max(pairs), 2), "observed"
        note = (f"gap = the largest headline difference between two runs of the same coach "
                f"({sum(len(rs) > 1 for rs in by.values())} coaches with repeat runs)")
    else:
        gap, method = round(max(r.bootstrap_gap for r in runs), 2), "bootstrap"
        note = (f"no coach has two runs, so gap = the bootstrap estimate: the {P.GAP_QUANTILE:g} quantile of the "
                "difference between two resamples of one run's trials, largest over coaches; a real second run "
                "is better")
    spread_ci = None
    shared = [(x, y) for x in by[best] for y in by[worst] if x.deck_id == y.deck_id]
    if shared:  # paired over the same trials: the first runs of best and worst on one deck
        sb, sw = shared[0][0].scores, shared[0][1].scores
        idx = _boot_index(len(sb), b, seed + 2)
        spread_ci = _ci(100 * (sb[idx].mean(1) - sw[idx].mean(1)))
    strict = "PASS" if spread > gap and spread_ci is not None and spread_ci[0] > 0 else "KILL"
    return Verdict(verdict="PASS" if spread > gap else "KILL", spread=spread, gap=gap, gap_method=method, best=best,
                   worst=worst, coaches=means, spread_ci=spread_ci, strict=strict, note=note)


def table(runs: list[RunScore], v: Verdict | None) -> str:
    cols = ("coach", "run", "n", "headline", "95% CI", "naming", "fix", "regret", "pred MAE", "slope", "Brier",
            "boot gap")
    lines = ["All numbers MOCK (simulated swings; coaches' gains are PREDICTED). Report only.",
             "  ".join(f"{c:>10}" for c in cols)]
    for r in runs:
        vals = (r.coach[:10], r.run, r.n, f"{r.headline:.1f}", f"{r.headline_ci[0]:.0f}-{r.headline_ci[1]:.0f}",
                f"{r.naming_accuracy:.2f}", f"{r.fix_quality:.2f}", f"{r.mean_regret_pts:.2f}",
                f"{r.prediction_mae_pts:.2f}", "-" if r.calibration_slope is None else f"{r.calibration_slope:.2f}",
                f"{r.brier:.3f}", f"{r.bootstrap_gap:.1f}")
        lines.append("  ".join(f"{str(x):>10}" for x in vals))
    if v is not None:
        lines.append(f"VERDICT {v.verdict}: spread {v.spread:.2f} (best {v.best} - worst {v.worst}"
                     + (f", 95% CI {v.spread_ci[0]:.1f} to {v.spread_ci[1]:.1f}" if v.spread_ci else "")
                     + f") vs test-retest gap {v.gap:.2f} ({v.gap_method}). {v.note}.")
        lines.append(f"Stricter rule (REPORT): {v.strict} (spread > gap and the 95% CI of best minus worst above 0; "
                     "selftest R4 shows the plain rule passes about 1 time in 4 when coaches are equal).")
    return "\n".join(lines)


__all__ = ["PARTS", "RunScore", "Verdict", "bootstrap_gap", "headline", "per_trial", "score_run", "sheet_arrays",
           "table", "trial_parts", "verdict"]
