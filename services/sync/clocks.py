"""Match the watch's knocks to the phone's sounds and fit the watch clock against the phone clock.

    watch seconds = offset + (1 + drift_ppm / 1e6) x phone seconds

Phone seconds are on the clip's audio clock (the master). A sound reaches the phone
distance / 343 m/s after it happens, so each phone event time is its audio onset minus
that sound delay before it is fitted.

1. Coarse match: slide the watch events against the phone events within guess +- 3 s.
   For each offset, count the pairs that line up within 25 ms; the offset where the most
   line up wins. The gaps between events are what make one offset stand out, so the
   runner-up count is reported too, and a close runner-up is flagged as ambiguous.
2. Fine fit: pair each phone event with the nearest watch event under the current model,
   fit a robust line (Theil-Sen), drop pairs further from it than max(5 x MAD, 10 ms),
   then refit the kept pairs by least squares, twice. Short recordings (under 8 pairs or
   60 s) fit the offset only and keep a given drift (0 ppm unless told), and say so. Claps
   at both ends of a block also fit the drift: 3 or more matched events in each end quarter
   of a span of 60 s or more pin both ends of the line (audit M11).
3. The fit's residuals give rms_ms and worst_ms. Pairs dropped in step 2 are listed with
   their residuals, never hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import theilslopes

COARSE_WINDOW_S = 3.0
COARSE_TOL_S = 0.025
AMBIGUOUS_RATIO = 0.75  # runner-up count / best count above this: the coarse match is ambiguous
KEEP_MAD_K = 5.0
KEEP_FLOOR_S = 0.010  # never drop a pair closer than one watch sample to the line
MIN_PAIRS = 3
MIN_DRIFT_PAIRS = 8
MIN_DRIFT_SPAN_S = 60.0
MIN_END_RUN = 3  # claps at both ends of a block: this many matched in each end quarter fits the drift (audit M11)
END_SHARE = 0.25


class SyncFitError(ValueError):
    """Too few events line up to fit the clocks."""


@dataclass
class ClockFit:
    offset_s: float  # watch seconds at phone second 0
    drift_ppm: float
    drift_fitted: bool
    x_mean: float  # mean phone time of the kept pairs (for the line's uncertainty)
    sxx: float  # sum of squared deviations of the kept phone times
    sigma_s: float  # residual standard deviation of the kept pairs
    n: int
    drift_prior_unc_ppm: float = 0.0  # when the drift was given, not fitted
    phone_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    watch_s: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def slope(self) -> float:
        return 1.0 + self.drift_ppm * 1e-6

    def to_watch(self, phone_t: float | np.ndarray) -> float | np.ndarray:
        return self.offset_s + self.slope * np.asarray(phone_t, float)

    def to_phone(self, watch_t: float | np.ndarray) -> float | np.ndarray:
        return (np.asarray(watch_t, float) - self.offset_s) / self.slope

    def residuals_s(self) -> np.ndarray:
        return self.watch_s - self.to_watch(self.phone_s)

    def line_unc_s(self, phone_t: float) -> float:
        """One-sigma uncertainty of the fitted line at phone_t (not of a single event)."""
        if self.n == 0:
            return float("inf")
        var = self.sigma_s**2 / self.n
        if self.drift_fitted and self.sxx > 0:
            var += self.sigma_s**2 * (phone_t - self.x_mean) ** 2 / self.sxx
        else:
            var += (self.drift_prior_unc_ppm * 1e-6 * (phone_t - self.x_mean)) ** 2
        return float(np.sqrt(var))

    @property
    def offset_unc_s(self) -> float:
        """Uncertainty of offset_s, the clock difference at phone second 0 (includes the drift's)."""
        return self.line_unc_s(0.0)

    @property
    def offset_mid_s(self) -> float:
        """The clock difference (watch - phone) at the middle of the events, where the fit pins it best."""
        return float(self.to_watch(self.x_mean) - self.x_mean)

    @property
    def offset_mid_unc_s(self) -> float:
        return self.line_unc_s(self.x_mean)

    @property
    def drift_unc_ppm(self) -> float | None:
        if not self.drift_fitted:
            return self.drift_prior_unc_ppm or None
        return float(self.sigma_s / np.sqrt(self.sxx) * 1e6) if self.sxx > 0 else None


def coarse_offset(phone_t: np.ndarray, watch_t: np.ndarray, guess: float = 0.0,
                  window: float | None = COARSE_WINDOW_S, tol: float = COARSE_TOL_S) -> dict[str, Any]:
    """The offset (watch - phone) where the most events line up within tol. window None searches everything."""
    p, w = np.sort(np.asarray(phone_t, float)), np.sort(np.asarray(watch_t, float))
    if p.size == 0 or w.size == 0:
        raise SyncFitError(f"nothing to match: {p.size} phone events, {w.size} watch events")
    d = (w[None, :] - p[:, None]).ravel()
    if window is not None:
        d = d[np.abs(d - guess) <= window + tol]
    if d.size == 0:
        raise SyncFitError(f"no watch event within {window} s of any phone event around offset {guess:.3f} s")
    d.sort()
    ends = np.searchsorted(d, d + 2 * tol, side="right")
    counts = ends - np.arange(d.size)
    i = int(np.argmax(counts))
    best = float(np.median(d[i:ends[i]]))
    far = np.abs((d + tol) - best) > 4 * tol  # windows centred well away from the winner
    runner = int(counts[far].max()) if far.any() else 0
    return {"offset_s": best, "count": int(counts[i]), "runner_up_count": runner,
            "ambiguous": bool(counts[i] < MIN_PAIRS or runner >= AMBIGUOUS_RATIO * counts[i]),
            "guess_s": guess, "window_s": window, "tol_s": tol}


def pair_events(phone_t: np.ndarray, watch_t: np.ndarray, model: ClockFit | None, offset: float,
                tol: float) -> list[tuple[int, int, float]]:
    """One-to-one pairs (phone index, watch index, residual s) within tol of the model, closest first."""
    mapped = model.to_watch(phone_t) if model is not None else np.asarray(phone_t) + offset
    cands = []
    for i, m in enumerate(mapped):
        j = int(np.searchsorted(watch_t, m))
        for jj in (j - 1, j):
            if 0 <= jj < watch_t.size and abs(watch_t[jj] - m) <= tol:
                cands.append((abs(watch_t[jj] - m), i, jj, float(watch_t[jj] - m)))
    cands.sort()
    used_p, used_w, out = set(), set(), []
    for _, i, j, r in cands:
        if i not in used_p and j not in used_w:
            used_p.add(i)
            used_w.add(j)
            out.append((i, j, r))
    return sorted(out)


def ends_pinned(x: np.ndarray) -> bool:
    """MIN_END_RUN or more events in each end quarter of a span of MIN_DRIFT_SPAN_S or more (claps at both ends)."""
    x = np.asarray(x, float)
    if x.size < 2 * MIN_END_RUN:
        return False
    span = float(np.ptp(x))
    if span < MIN_DRIFT_SPAN_S:
        return False
    first = int((x <= x.min() + END_SHARE * span).sum())
    last = int((x >= x.max() - END_SHARE * span).sum())
    return first >= MIN_END_RUN and last >= MIN_END_RUN


def _fit_line(x: np.ndarray, y: np.ndarray, fit_drift: bool, drift_ppm: float, drift_prior_unc_ppm: float,
              robust: bool) -> ClockFit:
    if fit_drift:
        if robust:
            slope, intercept, _, _ = theilslopes(y, x)
        else:
            slope, intercept = np.polyfit(x, y, 1)
        slope, intercept = float(slope), float(intercept)
    else:
        slope = 1.0 + drift_ppm * 1e-6
        r = y - slope * x
        intercept = float(np.median(r) if robust else np.mean(r))
    res = y - (intercept + slope * x)
    dof = max(1, x.size - (2 if fit_drift else 1))
    xm = float(x.mean())
    return ClockFit(offset_s=intercept, drift_ppm=(slope - 1.0) * 1e6, drift_fitted=fit_drift, x_mean=xm,
                    sxx=float(((x - xm) ** 2).sum()), sigma_s=float(np.sqrt((res**2).sum() / dof)), n=int(x.size),
                    drift_prior_unc_ppm=0.0 if fit_drift else drift_prior_unc_ppm, phone_s=x, watch_s=y)


def fit_clocks(phone_t: list[float] | np.ndarray, watch_t: list[float] | np.ndarray, guess: float = 0.0,
               window: float | None = COARSE_WINDOW_S, drift_ppm: float = 0.0, drift_prior_unc_ppm: float = 50.0,
               fit_drift: bool | None = None) -> dict[str, Any]:
    """Coarse match, then the robust fine fit. phone_t: event times already corrected for the sound delay."""
    p = np.sort(np.asarray(phone_t, float))
    w = np.sort(np.asarray(watch_t, float))
    coarse = coarse_offset(p, w, guess, window)
    pairs = pair_events(p, w, None, coarse["offset_s"], 4 * COARSE_TOL_S)
    if len(pairs) < MIN_PAIRS:
        raise SyncFitError(f"only {len(pairs)} events line up; at least {MIN_PAIRS} are needed")
    model: ClockFit | None = None
    kept: list[tuple[int, int, float]] = pairs
    for robust in (True, False, False):
        x = np.array([p[i] for i, _, _ in kept])
        y = np.array([w[j] for _, j, _ in kept])
        drift_ok = bool((x.size >= MIN_DRIFT_PAIRS and np.ptp(x) >= MIN_DRIFT_SPAN_S) or ends_pinned(x))
        use_drift = drift_ok if fit_drift is None else bool(fit_drift and x.size >= MIN_PAIRS + 1)
        model = _fit_line(x, y, use_drift, drift_ppm, drift_prior_unc_ppm, robust)
        res = model.residuals_s()
        mad = 1.4826 * float(np.median(np.abs(res - np.median(res))))
        keep_tol = max(KEEP_MAD_K * mad, KEEP_FLOOR_S)
        candidates = pair_events(p, w, model, 0.0, 4 * COARSE_TOL_S)
        kept = [c for c in candidates if abs(c[2]) <= keep_tol]
        if len(kept) < MIN_PAIRS:
            raise SyncFitError(f"only {len(kept)} pairs stay close to the fitted line")
    assert model is not None
    x = np.array([p[i] for i, _, _ in kept])
    y = np.array([w[j] for _, j, _ in kept])
    final = _fit_line(x, y, model.drift_fitted, drift_ppm, drift_prior_unc_ppm, robust=False)
    res = final.residuals_s()
    kept_set = {(i, j) for i, j, _ in kept}
    dropped = [{"phone_s": round(float(p[i]), 4), "watch_s": round(float(w[j]), 4),
                "residual_ms": round(float(w[j] - final.to_watch(p[i])) * 1000, 2)}
               for i, j, _ in pair_events(p, w, final, 0.0, 4 * COARSE_TOL_S) if (i, j) not in kept_set]
    return {
        "fit": final,
        "coarse": coarse,
        "rms_ms": float(np.sqrt(np.mean(res**2)) * 1000),
        "worst_ms": float(np.abs(res).max() * 1000),
        "pairs": [{"phone_s": round(float(a), 5), "watch_s": round(float(b), 5), "residual_ms": round(float(r) * 1000, 2)}
                  for a, b, r in zip(x, y, res)],
        "dropped": dropped,
        "n_phone_events": int(p.size),
        "n_watch_events": int(w.size),
    }
