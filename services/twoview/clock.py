"""Tie two devices' clocks by the sounds they both heard. Pure functions on onset times. Owner: aryan.

Device B's clock against device A's (the master, camera A's audio clock) is a line: t_B = a + b t_A.
Each shared sound i was made at one place and reached the two microphones after different travel
times, so those are removed first: tau = onset - distance / c. The line is then fitted by generalised
least squares. Errors in where a sound was made are not independent from sound to sound (every racket
impact comes from about the same wrongly known spot), so the fit takes a full covariance between the
pairs, and its stated standard deviation carries that shared part honestly. A robust first pass
(Theil-Sen and a median) throws out pairs that are not the same sound.

Finding onsets is the acoustic package's job; matching them reuses sync.clocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sync.clocks import SyncFitError, coarse_offset, pair_events

from twoview.errors import ClockTieError

SOUND_SPEED = 343.0  # m/s at 20 C; pass acoustic.geometry's value when the session gives a temperature
ONSET_SD_S = 1.0e-4  # timing sd of one sharp onset on one device. ASSUMED
DRIFT_PRIOR_PPM = 50.0  # two phones' audio clocks rarely differ by more


@dataclass
class TieFit:
    """The fitted line t_B = a + b t_A with its covariance, centred at t_mid where it is known best."""

    a: float
    b: float
    t_mid: float
    cov: np.ndarray  # covariance of (offset at t_mid, slope)
    used: np.ndarray  # indices of the pairs the fit kept
    dropped: np.ndarray
    resid_s: np.ndarray = field(repr=False, default=None)
    drift_fitted: bool = True
    corrected: bool = True  # False when no travel times were removed
    report_only: bool = True

    def to_b(self, t_a: np.ndarray) -> np.ndarray:
        return self.a + self.b * np.asarray(t_a, float)

    def to_a(self, t_b: np.ndarray) -> np.ndarray:
        return (np.asarray(t_b, float) - self.a) / self.b

    def sd_at(self, t_a: float) -> float:
        """Standard deviation (s) of the predicted B time of a moment at master time t_a."""
        d = t_a - self.t_mid
        return float(np.sqrt(self.cov[0, 0] + 2 * d * self.cov[0, 1] + d * d * self.cov[1, 1]))

    @property
    def drift_ppm(self) -> float:
        return (self.b - 1.0) * 1e6

    @property
    def drift_sd_ppm(self) -> float:
        return float(np.sqrt(self.cov[1, 1]) * 1e6)

    @property
    def offset_mid_s(self) -> float:
        return self.a + self.b * self.t_mid

    @property
    def resid_sd_s(self) -> float:
        """Spread of the kept pairs round the line (root mean square with the fitted numbers taken off)."""
        n = len(self.resid_s)
        dof = max(n - (2 if self.drift_fitted else 1), 1)
        return float(np.sqrt(np.sum(self.resid_s ** 2) / dof))


def travel_times(sources: np.ndarray, mic: np.ndarray, c: float = SOUND_SPEED) -> np.ndarray:
    """Seconds each sound took from where it was made (n, 3) to a microphone (3,)."""
    return np.linalg.norm(np.atleast_2d(sources) - np.asarray(mic, float), axis=1) / c


def path_cov(sources: np.ndarray, mic_a: np.ndarray, mic_b: np.ndarray, each_sd_m: float | np.ndarray,
             shared_sd_m: float | np.ndarray = 0.0, groups: np.ndarray | None = None,
             c: float = SOUND_SPEED) -> np.ndarray:
    """Covariance (s^2, n x n) of the pairs' timing error that comes from not knowing where sounds were made.

    each_sd_m is each sound's own position sd per axis. shared_sd_m is a position error shared by every sound
    of the same group (a wrongly measured hitting spot moves every racket impact the same way).
    """
    S = np.atleast_2d(np.asarray(sources, float))
    ua = (S - mic_a) / np.linalg.norm(S - mic_a, axis=1, keepdims=True)
    ub = (S - mic_b) / np.linalg.norm(S - mic_b, axis=1, keepdims=True)
    g = (ub - ua) / c
    each = np.broadcast_to(np.asarray(each_sd_m, float), (len(S),))
    shared = np.broadcast_to(np.asarray(shared_sd_m, float), (len(S),))
    groups = np.zeros(len(S), int) if groups is None else np.asarray(groups)
    same = groups[:, None] == groups[None, :]
    return np.diag(each ** 2 * np.sum(g * g, axis=1)) + same * (shared[:, None] * shared[None, :]) * (g @ g.T)


def sound_tie(t_a: np.ndarray, t_b: np.ndarray, travel_a: np.ndarray | None = None,
              travel_b: np.ndarray | None = None, onset_sd_s: float = ONSET_SD_S,
              extra_cov: np.ndarray | None = None, drift_prior_ppm: float = DRIFT_PRIOR_PPM,
              robust: bool = True) -> TieFit:
    """Fit t_B = a + b t_A to matched onset pairs (t_a[i] and t_b[i] are the same sound on each device).

    travel_a and travel_b are the sounds' travel times to each microphone (see travel_times); None leaves the
    path difference in, and the result says so. extra_cov is path_cov's matrix. The slope has a prior of
    1 +- drift_prior_ppm, so a short recording gives a sensible line with an honest, wide slope.
    """
    ta, tb = np.asarray(t_a, float), np.asarray(t_b, float)
    if len(ta) != len(tb) or len(ta) < 2:
        raise ClockTieError(f"the clock tie needs at least 2 sounds heard by both devices and got {len(ta)}. Clap "
                            "three times in view of both, a second apart, and record again.")
    corrected = travel_a is not None and travel_b is not None
    x = ta - (travel_a if corrected else 0.0)
    y = tb - (travel_b if corrected else 0.0)
    C = 2.0 * onset_sd_s ** 2 * np.eye(len(x)) + (0.0 if extra_cov is None else np.asarray(extra_cov, float))
    keep = np.ones(len(x), bool)
    if robust and len(x) >= 4:
        span = float(np.ptp(x))
        slope = 1.0
        if span >= 30.0:
            i, j = np.triu_indices(len(x), 1)
            far = (x[j] - x[i]) > 0.25 * span
            if far.any():
                slope = float(np.clip(np.median((y[j] - y[i])[far] / (x[j] - x[i])[far]), 1 - 5e-4, 1 + 5e-4))
        r = y - slope * x
        r = r - np.median(r)
        mad = 1.4826 * float(np.median(np.abs(r)))
        keep = np.abs(r) <= np.maximum(5.0 * np.sqrt(np.diag(C)), 5.0 * mad) + 2e-4
        if keep.sum() < 2:
            keep[:] = True
    xk, yk, Ck = x[keep], y[keep], C[np.ix_(keep, keep)]
    t_mid = float(np.mean(xk))
    X = np.stack([np.ones(len(xk)), xk - t_mid], axis=1)
    Ci = np.linalg.inv(Ck)
    prior = np.diag([0.0, 1.0 / (drift_prior_ppm * 1e-6) ** 2])
    H = X.T @ Ci @ X + prior
    beta = np.linalg.solve(H, X.T @ Ci @ yk + prior @ np.array([0.0, 1.0]))
    cov = np.linalg.inv(H)
    fitted = bool(np.sqrt(cov[1, 1]) < 0.5 * drift_prior_ppm * 1e-6)
    return TieFit(a=float(beta[0] - beta[1] * t_mid), b=float(beta[1]), t_mid=t_mid, cov=cov,
                  used=np.flatnonzero(keep), dropped=np.flatnonzero(~keep), resid_s=yk - X @ beta,
                  drift_fitted=fitted, corrected=corrected)


def match_onsets(t_a: np.ndarray, t_b: np.ndarray, guess_s: float = 0.0, window_s: float | None = 3.0,
                 tol_s: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into t_a and t_b) of onsets that are the same sound, found around offset guess_s (t_b - t_a).

    Two passes: the offset where most onsets line up (sync.clocks.coarse_offset), one-to-one pairs round it,
    then a line through those pairs and pairs again round the line, which follows a drifting clock.
    """
    ta, tb = np.sort(np.asarray(t_a, float)), np.sort(np.asarray(t_b, float))
    try:
        coarse = coarse_offset(ta, tb, guess_s, window_s, tol_s)
    except SyncFitError as e:
        raise ClockTieError(f"no sounds line up between the two recordings ({e}). Check that both recorded the "
                            "same moment and that the claps are loud in both.") from None
    pairs = pair_events(ta, tb, None, coarse["offset_s"], tol_s)
    if len(pairs) >= 3 and np.ptp(ta[[p[0] for p in pairs]]) > 30.0:
        ia, ib = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
        line = np.polyfit(ta[ia], tb[ib] - ta[ia], 1)
        pairs = pair_events(ta + np.polyval(line, ta), tb, None, 0.0, tol_s)
    if len(pairs) < 2:
        raise ClockTieError(f"only {len(pairs)} sound(s) were heard by both devices; the tie needs at least 2. "
                            "Clap three times in view of both, a second apart, and record again.")
    return np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
