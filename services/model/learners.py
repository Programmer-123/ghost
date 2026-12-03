"""The models, simplest first. Owner: aryan.

a. average     predict the training average. Its 80% range is the training outcomes' 10th to 90th percentile.
b. physics     the hackathon's assumed physics: physics.compare.compare() on the hit's own skeleton
               (swings/<hit_id>.json), read off its PREDICTED ball. It learns nothing, so it needs no
               training rows, only a skeleton file per hit. No range: it is one deterministic guess.
c. ridge       linear regression with a ridge penalty on standardised features, the penalty picked by
               leave-one-out error inside the training rows. Its 80% range is the prediction plus the
               10th and 90th percentile of those leave-one-out errors.
d. gp          a Gaussian process. Chosen over gradient boosting with quantiles because there are only
               about 190 rows: a GP fits a smooth relation with two settings (how far apart two swings
               must be to behave differently, and how noisy one ball is), both picked by the data's own
               likelihood, and its 80% range comes from the same fit. The range also widens for a swing
               far from any the player has played, which is what the smallest fix needs: a change to a
               swing never played gets a wide range, so its low end can't clear zero. Boosting with
               quantiles fits three separate models whose ranges can cross, and needs more rows.
               Squared-exponential kernel on standardised features (one length scale), a white-noise
               term, the signal size profiled out, both settings chosen on a fixed grid. Exact and fast,
               so the 1,000-shuffle test refits the whole procedure every time.
e. grey box    ridge predicts launch speed and both launch angles, then physics/ball.py's flight (gravity
               and drag, coach/rules_fix.fly_to_front_wall) carries the ball from the hit's own contact
               point to the front wall. Its range carries the launch predictions' leave-one-out errors
               through the flight (linearised).

Every learner returns PREDICTED numbers. average, ridge and gp share one interface:
    fit(X, y) -> a fitted model with predict(X) -> (mean, low, high), the 80% range
    predict_batch(Xtrain, Ytrain, Xtest) -> means for many outcome columns at once (the shuffle test)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from coach.baseline import Z80
from coach.hits import finite
from coach.rules_fix import FixError, contact_point, fly_to_front_wall

LOW_PCT, HIGH_PCT = 10.0, 90.0  # the 80% range


def standardise(Xtr: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Each column scaled by the training rows' mean and spread (a constant column is left at 0)."""
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return ((Xtr - mu) / sd, *((o - mu) / sd for o in others))


# ---- a. the average ------------------------------------------------------------------------------

@dataclass
class FittedAverage:
    mean: float
    low: float
    high: float

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(X)
        return np.full(n, self.mean), np.full(n, self.low), np.full(n, self.high)


class Average:
    name = "average"

    def fit(self, X: np.ndarray, y: np.ndarray) -> FittedAverage:
        y = np.asarray(y, float)
        return FittedAverage(float(y.mean()), float(np.percentile(y, LOW_PCT)), float(np.percentile(y, HIGH_PCT)))

    def predict_batch(self, Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        return np.repeat(Ytr.mean(axis=0, keepdims=True), len(Xte), axis=0)


# ---- c. ridge -------------------------------------------------------------------------------------

@dataclass
class FittedRidge:
    mu: np.ndarray
    sd: np.ndarray
    coef: np.ndarray  # on standardised features
    intercept: float
    alpha: float
    loo_low: float  # 10th and 90th percentile of the leave-one-out errors (truth minus prediction)
    loo_high: float
    loo_resid: np.ndarray

    def mean(self, X: np.ndarray) -> np.ndarray:
        return self.intercept + ((X - self.mu) / self.sd) @ self.coef

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.mean(X)
        return m, m + self.loo_low, m + self.loo_high


class Ridge:
    name = "ridge"
    ALPHAS = np.logspace(-4, 2, 13)  # times the number of training rows

    def _ops(self, Xtr: np.ndarray, Xte: np.ndarray) -> list[tuple[float, np.ndarray, np.ndarray, np.ndarray]]:
        Xs, Xts = standardise(Xtr, Xte)
        n, d = Xs.shape
        out = []
        for a in self.ALPHAS * n:
            G = np.linalg.solve(Xs.T @ Xs + a * np.eye(d), Xs.T)  # (d, n): coefficients = G @ y_centred
            H = Xs @ G
            h = np.clip(np.diag(H) + 1.0 / n, 0.0, 1.0 - 1e-9)  # the intercept adds 1/n
            out.append((float(a), H, h, Xts @ G))
        return out

    def predict_batch(self, Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        Ytr = np.asarray(Ytr, float).reshape(len(Xtr), -1)
        mean = Ytr.mean(axis=0, keepdims=True)
        Yc = Ytr - mean
        best_err = np.full(Yc.shape[1], np.inf)
        best = np.zeros((len(Xte), Yc.shape[1]))
        for _, H, h, M in self._ops(Xtr, Xte):
            loo = (Yc - H @ Yc) / (1.0 - h)[:, None]
            err = (loo ** 2).mean(axis=0)
            better = err < best_err
            if better.any():
                best[:, better] = (M @ Yc[:, better])
                best_err[better] = err[better]
        return mean + best

    def fit(self, X: np.ndarray, y: np.ndarray) -> FittedRidge:
        X, y = np.asarray(X, float), np.asarray(y, float)
        Xs, = standardise(X)
        n, d = Xs.shape
        ym = float(y.mean())
        yc = y - ym
        best: tuple[float, float, np.ndarray] | None = None
        for a, H, h, _M in self._ops(X, X[:1]):
            loo = (yc - H @ yc) / (1.0 - h)
            err = float((loo ** 2).mean())
            if best is None or err < best[0]:
                best = (err, a, loo)
        assert best is not None
        _, alpha, loo = best
        coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(d), Xs.T @ yc)
        mu, sd = X.mean(axis=0), np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
        return FittedRidge(mu=mu, sd=sd, coef=coef, intercept=ym, alpha=alpha,
                           loo_low=float(np.percentile(loo, LOW_PCT)), loo_high=float(np.percentile(loo, HIGH_PCT)),
                           loo_resid=loo)


# ---- d. Gaussian process --------------------------------------------------------------------------

def _sqdist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2.0 * A @ B.T, 0.0)


def _kernel(A: np.ndarray, B: np.ndarray, length: float) -> np.ndarray:
    return np.exp(-0.5 * _sqdist(A, B) / (length * length))


@dataclass
class FittedGP:
    """A GP with kernel s2 * (exp(-|x - x'|^2 / 2 length^2) + noise * [x = x']), on standardised features."""

    mu: np.ndarray
    sd: np.ndarray
    Xs: np.ndarray  # standardised training features
    y_mean: float
    yc: np.ndarray  # training outcomes minus their mean
    length: float
    noise: float  # the white-noise variance as a share of the signal variance
    s2: float
    log_ml: float

    def __post_init__(self) -> None:
        R = _kernel(self.Xs, self.Xs, self.length)
        e, Q = np.linalg.eigh(R)
        self._e, self._Q = np.maximum(e, 0.0), Q
        self._w = 1.0 / (self._e + self.noise)
        self._c = Q @ (self._w * (Q.T @ self.yc))  # (R + noise I)^-1 yc

    def _scaled(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, float) - self.mu) / self.sd

    def latent(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(mean, covariance) of the smooth relation at these swings, without one ball's noise."""
        Z = self._scaled(X)
        A = _kernel(Z, self.Xs, self.length) @ self._Q
        mean = self.y_mean + _kernel(Z, self.Xs, self.length) @ self._c
        cov = self.s2 * (_kernel(Z, Z, self.length) - (A * self._w) @ A.T)
        return mean, 0.5 * (cov + cov.T)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mean and 80% range for one new ball at each swing (one ball's noise included)."""
        Z = self._scaled(X)
        K = _kernel(Z, self.Xs, self.length)
        mean = self.y_mean + K @ self._c
        A = K @ self._Q
        var = self.s2 * np.maximum(1.0 + self.noise - (A * A * self._w).sum(axis=1), 1e-12)
        sd = np.sqrt(var)
        return mean, mean - Z80 * sd, mean + Z80 * sd

    def to_json(self) -> dict[str, Any]:
        return {"mu": self.mu.tolist(), "sd": self.sd.tolist(), "Xs": self.Xs.tolist(), "y_mean": self.y_mean,
                "yc": self.yc.tolist(), "length": self.length, "noise": self.noise, "s2": self.s2,
                "log_ml": self.log_ml}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "FittedGP":
        return cls(mu=np.asarray(d["mu"], float), sd=np.asarray(d["sd"], float), Xs=np.asarray(d["Xs"], float),
                   y_mean=float(d["y_mean"]), yc=np.asarray(d["yc"], float), length=float(d["length"]),
                   noise=float(d["noise"]), s2=float(d["s2"]), log_ml=float(d["log_ml"]))


class GP:
    name = "gp"
    LENGTHS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # times sqrt(number of features)
    NOISES = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)  # white-noise variance / signal variance

    def _grid(self, d: int) -> list[float]:
        return [float(L * math.sqrt(max(d, 1))) for L in self.LENGTHS]

    def _choose(self, Xs: np.ndarray, Yc: np.ndarray, Xts: np.ndarray | None):
        """For each outcome column: the (length, noise) with the highest likelihood, its signal size, its
        log likelihood, and (when Xts is given) its mean prediction at Xts."""
        n, P = Yc.shape
        best_ml = np.full(P, -np.inf)
        best = {"length": np.zeros(P), "noise": np.zeros(P), "s2": np.zeros(P),
                "pred": None if Xts is None else np.zeros((len(Xts), P))}
        for length in self._grid(Xs.shape[1]):
            e, Q = np.linalg.eigh(_kernel(Xs, Xs, length))
            e = np.maximum(e, 0.0)
            Z = Q.T @ Yc
            A = None if Xts is None else _kernel(Xts, Xs, length) @ Q
            for noise in self.NOISES:
                w = 1.0 / (e + noise)
                s2 = np.maximum((Z * Z * w[:, None]).sum(axis=0) / n, 1e-300)
                ml = -0.5 * n * np.log(s2) - 0.5 * np.log(e + noise).sum() - 0.5 * n
                better = ml > best_ml
                if not better.any():
                    continue
                best_ml[better] = ml[better]
                best["length"][better], best["noise"][better], best["s2"][better] = length, noise, s2[better]
                if A is not None:
                    best["pred"][:, better] = A @ (Z[:, better] * w[:, None])
        return best, best_ml

    def predict_batch(self, Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
        Ytr = np.asarray(Ytr, float).reshape(len(Xtr), -1)
        Xs, Xts = standardise(Xtr, Xte)
        mean = Ytr.mean(axis=0, keepdims=True)
        best, _ = self._choose(Xs, Ytr - mean, Xts)
        return mean + best["pred"]

    def fit(self, X: np.ndarray, y: np.ndarray) -> FittedGP:
        X, y = np.asarray(X, float), np.asarray(y, float)
        mu, sd = X.mean(axis=0), np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
        Xs = (X - mu) / sd
        ym = float(y.mean())
        best, ml = self._choose(Xs, (y - ym)[:, None], None)
        return FittedGP(mu=mu, sd=sd, Xs=Xs, y_mean=ym, yc=y - ym, length=float(best["length"][0]),
                        noise=float(best["noise"][0]), s2=float(best["s2"][0]), log_ml=float(ml[0]))


# ---- e. grey box ----------------------------------------------------------------------------------

LAUNCH = ("speed_launch_mps", "launch_elev_deg", "launch_dir_deg")
STEP = {"speed_launch_mps": 1.0, "launch_elev_deg": 0.5, "launch_dir_deg": 0.5}  # finite-difference steps


def wall_from_launch(geometry: Any, row: dict[str, Any], launch: np.ndarray) -> tuple[float, float] | None:
    """(wall height, wall sideways from the forehand wall) for this launch from the hit's own contact
    point, by ball.py's flight; None when the ball never reaches the front wall."""
    speed, elev, az = (float(v) for v in launch)
    if not (math.isfinite(speed) and speed > 0 and math.isfinite(elev) and math.isfinite(az)):
        return None
    try:
        p = fly_to_front_wall(contact_point(SimpleNamespace(geometry=geometry), row), speed, elev, az)
    except FixError:
        return None
    return float(p[1]), float(geometry.forehand_x(float(p[0])))


@dataclass
class FittedGreyBox:
    fits: list[FittedRidge]  # one per LAUNCH column
    cov: np.ndarray  # covariance of the leave-one-out launch errors (3 x 3)

    def predict(self, X: np.ndarray, rows: list[dict[str, Any]], geometry_of) -> dict[str, tuple[np.ndarray, ...]]:
        """{outcome: (mean, low, high)} for speed, wall height and wall sideways."""
        L = np.column_stack([f.mean(X) for f in self.fits])
        n = len(X)
        out = {c: (np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)) for c in ("wall_y_m", "wall_x_m")}
        for i, row in enumerate(rows):
            geo = geometry_of(row)
            base = wall_from_launch(geo, row, L[i])
            if base is None:
                continue
            J = np.zeros((2, 3))
            for k, c in enumerate(LAUNCH):
                step = np.zeros(3)
                step[k] = STEP[c]
                moved = wall_from_launch(geo, row, L[i] + step)
                if moved is None:
                    J = None
                    break
                J[:, k] = (np.array(moved) - np.array(base)) / STEP[c]
            if J is None:
                continue
            var = np.maximum(np.diag(J @ self.cov @ J.T), 0.0)
            for k, c in enumerate(("wall_y_m", "wall_x_m")):
                half = Z80 * math.sqrt(var[k])
                out[c][0][i], out[c][1][i], out[c][2][i] = base[k], base[k] - half, base[k] + half
        sp = self.fits[0]
        m = L[:, 0]
        out["speed_launch_mps"] = (m, m + sp.loo_low, m + sp.loo_high)
        return out


class GreyBox:
    name = "grey box"

    def fit(self, X: np.ndarray, rows: list[dict[str, Any]]) -> FittedGreyBox | None:
        """None when the training rows lack launch speed or angles."""
        L = np.array([[finite(r.get(c)) if finite(r.get(c)) is not None else np.nan for c in LAUNCH] for r in rows])
        ok = np.isfinite(L).all(axis=1)
        if ok.sum() < max(5, X.shape[1] + 2):
            return None
        fits = [Ridge().fit(X[ok], L[ok, k]) for k in range(3)]
        R = np.column_stack([f.loo_resid for f in fits])
        return FittedGreyBox(fits=fits, cov=np.cov(R, rowvar=False))


# ---- b. the hackathon's assumed physics -----------------------------------------------------------

class AssumedPhysics:
    """physics.compare.compare() on each hit's own skeleton: the ball the hackathon coach would have drawn."""

    name = "physics"

    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = Path(sessions_dir)

    def predict_row(self, row: dict[str, Any], geometry: Any) -> dict[str, float] | None:
        """{outcome: PREDICTED value} from the hit's skeleton file, or None when it has none or compare() refuses."""
        from measure.hit_files import HitFileError, swing_path  # noqa: PLC0415 - only when skeletons are used
        from physics.compare import compare  # noqa: PLC0415

        try:
            path = swing_path(str(row.get("session")), str(row.get("hit_id")), self.sessions_dir)
        except HitFileError:
            return None
        if not path.is_file():
            return None
        try:
            swing = json.loads(path.read_text(encoding="utf-8"))
            hand = "L" if getattr(geometry, "hand", "right") == "left" else "R"
            spot = None
            cx, cz = finite(row.get("contact_x_m")), finite(row.get("contact_z_m"))
            if cx is not None and cz is not None:
                spot = {"x": geometry.x_from_forehand(cx), "z": cz, "label": "MEASURED",
                        "method": "the hit table's contact_x_m and contact_z_m"}
            out = compare(swing, "straighten_elbow", 0.0, hand=hand, side="forehand", intent=None, spot=spot)
        except (ValueError, OSError, KeyError, TypeError):
            return None
        ball = out["you"]["ball"]
        front = next((e for e in ball.get("events", []) if e.get("type") == "front_wall"), None)
        return {
            "speed_launch_mps": float(ball["speedKmh"]) / 3.6,
            "wall_y_m": np.nan if ball.get("frontWallHeightM") is None else float(ball["frontWallHeightM"]),
            "wall_x_m": np.nan if front is None else float(geometry.forehand_x(float(front["point"][0]))),
        }


__all__ = [
    "AssumedPhysics", "Average", "FittedAverage", "FittedGP", "FittedGreyBox", "FittedRidge", "GP", "GreyBox",
    "LAUNCH", "Ridge", "standardise", "wall_from_launch",
]
