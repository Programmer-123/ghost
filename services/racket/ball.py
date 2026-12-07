"""The ball labels the face: a rigid impact, turned round to give the face normal from the launch. Owner: aryan.

The planted and the assumed impact are the same documented model. At the struck point of the strings, with
v_rel = v_in - v_cp (ball minus racket point) and n the face normal:

    along the normal:   (v_out - v_cp) . n = -e (v_rel . n)         e: apparent restitution
    along the strings:  (v_out - v_cp)_t  = k (v_rel)_t             k: the share of sliding speed kept

so   v_out = v_cp + k v_rel - (k + e) (v_rel . n) n,   and turned round:

    n  is along  v_out - (1 - k) v_cp - k v_in        (e drops out of the direction)

Everything this gives for a real hit is PREDICTED from ASSUMED impact parameters, never MEASURED:

- e = 0.31, range 0.2 to 0.4: the repo's own constants (physics/ball.py: string restitution 0.70, effective
  racket mass 80 g, ball 24 g give (0.70 * 80 - 24) / 104 = 0.31).
- k = 0.6, range 0.4 to 0.8: ASSUMED. Oblique-impact measurements on strung rackets (Cross, "Grip-slip
  behavior of a bouncing ball", Am. J. Phys. 2002; Brody, Cross and Lindsey, "The Physics and Technology of
  Tennis", 2002) find a ball leaves the strings with a good part of its sliding speed. No squash-ball figure
  was found, so the range is wide and the sensitivity is reported.
- Not modelled: the face turning while the ball is on the strings after an off-centre hit, ball spin, and
  the ball's own squash. See the doc's limits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.ball import BALL_DIAMETER_M, BALL_MASS_KG, RACKET_EFFECTIVE_MASS_KG, STRING_COR, launch_direction

from racket.model import face_angles

BALL_RADIUS_M = 0.5 * BALL_DIAMETER_M
E_APPARENT = (STRING_COR * RACKET_EFFECTIVE_MASS_KG - BALL_MASS_KG) / (RACKET_EFFECTIVE_MASS_KG + BALL_MASS_KG)
K_TANGENT = 0.6  # ASSUMED, see the module docstring
E_RANGE, K_RANGE = (0.2, 0.4), (0.4, 0.8)
DEFAULT_V_IN = np.array([0.0, -1.0, 2.0])  # ASSUMED fed ball: dropping, drifting back from the front wall (m/s)
V_IN_SD = 1.5  # ASSUMED spread of the fed ball's velocity, each axis (m/s)
LABEL = "PREDICTED"


class BallError(ValueError):
    """A launch or calibration input that cannot be used."""


@dataclass(frozen=True)
class Impact:
    e: float = E_APPARENT
    k: float = K_TANGENT
    label: str = "ASSUMED"


def strike(v_in: np.ndarray, v_cp: np.ndarray, n: np.ndarray, impact: Impact = Impact()) -> np.ndarray:
    """The ball's velocity after the impact."""
    n = n / np.linalg.norm(n)
    rel = v_in - v_cp
    return v_cp + impact.k * rel - (impact.k + impact.e) * (rel @ n) * n


def launch_of(v_out: np.ndarray) -> np.ndarray:
    """Speed (m/s), elevation (deg) and direction (deg, + towards the right wall) of a velocity."""
    speed = float(np.linalg.norm(v_out))
    return np.array([speed, np.degrees(np.arcsin(v_out[1] / speed)), np.degrees(np.arctan2(v_out[0], -v_out[2]))])


def velocity_of(launch: np.ndarray) -> np.ndarray:
    return float(launch[0]) * np.asarray(launch_direction(float(launch[1]), float(launch[2])), float)


def wall_point(start: np.ndarray, launch: np.ndarray) -> np.ndarray:
    """Where the flight model puts the ball on the front wall: (x, y). PREDICTED. Uses the coach's own flight."""
    from coach.rules_fix import fly_to_front_wall

    try:
        hit = fly_to_front_wall(np.asarray(start, float), float(launch[0]), float(launch[1]), float(launch[2]))
    except ValueError:
        return np.array([np.nan, np.nan])
    return np.array([float(hit[0]), float(hit[1])])


def implied_normal(launch: np.ndarray, v_cp: np.ndarray, v_in: np.ndarray | None = None,
                   impact: Impact = Impact()) -> np.ndarray:
    """The unit face normal (pointing at the front wall) that the launch implies. PREDICTED."""
    v_in = DEFAULT_V_IN if v_in is None else np.asarray(v_in, float)
    d = velocity_of(launch) - (1.0 - impact.k) * np.asarray(v_cp, float) - impact.k * v_in
    size = np.linalg.norm(d)
    if size < 1e-6:
        raise BallError("the launch and the racket-head velocity cancel, so no face normal follows from them")
    d = d / size
    return -d if d[2] > 0 else d


def implied_face(launch: np.ndarray, launch_sd: np.ndarray, v_cp: np.ndarray, v_cp_cov: np.ndarray,
                 v_in: np.ndarray | None = None, v_in_sd: float = V_IN_SD, impact: Impact = Impact(),
                 hand: str = "right") -> tuple[np.ndarray, np.ndarray, dict]:
    """Ball-implied (face_open_deg, face_side_deg), their 2x2 covariance and the implied restitution.

    The covariance carries the launch's noise, the racket-head velocity's covariance and the fed ball's
    spread. It does NOT carry the doubt about k: that is a shared bias, reported by `sensitivity`.
    """
    v_in = DEFAULT_V_IN if v_in is None else np.asarray(v_in, float)
    x0 = np.concatenate([launch, v_cp, v_in])

    def f(x: np.ndarray) -> np.ndarray:
        return face_angles(implied_normal(x[:3], x[3:6], x[6:9], impact), hand)

    J = np.zeros((2, 9))
    for i in range(9):
        h = 1e-4 * max(1.0, abs(x0[i]))
        d = np.zeros(9)
        d[i] = h
        J[:, i] = (f(x0 + d) - f(x0 - d)) / (2 * h)
    S = np.zeros((9, 9))
    S[:3, :3] = np.diag(np.asarray(launch_sd, float) ** 2)
    S[3:6, 3:6] = v_cp_cov
    S[6:, 6:] = v_in_sd ** 2 * np.eye(3)
    n = implied_normal(launch, v_cp, v_in, impact)
    rel_n = (v_in - np.asarray(v_cp)) @ n
    out_n = (velocity_of(launch) - np.asarray(v_cp)) @ n
    info = {"e_implied": float(-out_n / rel_n) if abs(rel_n) > 1e-6 else float("nan"), "label": LABEL}
    return f(x0), J @ S @ J.T, info


def sensitivity(launch: np.ndarray, v_cp: np.ndarray, v_in: np.ndarray | None = None,
                hand: str = "right") -> list[dict]:
    """How far the ball-implied face moves when each ASSUMED input moves across its range. Degrees."""
    base = face_angles(implied_normal(launch, v_cp, v_in), hand)
    rows = []
    for k in (K_RANGE[0], K_TANGENT * 0.7, K_TANGENT * 1.3, K_RANGE[1]):
        got = face_angles(implied_normal(launch, v_cp, v_in, Impact(k=k)), hand)
        rows.append({"what": f"k = {k:.2f}", "d_open_deg": float(got[0] - base[0]),
                     "d_side_deg": float(got[1] - base[1])})
    for e in (E_RANGE[0], E_APPARENT * 0.7, E_APPARENT * 1.3, E_RANGE[1]):
        got = face_angles(implied_normal(launch, v_cp, v_in, Impact(e=e)), hand)
        rows.append({"what": f"e = {e:.2f}", "d_open_deg": float(got[0] - base[0]),
                     "d_side_deg": float(got[1] - base[1])})
    vin0 = DEFAULT_V_IN if v_in is None else np.asarray(v_in, float)
    for axis, name in enumerate("xyz"):
        got = face_angles(implied_normal(launch, v_cp, vin0 + 2.0 * np.eye(3)[axis]), hand)
        rows.append({"what": f"incoming ball {name} + 2 m/s", "d_open_deg": float(got[0] - base[0]),
                     "d_side_deg": float(got[1] - base[1])})
    return rows


@dataclass(frozen=True)
class Calibration:
    zero: float  # added to the feature's gain * (x - mean_x) to give the ball-implied angle
    gain: float
    mean_x: float
    resid_sd: float
    n: int
    label: str = LABEL

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.zero + self.gain * (np.asarray(x, float) - self.mean_x)


def fit_calibration(x: np.ndarray, y: np.ndarray, fit_gain: bool = True) -> Calibration:
    """Least squares y = zero + gain (x - mean x). With fit_gain False the gain is 1 and only the zero is fitted."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        raise BallError(f"a calibration needs at least 3 hits with a ball and a face angle; got {len(x)}")
    mx = float(x.mean())
    sxx = float(np.sum((x - mx) ** 2))
    gain = float(np.sum((x - mx) * (y - y.mean())) / sxx) if (fit_gain and sxx > 1e-12) else 1.0
    zero = float(y.mean()) if fit_gain else float(np.mean(y - (x - mx)))
    resid = y - (zero + gain * (x - mx))
    return Calibration(zero=zero, gain=gain, mean_x=mx, resid_sd=float(np.std(resid, ddof=min(2, len(x) - 1))),
                       n=len(x))


def held_out(x: np.ndarray, y: np.ndarray, blocks: np.ndarray, fit_gain: bool = True) -> tuple[np.ndarray, list]:
    """Calibrated x for every hit, each from a calibration fitted on the OTHER blocks only.

    No hit is ever scored with a calibration that used its own ball (or its block's).
    """
    x, y, blocks = np.asarray(x, float), np.asarray(y, float), np.asarray(blocks)
    ids = np.unique(blocks)
    if len(ids) < 2:
        raise BallError("holding blocks out needs at least 2 blocks in the session")
    out, fits = np.full(len(x), np.nan), []
    for b in ids:
        test = blocks == b
        cal = fit_calibration(x[~test], y[~test], fit_gain)
        out[test] = cal.apply(x[test])
        fits.append(cal)
    return out, fits


__all__ = ["BALL_MASS_KG", "BALL_RADIUS_M", "BallError", "Calibration", "DEFAULT_V_IN", "E_APPARENT", "E_RANGE",
           "Impact",
           "K_RANGE", "K_TANGENT", "V_IN_SD", "fit_calibration", "held_out", "implied_face", "implied_normal",
           "launch_of", "sensitivity", "strike", "velocity_of", "wall_point"]
