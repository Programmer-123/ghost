"""From two sounds to a measured ball: flight time, launch speed and speed at the wall.

The phone hears the racket, then the front wall. The gap it hears is longer than the
ball's flight, because the wall's sound has further to travel to the phone:

    flight time = gap - (d3 - d2) / c

d2 is racket to phone, d3 is wall point to phone, c is the speed of sound (343 m/s at
about 20 C). Worked example from the plan: gap 140 ms, d3 = 10.0 m, d2 = 5.2 m gives a
correction of 4.8 / 343 = 14.0 ms and a flight time of 126.0 ms.

Speed: the ball slows under air drag, which grows with speed squared, using the same
drag constant as services/physics/ball.py. Along a straight path of length d,
dv/dt = -k v^2 has the exact solution

    x(t) = ln(1 + k v0 t) / k   so   v0 = (exp(k d) - 1) / (k T)   and   v_wall = v0 exp(-k d)

For the worked example (d = 5.1 m, T = 126.0 ms) that is 42.2 m/s at launch, 152 km/h.
Gravity bends the path by a few centimetres over 0.13 s and changes the path length by
well under 0.1%, so it is left out here; solve_launch() below includes it when the
contact point and the wall point are both known.

Uncertainty: a Monte Carlo over the timing error of both sounds, the tape-measure error
of every position, where on the wall the ball struck (when video has not measured it),
and the temperature (when session.yaml does not give it).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import least_squares

from acoustic.geometry import UNKNOWN_WALL_POINT_UNC_M, Geometry, sound_speed
from physics.ball import _K_DRAG, _rk4  # same drag model as the PREDICTED ball

K_DRAG = _K_DRAG  # 1/m: 0.5 * rho * Cd * area / mass
TEMPERATURE_UNC_C = 5.0  # when session.yaml has no temperature: 343 m/s +/- about 3 m/s
MC_SAMPLES = 4000


def flight_time(racket_time: float, wall_time: float, geometry: Geometry, wall_point: np.ndarray | None = None) -> float:
    """Ball flight time in seconds, corrected for the extra sound travel from the wall."""
    d = geometry.distances(wall_point)
    return (wall_time - racket_time) - (d["d3_m"] - d["d2_m"]) / geometry.c


def ball_speed(flight_time_s: float, path_length_m: float, k: float = K_DRAG) -> tuple[float, float]:
    """(launch speed, speed at the wall) in m/s for a ball covering path_length_m in flight_time_s."""
    if not (flight_time_s > 0 and path_length_m > 0):
        raise ValueError(f"flight time and path length must be positive, got {flight_time_s} s and {path_length_m} m")
    v0 = (math.exp(k * path_length_m) - 1.0) / (k * flight_time_s)
    return v0, v0 * math.exp(-k * path_length_m)


@dataclass(frozen=True)
class FlightEstimate:
    gap_s: float
    correction_s: float
    flight_time_s: float
    flight_time_unc_s: float
    d1_m: float
    d2_m: float
    d3_m: float
    speed_launch_mps: float
    speed_launch_unc_mps: float
    speed_wall_mps: float
    sound_speed_mps: float
    wall_point_source: str  # "video" or "assumed target"

    @property
    def speed_unc_pct(self) -> float:
        return 100.0 * self.speed_launch_unc_mps / self.speed_launch_mps

    def to_dict(self) -> dict:
        d = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in asdict(self).items()}
        d["speed_unc_pct"] = round(self.speed_unc_pct, 2)
        return d


def estimate_flight(
    racket_time: float,
    wall_time: float,
    geometry: Geometry,
    racket_unc_s: float = 0.0,
    wall_unc_s: float = 0.0,
    wall_point: np.ndarray | None = None,
    wall_point_unc_m: float | None = None,
    samples: int = MC_SAMPLES,
    seed: int = 0,
) -> FlightEstimate:
    """Flight time and ball speed with a Monte Carlo uncertainty.

    wall_point: court xyz where the ball struck, from video. When None the session's
    target point stands in, with UNKNOWN_WALL_POINT_UNC_M of spread in both directions.
    """
    known_wall = wall_point is not None
    w = geometry.target if wall_point is None else np.asarray(wall_point, float)
    w_unc = (wall_point_unc_m if wall_point_unc_m is not None else
             (0.05 if known_wall else UNKNOWN_WALL_POINT_UNC_M))
    d = geometry.distances(w)
    gap = wall_time - racket_time
    corr = (d["d3_m"] - d["d2_m"]) / geometry.c
    t = gap - corr
    v0, vw = ball_speed(t, d["d1_m"])

    rng = np.random.default_rng(seed)
    n = samples
    tape = geometry.tape_unc_m
    phone = geometry.phone + rng.normal(0, tape, (n, 3))
    contact = geometry.contact + rng.normal(0, tape, (n, 3))
    wall = np.repeat(w[None, :], n, axis=0)
    wall[:, :2] += rng.normal(0, w_unc, (n, 2))
    if geometry.temperature_c is None:
        temps = 20.0 + rng.normal(0, TEMPERATURE_UNC_C, n)
    else:
        temps = geometry.temperature_c + rng.normal(0, 1.0, n)
    c = np.array([sound_speed(x) for x in temps])
    gaps = gap - rng.normal(0, racket_unc_s, n) + rng.normal(0, wall_unc_s, n)
    d1 = np.linalg.norm(wall - contact, axis=1)
    d2 = np.linalg.norm(contact - phone, axis=1)
    d3 = np.linalg.norm(wall - phone, axis=1)
    ts = gaps - (d3 - d2) / c
    ok = ts > 0
    v0s = (np.exp(K_DRAG * d1[ok]) - 1.0) / (K_DRAG * ts[ok])
    return FlightEstimate(
        gap_s=gap,
        correction_s=corr,
        flight_time_s=t,
        flight_time_unc_s=float(np.std(ts)),
        d1_m=d["d1_m"],
        d2_m=d["d2_m"],
        d3_m=d["d3_m"],
        speed_launch_mps=v0,
        speed_launch_unc_mps=float(np.std(v0s)) if ok.sum() > 10 else float("nan"),
        speed_wall_mps=vw,
        sound_speed_mps=geometry.c,
        wall_point_source="video" if known_wall else "assumed target",
    )


def _fly_to_front_wall(p0: np.ndarray, v0: np.ndarray, dt: float = 0.00025, t_max: float = 1.0):
    """Integrate the ball (gravity + drag, ball.py model) until it reaches z = 0."""
    p, v, t = p0.astype(float).copy(), v0.astype(float).copy(), 0.0
    while t < t_max:
        p1, v1 = _rk4(p, v, dt)
        if p1[2] <= 0.0:
            f = p[2] / (p[2] - p1[2]) if p[2] != p1[2] else 1.0
            return p + f * (p1 - p), v + f * (v1 - v), t + f * dt
        p, v, t = p1, v1, t + dt
    return None


def solve_launch(contact: np.ndarray, wall_point: np.ndarray, flight_time_s: float, dt: float = 0.00025) -> dict:
    """Launch speed and angles that carry the ball from contact to wall_point in flight_time_s.

    Uses the gravity-plus-drag flight of services/physics/ball.py, integrated in steps of dt seconds.
    Angles use ball.py's convention: elevation + = upwards; direction (azimuth) 0 = straight at the
    front wall, + = towards the right wall (x up). Raises ValueError when the inputs can't describe a
    flight (a flight time or distance that isn't positive) or no launch found reaches the front wall.
    """
    contact = np.asarray(contact, float)
    wall_point = np.asarray(wall_point, float)
    chord = wall_point - contact
    dist = float(np.linalg.norm(chord))
    if not (np.isfinite(chord).all() and math.isfinite(flight_time_s)):
        raise ValueError(f"need finite points and flight time, got {flight_time_s} s and {chord.tolist()}")
    v_guess, _ = ball_speed(flight_time_s, dist)
    el0 = math.degrees(math.asin(chord[1] / dist))
    az0 = math.degrees(math.atan2(chord[0], -chord[2]))

    def direction(el: float, az: float) -> np.ndarray:
        e, a = math.radians(el), math.radians(az)
        return np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)])

    def resid(params: np.ndarray) -> np.ndarray:
        v, el, az = params
        out = _fly_to_front_wall(contact, v * direction(el, az), dt)
        if out is None:
            return np.array([10.0, 10.0, 10.0])
        p, _, t = out
        return np.array([p[0] - wall_point[0], p[1] - wall_point[1], (t - flight_time_s) * 50.0])

    sol = least_squares(resid, x0=[v_guess, el0, az0], x_scale=[10.0, 5.0, 5.0], xtol=1e-10, ftol=1e-10)
    v, el, az = sol.x
    flown = _fly_to_front_wall(contact, v * direction(el, az), dt)
    if flown is None:
        raise ValueError("no launch found that reaches the front wall within a second")
    p, vw, t = flown
    return {
        "speed_launch_mps": float(v),
        "launch_elev_deg": float(el),
        "launch_dir_deg": float(az),
        "speed_wall_mps": float(np.linalg.norm(vw)),
        "residual_m": float(np.linalg.norm(p[:2] - wall_point[:2])),
        "residual_s": float(t - flight_time_s),
    }
