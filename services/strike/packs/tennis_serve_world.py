"""The tennis serve pack's toy world (MOCK): a projectile with air drag over a net, and no spin. Owner: aryan.

A toy world proves the plumbing, not the sport: its made-up constants give the kernel known answers to find, and
none of its numbers is a claim about real serving.

The ball flies from the contact point under gravity and quadratic air drag, with no spin (so no Magnus lift):

    dv/dt = -K |v| v - g,    K = rho C_d (pi r^2) / (2 m)

Drag acts along the velocity and gravity straight down, so the flight stays in one vertical plane, along the face's
aim. It is integrated in that plane with fourth-order Runge-Kutta steps of DT_S seconds, and the net crossing and
the landing are found by linear interpolation inside a step.

Standard values: the court (ITF Rules of Tennis: 23.77 m long, so 11.885 m from baseline to net; the net 0.914 m
high at the centre; the service line 6.40 m from the net; a service box 4.115 m wide), the ball (56.0 to 59.4 g,
6.54 to 6.86 cm across) and its drag coefficient, taken as 0.55 for a ball that is not spinning (wind-tunnel and
flight measurements give roughly 0.5 to 0.6; for example Mehta and Pallis, Sports Engineering, 2001).

Made up (MOCK): the ball leaves at BALL_PER_RACKET times the racket speed, along the face (tilt up, aim sideways);
leaning the trunk forward moves the contact point into the court by LEAN_REACH_M times the sine of the lean; the toss
height changes nothing in this world, so the kernel should find no use for it.

Outcomes: the ball's speed leaving the racket; its height at the net minus the net's height; where it lands beyond
the net (depth) and sideways from the centre line (+ is wide); and whether it is in (over the net and inside the
service box: 1 in, 0 out). A simulated player's usual serve lands at AIM; their target is that serve's outcomes.

Only shifts whose undo is the world's own best fix count as faults (FAULTS). With the world's noiseless rules in
place of the GP (a perfect predictor), `python -m strike.validate --calibrate tennis_serve` picks the undo of
slower, face-up, aim-wide and aim-centre in 40 of 40 players each (seeds 1000 to 1039, which the checks never use),
but not of faster (30%: tilting the face down does as well), reach-up (52%), low-contact (57%), face-down (92%) or
lean-in (8%). All MOCK.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from strike.kernel.event import MOCK, StrikeError, StrikeEvent
from strike.kernel.pack import SimPlayer, Target

FEATURES = ("toss_height_m", "contact_height_m", "racket_speed_mps", "face_tilt_deg", "face_aim_deg",
            "trunk_tilt_deg")
OUTCOMES = ("speed_mps", "net_clearance_m", "landing_depth_m", "landing_side_m", "in_box")
SCORED = ("speed_mps", "net_clearance_m", "landing_depth_m", "landing_side_m")  # what a target can aim at

NET_X_M = 23.77 / 2.0
NET_HEIGHT_M = 0.914
SERVICE_LINE_M = 6.40
BOX_WIDTH_M = 8.23 / 2.0
G = 9.81
MASS_KG = 0.0577
RADIUS_M = 0.0335
AIR_KG_M3 = 1.21
DRAG_COEFFICIENT = 0.55
K_PER_M = AIR_KG_M3 * DRAG_COEFFICIENT * math.pi * RADIUS_M ** 2 / (2.0 * MASS_KG)
BALL_PER_RACKET = 1.4  # MOCK
LEAN_REACH_M = 1.2  # MOCK
DT_S = 0.005  # s: RK4 steps; 2 ms steps change no landing by more than 0.2 mm
MAX_FLIGHT_S = 10.0
AIM = {"landing_depth_m": 5.4, "landing_side_m": 1.0}  # MOCK: a usual serve, 1 m inside both lines

SPREAD = {"toss_height_m": 0.1, "contact_height_m": 0.04, "racket_speed_mps": 1.0, "face_tilt_deg": 0.3,
          "face_aim_deg": 0.5, "trunk_tilt_deg": 2.0}  # MOCK: one serve to the next, inside a block
NOISE = {"speed_mps": 0.5, "net_clearance_m": 0.03, "landing_depth_m": 0.15, "landing_side_m": 0.15}  # MOCK
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "faster": {"racket_speed_mps": 3.0},
    "slower": {"racket_speed_mps": -3.0},
    "reach-up": {"contact_height_m": 0.12},
    "low-contact": {"contact_height_m": -0.12},
    "face-up": {"face_tilt_deg": 0.8},
    "face-down": {"face_tilt_deg": -0.8},
    "aim-wide": {"face_aim_deg": 2.5},
    "aim-centre": {"face_aim_deg": -2.5},
    "lean-in": {"trunk_tilt_deg": 8.0},
}
PER_BLOCK = 15
FAULT_STRIKES = 5  # like the blind trial's baseline balls
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift)  # every shift can be planted as a fault
FAULTS = ("slower", "face-up", "aim-wide", "aim-centre")  # the ones whose undo is the world's best fix


def _rates(s: np.ndarray) -> np.ndarray:
    _, _, vr, vy = s
    speed = np.sqrt(vr * vr + vy * vy)
    return np.stack([vr, vy, -K_PER_M * speed * vr, -K_PER_M * speed * vy - G])


def fly(height: np.ndarray, speed: np.ndarray, tilt_deg: np.ndarray,
        reach_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(height after reach_m along the ball's line, 0 if it landed first; distance along its line where it lands)."""
    el = np.radians(tilt_deg)
    s = np.stack([np.zeros_like(height), height, speed * np.cos(el), speed * np.sin(el)]).astype(float)
    at_reach = np.full(np.shape(height), np.nan)
    land = np.full(np.shape(height), np.nan)
    t = 0.0
    while np.isnan(land).any():
        if t > MAX_FLIGHT_S:
            raise StrikeError("a toy serve never landed; its speed or tilt is far outside the world's range")
        k1 = _rates(s)
        k2 = _rates(s + 0.5 * DT_S * k1)
        k3 = _rates(s + 0.5 * DT_S * k2)
        k4 = _rates(s + DT_S * k3)
        new = s + DT_S / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r0, y0, r1, y1 = s[0], s[1], new[0], new[1]
        cross = np.isnan(at_reach) & np.isnan(land) & (r0 < reach_m) & (r1 >= reach_m)
        at_reach = np.where(cross, y0 + (y1 - y0) * (reach_m - r0) / np.where(r1 > r0, r1 - r0, 1.0), at_reach)
        down = np.isnan(land) & (y0 >= 0.0) & (y1 < 0.0)
        land = np.where(down, r0 + (r1 - r0) * y0 / np.where(y0 > y1, y0 - y1, 1.0), land)
        s, t = new, t + DT_S
    return np.where(np.isnan(at_reach), 0.0, at_reach), land


def in_box(clearance: np.ndarray, depth: np.ndarray, side: np.ndarray) -> np.ndarray:
    """1.0 for a serve over the net and inside the service box, else 0.0."""
    ok = (clearance > 0) & (depth > 0) & (depth <= SERVICE_LINE_M) & (side >= 0) & (side <= BOX_WIDTH_M)
    return ok.astype(float)


def serve(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (1-D arrays of one length)."""
    speed = BALL_PER_RACKET * np.asarray(f["racket_speed_mps"], float)
    x0 = LEAN_REACH_M * np.sin(np.radians(f["trunk_tilt_deg"]))
    az = np.radians(f["face_aim_deg"])
    y_net, r_land = fly(np.asarray(f["contact_height_m"], float), speed, np.asarray(f["face_tilt_deg"], float),
                        (NET_X_M - x0) / np.cos(az))
    clearance = y_net - NET_HEIGHT_M
    depth = x0 + r_land * np.cos(az) - NET_X_M
    side = r_land * np.sin(az)
    return {"speed_mps": speed, "net_clearance_m": clearance, "landing_depth_m": depth, "landing_side_m": side,
            "in_box": in_box(clearance, depth, side)}


def tilt_for(height: float, speed: float, distance_m: float) -> float:
    """The face tilt (deg) at which a ball from this height and speed lands distance_m along its line."""
    tilts = np.linspace(-12.0, 0.0, 241)
    _, land = fly(np.full(tilts.shape, height), np.full(tilts.shape, speed), tilts, np.full(tilts.shape, np.inf))
    if not land[0] <= distance_m <= land[-1]:
        raise StrikeError(f"no face tilt from -12 to 0 deg lands a serve {distance_m:.1f} m away")
    return float(np.interp(distance_m, land, tilts))


def usual_serve(rng: np.random.Generator) -> dict[str, float]:
    """A simulated player's own usual serve (MOCK), with the face set so that it lands at AIM."""
    u = {"toss_height_m": float(rng.uniform(0.6, 1.2)), "contact_height_m": float(rng.uniform(2.55, 2.85)),
         "racket_speed_mps": float(rng.uniform(30.0, 36.0)), "trunk_tilt_deg": float(rng.uniform(15.0, 25.0))}
    ahead = AIM["landing_depth_m"] + NET_X_M - LEAN_REACH_M * math.sin(math.radians(u["trunk_tilt_deg"]))
    u["face_aim_deg"] = math.degrees(math.atan2(AIM["landing_side_m"], ahead))
    u["face_tilt_deg"] = tilt_for(u["contact_height_m"], BALL_PER_RACKET * u["racket_speed_mps"],
                                  math.hypot(ahead, AIM["landing_side_m"]))
    return u


class TennisWorld:
    """The toy world. target(aim) comes from the pack (packs/tennis_serve.py)."""

    candidates: tuple[str, ...] = CANDIDATES
    faults: tuple[str, ...] = FAULTS

    def __init__(self, target: Callable[[dict[str, float]], Target]) -> None:
        self.target = target

    def _features(self, usual: dict[str, float], shifts: list[dict[str, float]],
                  rng: np.random.Generator) -> dict[str, np.ndarray]:
        """One serve per shift: the usual serve, plus the shift, plus the serve-to-serve spread."""
        n = len(shifts)
        return {c: usual[c] + np.array([s.get(c, 0.0) for s in shifts]) + SPREAD[c] * rng.standard_normal(n)
                for c in FEATURES}

    def _outcomes(self, clean: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Flight and measuring noise on the scored outcomes; in or out is called from the noisy ones."""
        n = len(clean[SCORED[0]])
        y = {c: clean[c] + NOISE[c] * rng.standard_normal(n) for c in SCORED}
        y["in_box"] = in_box(y["net_clearance_m"], y["landing_depth_m"], y["landing_side_m"])
        return y

    def _events(self, name: str, blocks: list[str], f: dict[str, np.ndarray],
                y: dict[str, np.ndarray]) -> list[StrikeEvent]:
        return [StrikeEvent(id=f"{name}-{i + 1:03d}", player="server1", session=name, block=b, time=25.0 * (i + 1),
                            features={c: float(f[c][i]) for c in FEATURES},
                            outcomes={c: float(y[c][i]) for c in OUTCOMES}, quality={}, label=MOCK)
                for i, b in enumerate(blocks)]

    def session(self, seed: int, null: bool = False, per_block: int | None = None) -> list[StrikeEvent]:
        """The pack's ten blocks for one simulated player. null: each serve gets another serve's outcomes, so
        nothing in the serve predicts them."""
        rng = np.random.default_rng([seed, 0])
        usual = usual_serve(rng)
        blocks = [b for b in BLOCKS for _ in range(per_block or PER_BLOCK)]
        f = self._features(usual, [BLOCKS[b] for b in blocks], rng)
        y = self._outcomes(serve(f), rng)
        if null:
            order = rng.permutation(len(blocks))
            y = {c: v[order] for c, v in y.items()}
        return self._events(f"mock-tennis-{seed}", blocks, f, y)

    def player(self, seed: int, fault: str) -> SimPlayer:
        """A simulated player: the ten blocks to learn from, then FAULT_STRIKES serves with the fault. The usual
        serve flies in the same call, as the last row, for the target."""
        if fault not in self.candidates:
            raise StrikeError(f"the tennis world can't plant {fault!r}; it can plant {', '.join(self.candidates)}")
        rng = np.random.default_rng([seed, 1 + self.candidates.index(fault)])
        usual = usual_serve(rng)
        blocks = [b for b in BLOCKS for _ in range(PER_BLOCK)]
        f = self._features(usual, [BLOCKS[b] for b in blocks] + [BLOCKS[fault]] * FAULT_STRIKES, rng)
        clean = serve({c: np.append(f[c], usual[c]) for c in FEATURES})
        aim = {c: float(clean[c][-1]) for c in SCORED}
        y = self._outcomes({c: v[:-1] for c, v in clean.items()}, rng)
        events = self._events(f"mock-tennis-player-{seed}", blocks + [f"trial-{fault}"] * FAULT_STRIKES, f, y)
        (feature, shift), = BLOCKS[fault].items()
        return SimPlayer(fault=fault, planted=(feature, -1 if shift > 0 else 1), training=events[:len(blocks)],
                         strikes=events[len(blocks):], target=self.target(aim), truth=self.truth)

    def truth(self, strikes: list[StrikeEvent], X: np.ndarray) -> dict[str, np.ndarray]:
        """The noiseless outcomes at these features (columns in FEATURES order)."""
        return serve({c: X[:, j] for j, c in enumerate(FEATURES)})


__all__ = ["AIM", "BLOCKS", "CANDIDATES", "FAULTS", "FEATURES", "K_PER_M", "OUTCOMES", "SCORED", "TennisWorld", "fly",
           "in_box", "serve", "tilt_for", "usual_serve"]
