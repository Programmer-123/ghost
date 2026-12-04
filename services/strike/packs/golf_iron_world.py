"""The golf iron pack's toy world (MOCK): a D-plane start line and curve, and a vacuum carry. Owner: aryan.

A toy world proves the plumbing, not the sport. It gives the kernel something with known answers to find; its
constants are made up, and none of its numbers is a claim about real golf.

The standard results it leans on, qualitatively:
- The D-plane (T. Jorgensen, The Physics of Golf, 2nd ed. 1999; TrackMan's "new ball flight laws"): the ball
  starts mostly where the face points and partly along the club path. For an iron the usual rule of thumb is
  about 75% face and 25% path. FACE_SHARE uses it for the start line and, the same way, for the launch angle,
  which sits between the dynamic loft and the attack angle.
- The ball curves away from the path towards the face: the spin axis tilts by about atan(face-to-path / spin loft),
  where spin loft is dynamic loft minus attack angle.
- Spin grows with spin loft and with ball speed.
- A strike off the centre of the face loses ball speed, and a toe strike hooks (the gear effect).
The carry is a vacuum projectile's range for the ball speed and launch angle: lift and drag are treated as
cancelling, which in real flight they do not. Offline is + to the right of the target line.

A session is the pack's ten blocks of deliberate variation. A simulated player has their own usual swing; their
target is where that swing lands, and their last strikes carry one planted fault (a block's shift). The planted
fix undoes it.

Only shifts whose undo is the world's own best fix count as faults (FAULTS). With the world's noiseless rules in
place of the GP (a perfect predictor), `python -m strike.validate --calibrate golf_iron` picks the undo of faster,
slower, face-open and face-closed in 40 of 40 players each (seeds 1000 to 1039, which the checks never use), but
not of the path shifts (48% and 40%: turning the face makes up the miss as well), steeper (2%: more speed makes up
the lost carry), toe (85%) or heel (78%). All MOCK.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from strike.kernel.event import MOCK, StrikeError, StrikeEvent
from strike.kernel.pack import SimPlayer, Target

FEATURES = ("club_speed_mps", "club_path_deg", "face_angle_deg", "attack_angle_deg", "impact_x_mm")
OUTCOMES = ("carry_m", "offline_m", "launch_deg", "spin_rpm")

G = 9.81  # m/s^2
SMASH = 1.33  # MOCK: ball speed per club speed, struck from the centre of the face
SMASH_LOSS_PER_MM2 = 3e-4  # MOCK: smash factor lost per mm squared off the centre
LOFT_DEG = 24.0  # MOCK: the dynamic loft the toy club delivers
FACE_SHARE = 0.75  # the D-plane rule of thumb for an iron (see the module docstring)
SPIN_PER_DEG_MPS = 4.0  # MOCK: rpm per degree of spin loft per m/s of ball speed
CURVE_SHARE = 0.5  # MOCK: the curve is this share of carry times the sine of the spin axis tilt
GEAR_M_PER_MM = 0.3  # MOCK: metres a toe (+) strike curves left per mm off the centre

SPREAD = {"club_speed_mps": 0.8, "club_path_deg": 1.0, "face_angle_deg": 0.8, "attack_angle_deg": 0.8,
          "impact_x_mm": 4.0}  # MOCK: one strike to the next, inside a block
NOISE = {"carry_m": 2.5, "offline_m": 2.0, "launch_deg": 0.4, "spin_rpm": 200.0}  # MOCK: flight and measuring
BLOCKS: dict[str, dict[str, float]] = {  # MOCK: what each block shifts
    "normal": {},
    "faster": {"club_speed_mps": 3.0},
    "slower": {"club_speed_mps": -3.0},
    "face-open": {"face_angle_deg": 3.0},
    "face-closed": {"face_angle_deg": -3.0},
    "in-to-out": {"club_path_deg": 4.0},
    "out-to-in": {"club_path_deg": -4.0},
    "steeper": {"attack_angle_deg": -3.0},
    "toe": {"impact_x_mm": 12.0},
    "heel": {"impact_x_mm": -12.0},
}
PER_BLOCK = 15
FAULT_STRIKES = 5  # like the blind trial's baseline balls
CANDIDATES = tuple(b for b, shift in BLOCKS.items() if shift)  # every shift can be planted as a fault
FAULTS = ("faster", "slower", "face-open", "face-closed")  # the ones whose undo is the world's best fix


def flight(f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The noiseless outcomes for these features (arrays of any one shape)."""
    v = (SMASH - SMASH_LOSS_PER_MM2 * f["impact_x_mm"] ** 2) * f["club_speed_mps"]
    launch = FACE_SHARE * LOFT_DEG + (1.0 - FACE_SHARE) * f["attack_angle_deg"]
    spin_loft = LOFT_DEG - f["attack_angle_deg"]
    start = FACE_SHARE * f["face_angle_deg"] + (1.0 - FACE_SHARE) * f["club_path_deg"]
    tilt = np.arctan2(f["face_angle_deg"] - f["club_path_deg"], spin_loft)
    carry = v ** 2 * np.sin(2.0 * np.radians(launch)) / G
    offline = carry * np.tan(np.radians(start)) + CURVE_SHARE * carry * np.sin(tilt) - GEAR_M_PER_MM * f["impact_x_mm"]
    return {"carry_m": carry, "offline_m": offline, "launch_deg": launch, "spin_rpm": SPIN_PER_DEG_MPS * spin_loft * v}


def usual_swing(rng: np.random.Generator) -> dict[str, float]:
    """A simulated player's own usual swing (MOCK): face near their path, a downward strike near the centre."""
    path = float(rng.uniform(-1.5, 1.5))
    return {"club_speed_mps": float(rng.uniform(34.0, 42.0)), "club_path_deg": path,
            "face_angle_deg": path + float(rng.uniform(-0.5, 0.5)), "attack_angle_deg": float(rng.uniform(-5.0, -2.0)),
            "impact_x_mm": float(rng.uniform(-2.0, 2.0))}


class GolfWorld:
    """The toy world. target(carry, offline) comes from the pack (packs/golf_iron.py)."""

    candidates: tuple[str, ...] = CANDIDATES
    faults: tuple[str, ...] = FAULTS

    def __init__(self, target: Callable[[float, float], Target]) -> None:
        self.target = target

    def _features(self, usual: dict[str, float], shifts: list[dict[str, float]],
                  rng: np.random.Generator) -> dict[str, np.ndarray]:
        """One strike per shift: the usual swing, plus the shift, plus the strike-to-strike spread."""
        n = len(shifts)
        return {c: usual[c] + np.array([s.get(c, 0.0) for s in shifts]) + SPREAD[c] * rng.standard_normal(n)
                for c in FEATURES}

    def _outcomes(self, clean: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
        n = len(clean[OUTCOMES[0]])
        return {c: clean[c] + NOISE[c] * rng.standard_normal(n) for c in OUTCOMES}

    def _events(self, name: str, blocks: list[str], f: dict[str, np.ndarray],
                y: dict[str, np.ndarray]) -> list[StrikeEvent]:
        return [StrikeEvent(id=f"{name}-{i + 1:03d}", player="golfer1", session=name, block=b, time=30.0 * (i + 1),
                            features={c: float(f[c][i]) for c in FEATURES},
                            outcomes={c: float(y[c][i]) for c in OUTCOMES}, quality={}, label=MOCK)
                for i, b in enumerate(blocks)]

    def session(self, seed: int, null: bool = False, per_block: int | None = None) -> list[StrikeEvent]:
        """The pack's ten blocks for one simulated player. null: each strike gets another strike's outcomes, so
        nothing in the swing predicts them."""
        rng = np.random.default_rng([seed, 0])
        usual = usual_swing(rng)
        blocks = [b for b in BLOCKS for _ in range(per_block or PER_BLOCK)]
        f = self._features(usual, [BLOCKS[b] for b in blocks], rng)
        y = self._outcomes(flight(f), rng)
        if null:
            order = rng.permutation(len(blocks))
            y = {c: v[order] for c, v in y.items()}
        return self._events(f"mock-golf-{seed}", blocks, f, y)

    def player(self, seed: int, fault: str) -> SimPlayer:
        """A simulated player: the ten blocks to learn from, then FAULT_STRIKES strikes with the fault."""
        if fault not in self.candidates:
            raise StrikeError(f"the golf world can't plant {fault!r}; it can plant {', '.join(self.candidates)}")
        rng = np.random.default_rng([seed, 1 + self.candidates.index(fault)])
        usual = usual_swing(rng)
        blocks = [b for b in BLOCKS for _ in range(PER_BLOCK)]
        f = self._features(usual, [BLOCKS[b] for b in blocks] + [BLOCKS[fault]] * FAULT_STRIKES, rng)
        y = self._outcomes(flight(f), rng)
        events = self._events(f"mock-golf-player-{seed}", blocks + [f"trial-{fault}"] * FAULT_STRIKES, f, y)
        aim = flight({c: np.array([usual[c]]) for c in FEATURES})
        (feature, shift), = BLOCKS[fault].items()
        return SimPlayer(fault=fault, planted=(feature, -1 if shift > 0 else 1), training=events[:len(blocks)],
                         strikes=events[len(blocks):], target=self.target(float(aim["carry_m"][0]),
                                                                          float(aim["offline_m"][0])),
                         truth=self.truth)

    def truth(self, strikes: list[StrikeEvent], X: np.ndarray) -> dict[str, np.ndarray]:
        """The noiseless outcomes at these features (columns in FEATURES order)."""
        return flight({c: X[:, j] for j, c in enumerate(FEATURES)})


__all__ = ["BLOCKS", "CANDIDATES", "FACE_SHARE", "FAULTS", "FEATURES", "GolfWorld", "OUTCOMES", "flight",
           "usual_swing"]
