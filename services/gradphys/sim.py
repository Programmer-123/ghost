"""Made-up swings and planted worlds, every number MOCK. Owner: aryan.

The main world is a right-handed forehand: nine hinges from the hips out (pelvis turn, trunk turn on the pelvis,
the shoulder's swing, raise and twist, the elbow, the forearm's roll, the wrist's cock and its sideways bend),
the racket 0.45 m past the wrist (physics/skeleton.py RACKET_HEAD_M), the repo's impact (e = 0.31, k = 0.6) and
flight. Bone lengths and the nominal swing were set by hand before any check was run: a hand about 0.6 m from
the hip line, a racket head near 25 m/s, peaks running from the hips out to the hand as in
mechanics/chain_sim.py. The nominal swing is then aimed (chain.calibrate): turned to face the front wall, placed
at physics.ball's forehand drive spot and given the grip that sends it at 8 degrees up, straight.

Planted worlds for G3 (fixed with the main world, before any result):

    face    the face points where face.open and face.side say, whatever the arm does (a gimbal), and the ball
            leaves along the face (k = 1). The arm changes only the ball's speed and nothing else.
    elbow   a flat arm: the pelvis, trunk and shoulder turn only about the vertical, the forearm and racket are
            one rigid lever below the elbow, only the elbow turns at contact, and the ball leaves with the
            string centre's velocity (e = 0, k = 0), so the face does nothing.
    pair    the elbow world with a second hinge beside the elbow, a shoulder raise about the same horizontal
            axis: two hinges that tilt the lever the same way. Reported, with no bar.

Both G3 worlds favour their planted hinge by construction: in each, every other input reaches the wall height
only through second-order paths. G3 therefore checks the bookkeeping (the right input, the right units, the right
rank), not that physics finds a subtle effect.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gradphys.chain import Joint, World, calibrate

Y, X_, Z = (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
UPPER_ARM_M, FOREARM_M, REACH_M = 0.30, 0.26, 0.45  # REACH_M: physics/skeleton.py RACKET_HEAD_M
SHOULDER_OFFSET_M = (0.18, 0.47, 0.0)  # hip centre to the racket shoulder, in the thorax's frame
# The hinges are written with the arm hanging straight down (-y), the player facing -z, the right side +x.
MAIN_JOINTS = (
    Joint("pelvis", Y),
    Joint("trunk", Y),
    Joint("shoulder_swing", Y, SHOULDER_OFFSET_M),
    Joint("shoulder_raise", Z),
    Joint("shoulder_twist", Y),
    Joint("elbow", (-1.0, 0.0, 0.0), (0.0, -UPPER_ARM_M, 0.0), zero=180.0),  # 180 = straight, as the hit table
    Joint("forearm_roll", Y),
    Joint("wrist_cock", X_, (0.0, -FOREARM_M, 0.0)),
    Joint("wrist_bend", Z),
)
# (angle at contact deg, peak rate deg/s, peak ms from contact, width ms) of the nominal swing, by hinge.
NOMINAL = {
    "pelvis": (20.0, 500.0, -110.0, 50.0),
    "trunk": (15.0, 700.0, -90.0, 45.0),
    "shoulder_swing": (-10.0, 900.0, -60.0, 40.0),
    "shoulder_raise": (40.0, 150.0, -50.0, 40.0),
    "shoulder_twist": (10.0, 2500.0, -25.0, 30.0),
    "elbow": (150.0, 800.0, -40.0, 30.0),
    "forearm_roll": (0.0, 1200.0, -15.0, 25.0),
    "wrist_cock": (-20.0, 1500.0, -10.0, 25.0),
    "wrist_bend": (20.0, 300.0, -10.0, 25.0),
}
FACE_NOMINAL = (0.0, 0.0)
# How much the made-up swings vary around the nominal one (one sd). MOCK.
SPREAD = {"angle": 5.0, "rate_share": 0.10, "peak_ms": 8.0, "width_share": 0.10, "face": 2.0}
# The ASSUMED camera-only input sd (the fallback when fusion gives none): degrees, a share of the value, ms.
ASSUMED_SD = {"angle": 3.0, "hidden_angle": 6.0, "rate_share": 0.10, "peak_ms": 5.0, "width_share": 0.10,
              "face": 2.0}
HIDDEN = ("shoulder_twist", "forearm_roll", "wrist_cock", "wrist_bend")  # hinges a camera skeleton barely sees


def vector(world: World, table: dict[str, tuple[float, float, float, float]],
           face: tuple[float, float] = FACE_NOMINAL) -> np.ndarray:
    """The input vector of a swing given as {hinge: (angle, rate, peak, width)}."""
    cols = [[table[j.name][i] for j in world.joints] for i in range(4)]
    return np.array([v for col in cols for v in col] + list(face), dtype=float)


def _forward_signs(world: World, x: np.ndarray) -> np.ndarray:
    """x with each hinge's peak rate signed so that, at contact, it pushes the string centre the way the whole
    chain moves it (repeated until no sign changes). Done once per world, before any check."""
    from gradphys.chain import racket

    x = x.copy()
    J = world.J
    for _ in range(6):
        rk = racket(world, x[None])
        w = x[J:2 * J] / np.cosh(x[2 * J:3 * J] / x[3 * J:4 * J]) ** 2
        parts = w[:, None] * np.cross(rk.axes[0], rk.head[0][None, :] - rk.origins[0])
        total = parts.sum(axis=0)
        flip = (parts @ total) < 0
        if not flip.any():
            break
        x[J:2 * J][flip] *= -1.0
    return x


def main_world() -> tuple[World, np.ndarray]:
    """(the main forehand world, aimed, and its nominal swing). MOCK."""
    raw = World(name="forehand", joints=MAIN_JOINTS, head=(0.0, -REACH_M, 0.0))
    x = _forward_signs(raw, vector(raw, NOMINAL))
    return calibrate(raw, x), x


def face_world() -> tuple[World, np.ndarray]:
    """G3's face world: a gimbal face and k = 1, on the main world's arm. MOCK."""
    raw = World(name="planted: face only", joints=MAIN_JOINTS, head=(0.0, -REACH_M, 0.0), face="gimbal", k=1.0)
    x = _forward_signs(raw, vector(raw, NOMINAL))
    return calibrate(raw, x), x


ELBOW_TABLE = {"pelvis": (20.0, 0.0, -110.0, 50.0), "trunk": (15.0, 0.0, -90.0, 45.0),
               "shoulder_swing": (-10.0, 0.0, -60.0, 40.0), "elbow": (150.0, 2500.0, -10.0, 30.0)}
LEVER_TILT_DEG = 8.0  # the lever below the elbow leans this far forward at the nominal swing: an 8 degree launch


def elbow_world(pair: bool = False) -> tuple[World, np.ndarray]:
    """G3's elbow world (pair=False) or the two-hinge REPORT world (pair=True). MOCK."""
    zero = ELBOW_TABLE["elbow"][0] - LEVER_TILT_DEG
    joints = [Joint("pelvis", Y), Joint("trunk", Y), Joint("shoulder_swing", Y, SHOULDER_OFFSET_M)]
    table = dict(ELBOW_TABLE)
    if pair:
        joints.append(Joint("shoulder_raise", X_, zero=0.0))
        table["shoulder_raise"] = (0.0, 0.0, -50.0, 40.0)
    joints.append(Joint("elbow", X_, (0.0, -UPPER_ARM_M, 0.0), zero=zero))
    name = "planted: two hinges tilt the lever" if pair else "planted: elbow only"
    raw = World(name=name, joints=tuple(joints), head=(0.0, -(FOREARM_M + REACH_M), 0.0), e=0.0, k=0.0)
    x = _forward_signs(raw, vector(raw, table))
    return calibrate(raw, x), x


def population(world: World, x0: np.ndarray, n: int, seed: int, frozen: tuple[str, ...] = ()) -> np.ndarray:
    """(n, inputs) made-up swings around x0, seeded. Hinges in `frozen` keep a zero rate (they do not turn at
    contact). Peaks stay before contact and widths stay positive."""
    rng = np.random.default_rng(seed)
    J = world.J
    X = np.repeat(x0[None], n, axis=0)
    X[:, :J] += rng.normal(0.0, SPREAD["angle"], (n, J))
    X[:, J:2 * J] *= 1.0 + rng.normal(0.0, SPREAD["rate_share"], (n, J))
    X[:, 2 * J:3 * J] = np.minimum(X[:, 2 * J:3 * J] + rng.normal(0.0, SPREAD["peak_ms"], (n, J)), -1.0)
    X[:, 3 * J:4 * J] *= np.clip(1.0 + rng.normal(0.0, SPREAD["width_share"], (n, J)), 0.5, 1.5)
    X[:, -2:] += rng.normal(0.0, SPREAD["face"], (n, 2))
    for name in frozen:
        X[:, J + [j.name for j in world.joints].index(name)] = 0.0
    return X


def assumed_sd(world: World, x: np.ndarray) -> np.ndarray:
    """(inputs,) the ASSUMED camera-only sd of each input of swing x (sim.ASSUMED_SD): 3 deg for a hinge the
    camera sees, 6 deg for one it barely sees, 10% of each rate and width, 5 ms on each peak, 2 deg on the face.
    A hinge whose rate is zero keeps a zero sd on its rate (it does not turn)."""
    J = world.J
    sd = np.empty(world.n_inputs)
    for j, joint in enumerate(world.joints):
        sd[j] = ASSUMED_SD["hidden_angle" if joint.name in HIDDEN else "angle"]
    sd[J:2 * J] = ASSUMED_SD["rate_share"] * np.abs(x[J:2 * J])
    sd[2 * J:3 * J] = ASSUMED_SD["peak_ms"]
    sd[3 * J:4 * J] = ASSUMED_SD["width_share"] * np.abs(x[3 * J:4 * J])
    sd[-2:] = ASSUMED_SD["face"]
    return sd


def with_contact(world: World, contact: tuple[float, float, float]) -> World:
    """The same world met at another fixed contact point (only used by a world whose contact is fixed)."""
    return replace(world, fixed_contact=contact)


__all__ = ["ASSUMED_SD", "ELBOW_TABLE", "FACE_NOMINAL", "HIDDEN", "MAIN_JOINTS", "NOMINAL", "SPREAD", "assumed_sd",
           "elbow_world", "face_world", "main_world", "population", "vector"]
