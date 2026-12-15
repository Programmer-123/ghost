"""What the five newer toy worlds share: a seeded session and simulated player, and a 2-D flight. Owner: aryan.

tennis_forehand, badminton_smash, cricket_bowling, boxing_punch and javelin_throw each keep their own physics and
constants in <sport>_world.py; this file holds only the plumbing they would otherwise copy from tennis_serve_world.py
(which is left as it is). A world here says:

    features, outcomes, scored    names, in order; scored are the outcomes a target can aim at
    blocks                        {block: {feature: shift}}: what each block of deliberate variation shifts
    spread, noise                 one strike to the next inside a block (features), and flight and measuring
                                  noise (scored outcomes)
    usual(rng)                    a simulated player's own usual strike
    physics(f)                    the noiseless outcomes for these features (1-D arrays of one length)
    called(y)                     outcomes called from the noisy scored ones (for example in or out); {} if none

A session is every block, PER_BLOCK strikes each. A simulated player learns from those blocks, then makes
FAULT_STRIKES strikes with one block's shift planted; their target aims at their own usual strike's noiseless
outcomes, and the planted fix undoes the shift. Everything a world makes is MOCK.

fly() is fourth-order Runge-Kutta in one vertical plane, as in tennis_serve_world.py, for any acceleration that
depends on the velocity alone (drag, lift, Magnus), with the crossing of a given distance (a net) and the landing
found by linear interpolation inside a step.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from strike.kernel.event import MOCK, StrikeError, StrikeEvent
from strike.kernel.pack import SimPlayer, Target

PER_BLOCK = 15
FAULT_STRIKES = 5  # like the blind trial's baseline balls
Accel = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def fly(height: np.ndarray, speed: np.ndarray, angle_deg: np.ndarray, accel: Accel, reach_m: np.ndarray,
        dt_s: float, max_flight_s: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
    """(height when the flight has gone reach_m along the ground, 0 if it landed first; distance where it lands).

    The flight starts at (0, height) with this speed at angle_deg above the horizontal; accel(vx, vy) gives the
    acceleration, gravity included."""
    height = np.asarray(height, float)
    el = np.radians(angle_deg)
    s = np.stack([np.zeros_like(height), height, speed * np.cos(el), speed * np.sin(el)]).astype(float)

    def rates(z: np.ndarray) -> np.ndarray:
        ax, ay = accel(z[2], z[3])
        return np.stack([z[2], z[3], ax, ay])

    at_reach = np.full(height.shape, np.nan)
    land = np.full(height.shape, np.nan)
    t = 0.0
    while np.isnan(land).any():
        if t > max_flight_s:
            raise StrikeError("a toy flight never landed; its speed or angle is far outside the world's range")
        k1 = rates(s)
        k2 = rates(s + 0.5 * dt_s * k1)
        k3 = rates(s + 0.5 * dt_s * k2)
        k4 = rates(s + dt_s * k3)
        new = s + dt_s / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r0, y0, r1, y1 = s[0], s[1], new[0], new[1]
        cross = np.isnan(at_reach) & np.isnan(land) & (r0 < reach_m) & (r1 >= reach_m)
        at_reach = np.where(cross, y0 + (y1 - y0) * (reach_m - r0) / np.where(r1 > r0, r1 - r0, 1.0), at_reach)
        down = np.isnan(land) & (y0 >= 0.0) & (y1 < 0.0)
        land = np.where(down, r0 + (r1 - r0) * y0 / np.where(y0 > y1, y0 - y1, 1.0), land)
        s, t = new, t + dt_s
    return np.where(np.isnan(at_reach), 0.0, at_reach), land


def solve(fn: Callable[[np.ndarray], np.ndarray], want: float, low: float, high: float, what: str,
          points: int = 241) -> float:
    """The x in [low, high] where the increasing function fn(x) equals want, by interpolation on a grid."""
    xs = np.linspace(low, high, points)
    ys = fn(xs)
    if not ys[0] <= want <= ys[-1] or not np.all(np.diff(ys) > 0):
        raise StrikeError(f"no {what} from {low:g} to {high:g} gives {want:g}")
    return float(np.interp(want, ys, xs))


class ToyWorld:
    """A toy world's sessions and simulated players. Subclasses set the class attributes and the three methods;
    target(aim) comes from the pack."""

    sport: str = ""  # used in session names and messages
    player_name: str = ""
    gap_s: float = 20.0  # seconds between strikes, for the strikes' times
    features: tuple[str, ...] = ()
    outcomes: tuple[str, ...] = ()
    scored: tuple[str, ...] = ()
    blocks: dict[str, dict[str, float]] = {}
    spread: dict[str, float] = {}
    noise: dict[str, float] = {}
    candidates: tuple[str, ...] = ()
    faults: tuple[str, ...] = ()

    def __init__(self, target: Callable[[dict[str, float]], Target]) -> None:
        self.target = target

    def usual(self, rng: np.random.Generator) -> dict[str, float]:
        raise NotImplementedError

    def physics(self, f: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def called(self, y: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {}

    def _features(self, usual: dict[str, float], shifts: list[dict[str, float]],
                  rng: np.random.Generator) -> dict[str, np.ndarray]:
        """One strike per shift: the usual strike, plus the shift, plus the strike-to-strike spread."""
        n = len(shifts)
        return {c: usual[c] + np.array([s.get(c, 0.0) for s in shifts]) + self.spread[c] * rng.standard_normal(n)
                for c in self.features}

    def _outcomes(self, clean: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Noise on the scored outcomes; the called ones come from the noisy values."""
        n = len(clean[self.scored[0]])
        y = {c: clean[c] + self.noise[c] * rng.standard_normal(n) for c in self.scored}
        y.update(self.called(y))
        return y

    def _events(self, name: str, blocks: list[str], f: dict[str, np.ndarray],
                y: dict[str, np.ndarray]) -> list[StrikeEvent]:
        return [StrikeEvent(id=f"{name}-{i + 1:03d}", player=self.player_name, session=name, block=b,
                            time=self.gap_s * (i + 1), features={c: float(f[c][i]) for c in self.features},
                            outcomes={c: float(y[c][i]) for c in self.outcomes}, quality={}, label=MOCK)
                for i, b in enumerate(blocks)]

    def session(self, seed: int, null: bool = False, per_block: int | None = None) -> list[StrikeEvent]:
        """Every block for one simulated player. null: each strike gets another strike's outcomes, so nothing in
        the strike predicts them."""
        rng = np.random.default_rng([seed, 0])
        usual = self.usual(rng)
        blocks = [b for b in self.blocks for _ in range(per_block or PER_BLOCK)]
        f = self._features(usual, [self.blocks[b] for b in blocks], rng)
        y = self._outcomes(self.physics(f), rng)
        if null:
            order = rng.permutation(len(blocks))
            y = {c: v[order] for c, v in y.items()}
        return self._events(f"mock-{self.sport}-{seed}", blocks, f, y)

    def player(self, seed: int, fault: str) -> SimPlayer:
        """A simulated player: every block to learn from, then FAULT_STRIKES strikes with the fault. The usual
        strike goes through the physics in the same call, as the last row, for the target."""
        if fault not in self.candidates:
            raise StrikeError(f"the {self.sport} world can't plant {fault!r}; it can plant "
                              f"{', '.join(self.candidates)}")
        rng = np.random.default_rng([seed, 1 + self.candidates.index(fault)])
        usual = self.usual(rng)
        blocks = [b for b in self.blocks for _ in range(PER_BLOCK)]
        f = self._features(usual, [self.blocks[b] for b in blocks] + [self.blocks[fault]] * FAULT_STRIKES, rng)
        clean = self.physics({c: np.append(f[c], usual[c]) for c in self.features})
        aim = {c: float(clean[c][-1]) for c in self.scored}
        y = self._outcomes({c: v[:-1] for c, v in clean.items()}, rng)
        events = self._events(f"mock-{self.sport}-player-{seed}", blocks + [f"trial-{fault}"] * FAULT_STRIKES, f, y)
        (feature, shift), = self.blocks[fault].items()
        return SimPlayer(fault=fault, planted=(feature, -1 if shift > 0 else 1), training=events[:len(blocks)],
                         strikes=events[len(blocks):], target=self.target(aim), truth=self.truth)

    def truth(self, strikes: list[StrikeEvent], X: np.ndarray) -> dict[str, np.ndarray]:
        """The noiseless outcomes at these features (columns in the world's feature order)."""
        return self.physics({c: X[:, j] for j, c in enumerate(self.features)})


__all__ = ["Accel", "FAULT_STRIKES", "PER_BLOCK", "ToyWorld", "fly", "solve"]
