"""What a sport pack declares, so the kernel can work on any sport without knowing it. Owner: aryan.

    Feature   a number at the moment of the strike: its unit, the sensor that measures it, whether the player can
              change it on purpose, a cue for each direction, a safe range, and the largest and smallest step
              one cue may ask for
    Outcome   a number about the result: its unit, its sensor and what "better" means
    Target    the loss the smallest fix lowers, computed from outcomes; it broadcasts over arrays
    Gate      a quality flag a strike must carry to be used; a strike that fails one is left out, with the reason
    Block     one block of the deliberate-variation protocol: its name, the instruction and what it varies
    World     the pack's synthetic world for tests: sessions with known relations, the same sessions with nothing
              to find (null), and simulated players with a planted fault. Everything a world makes is MOCK.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from strike.kernel.event import StrikeError, StrikeEvent

BETTER: tuple[str, ...] = ("higher", "lower", "closer to the target", "not scored")


@dataclass(frozen=True)
class Feature:
    """A number at the moment of the strike."""

    name: str
    unit: str
    sensor: str
    changeable: bool  # can the player change it on purpose? Only these are ever offered as a fix
    cue_down: str  # what the player is told, to lower it
    cue_up: str  # what the player is told, to raise it
    safe_range: tuple[float, float] | None = None  # no fix may move the strikes' median outside it
    directions: tuple[int, ...] = (-1, 1)  # the ways a fix may move it
    max_step: float = math.inf  # the largest change one cue may ask for, in its unit
    min_step: float = 0.0  # the smallest change worth a cue, in its unit

    def cue(self, direction: int) -> str:
        return self.cue_up if direction > 0 else self.cue_down


@dataclass(frozen=True)
class Outcome:
    """A number about the result of the strike."""

    name: str
    unit: str
    sensor: str
    better: str  # one of BETTER


Loss = Callable[[dict[str, np.ndarray]], np.ndarray]


@dataclass(frozen=True)
class Target:
    """The loss the smallest fix lowers. loss takes {outcome: array} (any shape, all alike) and returns the loss of
    each element, in `unit`."""

    name: str
    unit: str
    outcomes: tuple[str, ...]
    loss: Loss
    aim: dict[str, float] = field(default_factory=dict)  # the outcome values it aims at, for the record
    description: str = ""


@dataclass(frozen=True)
class Gate:
    """A strike is used only when its quality flag `flag` (or `default` when it has none) is `value`."""

    flag: str
    value: Any
    reason: str  # why a strike that fails it is left out, in the same words every time
    default: Any = None

    def passes(self, flag_value: Any) -> bool:
        if isinstance(self.value, bool):
            return flag_value is self.value  # True means the bool True, not 1 or a numpy bool
        return bool(flag_value == self.value)


@dataclass(frozen=True)
class Block:
    """One block of the deliberate-variation protocol."""

    name: str
    instruction: str
    varies: tuple[str, ...]  # the features it moves on purpose; empty for a normal block


TruthFn = Callable[[list[StrikeEvent], np.ndarray], dict[str, np.ndarray]]


@dataclass
class SimPlayer:
    """A simulated player for the fix search's check (MOCK): their training session, then a few strikes with one
    planted fault, the target their usual strike hits, and the world's own noiseless outcomes."""

    fault: str
    planted: tuple[str, int]  # (feature, direction) that undoes the fault: the fix the search should find
    training: list[StrikeEvent]
    strikes: list[StrikeEvent]
    target: Target
    truth: TruthFn  # (strikes, their features in the pack's order) -> {outcome: noiseless values}


class World(Protocol):
    """A pack's synthetic world. Every strike it makes is labelled MOCK.

    candidates are every fault the world can plant; faults are the candidates whose undo is the world's own best
    fix (a perfect predictor picks it), so the fix search can be scored against them."""

    candidates: tuple[str, ...]
    faults: tuple[str, ...]

    def session(self, seed: int, null: bool = False, per_block: int | None = None) -> list[StrikeEvent]:
        """A made-up session with the pack's blocks. null=True gives each strike another strike's outcomes at
        random, so nothing in the features predicts them."""
        ...

    def player(self, seed: int, fault: str) -> SimPlayer:
        """A simulated player whose last strikes carry this planted fault (any of the candidates)."""
        ...


@dataclass(frozen=True)
class SportPack:
    """Everything the kernel needs to know about one sport."""

    name: str
    title: str
    features: tuple[Feature, ...]
    outcomes: tuple[Outcome, ...]
    target: Target  # the default target; a session or a simulated player may bring its own
    gates: tuple[Gate, ...]
    blocks: tuple[Block, ...]
    world: World

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features)

    @property
    def outcome_names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.outcomes)

    def feature(self, name: str) -> Feature:
        for f in self.features:
            if f.name == name:
                return f
        raise StrikeError(f"the {self.name} pack has no feature {name!r}; its features are "
                          f"{', '.join(self.feature_names)}")

    def sensors(self) -> tuple[str, ...]:
        """Every sensor the pack reads, the features' first, each once."""
        return tuple(dict.fromkeys([f.sensor for f in self.features] + [o.sensor for o in self.outcomes]))


__all__ = ["BETTER", "Block", "Feature", "Gate", "Loss", "Outcome", "SimPlayer", "SportPack", "Target", "TruthFn",
           "World"]
