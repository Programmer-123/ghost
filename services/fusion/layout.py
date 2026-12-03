"""Where every unknown of the problem lives in the solver's one long vector. Owner: aryan.

The unknowns come in named blocks. A block is a list of elements of one kind: plain vectors ("vec": a joint's
position, a bone length) or rotations ("so3": a 3 x 3 matrix, moved by 3 numbers at a time). A block is either
per frame (so many elements in every frame) or shared (the same unknowns for the whole swing).

The solver's matrix is cheap to factorise when unknowns that appear in the same factor sit close together.
So the vector is laid out frame by frame, and inside a frame the blocks with the same number of elements are
interleaved (joint 0's position, velocity, joint 1's position, velocity, ...). The shared blocks go at the
end, in a border the solver treats on its own (fusion/linalg.py).

    Layout(times, specs)          builds the map
    layout.index(name, elements)  -> the places of those elements in the vector
    layout.retract(state, step)   -> the state moved by a solver step (rotations turn on the right)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fusion import so3
from fusion.config import FusionError

State = dict[str, np.ndarray]  # block name -> values: (count, dim) for "vec", (count, 3, 3) for "so3"


@dataclass(frozen=True)
class BlockSpec:
    """One named block of unknowns and where it starts."""

    name: str
    init: np.ndarray  # starting values: (count, dim) for "vec", (count, 3, 3) for "so3"
    kind: str = "vec"  # "vec" or "so3"
    per_frame: int = 0  # elements in each frame; 0 means a shared block

    @property
    def dim(self) -> int:
        """How many numbers move one element (3 for a rotation)."""
        return 3 if self.kind == "so3" else int(np.asarray(self.init).shape[1])

    @property
    def count(self) -> int:
        return int(np.asarray(self.init).shape[0])


class Layout:
    """The map from (block, element) to places in the solver's vector, for one swing."""

    def __init__(self, times: np.ndarray, specs: list[BlockSpec], context: dict[str, Any] | None = None) -> None:
        self.times = np.asarray(times, dtype=float)
        self.K = len(self.times)
        self.context: dict[str, Any] = dict(context or {})  # what sources may need to know (hand, q per joint)
        self.specs: dict[str, BlockSpec] = {}
        for s in specs:
            if s.name in self.specs:
                raise FusionError(f"two blocks are both called {s.name!r}; every block of unknowns needs its own name")
            if s.kind not in ("vec", "so3"):
                raise FusionError(f"block {s.name!r} has kind {s.kind!r}; it must be 'vec' or 'so3'")
            shape = np.asarray(s.init).shape
            if (s.kind == "so3" and shape[1:] != (3, 3)) or (s.kind == "vec" and len(shape) != 2):
                raise FusionError(f"block {s.name!r} has starting values of shape {shape}; a 'vec' block needs "
                                  "(count, dim) and an 'so3' block (count, 3, 3)")
            if s.per_frame and s.count != s.per_frame * self.K:
                raise FusionError(f"block {s.name!r} needs {s.per_frame} elements in each of {self.K} frames, "
                                  f"not {s.count} in all")
            self.specs[s.name] = s
        # Per-frame blocks: those with the same number of elements per frame are interleaved element by element.
        groups: dict[int, list[BlockSpec]] = {}
        for s in specs:
            if s.per_frame:
                groups.setdefault(s.per_frame, []).append(s)
        self._local: dict[str, np.ndarray] = {}
        offset = 0
        for per, members in groups.items():
            for s in members:
                self._local[s.name] = np.zeros(per, dtype=np.int64)
            for i in range(per):
                for s in members:
                    self._local[s.name][i] = offset
                    offset += s.dim
        self.m = offset  # numbers per frame
        self.nb = self.K * self.m  # numbers in the banded (per-frame) part
        self._shared: dict[str, int] = {}
        offset = 0
        for s in specs:
            if not s.per_frame:
                self._shared[s.name] = offset
                offset += s.count * s.dim
        self.ns = offset  # numbers in the shared border
        self.n = self.nb + self.ns

    def is_shared(self, name: str) -> bool:
        return name in self._shared

    def spec(self, name: str) -> BlockSpec:
        if name not in self.specs:
            raise FusionError(f"no block of unknowns is called {name!r}; this swing has {sorted(self.specs)}")
        return self.specs[name]

    def index(self, name: str, elements: np.ndarray) -> np.ndarray:
        """The places (len(elements), dim) in the solver's vector of some elements of a block."""
        s = self.spec(name)
        e = np.asarray(elements, dtype=np.int64)
        if e.size and (e.min() < 0 or e.max() >= s.count):
            raise FusionError(f"block {name!r} has {s.count} elements; a factor asked for element {int(e.max())}")
        if s.per_frame:
            first = (e // s.per_frame) * self.m + self._local[name][e % s.per_frame]
        else:
            first = self.nb + self._shared[name] + e * s.dim
        return first[:, None] + np.arange(s.dim)

    def element(self, name: str, frame: np.ndarray | int, i: np.ndarray | int = 0) -> np.ndarray:
        """The element number of the i-th member of a per-frame block in the given frame(s)."""
        return np.asarray(frame, dtype=np.int64) * self.spec(name).per_frame + np.asarray(i, dtype=np.int64)

    def start(self) -> State:
        """The starting state: a fresh copy of every block's starting values."""
        return {name: np.array(s.init, dtype=float) for name, s in self.specs.items()}

    def retract(self, state: State, step: np.ndarray) -> State:
        """The state moved by a step of the solver's vector. Vectors add; a rotation R becomes R Exp(step)."""
        out: State = {}
        for name, s in self.specs.items():
            d = step[self.index(name, np.arange(s.count))]
            out[name] = state[name] @ so3.exp(d) if s.kind == "so3" else state[name] + d
        return out


@dataclass
class Factor:
    """One kind of information about the unknowns: many residuals of the same form, evaluated together.

    Each of the m residuals touches one element from each slot. Slot i is the block `blocks[i]`, and residual
    number r uses that block's element `elements[i][r]`. `residual(*values)` gets one array per slot, the values
    of those elements ((m, dim), or (m, 3, 3) for rotations), and returns (m, d).

    jacobian(*values) returns one (m, d, dim) array per slot: how the residual changes when the element moves
    (for a rotation, when it turns by a small vector on the right). Leave it None and the solver takes central
    differences instead; such a factor is flagged `numerical` in the result's diagnostics.

    The noise model is `sd` (a number, (d,) or (m, d): independent noise on each residual number) or, for
    correlated noise, `sqrt_info` ((d, d) or (m, d, d): a matrix W with W^T W the inverse covariance). `huber`,
    when set, makes the loss linear once a residual is more than that many standard deviations long.

    curvature(*values, weight) is optional and only speeds the solver up and sharpens the covariance: for a
    residual that bends (a distance, say), it returns {(a, b): (m, dim_a, dim_b)} for slots a <= b, the sum over
    the residual's numbers of weight (m, d) times that number's second derivative. It needs `sd`, not
    `sqrt_info`, and must be positive semi-definite whenever every weight is 0 or more.
    """

    name: str
    blocks: tuple[str, ...]
    elements: tuple[np.ndarray, ...]
    residual: Any
    jacobian: Any = None
    sd: Any = 1.0
    sqrt_info: np.ndarray | None = None
    huber: float | None = None
    linear: bool = False  # the residual is a linear function of its unknowns: its Jacobian never changes
    curvature: Any = None
    note: str = ""

    @property
    def numerical(self) -> bool:
        """True when the Jacobian is taken by differences, not written out."""
        return self.jacobian is None

    @property
    def size(self) -> int:
        return int(len(self.elements[0])) if self.elements else 0


class FactorSource:
    """One source of information about the swing (a sensor, a prior, a constraint).

    Subclass it, and give `factors`. A source that needs unknowns of its own (the gyro's forearm rotations, a
    sensor's bias) also gives `blocks`. The solver never needs to know what kind of sensor it is."""

    name: str = "source"

    def blocks(self, times: np.ndarray, start: State) -> list[BlockSpec]:
        """Extra blocks of unknowns this source needs, with starting values. `start` holds the starting values
        of the blocks declared before it (the joints' positions "p" and velocities "v" at least)."""
        return []

    def factors(self, layout: Layout) -> list[Factor]:
        """The factors, for this layout of the unknowns."""
        raise NotImplementedError


@dataclass
class Diagnostics:
    """What the solver reports about one solve."""

    cost: float = float("nan")
    iterations: int = 0
    converged: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


__all__ = ["BlockSpec", "Diagnostics", "Factor", "FactorSource", "Layout", "State"]
