"""One day of swings as the instruments and the gate see it. Owner: aryan.

Day holds what an instrument may read (skeleton, watch and sound arrays) and what the tools may describe (the
nine features, the blocks). It never holds an outcome. Outcomes live in their own record and are handed only
to the gate, so no tool can leak them by accident.

Array layout, per hit:
    swing  {"times": (n,) seconds, 0 at the moment of contact, "joints": (n, 33, 3) metres, hip-centred,
            y up, NaN where the pose is missing, "contact": row number of the moment of contact,
            "hand": "right" or "left"}
    watch  None, or {"t": (m,) seconds from contact, "gyro": (m, 3), "acc": (m, 3), "quat": (m, 4) or None}
    sound  None, or {"rate_hz": float, "samples": (k,) from 20 ms before the racket hit to 80 ms after,
            "hit_index": the sample at which the hit is}
"""

from __future__ import annotations

import io as _bytes_io
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from discovery.errors import DataError

N_JOINTS = 33
SOUND_BEFORE_S = 0.020
SOUND_AFTER_S = 0.080
WATCH_HALF_WINDOW_S = 0.5
Arrays = tuple[list[dict[str, Any]], list[dict[str, Any] | None], list[dict[str, Any] | None]]


@dataclass(frozen=True)
class Outcomes:
    """The ball columns of a day, row for row with the Day. NaN where a hit has no value. Gate only."""
    names: tuple[str, ...]
    values: np.ndarray  # (n, len(names))

    def column(self, name: str) -> np.ndarray:
        if name not in self.names:
            raise DataError(f"this day has no outcome called {name}; it has {', '.join(self.names)}")
        return self.values[:, self.names.index(name)]


@dataclass
class Day:
    """One session's usable drives, in the order they were played. No outcome is in here."""
    session: str
    label: str                      # MOCK for made-up data, PREDICTED for a real session. Never MEASURED.
    hit_ids: list[str]
    blocks: list[str]
    features: np.ndarray            # (n, 9), columns in model.data.FEATURES order
    feature_names: tuple[str, ...]
    arrays: Callable[[], Arrays] | Arrays = field(repr=False)   # the lists, or a recipe for them
    notes: list[str] = field(default_factory=list)
    latent: dict[str, Any] = field(default_factory=dict, repr=False)   # the simulator's hidden table, MOCK only
    _made: Arrays | None = field(default=None, repr=False)
    _payload: bytes | None = field(default=None, repr=False)

    @property
    def n(self) -> int:
        return len(self.hit_ids)

    def materialised(self) -> Arrays:
        """(swings, watch, sound) lists, built once when the day keeps them as a recipe (the simulator does)."""
        if self._made is None:
            made = self.arrays() if callable(self.arrays) else self.arrays
            if not (len(made[0]) == len(made[1]) == len(made[2]) == self.n):
                raise DataError("the day's swing, watch and sound lists do not have one entry per hit")
            self._made = made
        return self._made

    def payload(self) -> bytes:
        """The day's arrays packed for the sandbox child (kept in memory, never written to disk)."""
        if self._payload is None:
            self._payload = pack(*self.materialised())
        return self._payload


def _offsets(lengths: list[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def pack(swings: list[dict[str, Any]], watch: list[dict[str, Any] | None],
         sound: list[dict[str, Any] | None]) -> bytes:
    """All hits' arrays in one in-memory npz: a dozen long arrays plus where each hit starts and ends."""
    def cat(parts: list[np.ndarray], tail: tuple[int, ...]) -> np.ndarray:
        parts = [np.asarray(p, float).reshape((-1,) + tail) for p in parts]
        return np.concatenate(parts) if parts else np.zeros((0,) + tail)

    out: dict[str, np.ndarray] = {
        "sw_off": _offsets([len(s["times"]) for s in swings]),
        "sw_times": cat([s["times"] for s in swings], ()),
        "sw_joints": cat([s["joints"] for s in swings], (N_JOINTS, 3)),
        "sw_contact": np.array([int(s["contact"]) for s in swings], dtype=np.int64),
        "sw_left": np.array([str(s.get("hand", "right")) == "left" for s in swings], dtype=bool),
    }
    empty = np.zeros(0)
    out["w_off"] = _offsets([0 if w is None else len(w["t"]) for w in watch])
    out["w_t"] = cat([empty if w is None else w["t"] for w in watch], ())
    out["w_gyro"] = cat([np.zeros((0, 3)) if w is None else w["gyro"] for w in watch], (3,))
    out["w_acc"] = cat([np.zeros((0, 3)) if w is None else w["acc"] for w in watch], (3,))
    has_quat = [w is not None and w.get("quat") is not None for w in watch]
    out["w_has_quat"] = np.array(has_quat, dtype=bool)
    out["w_quat"] = cat([w["quat"] if q else np.full((0 if w is None else len(w["t"]), 4), np.nan)
                         for w, q in zip(watch, has_quat)], (4,))
    out["w_none"] = np.array([w is None for w in watch], dtype=bool)
    out["s_off"] = _offsets([0 if s is None else len(s["samples"]) for s in sound])
    out["s_samples"] = cat([empty if s is None else s["samples"] for s in sound], ())
    out["s_rate"] = np.array([0.0 if s is None else float(s["rate_hz"]) for s in sound])
    out["s_hit"] = np.array([0 if s is None else int(s["hit_index"]) for s in sound], dtype=np.int64)
    out["s_none"] = np.array([s is None for s in sound], dtype=bool)
    buffer = _bytes_io.BytesIO()
    np.savez(buffer, **out)
    return buffer.getvalue()
