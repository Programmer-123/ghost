"""The RULES height model's slope, locked once at Sunday's lock (the switch rule). Owner: aryan.

The hackathon's height model is ASSUMED: each degree the forearm rolls over at contact lowers the
launch 0.3 degrees (coach/rules_fix.py ELEV_MODELS, -ROLL_CLOSES x FACE_PER_ROLL_DEG), and its range
comes from varying that slope by AIM_K_SPREAD either way. The data days measure both numbers on
every drive, so scripts/physics_check.py fits the slope (coach/physics_check.py).

The switch rule, fixed on 3 Dec 2026 before any counted data (docs/showcase/CLAIMS.md, C2):

- At Sunday's lock (Sun 6 Dec 21:30 London, the model gate's deadline), the RULES height model
  switches only if the fitted slope's whole 80% interval is steeper than -0.3 (both ends below it).
  It then uses the fitted slope: its central value, with the slope's own interval as the range in
  place of AIM_K_SPREAD.
- Otherwise it keeps -0.3: when the interval includes -0.3, and when the fit is shallower than -0.3
  (down to zero or the other sign). Noise in the watch's roll can only pull a fitted slope towards
  zero, so a shallower fit can't be told apart from that noise.
- The slope comes from the data days only, never trial data.
- No lock by then, or too little data to report a slope, also keeps -0.3.

`python ../scripts/physics_check.py <data sessions> --lock` writes the verdict here, once:

    data/processed/baselines/<player>.height-slope.json      (git-ignored)

It sits next to the frozen baseline (coach/baseline.py) and not inside it, for three reasons. The
baseline is rebuilt with `python -m coach.baseline`, and a rebuild must not drop or change the
slope. Writing the lock must not touch the file the trials are measured against. And with no lock
file nothing about the baseline, or any prediction, changes at all.

A lock is written once and never overwritten. It records a verdict either way (`switched` true or
false), so the decision can't be made again later with other data. The MOCK table never gets a
lock: its numbers are made up, and its demo keeps the ASSUMED model.

    load(player)        the saved lock, or None
    for_table(table)    the lock the coach uses with this hit table (None for MOCK, or with no lock)
    save(lock)          write it; refuses a second lock and anything MOCK
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from coach.baseline import BASELINES_DIR, BaselineError, path_for
from coach.hits import HitTable

FORMAT = 1
SUFFIX = ".height-slope.json"
COLUMN = "forearm_roll_deg"  # the one column the height model reads
# Sunday's lock: Sun 6 Dec 2026 21:30 London time, the model gate's deadline in CLAIMS.md. London is on GMT
# in December, so that is 21:30 UTC. A lock is written on that Sunday, up to that minute.
LOCK_OPENS = datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)
DEADLINE = datetime(2026, 12, 6, 21, 30, tzinfo=timezone.utc)
DEADLINE_WORDS = "Sun 6 Dec 2026, 21:30 London time"


class HeightLockError(ValueError):
    """The lock can't be written or read."""


@dataclass(frozen=True)
class HeightLock:
    """The verdict written at Sunday's lock. `switched` False keeps the ASSUMED slope."""

    player: str
    sessions: tuple[str, ...]  # the data sessions the slope was fitted on
    locked_at: str  # ISO time
    switched: bool
    why: str  # the verdict in words
    assumed_slope: float  # the ASSUMED degrees of launch per degree of roll it was compared with
    slope: float | None = None  # FITTED degrees of launch per degree of roll (+ = higher), None when not reported
    interval80: tuple[float, float] | None = None  # the block bootstrap's 80% interval of the slope
    hits: int = 0
    blocks: int = 0
    draws: int = 0
    seed: int = 0
    code_sha12: str | None = None

    def __post_init__(self) -> None:
        if self.switched and (self.slope is None or self.interval80 is None):
            raise HeightLockError("a lock that switched needs the fitted slope and its interval")
        if self.interval80 is not None and not self.interval80[0] <= self.interval80[1]:
            raise HeightLockError("the interval's low end must not be above its high end")

    def sweep(self) -> tuple[float, float, float]:
        """(low, middle, high) slope for the range of a prediction: the interval's end nearer zero, the
        fitted slope, and the end further from zero, as the ASSUMED sweep runs from the weaker slope to the
        stronger one."""
        if not self.switched:
            raise HeightLockError("this lock kept the ASSUMED slope, so it has no fitted sweep")
        lo, hi = sorted(self.interval80, key=abs)
        return float(lo), float(self.slope), float(hi)

    def basis(self) -> str:
        """What a prediction made with the fitted slope says it rests on. No word here may name a trial's
        condition (coach/tools.py CONDITION_WORDS): in a blind trial such a tool result is withheld."""
        way = "lowers" if self.slope < 0 else "raises"
        lo, hi = self.interval80
        return (f"FITTED face model: each degree the forearm rolls over at contact {way} the launch "
                f"{abs(self.slope):g} degrees, the slope within blocks over {self.hits} drives in {self.blocks} blocks "
                f"of the player's data days (80% interval {lo:g} to {hi:g} degrees of launch per degree of roll, "
                f"+ = higher). It replaced the ASSUMED {abs(self.assumed_slope):g} degrees at the lock; only the "
                f"change in roll is used")

    def describe(self) -> str:
        when = self.locked_at[:16].replace("T", " ")
        if self.switched:
            return (f"locked {when} UTC: FITTED slope {self.slope:g} (80% interval {self.interval80[0]:g} to "
                    f"{self.interval80[1]:g}) over {self.hits} drives in {self.blocks} blocks")
        return f"locked {when} UTC: kept the ASSUMED slope {self.assumed_slope:g} ({self.why})"

    # ---- files ------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT, "player": self.player, "sessions": list(self.sessions), "locked_at": self.locked_at,
            "deadline": DEADLINE.isoformat(timespec="seconds"), "switched": self.switched, "why": self.why,
            "assumed_slope": self.assumed_slope, "slope": self.slope,
            "interval80": None if self.interval80 is None else list(self.interval80),
            "hits": self.hits, "blocks": self.blocks, "draws": self.draws, "seed": self.seed,
            "code_sha12": self.code_sha12,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "HeightLock":
        if d.get("format") != FORMAT:
            raise HeightLockError(f"lock format {d.get('format')!r} is not {FORMAT}")
        if not isinstance(d["switched"], bool):
            raise HeightLockError("switched must be true or false")
        iv = d.get("interval80")
        return cls(
            player=str(d["player"]), sessions=tuple(str(s) for s in d["sessions"]), locked_at=str(d["locked_at"]),
            switched=d["switched"], why=str(d.get("why") or ""), assumed_slope=float(d["assumed_slope"]),
            slope=None if d.get("slope") is None else float(d["slope"]),
            interval80=None if iv is None else (float(iv[0]), float(iv[1])),
            hits=int(d.get("hits") or 0), blocks=int(d.get("blocks") or 0), draws=int(d.get("draws") or 0),
            seed=int(d.get("seed") or 0), code_sha12=None if d.get("code_sha12") is None else str(d["code_sha12"]),
        )


def lock_path(player: str, baselines_dir: Path = BASELINES_DIR) -> Path:
    """<baselines>/<player>.height-slope.json. A player id has no dot, so it never collides with a baseline."""
    try:
        return path_for(player, baselines_dir).with_suffix(SUFFIX)
    except BaselineError as exc:
        raise HeightLockError(str(exc)) from None


def load(player: str, baselines_dir: Path = BASELINES_DIR) -> HeightLock | None:
    path = lock_path(player, baselines_dir)
    if not path.is_file():
        return None
    try:
        lock = HeightLock.from_json(json.loads(path.read_text(encoding="utf-8")))
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        # A lock that can't be read is never silently treated as "no lock": that would change predictions.
        raise HeightLockError(f"{path} is not a height-slope lock this code can read: {exc}") from None
    if lock.player != player:
        raise HeightLockError(f"{path} is for {lock.player}, not {player}")
    return lock


def save(lock: HeightLock, baselines_dir: Path = BASELINES_DIR) -> Path:
    """Write the lock. Refuses when one exists: the verdict is made once."""
    path = lock_path(lock.player, baselines_dir)
    if path.exists():
        raise HeightLockError(f"{path} already holds a lock, and a lock is written once. It was not changed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:  # "x": never over a file made since the check above
        f.write(json.dumps(lock.to_json(), indent=1) + "\n")
    return path


def for_table(table: HitTable, baselines_dir: Path = BASELINES_DIR) -> HeightLock | None:
    """The lock the coach uses with this hit table: the player's saved one, never for the MOCK table."""
    if table.mock:
        return None
    return load(table.player, baselines_dir)


def fitted(lock: HeightLock | None, column: str) -> HeightLock | None:
    """The lock when it switched the model for this column, else None: the ASSUMED model stands."""
    return lock if (lock is not None and lock.switched and column == COLUMN) else None


__all__ = [
    "COLUMN", "DEADLINE", "DEADLINE_WORDS", "HeightLock", "HeightLockError", "LOCK_OPENS", "fitted", "for_table",
    "load", "lock_path", "save",
]
