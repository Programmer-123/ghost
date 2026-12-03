"""A height-slope lock. Unused since 3 Dec 2026: no lock reaches a prediction any more. Owner: aryan.

The RULES height model is ASSUMED: each degree the forearm rolls over at contact lowers the launch
0.3 degrees (coach/rules_fix.py ELEV_MODELS, -ROLL_CLOSES x FACE_PER_ROLL_DEG), and its range comes
from varying that slope by AIM_K_SPREAD either way. The coach keeps that through the data days and
the blind trials, whatever the data days' fit says (docs/showcase/CLAIMS.md, C2).

What this file was for. A rule fixed early on 3 Dec 2026 let the slope fitted on the data days
(scripts/physics_check.py) replace -0.3 at "Sunday's lock", when the fit's 80% interval excluded
-0.3. `physics_check.py --lock` was to write that verdict here, once:

    data/processed/baselines/<player>.height-slope.json      (git-ignored)

The rule was dropped later the same day, before any counted data. A lock could only be written on
Sun 6 Dec 2026, so the script never wrote one. The fit is reported only. Why:

- Noise in the watch's forearm roll pulls a slope fitted within blocks towards zero, by an amount
  this data can't measure. So "the interval excludes -0.3" could come from the watch alone.
- The slope within blocks is how launch and roll move together from one hit to the next. The coach
  predicts what a deliberate change in roll does, and that is a different question.
- A fitted slope would have reached the blind trials with no held-out test. Measured data replaces
  RULES only through the model gate (C4), which has one.

What is left, and why. `fitted()` is the one gate coach/rules_fix.py asks before it uses a lock,
and it now answers None for every lock. So a lock file on disk, whatever it says, changes no
prediction. Nothing writes one either: `--lock` is refused, and only the tests call `save()`.
The rest is left in place until after the showcase, because taking it out touches five files, and
that is the bigger risk before counted data:

- `HeightLock`, `load()`, `save()` and `lock_path()` still read and write the file's format.
- coach/tools.py (ToolContext) still calls `for_table()`, and the trial runner's preflight
  (coach/trial_run.py) still calls `load()`. So a lock file that can't be read still stops the
  coach, and a blind trial still refuses a lock file that names the trial's own session. Moving
  or deleting the stray file clears either. With no file, which is the normal case, nothing here
  does anything.
- `DEADLINE`, `LOCK_OPENS` and `DEADLINE_WORDS` are the dropped rule's times. Nothing acts on them:
  `to_json` still writes `DEADLINE` into a lock file, and that is all.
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
# The dropped rule's times, which nothing acts on now. Sunday's lock was Sun 6 Dec 2026 21:30 London time, the
# model gate's deadline in CLAIMS.md. London is on GMT in December, so that is 21:30 UTC. A lock was to be
# written on that Sunday, up to that minute.
LOCK_OPENS = datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc)
DEADLINE = datetime(2026, 12, 6, 21, 30, tzinfo=timezone.utc)
DEADLINE_WORDS = "Sun 6 Dec 2026, 21:30 London time"


class HeightLockError(ValueError):
    """The lock can't be written or read."""


@dataclass(frozen=True)
class HeightLock:
    """The verdict the dropped rule was to write at Sunday's lock. Unused: whatever `switched` says, the coach
    keeps the ASSUMED slope (see `fitted`). `sweep`, `basis` and `describe` are what a switched lock would have
    given a prediction, and nothing asks for them now."""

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
        # A lock file that can't be read is still an error, never "no lock", as it was under the dropped rule.
        # It could change no prediction now (see `fitted`); moving or deleting the file clears it.
        raise HeightLockError(f"{path} is not a height-slope lock this code can read: {exc}") from None
    if lock.player != player:
        raise HeightLockError(f"{path} is for {lock.player}, not {player}")
    return lock


def save(lock: HeightLock, baselines_dir: Path = BASELINES_DIR) -> Path:
    """Write the lock. Refuses when one exists. Only the tests call this now: `--lock` is gone."""
    path = lock_path(lock.player, baselines_dir)
    if path.exists():
        raise HeightLockError(f"{path} already holds a lock, and a lock is written once. It was not changed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as f:  # "x": never over a file made since the check above
        f.write(json.dumps(lock.to_json(), indent=1) + "\n")
    return path


def for_table(table: HitTable, baselines_dir: Path = BASELINES_DIR) -> HeightLock | None:
    """The lock file the coach still looks for with this hit table: the player's saved one, never for the MOCK
    table. Whatever it holds changes no prediction (see `fitted`)."""
    if table.mock:
        return None
    return load(table.player, baselines_dir)


def fitted(lock: HeightLock | None, column: str) -> HeightLock | None:
    """None, for every lock and every column: the ASSUMED model stands (docs/showcase/CLAIMS.md, C2).

    This is the one gate coach/rules_fix.py asks before it uses a lock's slope, range or wording. Since
    3 Dec 2026 the fitted slope is reported only, so no lock passes: not one that says it switched, and not
    one read from a file left on disk. (Before, a lock that switched passed for `COLUMN`.)"""
    return None


__all__ = [
    "COLUMN", "DEADLINE", "DEADLINE_WORDS", "HeightLock", "HeightLockError", "LOCK_OPENS", "fitted", "for_table",
    "load", "lock_path", "save",
]
