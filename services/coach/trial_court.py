"""The make-believe court for a blind-trial dry run (scripts/blind_trial.py --dry-run). Owner: aryan.

On trial day the balls reach the hit table through the phone and measure.build. At home there is no
court, so a dry run plays the player's part: when the routine says "hit 5 balls", the court adds 5 rows
to the dry run's own hit table, the way measure.build would. Nothing here is a measurement, and nothing
here ever writes outside the dry run's folder (data/processed/trials-dryrun/<session>/).

Two courts:

- SyntheticCourt: made-up hits from a simple made-up player (labelled SYNTHETIC). The player's ball
  follows the RULES coach's own aim and height models, at 80% of their ASSUMED strength, with noise, so
  every step runs: the coach finds a fix, logs it, and the retest measures a change. On the retest the
  made-up player keeps the trial's condition and makes a share of the cue's change (sometimes none), as
  CLAIMS.md asks of the real player. Its numbers say nothing about the real coach: a coach scores well
  on it because it was made to match the coach's own models.
- RecordedCourt: rows from recorded hit tables (aryan's old sessions, for example). Their timing and
  measuring gaps are real, but those sessions had no wall point, so the coach declines and the retest
  can't be scored. It rehearses the routine, not the coach.

Both build the frozen baseline the blind trial needs from a made-up training session (two Normal
blocks and one block of each condition), saved in the dry run's own baselines folder.

The court plays the player, so it reads the secret order: the player is the one person who knows the
condition. The coach never gets anything from this module.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.geometry import ASSUMED
from coach import trial_log
from coach.baseline import build as build_baseline
from coach.baseline import save as save_baseline
from coach.hit_table import DEFAULT_PLAYER_ID, HIT_TABLE_COLUMNS
from coach.hits import HitTable, HitTableError, finite, read_parquet
from coach.rules_fix import (
    AIM_MODELS, ELEV_MODELS, FIX_COLUMNS, FixError, contact_point, fly_to_front_wall, side_of,
)
from coach.tools import CONDITION_WORDS, PREDICTIONS_FILE
from coach.trial_design import BASELINE_BALLS, CONDITIONS, RETEST_BALLS
from measure.build import write_table

SYNTHETIC = "SYNTHETIC"
TRAINING_SUFFIX = "train"  # the made-up training session: <dry-run session prefix>-train

# The made-up player's usual swing: mean and spread of each column on a Normal ball.
NORMAL_MEAN: dict[str, float] = {
    "elbow_deg": 146.0, "shoulder_turn_deg": 24.0, "stance_deg": 32.0, "hand_vs_front_foot_m": 0.20,
    "hand_speed_mps": 10.0, "contact_height_m": 0.60, "forearm_roll_deg": 135.0, "roll_rate_dps": 1500.0,
    "heading_change_deg": 100.0, "speed_launch_mps": 40.0,
}
NORMAL_SD: dict[str, float] = {
    "elbow_deg": 4.0, "shoulder_turn_deg": 1.0, "stance_deg": 3.0, "hand_vs_front_foot_m": 0.015,
    "hand_speed_mps": 0.6, "contact_height_m": 0.03, "forearm_roll_deg": 2.5, "roll_rate_dps": 150.0,
    "heading_change_deg": 8.0, "speed_launch_mps": 2.0,
}
# What each condition does to the made-up swing.
CONDITION_SHIFT: dict[str, dict[str, float]] = {
    "late": {"hand_vs_front_foot_m": -0.15},
    "early": {"hand_vs_front_foot_m": +0.15},
    "open": {"forearm_roll_deg": -20.0},
    "closed": {"forearm_roll_deg": +20.0},
    "normal": {},
}
TRUE_SHARE = 0.8  # the made-up ball follows 80% of the RULES models' ASSUMED k
AIM_NOISE_DEG = 0.5
ELEV_NOISE_DEG = 0.3
AIM_BIAS_DEG = 0.6  # the made-up player's usual swing lands a little off the target
COMPLY_NEVER = 0.15  # share of retests where the made-up player doesn't make the cue's change at all
COMPLY_RANGE = (0.3, 1.0)  # otherwise the share of the change they make
assert set(CONDITION_SHIFT) == set(CONDITIONS)
TRAINING_BLOCKS: tuple[tuple[str, str, int], ...] = (
    ("normal", "normal", 16), ("normal-2", "normal", 16),
    ("late", "late", 10), ("early", "early", 10), ("open", "open", 10), ("closed", "closed", 10),
)
SECONDS_BETWEEN_BALLS = 9.0


class CourtError(RuntimeError):
    """The dry-run court can't play."""


def _blank_row() -> dict[str, Any]:
    return {c: None for c in HIT_TABLE_COLUMNS} | {"flags": None}


def table_path(sessions_dir: Path, session: str) -> Path:
    return sessions_dir / session / "hits.parquet"


def read_rows(sessions_dir: Path, session: str) -> list[dict[str, Any]]:
    path = table_path(sessions_dir, session)
    if not path.is_file():
        return []
    return read_parquet(path)


@dataclass
class Player:
    """The made-up player's swing and ball (SyntheticCourt)."""

    rng: random.Random
    geometry: Any = ASSUMED

    def __post_init__(self) -> None:
        self._table = HitTable(session="dryrun", rows=[], source="dryrun", mock=False, geometry=self.geometry,
                               geometry_label="ASSUMED")
        p0 = self.geometry.contact.astype(float)
        t = self.geometry.target
        self.az_target = math.degrees(math.atan2(t[0] - p0[0], p0[2]))
        speed = NORMAL_MEAN["speed_launch_mps"]
        elev = 5.0
        for _ in range(6):  # Newton steps on the flight, as rules_fix's height rule does
            y0 = fly_to_front_wall(p0, speed, elev, self.az_target)[1]
            slope = fly_to_front_wall(p0, speed, elev + 1.0, self.az_target)[1] - y0
            elev -= (y0 - t[1]) / slope
        self.elev_target = elev

    def swing(self, condition: str, change: dict[str, float] | None = None) -> dict[str, float]:
        """One ball's body numbers and launch: the usual swing, the condition's shift, and a cue's change."""
        s = {c: self.rng.gauss(NORMAL_MEAN[c], NORMAL_SD[c]) for c in NORMAL_MEAN}
        for c, d in {**CONDITION_SHIFT[condition]}.items():
            s[c] += d
        for c, d in (change or {}).items():
            s[c] = s.get(c, NORMAL_MEAN.get(c, 0.0)) + d
        side = side_of(self._table)
        aim = sum(k * (s[c] - NORMAL_MEAN[c]) for c, (k, _) in AIM_MODELS.items() if c in s)
        elev = sum(k * (s[c] - NORMAL_MEAN[c]) for c, (k, _) in ELEV_MODELS.items() if c in s)
        s["launch_dir_deg"] = self.az_target + AIM_BIAS_DEG + side * TRUE_SHARE * aim + self.rng.gauss(0, AIM_NOISE_DEG)
        s["launch_elev_deg"] = self.elev_target + TRUE_SHARE * elev + self.rng.gauss(0, ELEV_NOISE_DEG)
        return s

    def row(self, swing: dict[str, float]) -> dict[str, Any]:
        """A hit-table row for one swing: the ball flown to the front wall from the contact point."""
        r = _blank_row()
        cx = self.geometry.forehand_x(float(self.geometry.contact[0])) + self.rng.gauss(0, 0.05)
        cz = float(self.geometry.contact[2]) + self.rng.gauss(0, 0.08)
        r.update({k: round(v, 3) for k, v in swing.items()})
        r.update({"contact_x_m": round(cx, 3), "contact_z_m": round(cz, 3)})
        p0 = contact_point(self._table, r)
        try:
            wall = fly_to_front_wall(p0, swing["speed_launch_mps"], swing["launch_elev_deg"], swing["launch_dir_deg"])
        except FixError:
            wall = None
        if wall is not None and wall[1] > 0:
            t = self.geometry.target
            r["wall_x_m"] = round(self.geometry.forehand_x(float(wall[0])), 3)
            r["wall_y_m"] = round(float(wall[1]), 3)
            r["wall_unc_m"] = 0.04
            r["miss_m"] = round(math.hypot(float(wall[0]) - t[0], float(wall[1]) - t[1]), 3)
            flight = float(np.linalg.norm(wall - p0)) / (0.93 * swing["speed_launch_mps"])
            r["flight_time_s"] = round(flight, 4)
            r["speed_wall_mps"] = round(0.86 * swing["speed_launch_mps"], 2)
            r["src_wall_time"] = r["src_wall_point"] = "auto"
        else:
            r["src_wall_time"] = r["src_wall_point"] = "failed"
        r["speed_launch_unc_mps"] = 1.2
        r["sync_unc_ms"] = 2.0
        r["peak_rot_dps"] = round(swing["roll_rate_dps"] * 1.3, 0)
        r["src_contact"] = "auto"
        r["side_wall_first"] = False
        r["clean"] = r["miss_m"] is not None
        r["flags"] = "synthetic dry run"
        return r


@dataclass
class Court:
    """What both dry-run courts share: the dry run's hit table and its numbering."""

    session: str
    sessions_dir: Path
    order: dict[str, str]
    trials_dir: Path
    seed: int = 9
    player_id: str = DEFAULT_PLAYER_ID
    label: str = SYNTHETIC
    pace_s: float = 0.0  # seconds each ball takes to hit and measure (0: at once)
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    # ---- what the routine calls ------------------------------------------------------------------

    def hit(self, trial: str, phase: str, n: int | None = None) -> list[str]:
        """The player hits n balls for one trial's phase ("baseline" or "retest"); returns the new hit ids.
        The rows go into the dry run's hit table at once, as if measured straight away."""
        if trial not in self.order:
            raise CourtError(f"{trial} is not in the order")
        n = n if n is not None else (BASELINE_BALLS if phase == "baseline" else RETEST_BALLS)
        rows = read_rows(self.sessions_dir, self.session)
        # A fresh generator per call, seeded by where the session is: a restarted dry run plays the same balls.
        self.rng = random.Random(f"{self.seed}-{trial}-{phase}-{len(rows)}")
        change = self.cue_change(trial) if phase == "retest" else None  # one share of the cue per retest
        new = [self._ball(trial, change) for _ in range(n)]
        t0 = max((finite(r.get("t_contact_s")) or 0.0 for r in rows), default=0.0)
        for i, r in enumerate(new, start=1):
            no = len(rows) + i
            r.update({"hit_id": f"{self.session}-{no:03d}", "session": self.session, "player_id": self.player_id,
                      "block": trial, "hit_no": no, "event": "drive", "feed": "tap", "cam_spot": "A",
                      "clip": f"DRYRUN_{trial}_{phase}.mov", "t_contact_s": round(t0 + SECONDS_BETWEEN_BALLS * i, 3)})
            if finite(r.get("flight_time_s")) is not None:
                r["t_wall_s"] = round(r["t_contact_s"] + r["flight_time_s"], 4)
        if self.pace_s > 0:
            time.sleep(self.pace_s * n)
        write_table(rows + new, table_path(self.sessions_dir, self.session))
        return [r["hit_id"] for r in new]

    def _ball(self, trial: str, change: dict[str, float] | None) -> dict[str, Any]:
        raise NotImplementedError

    def cue_change(self, trial: str) -> dict[str, float]:
        """The change the player makes on the retest: a share of the logged fix's change, from the trial's
        first prediction line (what the player was cued), or nothing after a decline."""
        decision = trial_log.decided(self.trials_dir / PREDICTIONS_FILE, self.session, trial)
        if decision is None or decision.get("kind") != "prediction":
            return {}
        column, sign = FIX_COLUMNS.get(str(decision.get("fix")), (None, 0.0))
        if column is None:
            return {}
        share = 0.0 if self.rng.random() < COMPLY_NEVER else self.rng.uniform(*COMPLY_RANGE)
        return {column: sign * float(decision.get("size") or 0.0) * share}


@dataclass
class SyntheticCourt(Court):
    """Made-up balls from a made-up player (see the module docstring)."""

    player: Player = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.player = Player(self.rng)

    def _ball(self, trial: str, change: dict[str, float] | None) -> dict[str, Any]:
        self.player.rng = self.rng
        return self.player.row(self.player.swing(self.order[trial], change))


@dataclass
class RecordedCourt(Court):
    """Rows from recorded hit tables, relabelled into the trial's block (see the module docstring)."""

    sources: tuple[Path, ...] = ()
    label: str = "RECORDED (old sessions)"
    pool: list[dict[str, Any]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        for p in self.sources:
            try:
                self.pool.extend(r for r in read_parquet(Path(p)) if r.get("event", "drive") == "drive")
            except (OSError, HitTableError) as exc:
                raise CourtError(f"can't read the recorded hit table {p}: {exc}") from None
        if not self.pool:
            raise CourtError("the recorded hit tables hold no drives")

    def _ball(self, trial: str, change: dict[str, float] | None) -> dict[str, Any]:
        src = self.rng.choice(self.pool)  # recorded balls can't take a cue
        r = _blank_row()
        for c in r:
            v = src.get(c)
            # no recorded text may name a condition: the blind check would (rightly) refuse the table
            r[c] = CONDITION_WORDS.sub("-", v) if isinstance(v, str) else v
        return r


def make_training(session: str, sessions_dir: Path, baselines_dir: Path, seed: int = 5,
                  player_id: str = DEFAULT_PLAYER_ID) -> Path:
    """The made-up training session (one Normal swing and each condition) and the frozen baseline built
    from it, saved in the dry run's own folders. Returns the baseline's path."""
    player = Player(random.Random(seed))
    rows: list[dict[str, Any]] = []
    for block, condition, n in TRAINING_BLOCKS:
        for _ in range(n):
            r = player.row(player.swing(condition))
            no = len(rows) + 1
            r.update({"hit_id": f"{session}-{no:03d}", "session": session, "player_id": player_id, "block": block,
                      "hit_no": no, "event": "drive", "feed": "tap", "cam_spot": "A",
                      "clip": f"DRYRUN_{block}.mov", "t_contact_s": round(SECONDS_BETWEEN_BALLS * no, 3)})
            rows.append(r)
    write_table(rows, table_path(sessions_dir, session))
    baseline = build_baseline(rows, player=player_id, sessions=[session], mock=False)
    return save_baseline(baseline, baselines_dir)


def training_session_name(session: str) -> str:
    return f"{session.rsplit('-trial', 1)[0]}-{TRAINING_SUFFIX}"


__all__ = [
    "CONDITION_SHIFT", "Court", "CourtError", "Player", "RecordedCourt", "SYNTHETIC", "SyntheticCourt",
    "make_training", "read_rows", "table_path", "training_session_name",
]
