"""The player's frozen baseline: what trial day is measured against (audit M8, H5, M7). Owner: aryan.

Built once from the training sessions (Saturday's and Sunday's blocks), with the model, and saved
to data/processed/baselines/<player>.json (git-ignored). Trial day never measures the player
against itself, because a trial session holds the injected faults.

- Own range (M8): the 10th to 90th percentile of each column over the training sessions' clean
  drives. A fix may not push a column outside it.
- Normal: the median and spread of each body column over the Normal block(s). A trial's baseline
  balls far from them show what changed, which is what the blind trial asks the coach to name.
- Miss spread (H5): how far one ball's miss strays from its own block's mean, pooled over every
  training block. The trials keep the fault through the retest, so the scatter inside a block is
  the noise that matters, and faulted blocks scatter more than Normal. Two 5-ball means differ by
  sqrt(1/5 + 1/5) = 0.63 times this spread from noise alone, so a PREDICTED gain whose low end is
  under twice that can't be seen in a 5-ball retest, and the coach declines.
- Usual miss (audit C2): the mean miss over the Normal block(s). The blind trial's naive guess is
  "the miss returns to the usual swing's average", and its error is the bar C1's prediction error
  must beat (coach/trial_score.py).
- Near swings (M7): a one-column fix can make a body position the player never played, because
  each block moves several columns at once. A changed swing is offered only when at least NEAR_K
  training drives lie within NEAR_RADIUS of it, the distance inside which 95% of training drives
  have their own NEAR_K nearest drives (each column scaled by its spread, root mean square over
  the columns both swings have).
- A feature a session left out on purpose (coach/hit_table.py LEFT_OUT: hand speed in a 4K60 session) is
  left out of the near columns when any training drive left it out, so the near radius is measured on the
  features every training drive has; and a group of hits' median swing leaves it out when any of the hits
  did (median_swing). A swing is still compared on the columns both swings have, so a 60 fps swing is never
  compared on hand speed, and nothing is filled in.

The MOCK table builds its baseline from its own rows, labelled MOCK. A real table with no saved
baseline has none: the tools say so, take the own range from today's session, and use the
ASSUMED 30 cm miss spread, a placeholder until a Normal block measures it.

Build and save it from services/ once the training sessions are measured:
    python -m coach.baseline --player player1 2026-12-05-sat 2026-12-06-sun
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from coach.hit_table import BODY, FEATURE_COLUMNS, WATCH
from coach.hits import OWN_RANGE_MIN_HITS, OWN_RANGE_PCT, REPO_ROOT, HitTable, features_left_out, finite, load_table
from coach.hits import percentile

BASELINES_DIR = REPO_ROOT / "data" / "processed" / "baselines"
FORMAT = 1

ASSUMED_MISS_SD_M = 0.30  # the audit's guess at one ball's miss spread, until a Normal block measures it
MIN_BLOCK_HITS = 3  # a block needs this many clean drives with a miss to count towards the miss spread
MIN_NORMAL_HITS = 6  # Normal-block drives needed for a column's median and spread
DETECT_SE = 2.0  # a gain must beat this many standard errors of the 5-ball difference
Z80 = 1.2816  # half-width of a two-sided 80% normal range, in standard errors
DEVIATION_Z = 2.0  # a column this many Normal spreads from its Normal median has changed
NEAR_K = 6  # the own-swing ghost's "fewer than 6 near swings" rule
NEAR_PCT = 95.0
NEAR_MIN_COLUMNS = 3  # two swings are compared only on at least this many shared columns

# Columns the own range and the Normal stats are kept for: the body and watch numbers at contact.
RANGE_COLUMNS: tuple[str, ...] = tuple(dict.fromkeys(BODY + WATCH + FEATURE_COLUMNS))


class BaselineError(ValueError):
    """The baseline can't be built or read."""


def is_normal_block(block: Any) -> bool:
    """True for the training days' Normal blocks ("normal", "Normal", "normal-2")."""
    return isinstance(block, str) and block.strip().lower().startswith("normal")


def is_training_drive(row: dict[str, Any]) -> bool:
    """A clean racket hit on a real ball (shadow swings and unclean hits never count)."""
    return row.get("clean") is True and row.get("event", "drive") == "drive"


@dataclass(frozen=True)
class Baseline:
    player: str
    sessions: tuple[str, ...]
    mock: bool
    built: str  # ISO time
    drives: int
    own_ranges: dict[str, tuple[float, float]]  # column -> (p10, p90)
    normal: dict[str, dict[str, float]]  # column -> {"median", "sd", "hits"}
    miss_sd_m: float | None  # pooled within-block spread of one ball's miss
    miss_blocks: int
    normal_miss_sd_m: float | None  # the same over the Normal block(s) only, for comparison
    near_columns: tuple[str, ...] = ()
    near_scale: dict[str, float] = field(default_factory=dict)  # column -> spread used to scale it
    near_radius: float | None = None
    near_vectors: tuple[tuple[float | None, ...], ...] = ()  # each training drive's near_columns values
    normal_miss_m: float | None = None  # mean miss over the Normal block(s): the blind trial's naive guess

    @property
    def label(self) -> str:
        return "MOCK" if self.mock else "MEASURED"

    def own_range(self, column: str) -> tuple[float, float] | None:
        r = self.own_ranges.get(column)
        return None if r is None else (float(r[0]), float(r[1]))

    def describe(self) -> str:
        if self.mock:
            return "built from the MOCK table itself"
        return f"frozen from {', '.join(self.sessions)} ({self.drives} clean drives), built {self.built[:10]}"

    # ---- M7: near swings ----------------------------------------------------------------

    def _distance(self, a: tuple[float | None, ...], b: tuple[float | None, ...]) -> float | None:
        terms = [((x - y) / self.near_scale[c]) ** 2 for c, x, y in zip(self.near_columns, a, b)
                 if x is not None and y is not None]
        if len(terms) < NEAR_MIN_COLUMNS:
            return None
        return math.sqrt(sum(terms) / len(terms))

    def vector(self, values: dict[str, Any]) -> tuple[float | None, ...]:
        return tuple(finite(values.get(c)) for c in self.near_columns)

    def near_count(self, values: dict[str, Any]) -> int | None:
        """How many training drives lie within near_radius of this swing, or None when it can't be told."""
        if self.near_radius is None:
            return None
        v = self.vector(values)
        if sum(x is not None for x in v) < NEAR_MIN_COLUMNS:
            return None
        return sum(1 for w in self.near_vectors if (d := self._distance(v, w)) is not None and d <= self.near_radius)

    # ---- files ------------------------------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["format"] = FORMAT
        d["own_ranges"] = {k: list(v) for k, v in self.own_ranges.items()}
        d["sessions"] = list(self.sessions)
        d["near_columns"] = list(self.near_columns)
        d["near_vectors"] = [list(v) for v in self.near_vectors]
        return d

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Baseline":
        if d.get("format") != FORMAT:
            raise BaselineError(f"baseline format {d.get('format')!r} is not {FORMAT}; build it again")
        return cls(
            player=str(d["player"]), sessions=tuple(d["sessions"]), mock=bool(d["mock"]), built=str(d["built"]),
            drives=int(d["drives"]), own_ranges={k: (float(v[0]), float(v[1])) for k, v in d["own_ranges"].items()},
            normal={k: {kk: float(vv) for kk, vv in v.items()} for k, v in d["normal"].items()},
            miss_sd_m=d["miss_sd_m"], miss_blocks=int(d["miss_blocks"]), normal_miss_sd_m=d["normal_miss_sd_m"],
            near_columns=tuple(d.get("near_columns", ())), near_scale={k: float(v) for k, v in d.get("near_scale", {}).items()},
            near_radius=d.get("near_radius"),
            near_vectors=tuple(tuple(None if x is None else float(x) for x in v) for v in d.get("near_vectors", ())),
            normal_miss_m=None if d.get("normal_miss_m") is None else float(d["normal_miss_m"]),
        )


def _values(rows: Iterable[dict[str, Any]], column: str) -> list[float]:
    return [v for v in (finite(r.get(column)) for r in rows) if v is not None]


def pooled_within_block_sd(rows: list[dict[str, Any]], column: str = "miss_m") -> tuple[float | None, int]:
    """(spread of one value about its own block's mean, pooled over blocks; blocks used). A block is
    one (session, block) pair with at least MIN_BLOCK_HITS values."""
    blocks: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        v = finite(r.get(column))
        if v is not None:
            blocks.setdefault((str(r.get("session")), str(r.get("block"))), []).append(v)
    ss = dof = used = 0
    for vals in blocks.values():
        if len(vals) >= MIN_BLOCK_HITS:
            m = statistics.fmean(vals)
            ss += sum((v - m) ** 2 for v in vals)
            dof += len(vals) - 1
            used += 1
    return (math.sqrt(ss / dof) if dof > 0 else None), used


def _near(columns: tuple[str, ...], rows: list[dict[str, Any]]) -> tuple[tuple[str, ...], dict[str, float],
                                                                         float | None, tuple]:
    scale = {}
    for c in columns:
        vals = _values(rows, c)
        if len(vals) >= 2 and statistics.stdev(vals) > 0:
            scale[c] = statistics.stdev(vals)
    cols = tuple(c for c in columns if c in scale)
    vectors = tuple(tuple(finite(r.get(c)) for c in cols) for r in rows)
    probe = Baseline(player="", sessions=(), mock=False, built="", drives=0, own_ranges={}, normal={},
                     miss_sd_m=None, miss_blocks=0, normal_miss_sd_m=None, near_columns=cols, near_scale=scale)
    kth = []
    for i, v in enumerate(vectors):
        ds = sorted(d for j, w in enumerate(vectors) if j != i and (d := probe._distance(v, w)) is not None)
        if len(ds) >= NEAR_K:
            kth.append(ds[NEAR_K - 1])
    radius = percentile(sorted(kth), NEAR_PCT) if len(kth) > NEAR_K else None
    return cols, scale, radius, vectors


def build(rows: list[dict[str, Any]], *, player: str, sessions: Iterable[str], mock: bool,
          clock: Callable[[], datetime] | None = None) -> Baseline:
    """The baseline from the training sessions' rows (one player's; non-drives and unclean hits are skipped)."""
    drives = [r for r in rows if is_training_drive(r)]
    if not drives:
        raise BaselineError("no clean drives to build a baseline from")
    own = {}
    for c in RANGE_COLUMNS:
        vals = sorted(_values(drives, c))
        if len(vals) >= OWN_RANGE_MIN_HITS:
            own[c] = (percentile(vals, OWN_RANGE_PCT[0]), percentile(vals, OWN_RANGE_PCT[1]))
    normal_rows = [r for r in drives if is_normal_block(r.get("block"))]
    normal = {}
    for c in RANGE_COLUMNS:
        vals = _values(normal_rows, c)
        if len(vals) >= MIN_NORMAL_HITS and statistics.stdev(vals) > 0:
            normal[c] = {"median": statistics.median(vals), "sd": statistics.stdev(vals), "hits": float(len(vals))}
    miss_sd, blocks = pooled_within_block_sd(drives)
    normal_miss_sd, _ = pooled_within_block_sd(normal_rows)
    normal_misses = _values(normal_rows, "miss_m")
    normal_miss = statistics.mean(normal_misses) if len(normal_misses) >= MIN_NORMAL_HITS else None
    gone = features_left_out(drives, FEATURE_COLUMNS)  # hand speed when a training session was 4K60
    cols, scale, radius, vectors = _near(tuple(c for c in FEATURE_COLUMNS if c not in gone), drives)
    now = (clock or (lambda: datetime.now(timezone.utc)))()
    return Baseline(player=player, sessions=tuple(sessions), mock=mock, built=now.isoformat(timespec="seconds"),
                    drives=len(drives), own_ranges=own, normal=normal, miss_sd_m=miss_sd, miss_blocks=blocks,
                    normal_miss_sd_m=normal_miss_sd, near_columns=cols, near_scale=scale, near_radius=radius,
                    near_vectors=vectors, normal_miss_m=normal_miss)


def path_for(player: str, baselines_dir: Path = BASELINES_DIR) -> Path:
    if not player or not all(ch.isalnum() or ch in "-_" for ch in player):
        raise BaselineError(f"player id {player!r} must be a short id of letters, digits, - or _")
    return baselines_dir / f"{player}.json"


def save(baseline: Baseline, baselines_dir: Path = BASELINES_DIR) -> Path:
    if baseline.mock:
        raise BaselineError("a MOCK baseline is never saved: it is built from the MOCK table each time")
    path = path_for(baseline.player, baselines_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline.to_json(), indent=1) + "\n", encoding="utf-8")
    return path


def load(player: str, baselines_dir: Path = BASELINES_DIR) -> Baseline | None:
    path = path_for(player, baselines_dir)
    if not path.is_file():
        return None
    try:
        return Baseline.from_json(json.loads(path.read_text(encoding="utf-8")))
    except (KeyError, TypeError, ValueError) as exc:
        raise BaselineError(f"{path} is not a baseline this code can read: {exc}") from None


def for_table(table: HitTable, baselines_dir: Path = BASELINES_DIR) -> Baseline | None:
    """The baseline the tools use with this table: the MOCK table's own, or the player's saved one."""
    if table.mock:
        return build(table.rows, player=table.player, sessions=(table.session,), mock=True,
                     clock=lambda: datetime(2026, 12, 5, tzinfo=timezone.utc))
    b = load(table.player, baselines_dir)
    if b is not None and b.player != table.player:
        raise BaselineError(f"the saved baseline is for {b.player}, not {table.player}")
    return b


# ---- what the tools ask of it ----------------------------------------------------------------

@dataclass(frozen=True)
class Noise:
    """One ball's miss spread and where it came from."""

    sd_m: float
    label: str  # MEASURED, MOCK or ASSUMED
    source: str

    def se_cm(self, balls_before: int, balls_after: int) -> float:
        """Standard error of the difference between two means of that many balls, in cm."""
        return 100.0 * self.sd_m * math.sqrt(1.0 / max(1, balls_before) + 1.0 / max(1, balls_after))

    def detectable_cm(self, balls_before: int, balls_after: int) -> float:
        """The smallest gain a retest of that many balls can tell from noise: DETECT_SE standard errors."""
        return DETECT_SE * self.se_cm(balls_before, balls_after)


def noise_for(baseline: Baseline | None) -> Noise:
    if baseline is not None and baseline.miss_sd_m is not None:
        where = "the MOCK table's blocks" if baseline.mock else "the training sessions' blocks"
        return Noise(baseline.miss_sd_m, baseline.label,
                     f"one ball's miss about its own block's mean, pooled over {where}")
    return Noise(ASSUMED_MISS_SD_M, "ASSUMED",
                 "a guess until the training days' blocks measure it: no baseline has been built yet")


def deviations(baseline: Baseline | None, rows: list[dict[str, Any]],
               columns: Iterable[str]) -> list[dict[str, Any]]:
    """How far these hits' median is from the Normal median, in Normal spreads, for each column
    that has Normal stats; largest first."""
    if baseline is None:
        return []
    out = []
    for c in columns:
        n = baseline.normal.get(c)
        vals = _values(rows, c)
        if n is None or not vals:
            continue
        now = statistics.median(vals)
        out.append({"column": c, "now": now, "normal": n["median"], "sd": n["sd"], "z": (now - n["median"]) / n["sd"],
                    "hits": len(vals)})
    return sorted(out, key=lambda d: -abs(d["z"]))


def median_swing(rows: list[dict[str, Any]], columns: Iterable[str]) -> dict[str, float | None]:
    """The median of each column over the rows: the swing a fix is applied to for the near-swings check. A column
    any of the rows' sessions left out on purpose (hand speed at 4K60) is None, so a mix of 240 and 60 fps hits
    is never given the 240 fps hits' hand speed."""
    columns = list(columns)
    gone = features_left_out(rows, columns)
    return {c: (statistics.median(v) if c not in gone and (v := _values(rows, c)) else None) for c in columns}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze the player's baseline from the training sessions.")
    ap.add_argument("sessions", nargs="+", help="training session folders under data/processed/sessions")
    ap.add_argument("--player", default=None, help="player id (default: each session's player)")
    ap.add_argument("--out", type=Path, default=BASELINES_DIR)
    args = ap.parse_args(argv)
    rows: list[dict[str, Any]] = []
    player = args.player
    for s in args.sessions:
        t = load_table(s, player=player)
        if t.mock:
            raise BaselineError("the training sessions must be real sessions, not the MOCK table")
        player = player or t.player
        if t.player != player:
            raise BaselineError(f"session {s} is {t.player}'s, not {player}'s")
        rows.extend(t.rows)
    b = build(rows, player=player, sessions=args.sessions, mock=False)
    path = save(b, args.out)
    spread = "unknown" if b.miss_sd_m is None else f"{100 * b.miss_sd_m:.0f} cm over {b.miss_blocks} blocks"
    usual = "unknown" if b.normal_miss_m is None else f"{100 * b.normal_miss_m:.0f} cm"
    print(f"wrote {path}: {b.drives} clean drives, miss spread {spread}, usual miss {usual}, "
          f"{len(b.own_ranges)} own ranges, {len(b.normal)} Normal columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ASSUMED_MISS_SD_M", "BASELINES_DIR", "Baseline", "BaselineError", "DETECT_SE", "DEVIATION_Z", "NEAR_K", "Z80",
    "Noise", "build", "deviations", "for_table", "is_normal_block", "load", "median_swing", "noise_for", "save",
]
