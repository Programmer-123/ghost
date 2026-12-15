"""The hit table as the coach agent reads it: the real hits.parquet when one exists, else a MOCK fixture.

Where it looks (no code change needed when real data arrives):

1. GHOST_SESSION (a session name such as 2026-12-05-data1), if set.
2. Otherwise the newest folder in data/processed/sessions/ that holds a hits.parquet
   (folder names start with the date, so the newest sorts last).
3. Otherwise the MOCK fixture in coach/tests/fixtures/mock_hits.json. Every number read
   from it is labelled MOCK, and every tool result says "mock": true.

The court facts (hand, hitting spot, target) come from that session's
data/raw/sessions/<session>/session.yaml when it exists (acoustic/geometry.py reads it),
else from the fixture, else the plan's example positions labelled ASSUMED.

Columns are the hit table contract (coach/hit_table.py, docs/showcase/SHOWCASE.md). Only
one player's rows are read: the session's player from session.yaml (else player1), so a
reference player's swings never enter your range, folds or notebook. Blocks named REF...
(REF-1, REF-L1) hold a reference player's swings, so they are never player1's rows, even
when a row there carries player1's id by mistake. Everything that reads the hit table (the
coach, the baseline, the trial report, and Prompt 10's model) reads it through load_table.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from acoustic.geometry import ASSUMED, Geometry, geometry_from_dict, load_geometry
from coach.hit_table import ALLOWED_VALUES, DEFAULT_PLAYER_ID, FEATURE_COLUMNS, HIT_TABLE_COLUMNS, LEFT_OUT

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_SESSIONS = REPO_ROOT / "data" / "processed" / "sessions"
RAW_SESSIONS = REPO_ROOT / "data" / "raw" / "sessions"
MOCK_FIXTURE = Path(__file__).resolve().parent / "tests" / "fixtures" / "mock_hits.json"
DEFAULT_PLAYER = DEFAULT_PLAYER_ID  # a short id, never a name: it ends up in recordings
REFERENCE_BLOCK_PREFIX = "REF"  # REF-1, REF-2, REF-L1: a reference player's blocks, never player1's

# The player's own range: the 10th to 90th percentile of what they actually did. A change
# is only offered inside it (the plan's smallest-fix rule), and only with this many hits.
OWN_RANGE_PCT = (10.0, 90.0)
OWN_RANGE_MIN_HITS = 10


class HitTableError(ValueError):
    """The hit table is missing, unreadable or does not follow the contract."""


@dataclass
class HitTable:
    session: str
    rows: list[dict[str, Any]]  # one dict per hit, keyed by HIT_TABLE_COLUMNS, in hit order
    source: str  # the file it came from
    mock: bool  # True for the fixture: every number is MOCK
    geometry: Geometry  # hand, hitting spot and target, court coordinates
    geometry_label: str  # "MEASURED" (tape-measured session.yaml), "MOCK" or "ASSUMED"
    player: str = DEFAULT_PLAYER
    _by_id: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_id = {str(r["hit_id"]): r for r in self.rows}

    @property
    def data_label(self) -> str:
        """The label every number read from the table carries."""
        return "MOCK" if self.mock else "MEASURED"

    def row(self, hit_id: str) -> dict[str, Any]:
        try:
            return self._by_id[str(hit_id)]
        except KeyError:
            near = ", ".join(str(r["hit_id"]) for r in self.rows[-3:])
            raise HitTableError(f"no hit {hit_id!r} in session {self.session}; the last hits are {near}") from None

    def ids(self) -> list[str]:
        return [str(r["hit_id"]) for r in self.rows]

    def last(self, n: int) -> list[dict[str, Any]]:
        return self.rows[-max(1, int(n)):]

    def own_range(self, column: str) -> tuple[float, float] | None:
        """(p10, p90) of a column over this session's clean hits, or None with too few."""
        vals = sorted(v for v in (finite(r.get(column)) for r in self.rows if r.get("clean")) if v is not None)
        if len(vals) < OWN_RANGE_MIN_HITS:
            return None
        return percentile(vals, OWN_RANGE_PCT[0]), percentile(vals, OWN_RANGE_PCT[1])


def finite(x: Any) -> float | None:
    """x as a float when it is a real finite number, else None (NaN, None, text, bools)."""
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


FLAG_SEP = "; "  # measure.build joins a row's reasons into its flags with this


def row_flags(row: dict[str, Any]) -> list[str]:
    """A row's flags as a list of reasons."""
    return [f.strip() for f in str(row.get("flags") or "").split(FLAG_SEP) if f.strip()]


def left_out(row: dict[str, Any], reasons: list[str] | None = None) -> tuple[str, ...]:
    """The features this row's session left out on purpose (coach/hit_table.py LEFT_OUT): each one empty, with its
    reason in the row's flags (or in reasons, measure.build's list before it joins them into flags)."""
    have = row_flags(row) if reasons is None else reasons
    return tuple(c for c, why in LEFT_OUT.items() if finite(row.get(c)) is None and why in have)


def features_left_out(rows: list[dict[str, Any]], features: tuple[str, ...] | list[str]) -> dict[str, str]:
    """{feature: why} for each of these features that any of the rows left out (left_out), in features' order.

    The rule wherever rows are fitted or summed up together (the model's training rows, the baseline's near swings,
    the median of the hits a fix is sized on): a feature any row's session left out is left out for all of them, so
    the features used are the ones every row has. A 240 fps row and a 60 fps row are never mixed on hand speed, no
    60 fps row is dropped for lacking it, and nothing is filled in. Empty when no row left anything out (every 120
    and 240 fps session)."""
    gone = {c for r in rows for c in left_out(r)}
    return {c: LEFT_OUT[c] for c in features if c in gone}


def percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile of an already sorted list (numpy's default method)."""
    if not sorted_vals:
        raise ValueError("no values")
    k = (len(sorted_vals) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def _clean_value(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):  # numpy scalars from parquet
        try:
            return _clean_value(v.item())
        except (AttributeError, ValueError):
            return v
    return v


def check_columns(rows: list[dict[str, Any]], source: str) -> None:
    if not rows:
        raise HitTableError(f"{source}: the hit table has no rows")
    missing = [c for c in HIT_TABLE_COLUMNS if c not in rows[0]]
    if missing:
        raise HitTableError(f"{source}: missing contract columns {missing} (see docs/showcase/SHOWCASE.md)")
    bad = sorted({f"{c}={r.get(c)!r}" for r in rows for c, allowed in ALLOWED_VALUES.items()
                  if r.get(c) is not None and r.get(c) not in allowed})
    if bad:
        raise HitTableError(f"{source}: values the contract does not allow: {', '.join(bad[:6])} "
                            "(see docs/showcase/SHOWCASE.md)")


def is_reference_block(block: Any) -> bool:
    """True for a reference player's block: its name starts with REF (REF-1, REF-L2), in any case."""
    return isinstance(block, str) and block.strip().upper().startswith(REFERENCE_BLOCK_PREFIX)


def for_player(rows: list[dict[str, Any]], player: str, source: str) -> list[dict[str, Any]]:
    """Only this player's rows. A table with none of them is refused, never read as someone else's.

    player1's rows never include a reference block (REF...), even a row there labelled player1 by
    mistake, so a reference swing can't enter their range, folds, model or notebook. A reference
    player's own rows (their player_id) keep their REF blocks.
    """
    theirs = [r for r in rows if str(r.get("player_id")) == player]
    mine = [r for r in theirs if not (player == DEFAULT_PLAYER and is_reference_block(r.get("block")))]
    if not mine:
        found = sorted({str(r.get("player_id")) for r in rows})
        why = " (only in REF blocks, which are a reference player's)" if theirs else ""
        raise HitTableError(f"{source}: no hits for player {player!r}{why} (the table has {found})")
    return mine


def read_parquet(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise HitTableError("reading hits.parquet needs pyarrow: pip install -r requirements.txt") from exc
    rows = pq.read_table(path).to_pylist()
    return [{k: _clean_value(v) for k, v in r.items()} for r in rows]


def _order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(r: dict[str, Any]) -> tuple:
        t = finite(r.get("t_contact_s"))
        n = finite(r.get("hit_no"))
        return (n if n is not None else math.inf, t if t is not None else math.inf, str(r.get("hit_id")))
    return sorted(rows, key=key)


def _session_geometry(session: str) -> tuple[Geometry, str, str]:
    """(geometry, label, player) from data/raw/sessions/<session>/session.yaml, else ASSUMED."""
    path = RAW_SESSIONS / session / "session.yaml"
    if path.is_file():
        geo = load_geometry(path)
        return geo, "MEASURED", str(geo.raw.get("player") or DEFAULT_PLAYER)
    return ASSUMED, "ASSUMED", DEFAULT_PLAYER


def newest_session(sessions_dir: Path = PROCESSED_SESSIONS) -> str | None:
    if not sessions_dir.is_dir():
        return None
    found = sorted(p.name for p in sessions_dir.iterdir() if (p / "hits.parquet").is_file())
    return found[-1] if found else None


def load_mock(path: Path = MOCK_FIXTURE, player: str | None = None) -> HitTable:
    data = json.loads(path.read_text(encoding="utf-8"))
    info = data["session"]
    player = player or str(info.get("player") or DEFAULT_PLAYER)
    rows = _order(data["rows"])
    check_columns(rows, str(path))
    return HitTable(
        session=str(info["session"]),
        rows=for_player(rows, player, str(path)),
        source=str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path),
        mock=True,
        geometry=geometry_from_dict(info),
        geometry_label="MOCK",
        player=player,
    )


def load_table(session: str | None = None, sessions_dir: Path | None = None,
               player: str | None = None) -> HitTable:
    """The hit table the agent works on (see the module docstring for the search order).

    player: whose rows to read; by default the session's player from session.yaml, else player1.
    """
    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else sessions_dir
    session = session or os.environ.get("GHOST_SESSION") or newest_session(sessions_dir)
    if session is None:
        return load_mock(player=player)
    path = sessions_dir / session / "hits.parquet"
    if not path.is_file():
        raise HitTableError(f"no hits.parquet for session {session!r} in {sessions_dir}")
    rows = _order(read_parquet(path))
    check_columns(rows, str(path))
    geo, label, session_player = _session_geometry(session)
    player = player or session_player
    return HitTable(session=session, rows=for_player(rows, player, str(path)), source=str(path), mock=False,
                    geometry=geo, geometry_label=label, player=player)


__all__ = [
    "FEATURE_COLUMNS", "FLAG_SEP", "HitTable", "HitTableError", "OWN_RANGE_MIN_HITS", "check_columns",
    "features_left_out", "finite", "for_player", "is_reference_block", "left_out", "load_mock", "load_table",
    "newest_session", "percentile", "row_flags",
]
