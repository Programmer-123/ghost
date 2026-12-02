"""A reference player's hits: found, loaded and kept apart from the player's own (Prompt 14).

A reference player hits in blocks named REF-1, REF-2 (REF-L1, REF-L2 for a left-hander) in the player's own
session folder, into the same hit table, with their own player_id (docs/showcase/SHOWCASE.md, player_id).
coach.hits.load_table never gives those rows to player1.

- exclude_reference(table): the rows that are NOT a reference player's. Anything that reads hits.parquet
  without coach.hits.load_table, Prompt 10's model first of all, must call it before training or quoting.
  Takes a pandas DataFrame, a pyarrow Table or a list of row dicts, and gives back the same kind.
- reference_sets(): the reference sets on file, one per session and reference player, with hit counts and dates.
- load_reference(session, player): one set's rows, read and checked like coach.hits reads the table, in hit
  order, each put into right-hand space for the hand that hit its block (session.yaml, reference/hands.py).

With no session on file, the MOCK reference set (tests/fixtures/mock_reference.json) stands in, labelled MOCK,
beside coach.hits' MOCK table. Its skeletons are made up (reference/synth.py) from each row's numbers.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from acoustic.geometry import load_geometry
from coach.hits import (PROCESSED_SESSIONS, RAW_SESSIONS, HitTableError, check_columns, finite, is_reference_block,
                        newest_session, read_parquet)
from reference.hands import hand_for
from reference.mirror import right_hand_row

MOCK_REFERENCE = Path(__file__).resolve().parent / "tests" / "fixtures" / "mock_reference.json"


def is_reference_row(row: dict[str, Any]) -> bool:
    return is_reference_block(row.get("block"))


def exclude_reference(table: Any) -> Any:
    """The table without a reference player's rows (blocks named REF...), as the same kind of table.

    A pandas DataFrame or a pyarrow Table needs a "block" column; a list of row dicts may leave it out of a row.
    """
    if hasattr(table, "loc") and hasattr(table, "columns"):  # pandas, without importing it
        if "block" not in table.columns:
            raise ValueError("the table has no block column, so its reference rows can't be found")
        keep = [not is_reference_block(b) for b in table["block"]]
        return table.loc[keep]
    if hasattr(table, "column_names") and hasattr(table, "filter"):  # pyarrow
        if "block" not in table.column_names:
            raise ValueError("the table has no block column, so its reference rows can't be found")
        import pyarrow as pa

        return table.filter(pa.array([not is_reference_block(b) for b in table.column("block").to_pylist()]))
    return [r for r in table if not is_reference_row(r)]


def _date(session: str) -> str | None:
    """The session's date from its name (2026-12-05-data1, mock-2026-12-05), or None."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", str(session))
    return m.group(1) if m else None


def _order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(r: dict[str, Any]) -> tuple:
        t, n = finite(r.get("t_contact_s")), finite(r.get("hit_no"))
        return (n if n is not None else math.inf, t if t is not None else math.inf, str(r.get("hit_id")))
    return sorted(rows, key=key)


@dataclass
class ReferenceSet:
    session: str
    player: str
    rows: list[dict[str, Any]]  # right-hand space ("mirrored": True on a left-hander's rows), in hit order
    hands: dict[str, str]  # block -> "right" or "left"
    source: str
    mock: bool
    raw_rows: list[dict[str, Any]] = field(default_factory=list, repr=False)  # as on file, before mirroring

    @property
    def label(self) -> str:
        return "MOCK" if self.mock else "MEASURED"

    @property
    def date(self) -> str | None:
        return _date(self.session)

    def hands_by_hit(self) -> dict[str, str]:
        return {str(r["hit_id"]): self.hands.get(str(r.get("block")), "right") for r in self.rows}

    def summary(self) -> dict[str, Any]:
        return {"session": self.session, "player_id": self.player, "label": self.label, "date": self.date,
                "blocks": sorted(self.hands), "hands": dict(sorted(self.hands.items())), "hits": len(self.rows),
                "clean_hits": sum(1 for r in self.rows if r.get("clean") is True)}

    def mock_skeletons(self) -> dict[str, dict]:
        """MOCK only: a made-up skeleton for each hit, from its own numbers (reference/synth.py)."""
        if not self.mock:
            raise HitTableError("made-up skeletons are for the MOCK reference set only")
        return {str(r["hit_id"]): mock_swing_for(r, i, self.hands.get(str(r.get("block")), "right"))
                for i, r in enumerate(self.raw_rows)}


def mock_swing_for(row: dict[str, Any], seed: int, hand: str = "right") -> dict:
    """A made-up skeleton for a MOCK row: its elbow at contact, timed on its t_contact_s. MOCK."""
    from reference.synth import synthetic_swing

    elbow = finite(row.get("elbow_deg")) or 150.0
    return synthetic_swing(hand="L" if hand == "left" else "R", t_contact_s=finite(row.get("t_contact_s")) or 12.0,
                           elbow_deg=(120.0, 95.0 + (seed % 5), elbow, 120.0), seed=seed, noise_m=0.002,
                           swing_id=str(row.get("hit_id")))


def _session_hands(session: str, blocks: set[str], raw_dir: Path) -> dict[str, str]:
    path = raw_dir / session / "session.yaml"
    geo = load_geometry(path) if path.is_file() else None
    return {b: hand_for(geo, block=b) for b in sorted(blocks)}


def _split(rows: list[dict[str, Any]], source: str) -> dict[str, list[dict[str, Any]]]:
    check_columns(rows, source)
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if is_reference_row(r):
            out.setdefault(str(r.get("player_id")), []).append(r)
    return out


def _mock_rows() -> tuple[str, list[dict[str, Any]], dict[str, str]]:
    data = json.loads(MOCK_REFERENCE.read_text(encoding="utf-8"))
    info = data["session"]
    hands = {str(k): str(v) for k, v in (info.get("hands") or {}).items()}
    return str(info["session"]), data["rows"], hands


def reference_sets(session: str | None = None, sessions_dir: Path | None = None,
                   raw_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every reference set on file (one session, or all), with hit counts and dates; the MOCK set when no
    session has a hit table."""
    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else sessions_dir
    raw_dir = RAW_SESSIONS if raw_dir is None else raw_dir
    if session is None:
        names = sorted(p.name for p in sessions_dir.iterdir() if (p / "hits.parquet").is_file()) \
            if sessions_dir.is_dir() else []
    else:
        names = [session]
    if not names:
        mock_session, rows, hands = _mock_rows()
        return [ReferenceSet(mock_session, pid, rs, hands, str(MOCK_REFERENCE), True).summary()
                for pid, rs in sorted(_split(rows, str(MOCK_REFERENCE)).items())]
    out = []
    for name in names:
        path = sessions_dir / name / "hits.parquet"
        if not path.is_file():
            raise HitTableError(f"no hits.parquet for session {name!r} in {sessions_dir}")
        for pid, rs in sorted(_split(read_parquet(path), str(path)).items()):
            hands = _session_hands(name, {str(r.get("block")) for r in rs}, raw_dir)
            out.append(ReferenceSet(name, pid, rs, hands, str(path), False).summary())
    return out


def mock_reference() -> ReferenceSet:
    """The MOCK reference set, whatever sessions are on file (beside coach.hits' MOCK table). MOCK."""
    name, rows, hands = _mock_rows()
    by_player = _split(rows, str(MOCK_REFERENCE))
    player = sorted(by_player)[0]
    raw = _order(by_player[player])
    rows_rh = [right_hand_row(r, hands.get(str(r.get("block")), "right")) for r in raw]
    return ReferenceSet(session=name, player=player, rows=rows_rh, hands=hands, source=str(MOCK_REFERENCE), mock=True,
                        raw_rows=raw)


def load_reference(session: str | None = None, player: str | None = None, sessions_dir: Path | None = None,
                   raw_dir: Path | None = None) -> ReferenceSet:
    """One reference set: the session's REF rows for one reference player, in right-hand space.

    session: default GHOST_SESSION or the newest session with a hit table, as coach.hits.load_table; the MOCK
    reference set when there is none. player: needed when the session holds two reference players.
    """
    import os

    sessions_dir = PROCESSED_SESSIONS if sessions_dir is None else sessions_dir
    raw_dir = RAW_SESSIONS if raw_dir is None else raw_dir
    session = session or os.environ.get("GHOST_SESSION") or newest_session(sessions_dir)
    if session is None:
        name, rows, hands = _mock_rows()
        source, mock = str(MOCK_REFERENCE), True
    else:
        path = sessions_dir / session / "hits.parquet"
        if not path.is_file():
            raise HitTableError(f"no hits.parquet for session {session!r} in {sessions_dir}")
        name, rows, source, mock = session, read_parquet(path), str(path), False
        hands = {}
    by_player = _split(rows, source)
    if not by_player:
        raise HitTableError(f"{source}: no reference hits (no block named REF...)")
    if player is None:
        if len(by_player) > 1:
            raise HitTableError(f"{source}: two or more reference players ({sorted(by_player)}); say which with player")
        player = next(iter(by_player))
    if player not in by_player:
        raise HitTableError(f"{source}: no reference hits for player {player!r} (the REF blocks hold {sorted(by_player)})")
    raw = _order(by_player[player])
    if not mock:
        hands = _session_hands(name, {str(r.get("block")) for r in raw}, raw_dir)
    rows_rh = [right_hand_row(r, hands.get(str(r.get("block")), "right")) for r in raw]
    return ReferenceSet(session=name, player=player, rows=rows_rh, hands=hands, source=source, mock=mock, raw_rows=raw)


__all__ = ["MOCK_REFERENCE", "ReferenceSet", "exclude_reference", "is_reference_row", "load_reference",
           "mock_reference", "mock_swing_for", "reference_sets"]
