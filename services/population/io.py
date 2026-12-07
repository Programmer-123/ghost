"""Every file this package reads or writes: hit tables, swing files, session.yaml, and its own reports. Owner: aryan.

Reads only through the repo's own readers where one exists: coach.hits.load_table for a player's rows (which
keeps a reference player's REF blocks out of player1's rows and in the reference player's own), and
model.data.dataset for the usable rows as arrays. It never opens data/processed/trials/ and never writes under
data/raw/ or data/processed/ except this package's own report folder, DEFAULT_OUT.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT, HitTable, HitTableError, load_table, read_parquet
from model.data import FEATURES, ModelDataError, dataset
from model.store import FIX_OUTCOMES

DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "frontier" / "population"
FORBIDDEN = "trials"  # data/processed/trials holds the blind trials' secret order: never read


class PopulationIOError(ValueError):
    """A file this package needs is missing or unreadable; the message says what to do."""


def _check_session_name(session: str) -> str:
    name = str(session).strip()
    if not name or "/" in name or "\\" in name or name.startswith(".") or name == FORBIDDEN:
        raise PopulationIOError(f"{session!r} is not a session name (a folder name in data/processed/sessions)")
    return name


def session_table(session: str, player: str | None = None, sessions_dir: Path | None = None) -> HitTable:
    """One player's rows of one session, through coach.hits.load_table."""
    name = _check_session_name(session)
    try:
        return load_table(name, sessions_dir=sessions_dir, player=player)
    except HitTableError as exc:
        raise PopulationIOError(str(exc)) from exc


def sessions(sessions_dir: Path | None = None) -> list[str]:
    """The session folders that hold a hits.parquet, in name order."""
    root = PROCESSED_SESSIONS if sessions_dir is None else sessions_dir
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.name != FORBIDDEN and (p / "hits.parquet").is_file())


def players_in(session: str, sessions_dir: Path | None = None) -> list[str]:
    """Every player id in a session's hit table (a reference player included)."""
    root = PROCESSED_SESSIONS if sessions_dir is None else sessions_dir
    rows = read_parquet(root / _check_session_name(session) / "hits.parquet")
    return sorted({str(r.get("player_id")) for r in rows if r.get("player_id") is not None})


def discover(sessions_dir: Path | None = None) -> dict[str, list[str]]:
    """player id -> the sessions that hold their hits."""
    out: dict[str, list[str]] = {}
    for s in sessions(sessions_dir):
        for p in players_in(s, sessions_dir):
            out.setdefault(p, []).append(s)
    return out


def parse_players(specs: list[str]) -> dict[str, list[str]]:
    """["p1:S1,S2", "p2:S3"] -> {"p1": ["S1", "S2"], "p2": ["S3"]}."""
    out: dict[str, list[str]] = {}
    for spec in specs:
        if ":" not in spec:
            raise PopulationIOError(f"{spec!r}: write each player as PLAYER:SESSION[,SESSION]")
        player, rest = spec.split(":", 1)
        names = [_check_session_name(s) for s in rest.split(",") if s.strip()]
        if not player.strip() or not names:
            raise PopulationIOError(f"{spec!r}: write each player as PLAYER:SESSION[,SESSION]")
        if player in out:
            raise PopulationIOError(f"player {player!r} is named twice")
        out[player.strip()] = names
    return out


@dataclass
class PlayerData:
    """One player's usable hits as arrays, with the tables they came from."""

    player: str
    tables: list[HitTable]
    X: np.ndarray  # (n, features), model.data.FEATURES order
    Y: np.ndarray  # (n, 2), FIX_OUTCOMES order
    rows: list[dict[str, Any]]
    mock: bool


def player_data(player: str, tables: list[HitTable]) -> PlayerData:
    try:
        ds = dataset(tables, FEATURES, FIX_OUTCOMES)
    except ModelDataError as exc:
        raise PopulationIOError(f"player {player}: {exc}") from exc
    return PlayerData(player, tables, ds.X, ds.Y, ds.rows, any(t.mock for t in tables))


def session_yaml(session: str, raw_dir: Path | None = None) -> dict[str, Any] | None:
    """data/raw/sessions/<session>/session.yaml as a dict, or None when there is none."""
    path = (RAW_SESSIONS if raw_dir is None else raw_dir) / _check_session_name(session) / "session.yaml"
    if not path.is_file():
        return None
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PopulationIOError(f"{path}: not valid YAML ({exc})") from exc
    return data if isinstance(data, dict) else None


def swing_files(session: str, hit_ids: list[str], sessions_dir: Path | None = None) -> list[dict[str, Any]]:
    """The swing files (swings/<hit_id>.json) that exist for these hits; unreadable ones are skipped."""
    root = (PROCESSED_SESSIONS if sessions_dir is None else sessions_dir) / _check_session_name(session) / "swings"
    out = []
    for h in hit_ids:
        path = root / f"{h}.json"
        if not path.is_file():
            continue
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return out


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (np.floating,)):
        return _clean(float(v))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return [_clean(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    """Write a JSON report atomically. Refuses data/raw, data/processed/trials and existing files there."""
    path = Path(path).expanduser().resolve()
    raw, processed = (REPO_ROOT / "data" / "raw").resolve(), (REPO_ROOT / "data" / "processed").resolve()
    if path.is_relative_to(raw) or path.is_relative_to(processed / FORBIDDEN):
        raise PopulationIOError(f"{path}: reports never go under data/raw or data/processed/trials")
    if path.is_relative_to(processed) and not path.is_relative_to(DEFAULT_OUT.resolve()):
        raise PopulationIOError(f"{path}: under data/processed only {DEFAULT_OUT} may be written")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(_clean({"report_only": True, **report}), fh, indent=2)
    os.replace(tmp, path)
    return path


__all__ = ["DEFAULT_OUT", "PlayerData", "PopulationIOError", "discover", "parse_players", "player_data",
           "players_in", "session_table", "session_yaml", "sessions", "swing_files", "write_report"]
