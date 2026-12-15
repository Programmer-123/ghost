"""What a report is built from: the hit table, and whatever else the session folder holds. Owner: aryan.

A source is one of:
- `mock`: the coach's 24-hit MOCK table (coach/tests/fixtures/mock_hits.json), shotq labels made from it once
  (report/tests/fixtures/mock_shotq_*.json) and MOCK skeletons from physics/tests/swing_factory.py. All MOCK.
- a processed session folder holding `hits.parquet` (data/processed/sessions/<session>/): read with
  coach.hits.load_table, so the court facts come from data/raw/sessions/<session>/session.yaml (or a given raw
  folder's). It is MOCK when its rows' flags, summary.json or session.yaml say so (shotq's rule).
- a `hits.parquet` file (its folder is then the session folder), or a hits JSON in the coach fixture's format
  (always MOCK).

Beside the hit table the folder may hold (each optional, read as data; shotq and bounce are never imported):
`shotq/labels.json` or `labels.json`, `shotq/contrast.json` or `contrast.json` (python -m shotq), `bounces.json`
(python -m bounce), `summary.json` (measure.build), and `swings/<hit_id>.json` (measure.build's skeletons).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from coach.hits import HitTable, HitTableError, check_columns, for_player, load_mock, load_table, read_parquet

HERE = Path(__file__).resolve().parent
MOCK_LABELS = HERE / "tests" / "fixtures" / "mock_shotq_labels.json"
MOCK_CONTRAST = HERE / "tests" / "fixtures" / "mock_shotq_contrast.json"


class InputError(ValueError):
    """The source can't be read as a session."""


@dataclass
class Session:
    table: HitTable
    folder: Path | None
    shotq_labels: dict[str, Any] | None = None
    shotq_contrast: dict[str, Any] | None = None
    bounces: dict[str, Any] | None = None
    summary: dict[str, Any] | None = None
    coach_run: dict[str, Any] | None = None
    swing_for: Callable[[dict[str, Any]], dict[str, Any] | None] = lambda row: None
    skeleton_label: str = "MEASURED"
    notes: list[str] = field(default_factory=list)  # files found but not used, and why

    @property
    def mock(self) -> bool:
        return self.table.mock


def _json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _first(folder: Path, names: tuple[str, ...]) -> Path | None:
    for n in names:
        p = folder / n
        if p.is_file():
            return p
    return None


def _swing_reader(folder: Path) -> Callable[[dict[str, Any]], dict[str, Any] | None]:
    def read(row: dict[str, Any]) -> dict[str, Any] | None:
        p = folder / "swings" / f"{row.get('hit_id')}.json"
        s = _json(p) if p.is_file() else None
        return s if s and isinstance(s.get("frames"), list) and s["frames"] else None
    return read


def mock_swing_for(row: dict[str, Any]) -> dict[str, Any]:
    """A MOCK skeleton for a MOCK hit: physics/tests/swing_factory.py's made-up forehand, leaning a little more
    or less with the hit's MOCK shoulder turn, so two hits do not draw identically. Never a player's swing."""
    from physics.tests.swing_factory import make_swing

    turn = row.get("shoulder_turn_deg")
    lean = 0.12 + (0.004 * (float(turn) - 20.0) if isinstance(turn, (int, float)) else 0.0)
    s = make_swing(y_up=True, lean=max(0.04, min(0.2, lean)))
    s["id"] = str(row.get("hit_id"))
    s["metadata"] = {"hand": "R", "mock": True, "note": "MOCK: physics/tests/swing_factory.py, not a real swing"}
    return s


def attach_shotq(session: Session, folder: Path, hits_mtime: float | None = None) -> None:
    """shotq's labels.json and contrast.json from folder (or its shotq/), each only when this session's, when
    the session does not hold one already, and (given hits_mtime) when written after the hit table: labels made
    before a rebuild judge the old hits, so they are left out and the reason noted."""
    lab = _first(folder, ("shotq/labels.json", "labels.json"))
    con = _first(folder, ("shotq/contrast.json", "contrast.json"))
    for path, attr in ((lab, "shotq_labels"), (con, "shotq_contrast")):
        if path is None or getattr(session, attr) is not None:
            continue
        if hits_mtime is not None and path.stat().st_mtime < hits_mtime:
            session.notes.append(f"{path}: older than hits.parquet (made before the last rebuild), not used")
            continue
        data = _json(path)
        if data is None:
            session.notes.append(f"{path.name}: not readable, not used")
        elif data.get("session") != session.table.session:
            session.notes.append(f"{path.name}: for session {data.get('session')!r}, not this one, not used")
        else:
            setattr(session, attr, data)


def _attach(session: Session, folder: Path) -> None:
    hits = folder / "hits.parquet"
    attach_shotq(session, folder, hits.stat().st_mtime if hits.is_file() else None)
    b = _first(folder, ("bounces.json", "bounce/bounces.json"))
    if b is not None:
        session.bounces = _json(b)
    s = _first(folder, ("summary.json",))
    if s is not None:
        session.summary = _json(s)
    if (folder / "swings").is_dir():
        session.swing_for = _swing_reader(folder)


def _mark_mock(table: HitTable, folder: Path, raw_yaml: Path | None = None) -> None:
    """A processed session folder is MOCK when its rows' flags say MOCK, measure.build's summary.json is labelled
    MOCK, or session.yaml says mock: true (shotq's rule, shotq.outcomes.is_mock): its numbers are then MOCK."""
    summ = _json(folder / "summary.json") or {}
    raw: dict[str, Any] = {}
    if raw_yaml is not None and raw_yaml.is_file():
        import yaml

        try:
            loaded = yaml.safe_load(raw_yaml.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            loaded = None
        raw = loaded if isinstance(loaded, dict) else {}
    if (any("MOCK" in str(r.get("flags") or "") for r in table.rows) or str(summ.get("label") or "").upper() == "MOCK"
            or bool(raw.get("mock"))):
        table.mock = True
        table.geometry_label = "MOCK"


def _with_raw_geometry(table: HitTable, raw_yaml: Path) -> None:
    """The court facts from a given raw session.yaml, when coach.hits found none under data/raw/sessions."""
    if table.geometry_label != "ASSUMED" or not raw_yaml.is_file():
        return
    from acoustic.geometry import load_geometry

    try:
        table.geometry = load_geometry(raw_yaml)
    except (OSError, ValueError) as exc:
        raise InputError(f"{raw_yaml}: cannot read the court facts ({exc})") from exc
    table.geometry_label = "MEASURED"


def load(source: str, player_id: str | None = None, raw_folder: Path | None = None) -> Session:
    """The session behind a source (see the module docstring). raw_folder: the raw session folder holding
    session.yaml, when it is not data/raw/sessions/<session> (the court facts are then read from it)."""
    if source == "mock":
        table = load_mock(player=player_id)
        sess = Session(table=table, folder=None, skeleton_label="MOCK")
        sess.shotq_labels = _json(MOCK_LABELS)
        sess.shotq_contrast = _json(MOCK_CONTRAST)
        sess.swing_for = mock_swing_for
        return sess
    path = Path(source).expanduser()
    try:
        if path.is_dir() and (path / "hits.parquet").is_file():
            table = load_table(path.name, sessions_dir=path.parent, player=player_id)
            folder = path
        elif path.is_file() and path.suffix == ".parquet":
            rows = read_parquet(path)
            check_columns(rows, str(path))
            names = sorted({str(r.get("session")) for r in rows})
            if len(names) != 1:
                raise InputError(f"{path}: the hit table holds {len(names)} sessions; give one session's table")
            if names[0] == path.parent.name:
                table = load_table(names[0], sessions_dir=path.parent.parent, player=player_id)
            else:
                from acoustic.geometry import ASSUMED
                mock = any("MOCK" in str(r.get("flags") or "") for r in rows)
                player = player_id or "player1"
                table = HitTable(session=names[0], rows=for_player(rows, player, str(path)), source=str(path),
                                 mock=mock, geometry=ASSUMED, geometry_label="ASSUMED", player=player)
            folder = path.parent
        elif path.is_file() and path.suffix == ".json":
            table = load_mock(path, player=player_id)
            folder = path.parent
        elif path.is_dir() and (path / "hits.json").is_file():
            table = load_mock(path / "hits.json", player=player_id)
            folder = path
        else:
            raise InputError(f"{source}: not a session folder with hits.parquet or hits.json, a hit table, "
                             "or the word mock")
    except HitTableError as exc:
        raise InputError(str(exc)) from exc
    if (folder / "hits.parquet").is_file() and not table.mock:
        from coach.hits import RAW_SESSIONS

        raw_yaml = (raw_folder if raw_folder is not None else RAW_SESSIONS / table.session) / "session.yaml"
        if raw_folder is not None:
            _with_raw_geometry(table, raw_yaml)
        _mark_mock(table, folder, raw_yaml)
    sess = Session(table=table, folder=folder, skeleton_label="MOCK" if table.mock else "MEASURED")
    _attach(sess, folder)
    return sess


def coach_turn(path: Path, session: str) -> tuple[dict[str, Any] | None, str]:
    """(the last shown coach turn of a saved run in public/agent-runs/, why not) for this session."""
    run = _json(path)
    if run is None:
        return None, f"{path.name}: not a readable saved coach run"
    if run.get("session") != session:
        return None, f"{path.name}: the saved coach turn is for session {run.get('session')!r}, not this one"
    for turn in reversed(run.get("turns") or []):
        events = turn.get("events") or []
        done = next((e for e in reversed(events) if e.get("type") == "done"), None)
        if not done or not done.get("ok"):
            continue
        last_retract = max((i for i, e in enumerate(events) if e.get("type") == "retract"), default=-1)
        text = "".join(str(e.get("text", "")) for e in events[last_retract + 1:] if e.get("type") == "text")
        return {"text": text.strip(), "cue": done.get("cue"), "live_api": bool(run.get("live_api")),
                "run_id": run.get("run_id"), "mock": bool(run.get("mock"))}, ""
    return None, f"{path.name}: no turn in it was shown to the player"
