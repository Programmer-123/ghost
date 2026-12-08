"""Every file this package reads or writes goes through here. Owner: aryan.

Reading: a court session (its hit table through coach.hits.load_table, its swing files through
coach.own_swing.load_swing), the pro-swing skeletons (data/processed/pro_shape, through the proshape
loaders), a fitted model, a swing file.

Writing: only a path the caller named with --out or --json, or the default folder
data/processed/frontier/ghostgen/ (git-ignored). guard() refuses anything under data/raw, data/processed/trials,
docs/showcase or the pro swings, anything else under data/processed (or the folder the pro_shape link points
into) outside this package's own folder, and an existing file outside that folder. Nothing here opens
data/processed/trials or an env file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from coach.baseline import is_training_drive
from coach.hits import REPO_ROOT, HitTable, HitTableError, finite, load_table
from coach.own_swing import load_swing
from measure.timing import moment_of_contact
from model.fix import contact_time

OUT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "ghostgen"
PRO_DIR = REPO_ROOT / "data" / "processed" / "pro_shape"
FORBIDDEN = (REPO_ROOT / "data" / "raw", REPO_ROOT / "data" / "processed" / "trials", REPO_ROOT / "docs" / "showcase")


class GhostIOError(ValueError):
    """A file this package needs is missing or unreadable, or a write would land where it must not."""


def _under(p: Path, root: Path) -> bool:
    return p == root or root in p.parents


def _show(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT)) if _under(p, REPO_ROOT) else str(p)


def guard(path: str | Path) -> Path:
    """The path, if this package may write there. Raises GhostIOError with the reason otherwise.

    Refused: anything under data/raw, data/processed/trials, docs/showcase or the pro swings; anything else
    under data/processed, or under the folder the pro_shape link points into, outside this package's own
    folder; and an existing file outside this package's own folder (ghostgen never overwrites a file it does
    not own). Both the path as given and the path with links followed are checked, so a link can't carry a
    write out of these rules."""
    given = Path(path).expanduser()
    given = Path(os.path.normpath(given if given.is_absolute() else Path.cwd() / given))
    found = given.resolve()
    processed = REPO_ROOT / "data" / "processed"
    data_roots = (processed, processed.resolve(), PRO_DIR.resolve().parent)  # the last: where the link points
    own = (OUT_DIR, OUT_DIR.resolve())
    for p in (given, found):
        for bad in FORBIDDEN + (PRO_DIR,):
            if _under(p, bad) or _under(p, bad.resolve()):
                raise GhostIOError(f"ghostgen never writes under {_show(bad)}: choose another --out "
                                   "path")
        inside = any(_under(p, root) for root in data_roots)
        if inside and not any(_under(p, root) for root in own):
            raise GhostIOError(f"{p} is under data/processed (or the data folder it links into), which belongs to "
                               f"the rest of Ghost: ghostgen writes there only inside "
                               f"{OUT_DIR.relative_to(REPO_ROOT)}. Choose another --out path")
    if found.name.startswith(".env"):
        raise GhostIOError("ghostgen never writes an env file")
    if found.is_file() and not any(_under(found, root) for root in own):
        raise GhostIOError(f"{found} already exists and is outside {OUT_DIR.relative_to(REPO_ROOT)}: ghostgen never "
                           "overwrites a file there. Choose a new --out path")
    return found


def write_json(path: str | Path, obj: Any) -> Path:
    """Write obj as JSON (no NaN allowed) to a guarded path: a temporary file beside it, then a rename."""
    p = guard(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def read_json(path: str | Path) -> Any:
    p = Path(path)
    if p.name.startswith(".env"):
        raise GhostIOError("ghostgen never reads an env file")
    if not p.is_file():
        raise GhostIOError(f"no file at {p}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GhostIOError(f"{p} is not readable JSON ({exc})") from exc


def model_path(session: str) -> Path:
    return OUT_DIR / session / "model.json"


def ghost_path(session: str, hit_id: str) -> Path:
    return OUT_DIR / session / f"{hit_id}-ghostgen.json"


# ---- a court session ---------------------------------------------------------------------------------------

def load_session(session: str, sessions_dir: Path | None = None) -> dict[str, Any]:
    """A session's training drives with their skeletons.

    Returns {"table", "hand" ("R" or "L"), "height_m", "swings": {hit_id: (swing, moment of contact)},
    "left_out": [(hit_id, why)]}. Training drives are the clean racket hits (coach.baseline.is_training_drive).
    """
    try:
        table: HitTable = load_table(session, sessions_dir)
    except HitTableError as exc:
        raise GhostIOError(f"session {session!r} can't be read: {exc}") from exc
    hand = "L" if str(table.geometry.hand).lower().startswith("l") else "R"
    height = finite((table.geometry.raw or {}).get("player_height_m"))
    swings: dict[str, tuple[dict[str, Any], float]] = {}
    left_out: list[tuple[str, str]] = []
    for row in table.rows:
        hid = str(row.get("hit_id"))
        if not is_training_drive(row):
            left_out.append((hid, "not a clean drive"))
            continue
        swing = load_swing(row, sessions_dir) if sessions_dir is not None else load_swing(row)
        if swing is None:
            left_out.append((hid, "no skeleton file"))
            continue
        swings[hid] = (swing, swing_contact(swing, row.get("t_contact_s")))
    return {"table": table, "hand": hand, "height_m": height, "swings": swings, "left_out": left_out}


def swing_contact(swing: dict[str, Any], t_contact_s: Any = None) -> float:
    """The moment of contact on a swing file's clock: the hit table's sound time less the sound's travel
    (measure.timing), else what the file itself records (model.fix.contact_time)."""
    hit = moment_of_contact(t_contact_s, swing)
    if hit is None:
        try:
            hit = contact_time(swing)
        except (KeyError, IndexError, TypeError, ValueError):
            hit = float("nan")
    return float(hit)


# ---- the pro-swing skeletons -------------------------------------------------------------------------------

def load_pro_index(root: Path = PRO_DIR) -> list[dict[str, Any]]:
    """swings.json: one dict per clip, each with its list of swing candidates."""
    data = read_json(Path(root) / "swings.json")
    if not isinstance(data, list):
        raise GhostIOError(f"{Path(root) / 'swings.json'} is not a list of clips")
    return data


def load_pro_raw(clip: str, root: Path = PRO_DIR) -> dict[str, Any] | None:
    """One clip's pose arrays through proshape.skeleton.load_raw, or None when the clip has no pose file."""
    from proshape.skeleton import load_raw

    path = Path(root) / "raw" / f"{clip}.npz"
    return load_raw(path) if path.is_file() else None


# ---- a MOCK session, for trying the commands and for the tests ---------------------------------------------

def write_mock_session(sessions_dir: str | Path, session: str, swings: list[dict[str, Any]],
                       height_m: float | None = None, hand: str = "R") -> Path:
    """Write MOCK swings as a session the repo's loaders can read: swings/<hit>.json (measure.hit_files) and a
    hits.parquet with every contract column (measure.build.write_table). Body columns are re-measured by
    model.fix.remeasure; every other column is empty. Never use this on a real session's folder."""
    from coach.hit_table import DEFAULT_PLAYER_ID, HIT_TABLE_COLUMNS
    from measure.build import write_table
    from measure.hit_files import write_swing
    from model.fix import remeasure

    base = guard(Path(sessions_dir) / session)
    if (base / "hits.parquet").exists():
        raise GhostIOError(f"{base} already holds a session: a MOCK session is only ever written to a new folder")
    rows = []
    for i, swing in enumerate(swings):
        swing = dict(swing, id=f"{session}-{i + 1:03d}")
        write_swing(session, swing, Path(sessions_dir))
        row: dict[str, Any] = {c: None for c in HIT_TABLE_COLUMNS}
        row.update(remeasure(swing, hand, height_m))
        meta = swing.get("metadata") or {}
        row.update({"hit_id": swing["id"], "session": session, "player_id": DEFAULT_PLAYER_ID, "block": "MOCK-1",
                    "hit_no": i + 1, "event": "drive", "clip": "MOCK", "contact_frame": int(swing["contactFrame"]),
                    "fps_real": float(swing["fps"]), "t_contact_s": float(meta.get("t_contact_s", meta.get("t_hit_s"))),
                    "scale_source": "height" if height_m else "assumed", "clean": True, "side_wall_first": False})
        rows.append(row)
    write_table(rows, base / "hits.parquet")
    return base
