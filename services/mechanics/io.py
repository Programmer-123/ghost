"""Every file the mechanics package reads or writes goes through here. Owner: aryan.

Reads: swing files (JSON), a watch window for one hit (JSON), and hit tables through coach.hits.load_table.
Writes: a report as JSON, only to the path the caller names (the commands default to
data/processed/frontier/mechanics/, which git ignores). Nothing here writes under data/raw, replaces a file
the measuring step wrote, or opens data/processed/trials.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mechanics.errors import MechanicsError, SwingFileError

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO / "data" / "processed" / "frontier" / "mechanics"
N_JOINTS = 33
FORBIDDEN = ("data/raw", "data/processed/trials", "docs/showcase")


def read_json(path: str | Path, what: str = "file") -> Any:
    """Parse a JSON file, with plain words when it is missing or damaged."""
    p = Path(path)
    if not p.is_file():
        raise SwingFileError(f"no {what} at {p}: check the path")
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SwingFileError(f"the {what} at {p} is not valid JSON ({exc}): write it again") from exc


def read_swing(path: str | Path) -> dict[str, Any]:
    """A Swing dict (lib/ghost/types.ts) from a swing file, checked for the shape the chain needs."""
    swing = read_json(path, "swing file")
    frames = swing.get("frames") if isinstance(swing, dict) else None
    if not isinstance(frames, list) or not frames:
        raise SwingFileError(f"{path} has no frames: it is not a swing file")
    for i, frame in enumerate(frames):
        joints = frame.get("joints") if isinstance(frame, dict) else None
        if not isinstance(joints, list) or len(joints) != N_JOINTS or any(len(j) != 3 for j in joints):
            raise SwingFileError(f"frame {i} of {path} does not hold {N_JOINTS} joints of x, y, z: the file is "
                                 "not a swing file, or it is damaged")
    return swing


def read_watch_window(path: str | Path) -> dict[str, Any]:
    """A watch series around one hit: {"t_s": seconds from contact, "roll_rate_dps" or "roll_deg"}.

    The file holds "t_ms" (or "t_s") from contact and "roll_rate_dps" and/or "roll_deg", as lists of equal
    length (wrist.metrics.roll_series writes t_ms and roll_deg)."""
    raw = read_json(path, "watch window")
    if not isinstance(raw, dict):
        raise SwingFileError(f"the watch window at {path} must be a JSON object with t_ms and roll_rate_dps or "
                             "roll_deg")
    if raw.get("t_s") is not None:
        t = np.asarray(raw["t_s"], dtype=float)
    elif raw.get("t_ms") is not None:
        t = np.asarray(raw["t_ms"], dtype=float) / 1000.0
    else:
        raise SwingFileError(f"the watch window at {path} has no t_ms: it needs sample times from contact")
    out: dict[str, Any] = {"t_s": t, "roll_rate_dps": None, "roll_deg": None}
    for key in ("roll_rate_dps", "roll_deg"):
        if raw.get(key) is not None:
            values = np.asarray(raw[key], dtype=float)
            if values.shape != t.shape:
                raise SwingFileError(f"{key} in {path} has {values.size} samples but there are {t.size} times")
            out[key] = values
    if out["roll_rate_dps"] is None and out["roll_deg"] is None:
        raise SwingFileError(f"the watch window at {path} has neither roll_rate_dps nor roll_deg")
    if t.size < 5 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
        raise SwingFileError(f"the watch window at {path} needs at least 5 samples at increasing times")
    return out


def read_watch_windows(path: str | Path) -> list[dict[str, Any]]:
    """Watch windows for the direct check, one per hit: [{"hit_id", "block", "t_s", "roll_rate_dps"}, ...].

    The file is a JSON object {"hits": [...]} (or the list itself). Each hit holds "block", sample times from
    contact as "t_ms" or "t_s", and "roll_rate_dps", lists of equal length at increasing times."""
    raw = read_json(path, "watch windows file")
    hits = raw.get("hits") if isinstance(raw, dict) else raw
    if not isinstance(hits, list) or not hits:
        raise SwingFileError(f"{path} holds no hits: it needs "
                             '{"hits": [{"block", "t_ms", "roll_rate_dps"}, ...]}')
    out = []
    for i, hit in enumerate(hits):
        if not isinstance(hit, dict) or hit.get("roll_rate_dps") is None:
            raise SwingFileError(f"hit {i} of {path} has no roll_rate_dps")
        t = hit.get("t_s")
        t = np.asarray(t, dtype=float) if t is not None else np.asarray(hit.get("t_ms", []), dtype=float) / 1000.0
        rate = np.asarray(hit["roll_rate_dps"], dtype=float)
        if t.size < 5 or t.shape != rate.shape or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
            raise SwingFileError(f"hit {i} of {path} needs at least 5 samples at increasing times, as many as its "
                                 "roll rates")
        out.append({"hit_id": hit.get("hit_id"), "block": str(hit.get("block")), "t_s": t, "roll_rate_dps": rate})
    return out


def session_exists(name: str, sessions_dir: Path | None = None) -> bool:
    """True when data/processed/sessions/<name>/hits.parquet is there (only its presence is checked)."""
    from coach.hits import PROCESSED_SESSIONS

    if not name or "/" in name or name.startswith("."):
        return False
    return ((PROCESSED_SESSIONS if sessions_dir is None else Path(sessions_dir)) / name / "hits.parquet").is_file()


def load_tables(sessions: list[str], sessions_dir: Path | None = None) -> list[Any]:
    """The hit tables of these sessions, each through coach.hits.load_table (data/processed/sessions/<name>)."""
    from coach.hits import HitTableError, load_table

    if not sessions:
        raise MechanicsError("name at least one session")
    tables = []
    for name in sessions:
        if not name or "/" in name or name.startswith("."):
            raise MechanicsError(f"{name!r} is not a session name: give the folder's name under "
                                 "data/processed/sessions")
        try:
            tables.append(load_table(name, sessions_dir))
        except HitTableError as exc:
            raise MechanicsError(f"session {name}: {exc}. Run the measuring step for it first.") from exc
    return tables


def synthetic_tables(null: bool = False, seed: int = 0) -> list[Any]:
    """model.synthetic's made-up session (MOCK), or its null variant where nothing in the swing predicts the ball."""
    from model import synthetic

    return [synthetic.session(seed=seed, null=null)]


def _plain(value: Any) -> Any:
    """A JSON-safe copy: numpy numbers and arrays become plain ones, and a number that is not finite becomes null."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def write_report(path: str | Path, report: dict[str, Any]) -> Path:
    """Write a report as JSON to `path` and return where it went. The report must say "report_only": true and
    carry a label. A path under data/raw, data/processed/trials or docs/showcase is refused, and so is any path
    under data/processed that is not under data/processed/frontier."""
    if report.get("report_only") is not True or not report.get("label"):
        raise MechanicsError("a mechanics report must carry \"report_only\": true and a label before it is written")
    p = Path(path).expanduser().resolve()
    posix = p.as_posix()
    for bad in FORBIDDEN:
        if f"/{bad}/" in posix + "/":
            raise MechanicsError(f"mechanics never writes under {bad}: choose another path for --json")
    if "/data/processed/" in posix + "/" and "/data/processed/frontier/" not in posix + "/":
        raise MechanicsError("under data/processed, mechanics writes only inside data/processed/frontier/ (the "
                             "measuring step owns the rest): choose a path there, or outside data/")
    if p.suffix.lower() != ".json":
        raise MechanicsError(f"reports are JSON: give --json a path that ends in .json, not {p.name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(_plain(report), indent=2, allow_nan=False) + "\n")
    return p


__all__ = ["DEFAULT_OUT_DIR", "REPO", "load_tables", "read_json", "read_swing", "read_watch_window",
           "read_watch_windows", "session_exists", "synthetic_tables", "write_report"]
