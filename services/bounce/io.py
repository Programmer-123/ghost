"""Every file bounce reads or writes: the session, its clips, hit table, floor clicks, sounds, outputs. Owner: aryan.

Reads (all read only): session.yaml, pilot_eye.yaml (its optional floor_px block), a floor clicks file, an
autocal suggested.json, the hit table (hits.parquet), the clip's frames (measure.wall_point.read_windows: every frame
decoded in order, so a frame number never lands a frame off) and frame clock (measure.pilot.default_frame_clock),
and the clip's sounds (acoustic.run.analyse, for the floor sound after each wall sound). data/processed/trials is
never opened.

Writes: only inside the --out folder, never inside data/raw, any folder named raw or trials, docs/showcase or the
session folder, and never over an existing file (a new --out each run).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "data" / "processed" / "frontier" / "bounce"
VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".avi")
FLOOR_KEY = "floor_px"
MATCH_WALL_S = 0.03  # a floor sound belongs to the hit whose wall sound acoustic heard within this of the table's


class BounceIOError(ValueError):
    """A file that cannot be read, or a place bounce will not write."""


def _parts(p: Path) -> tuple[str, ...]:
    return tuple(x.lower() for x in p.resolve().parts)


def check_read(path: str | Path) -> Path:
    p = Path(path).expanduser()
    parts = _parts(p)
    if any(parts[i] == "processed" and i + 1 < len(parts) and parts[i + 1] == "trials" for i in range(len(parts))):
        raise BounceIOError(f"{p}: bounce never opens data/processed/trials")
    return p


def check_out(path: str | Path, session: Path | None = None) -> Path:
    """The --out folder, refused when it is somewhere bounce must not write."""
    p = Path(path).expanduser().resolve()
    parts = _parts(p)
    if "raw" in parts or "trials" in parts:
        raise BounceIOError(f"{p}: bounce never writes inside a raw or trials folder; give another --out")
    if (REPO / "docs" / "showcase").resolve() in (p, *p.parents):
        raise BounceIOError(f"{p}: bounce never writes in docs/showcase")
    if session is not None and session.resolve() in (p, *p.parents):
        raise BounceIOError(f"{p}: bounce never writes inside the session folder; give another --out")
    return p


OUTPUT_GLOBS = ("bounces.json", "report.txt", "bounce-sheet-*.jpg")


def existing_outputs(out_dir: Path) -> list[Path]:
    """Outputs a run would write that are already in out_dir (checked before any work: never overwrite)."""
    if not out_dir.is_dir():
        return []
    return sorted(q for g in OUTPUT_GLOBS for q in out_dir.glob(g))


def summaries(folder: Path, hits_path: Path | None) -> list[dict[str, Any]]:
    """The session's build summaries: data/processed/sessions/<name>/summary.json, and the one beside --hits."""
    from measure.fixes import processed_dir_for

    places = [q for q in (processed_dir_for(folder), hits_path.parent if hits_path else None) if q is not None]
    out: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for q in places:
        f = (q / "summary.json").resolve()
        if f in seen or not f.is_file():
            continue
        seen.add(f)
        try:
            data = json.loads(check_read(f).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            out.append(data)
    return out


def is_mock(raw: dict[str, Any], sums: list[dict[str, Any]], forced: bool = False) -> bool:
    """The repo's mock rule (as measure/pilot.py and measure/wall_point.py): --mock, session.yaml mock: true, a
    build summary labelled MOCK, or any mock recording in it."""
    return bool(forced or raw.get("mock") or any(
        str(sm.get("label", "")).upper() == "MOCK" or any(bool(r.get("mock")) for r in (sm.get("recordings") or [])
                                                          if isinstance(r, dict))
        for sm in sums))


def write_new(path: Path, data: bytes | str) -> Path:
    """Create path (refuses to overwrite)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "xb" if isinstance(data, bytes) else "x"
    try:
        with open(path, mode, **({} if isinstance(data, bytes) else {"encoding": "utf-8"})) as f:
            f.write(data)
    except FileExistsError as exc:
        raise BounceIOError(f"{path} already exists: bounce never overwrites, give a new --out") from exc
    return path


def plain(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not math.isfinite(f) else f
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json(path: Path, report: dict[str, Any]) -> Path:
    return write_new(path, json.dumps(plain(report), indent=1) + "\n")


def read_yaml(path: Path) -> dict[str, Any]:
    import yaml

    p = check_read(path)
    if not p.is_file():
        raise BounceIOError(f"{p}: no such file")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise BounceIOError(f"{p}: expected a mapping at the top level")
    return data


def read_session(folder: Path) -> dict[str, Any]:
    p = check_read(folder)
    if not (p / "session.yaml").is_file():
        raise BounceIOError(f"{p}: no session.yaml (give the session folder)")
    return read_yaml(p / "session.yaml")


def read_eye(folder: Path) -> dict[str, Any]:
    p = check_read(folder) / "pilot_eye.yaml"
    return read_yaml(p) if p.is_file() else {}


def floor_block(eye: dict[str, Any], spot: str) -> Any:
    block = eye.get(FLOOR_KEY)
    if not isinstance(block, dict):
        return None
    return {str(k).strip().upper(): v for k, v in block.items()}.get(spot.strip().upper())


def find_clip(folder: Path, name: str) -> Path | None:
    stem = Path(str(name)).stem.lower()
    for sub in (folder / "phone", folder):
        if sub.is_dir():
            for c in sorted(sub.iterdir()):
                if c.suffix.lower() in VIDEO_SUFFIXES and c.stem.lower() == stem:
                    return c
    return None


def read_hits(path: Path) -> list[dict[str, Any]]:
    from coach.hits import read_parquet

    p = check_read(path)
    if not p.is_file():
        raise BounceIOError(f"{p}: no hit table (build the session with python -m measure.build, or give --hits)")
    return read_parquet(p)


def default_hits(folder: Path) -> Path:
    from measure.fixes import processed_dir_for

    proc = processed_dir_for(folder)
    if proc is None:
        raise BounceIOError(f"{folder} is not under data/raw/sessions: give --hits <hits.parquet>")
    return proc / "hits.parquet"


def read_json(path: Path) -> dict[str, Any]:
    p = check_read(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BounceIOError(f"{p}: cannot read it as JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise BounceIOError(f"{p}: expected a JSON object")
    return data


def frame_clock(clip: Path) -> Any:
    from measure.pilot import default_frame_clock

    return default_frame_clock(check_read(clip))


def frame_size(clip: Path) -> tuple[int, int]:
    """(width, height) as the video plays (autorotated, as the clicks are made)."""
    import cv2

    cap = cv2.VideoCapture(str(check_read(clip)))
    try:
        auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        if auto is not None:
            cap.set(auto, 1)
        ok, img = cap.read()
        if not ok or img is None:
            raise BounceIOError(f"can't read the video of {clip.name}")
        return int(img.shape[1]), int(img.shape[0])
    finally:
        cap.release()


def reader() -> Any:
    from measure.wall_point import read_windows

    return read_windows


def floor_sounds(clip: Path, session_yaml: Path, t_walls: list[float | None]) -> tuple[list[float | None], str]:
    """The floor sound acoustic heard after each table wall time (None when none), and what was done."""
    try:
        from acoustic.geometry import load_geometry
        from acoustic.run import analyse

        res = analyse(check_read(clip), load_geometry(session_yaml))
    except Exception as exc:  # noqa: BLE001 - the sound is a soft prior only; without it the video decides alone
        return [None] * len(t_walls), f"acoustic failed ({type(exc).__name__}): no floor sound prior"
    heard = [(h.get("t_wall_s"), h.get("t_floor_s")) for h in res.get("hits", [])]
    out: list[float | None] = []
    for tw in t_walls:
        best = None
        if tw is not None:
            cands = [(abs(float(w) - tw), f) for w, f in heard if w is not None]
            if cands:
                d, f = min(cands, key=lambda x: x[0])
                best = float(f) if d <= MATCH_WALL_S and f is not None else None
        out.append(best)
    return out, f"acoustic.run on {clip.name}: {sum(v is not None for v in out)} floor sounds matched"


def write_sheets(rows_img: list[np.ndarray], folder: Path, stem: str, title: str, per_sheet: int = 6) -> list[Path]:
    import cv2

    paths = []
    for s in range(0, len(rows_img), per_sheet):
        part = rows_img[s:s + per_sheet]
        width = max(r.shape[1] for r in part)
        part = [np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in part]
        head = np.zeros((26, width, 3), np.uint8)
        cv2.putText(head, title[:120], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", np.concatenate([head, *part], axis=0), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            paths.append(write_new(folder / f"{stem}-{s // per_sheet + 1:02d}.jpg", buf.tobytes()))
    return paths
