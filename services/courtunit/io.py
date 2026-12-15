"""Every file courtunit reads or writes, and the paths it refuses. Owner: aryan.

Reads (read only): a frame (an image, or the first usable frame of a clip, through cv2), the GhostCapture sidecar
beside a clip (capture/sidecar.py) for its field of view, a clicks file (mapclick's pilot_eye_clicks.yaml or a
plain name: [u, v] mapping), a hit table (hits.parquet or a CSV) and a radar CSV. Writes: a JSON report or a radar
CSV template, only where --json or --out says, never over an existing file, never under data/raw,
data/processed/trials or docs/showcase. Nothing under data/processed/trials is ever opened (the blind trials' order).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from courtunit.errors import BadFrameError, InputError, UnsafePathError

REPO = Path(__file__).resolve().parents[2]
NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
FIRST_SECONDS = 5.0  # a clip's frames are tried from its start for this long, 4 a second. ASSUMED
TRIES_PER_SECOND = 4


def _under(path: Path, parts: tuple[str, ...]) -> bool:
    p = path.expanduser().resolve().as_posix().lower() + "/"
    return any("/" + part.lower() + "/" in p for part in parts)


def check_read(path: str | Path) -> Path:
    p = Path(path)
    if _under(p, NO_READ):
        raise UnsafePathError(f"{p} is under data/processed/trials, which courtunit never opens (blind trials)")
    if not p.exists():
        raise InputError(f"{p} does not exist: check the path")
    return p


def check_write(path: str | Path) -> Path:
    p = Path(path)
    if _under(p, NO_WRITE):
        raise UnsafePathError(f"{p} is under data/raw, data/processed/trials or docs/showcase: courtunit never "
                              "writes there. Give another --json or --out path")
    if p.exists() or p.is_symlink():
        raise UnsafePathError(f"{p} already exists: courtunit never overwrites a file. Give a new name")
    return p


def write_text(path: str | Path, text: str) -> Path:
    p = check_write(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def write_json(path: str | Path, obj: dict) -> Path:
    return write_text(path, json.dumps(_clean({**obj, "report_only": True}), indent=2) + "\n")


def is_image(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def read_image(path: str | Path) -> np.ndarray:
    import cv2

    p = check_read(path)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise InputError(f"{p.name} could not be read as an image: use a PNG or JPEG frame, or the clip itself")
    return img


def first_good_frame(path: str | Path, use: Callable[[np.ndarray], Any]) -> tuple[np.ndarray, Any, dict]:
    """The first frame of a clip (or the image) for which use(frame) does not raise BadFrameError, use's result, and
    where it came from. Raises the last frame's BadFrameError, with how many frames were tried, if none is usable."""
    p = check_read(path)
    if is_image(p):
        img = read_image(p)
        return img, use(img), {"source": p.name, "frame": None}
    import cv2

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise InputError(f"{p.name} could not be opened as a clip or an image: use a .MOV/.MP4 clip or a PNG/JPEG "
                         "frame")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        step = max(1, int(round(fps / TRIES_PER_SECOND)))
        last: BadFrameError | None = None
        tried, i = 0, 0
        while i <= FIRST_SECONDS * fps:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                tried += 1
                try:
                    return frame, use(frame), {"source": p.name, "frame": i, "fps": round(float(fps), 2)}
                except BadFrameError as exc:
                    last = exc
            i += 1
    finally:
        cap.release()
    if last is None:
        raise InputError(f"{p.name} has no frames that could be read")
    raise BadFrameError(f"none of the {tried} frames tried in the first {FIRST_SECONDS:.0f} s of {p.name} could be "
                        f"used; the last one: {last}")


def sidecar_fov(clip: str | Path) -> tuple[float | None, str]:
    """The field of view in the GhostCapture sidecar beside a clip, or (None, why not)."""
    from capture.sidecar import load_sidecar, sidecar_for

    side = sidecar_for(check_read(clip))
    if side is None:
        return None, "no GhostCapture sidecar beside the clip"
    try:
        fov = (load_sidecar(check_read(side)).get("video") or {}).get("field_of_view_deg")
        fov = float(fov)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        return None, f"the sidecar {side.name} has no usable video.field_of_view_deg ({exc})"
    if not (20.0 <= fov <= 130.0):
        return None, f"the sidecar's field of view {fov} deg is not believable"
    return fov, f"sidecar {side.name}"


def read_clicks(path: str | Path, spot: str, known: set[str]) -> tuple[dict[str, list[float]], list[str]]:
    """Clicked court points {name: [u, v]} from mapclick's pilot_eye_clicks.yaml (wall_px and floor_px for the
    spot) or from a plain YAML or JSON mapping {name: [u, v]} (optionally under `points:`), and the names a person
    marked as not in view (a top-level `not_in_view:` list). Unknown names are refused, so a typo is not dropped."""
    import yaml

    p = check_read(path)
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise InputError(f"{p.name} could not be read as YAML or JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise InputError(f"{p.name} must be a mapping of point names to [u, v] pixels")
    raw: dict[str, Any] = {}
    if "wall_px" in data or "floor_px" in data:
        for block in ("wall_px", "floor_px"):
            spots = data.get(block) or {}
            if spots and spot not in spots:
                raise InputError(f"{p.name} has no {block} block for spot {spot!r} (it has {sorted(spots)}): "
                                 "give --spot")
            raw.update({k: v for k, v in (spots.get(spot) or {}).items() if k in known})
    else:
        body = {k: v for k, v in data.get("points", data).items() if k != "not_in_view"}
        bad = [k for k in body if k not in known]
        if bad:
            raise InputError(f"{p.name} names points courtunit does not know: {', '.join(map(str, bad))}. Known: "
                             + ", ".join(sorted(known)))
        raw = dict(body)
    out = {}
    for k, v in raw.items():
        if v is None:
            continue
        if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)):
            raise InputError(f"{p.name}: point {k} must be [u, v] pixels, not {v!r}")
        out[k] = [float(v[0]), float(v[1])]
    missing = [str(m) for m in (data.get("not_in_view") or [])]
    bad = [m for m in missing if m not in known]
    if bad:
        raise InputError(f"{p.name}: not_in_view names points courtunit does not know: {', '.join(bad)}")
    if not out and not missing:
        raise InputError(f"{p.name} holds no clicked points")
    return out, missing


def read_table(path: str | Path) -> Any:
    """A hit table: hits.parquet (from measure.build) or a CSV with the same columns."""
    import pandas as pd

    p = check_read(path)
    try:
        if p.suffix.lower() == ".parquet":
            return pd.read_parquet(p)
        return pd.read_csv(p)
    except Exception as exc:  # noqa: BLE001 - any reader error becomes one plain message
        raise InputError(f"{p.name} could not be read as a hit table (parquet or CSV): {exc}") from exc


def read_radar(path: str | Path) -> Any:
    import pandas as pd

    p = check_read(path)
    try:
        return pd.read_csv(p, comment="#", skipinitialspace=True)
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"{p.name} could not be read as a CSV: {exc}") from exc
