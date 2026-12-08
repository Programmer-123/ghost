"""Every file autocal reads or writes, and the paths it refuses. Owner: aryan.

Reads (all read only): a clip's frames through the repo's own frame reader (measure/wall_point.py read_windows,
autorotated as the wall clicks are), the GhostCapture sidecar beside a clip (capture/sidecar.py) for its field of
view, a session's session.yaml (acoustic/geometry.py load_geometry) and pilot_eye.yaml (measure/pilot.py
load_eye). Writes: reports and suggestions only to a path given with --out or --json (default
data/processed/frontier/autocal/, which git ignores). A path under data/raw, data/processed/trials or
docs/showcase is refused for writing, and anything under data/processed/trials is refused for reading too
(it holds the blind trials' order), after resolving symlinks and ignoring case. The guard runs on every file
actually opened, not only on its folder, so a file that is a symlink into a refused place is refused before it
is opened. A file is never overwritten: each output is created new (O_EXCL), and an output path that exists or
is a symlink is refused.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from autocal.errors import BadInputError, InputError, UnsafePathError

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = REPO / "data" / "processed" / "frontier" / "autocal"
NO_WRITE = ("data/raw", "data/processed/trials", "docs/showcase")
NO_READ = ("data/processed/trials",)
VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".MOV", ".MP4", ".M4V")


def _norm(path: str | Path) -> str:
    return Path(path).expanduser().resolve().as_posix().lower() + "/"


def check_read(path: str | Path) -> Path:
    """The path, unless it lies under data/processed/trials (never opened, not even to look)."""
    posix = _norm(path)
    for bad in NO_READ:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"autocal never opens anything under {bad} (the blind trials' files): choose a "
                                  "session folder under data/raw/sessions")
    return Path(path).expanduser()


def check_out(path: str | Path) -> Path:
    """The resolved path, unless it is somewhere autocal must never write."""
    posix = _norm(path)
    for bad in NO_WRITE:
        if f"/{bad}/" in posix:
            raise UnsafePathError(f"autocal never writes under {bad}: give --out or --json a folder outside it, "
                                  f"such as {DEFAULT_OUT_DIR}")
    if "/data/processed/" in posix and "/data/processed/frontier/" not in posix:
        raise UnsafePathError("under data/processed, autocal writes only inside data/processed/frontier/: choose a "
                              "path there, or outside data/")
    return Path(path).expanduser().resolve()


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def check_new_file(path: str | Path) -> Path:
    """The resolved path of a file autocal is about to create: refused when the path is a symlink, already
    exists, or (after resolving its folder) lies where autocal never writes."""
    given = Path(path).expanduser()
    if given.is_symlink():
        raise UnsafePathError(f"{given} is a symlink: autocal writes only new, plain files; choose a new path")
    p = check_out(given)
    if given.exists() or p.exists():
        raise InputError(f"{p} exists: autocal never overwrites a file; choose a new path")
    return p


def _create(p: Path, text: str) -> None:
    """Write text to a file that must not exist yet (O_EXCL: no overwrite, no following a symlink)."""
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def _json_text(report: dict[str, Any]) -> str:
    if report.get("report_only") is not True or not report.get("label"):
        raise InputError("an autocal report must carry \"report_only\": true and a label before it is written")
    return json.dumps(_plain(report), indent=2, allow_nan=False) + "\n"


def write_json(path: str | Path, report: dict[str, Any]) -> Path:
    """Write a labelled, report-only JSON report to a new file and return where it went."""
    text = _json_text(report)
    p = check_new_file(path)
    if p.suffix.lower() != ".json":
        raise InputError(f"reports are JSON: give a path that ends in .json, not {p.name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        _create(p, text)
    except FileExistsError as exc:
        raise InputError(f"{p} exists: autocal never overwrites a file; choose a new path") from exc
    return p


def write_suggestion(out_dir: str | Path, report: dict[str, Any], yaml_text: str) -> tuple[Path, Path]:
    """New files suggested.json and suggested.yaml in out_dir (a folder autocal may write to). Both paths are
    checked before either is written, so a refusal writes nothing."""
    d = check_out(out_dir)
    if d.suffix:
        raise InputError(f"--out is a folder for suggested.json and suggested.yaml, not a file ({d.name})")
    text = _json_text(report)
    j, y = check_new_file(d / "suggested.json"), check_new_file(d / "suggested.yaml")
    d.mkdir(parents=True, exist_ok=True)
    try:
        _create(j, text)
    except FileExistsError as exc:
        raise InputError(f"{j} exists: autocal never overwrites a file; choose a new path") from exc
    try:
        _create(y, yaml_text)
    except FileExistsError as exc:
        j.unlink()  # the json this call just created; nothing else is ever removed
        raise InputError(f"{y} exists: autocal never overwrites a file; choose a new path") from exc
    return j, y


def sidecar_fov(clip: str | Path) -> tuple[float | None, str]:
    """The field of view in the GhostCapture sidecar beside a clip, or (None, why not)."""
    from capture.sidecar import load_sidecar, sidecar_for

    side = sidecar_for(check_read(clip))
    if side is None:
        return None, "no GhostCapture sidecar beside the clip"
    check_read(side)  # the sidecar file itself, symlinks resolved, before it is opened
    try:
        fov = (load_sidecar(side).get("video") or {}).get("field_of_view_deg")
    except (OSError, ValueError) as exc:
        return None, f"the sidecar {side.name} could not be read ({exc})"
    if fov is None or not (10.0 < float(fov) < 150.0):
        return None, f"the sidecar {side.name} has no usable video.field_of_view_deg"
    return float(fov), f"sidecar {side.name}: video.field_of_view_deg {float(fov):.1f}"


def read_frames(clip: str | Path, n: int = 7, span: int = 2400) -> list[np.ndarray]:
    """n frames spread over the clip's first `span` frames, grey, autorotated, through measure/wall_point.py."""
    import cv2

    from measure.wall_point import read_windows

    clip = check_read(clip)
    if not Path(clip).is_file():
        raise InputError(f"the clip {clip} does not exist")
    cap = cv2.VideoCapture(str(clip))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if count <= 0:
        raise InputError(f"could not read the frame count of {clip}")
    top = min(count, span) - 1
    picks = sorted({int(round(v)) for v in np.linspace(0, top, max(1, n))})
    frames: list[np.ndarray] = []
    for _k, _idx, grey in read_windows(Path(clip), [(i, i) for i in picks], count):
        frames += [g for g in grey if g.size > 1]
    if not frames:
        raise InputError(f"no frames could be read from {clip}")
    return frames


def read_image(path: str | Path) -> np.ndarray:
    """One still frame (PNG or JPEG) as BGR."""
    import cv2

    p = check_read(path)
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise InputError(f"could not read the image {p}")
    return img


def find_clip(phone_dir: Path, name: str) -> Path | None:
    """The clip of that name (any case, any video suffix) in a session's phone folder."""
    stem = Path(str(name)).stem.lower()
    if not phone_dir.is_dir():
        return None
    for p in sorted(phone_dir.iterdir()):
        if p.suffix in VIDEO_SUFFIXES and p.stem.lower() == stem:
            return p
    return None


def read_session(folder: str | Path) -> dict[str, Any]:
    """A session folder's tape-measured references: {"geometry", "raw", "eye", "phone_dir"} (read only)."""
    from acoustic.geometry import load_geometry
    from measure.pilot import load_eye

    import yaml

    d = check_read(folder)
    if not d.exists():
        raise BadInputError(f"the session folder {d} does not exist")
    if not d.is_dir():
        raise BadInputError(f"{d} is a file, not a session folder")
    yml = d / "session.yaml"
    check_read(yml)  # every file is guarded itself: a session.yaml that links into the trials is never opened
    check_read(d / "pilot_eye.yaml")
    check_read(d / "phone")
    if not yml.is_file():
        raise InputError(f"{d} has no session.yaml, so there is no tape-measured phone position to compare with")
    try:
        geo = load_geometry(yml)
        eye = load_eye(d)
    except yaml.YAMLError as exc:
        raise BadInputError(f"a YAML file in {d} will not parse: {str(exc).splitlines()[0]}") from exc
    return {"geometry": geo, "raw": geo.raw, "eye": eye, "phone_dir": d / "phone"}
