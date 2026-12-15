"""The contact frame of two drives, cut from the player's own clip, as small JPEG data URIs. Owner: aryan.

    python -m report build ... --video <clip>    (and report session ... --video <clip>)

The hit table names each drive's clip (`clip`) and its frame at the moment of contact (`contact_frame`, the
racket sound's time less its travel, measure/timing.py; docs/showcase/SHOWCASE.md). The clip is decoded in order
from its first frame and never seeks (grab every frame, retrieve only the wanted ones), autorotated as it plays,
as shotq and synthview read clips: a seek with CAP_PROP_POS_FRAMES can land off on a clip with dropped frames. So
frame k here is frame k of the same ordered frame table measure uses.

`--video` is one clip or the folder holding the session's clips (or its phone/). A frame is used only when the
drive's clip is the given clip (by file name, case ignored; a row with no clip name is taken to be in it) or is
found by name in the given folder. Otherwise, or when the frame is past the clip's end, the page says why and
shows the skeletons alone. Nothing is written to disk: the JPEGs live only inside report.html, never in report.json.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from report.ledger import finite

WIDTH = 300  # pixels across each still
JPEG_QUALITY = 72


VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v")


def _clip_for(row: dict[str, Any], video: Path) -> tuple[Path | None, str]:
    """The clip holding this drive: the given file when the row's clip is it (or the row names none), else, when
    a folder is given, the file in it (or its phone/) with the row's clip name, case ignored."""
    clip = str(row.get("clip") or "").strip()
    name = Path(clip).name.lower()
    if video.is_dir():
        if not name:
            return None, f"drive {row.get('hit_id')} names no clip in the hit table"
        for sub in (video / "phone", video):
            if sub.is_dir():
                for c in sorted(sub.iterdir()):
                    if c.name.lower() == name and c.suffix.lower() in VIDEO_SUFFIXES:
                        return c, ""
        return None, f"drive {row.get('hit_id')} is in clip {Path(clip).name}, not in {video.name}"
    if name and name != video.name.lower():
        return None, f"drive {row.get('hit_id')} is in clip {Path(clip).name}, not {video.name}"
    if not video.is_file():
        return None, f"{video.name} is not a file"
    return video, ""


def _frame_of(row: dict[str, Any]) -> int | None:
    f = finite(row.get("contact_frame"))
    return None if f is None or f < 0 or f != int(f) else int(f)


def _jpeg(img: Any) -> str:
    import cv2

    h, w = img.shape[:2]
    if w != WIDTH:
        img = cv2.resize(img, (WIDTH, max(2, int(round(h * WIDTH / w)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise ValueError("could not encode the frame as JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _read(clip: Path, want: dict[int, list[str]], out: dict[str, Any]) -> None:
    """Decode clip in order up to the last wanted frame, filling out[name]["src"] (or "why")."""
    import cv2

    cap = cv2.VideoCapture(str(clip))
    auto = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", None)
    if auto is not None:
        cap.set(auto, 1)
    try:
        if not cap.isOpened():
            for names in want.values():
                for name in names:
                    out[name]["why"] = f"{clip.name} could not be opened as a video"
            return
        top = max(want)
        for i in range(top + 1):
            if not cap.grab():
                break
            if i in want:
                ok, img = cap.retrieve()
                for name in want.pop(i):
                    if ok and img is not None:
                        out[name]["src"] = _jpeg(img)
                    else:
                        out[name]["why"] = f"its contact frame in {clip.name} could not be decoded"
    finally:
        cap.release()
    for names in want.values():
        for name in names:
            out[name]["why"] = f"{clip.name} ends before this drive's contact frame"


def contact_stills(video: str | Path, rows: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """{name: {"hit_id", "clip", "frame", "src"} or {..., "why"}} for each named row (e.g. typical, best).
    video: the clip, or a folder holding the session's clips."""
    path = Path(video).expanduser()
    out: dict[str, Any] = {"video": path.name}
    if not path.exists():
        out["why"] = f"{path.name} is not a file or folder"
        return out
    by_clip: dict[Path, dict[int, list[str]]] = {}
    for name, row in rows.items():
        if row is None:
            continue
        clip, why = _clip_for(row, path)
        f = _frame_of(row)
        out[name] = {"hit_id": str(row.get("hit_id")), "clip": None if clip is None else clip.name, "frame": f}
        if clip is None:
            out[name]["why"] = why
        elif f is None:
            out[name]["why"] = f"drive {row.get('hit_id')} has no contact frame in the hit table"
        else:
            by_clip.setdefault(clip, {}).setdefault(f, []).append(name)
    for clip, want in by_clip.items():
        _read(clip, want, out)
    return out


__all__ = ["contact_stills"]
