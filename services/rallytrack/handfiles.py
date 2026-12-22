"""The two hand-made files, as text, and their one safe write: court_clicks.yaml (SPEC 4.1) and rally_marks.yaml
(SPEC 8.3). Owner: aryan.

The pages write these files beside the clip, where `run` and `validate --real` look for them (the session folder or
its phone/ folder). A write is an exclusive create. A file that is already there is never overwritten silently: the
page must be told to replace it, the file must not have changed since the page read it, a backup
(<name>.bak-<UTC time>) is made first by exclusive create, and the new text goes in through a temporary file and
one rename. After the write the file is read back through io.py's own reader; if that fails, the old file is put
back (or the new one removed). Never under data/processed/trials or docs/showcase, never through a link.

rally_marks.yaml holds SPEC 8.3's keys and one more, optional, per bounce: `frame`, the frame where the person
marked it (the only instant a bounce marked not seen has; R1f uses it so that a reported bounce there is not called
false). When a session folder's rally_marks.yaml already belongs to another clip, a second clip's marks go to
rally_marks-<clip stem>.yaml beside it; the real scorer reads both names.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import core
from . import io as rio
from .core import InputError

SHOWCASE = rio.REPO / "docs" / "showcase"
CLICKS_SOURCE = "hand-clicked on the rallytrack click page"
MARKS_SOURCE = "hand-clicked on the rallytrack marks page"


def check_by(name: str | None) -> str:
    """The person who clicks, as clicked_by: a name, never a machine's word (core.MACHINE_WORDS)."""
    by = (name or "").strip()
    if not by:
        raise InputError("--by: give the name of the person who will click (it is written as clicked_by)")
    if any(w in by.lower() for w in core.MACHINE_WORDS) or len(by) > 60 or any(c in by for c in "\n\r:#\"'"):
        raise InputError(f"--by {name!r}: give a person's plain name; a machine never fills these clicks")
    return by


def clip_path(clip: str | Path) -> Path:
    """A clip to click on: guarded (never data/processed/trials), a file, a video suffix."""
    p = rio.check_read(clip)
    if not p.is_file():
        raise InputError(f"{clip}: no such clip")
    if p.suffix.lower() not in rio.CLIP_SUFFIXES:
        raise InputError(f"{clip}: a clip is {', '.join(rio.CLIP_SUFFIXES)}")
    return p


def target_beside(clip: Path, name: str) -> Path:
    """Where a hand-made file for this clip goes: beside it. Refused under trials or docs/showcase, or a link."""
    p = rio.check_read(clip.parent / name)
    if p.suffix.lower() != ".yaml":
        raise InputError(f"{name}: hand-made files are YAML")
    if p == SHOWCASE or SHOWCASE in p.parents:
        raise InputError(f"{p}: rallytrack never writes under docs/showcase")
    if (clip.parent / name).is_symlink():
        raise InputError(f"{p} is a link: rallytrack never writes through one")
    return p


# ---- YAML text --------------------------------------------------------------------------------------------------

def _num(x: float, nd: int = 2) -> str:
    x = float(x)
    if not math.isfinite(x):
        raise InputError("a click is not a finite number")
    return f"{x:.{nd}f}"


def _str(s: str) -> str:
    return json.dumps(str(s))  # a JSON string is a YAML double-quoted scalar


def _uv(q: Any) -> str:
    return f"[{_num(q[0])}, {_num(q[1])}]"


def clicks_text(*, clicked_by: str, clip: str, frame: int, size: tuple[int, int], points: dict[str, Any],
                lines: dict[str, list[Any]], net_tape: list[Any], source: str = CLICKS_SOURCE,
                note: str = "") -> str:
    """court_clicks.yaml in SPEC 4.1's keys; a click is [u, v] in pixels (pixel centres, top left (0, 0))."""
    out = [f"# court_clicks.yaml (rallytrack, SPEC 4.1). {note}".rstrip(),
           f"source: {_str(source)}", f"clicked_by: {_str(clicked_by)}", f"clip: {_str(clip)}",
           f"frame: {int(frame)}", f"size: [{int(size[0])}, {int(size[1])}]"]
    out.append("points:" + ("" if points else " {}"))
    out += [f"  {n}: {_uv(q)}" for n, q in points.items()]
    out.append("lines:" + ("" if any(lines.values()) else " {}"))
    out += [f"  {n}: [{', '.join(_uv(q) for q in qs)}]" for n, qs in lines.items() if qs]
    out.append(f"net_tape: [{', '.join(_uv(q) for q in net_tape)}]")
    return "\n".join(out) + "\n"


def marks_text(*, clicked_by: str, clip: str, fps: float, spans: list[tuple[float, float]],
               bounces: list[dict[str, Any]], source: str = MARKS_SOURCE, note: str = "") -> str:
    """rally_marks.yaml in SPEC 8.3's keys, plus each bounce's optional frame (module docstring)."""
    out = [f"# rally_marks.yaml (rallytrack, SPEC 8.3). {note}".rstrip(),
           f"source: {_str(source)}", f"clicked_by: {_str(clicked_by)}", f"clip: {_str(clip)}", f"fps: {fps:g}",
           f"spans: [{', '.join(f'[{_num(a, 4)}, {_num(b, 4)}]' for a, b in spans)}]"]
    out.append("bounces:" + ("" if bounces else " []"))
    for b in bounces:
        out.append(f"  - id: {_str(b['id'])}")
        out.append(f"    seen: {'true' if b['seen'] else 'false'}")
        if b.get("frame") is not None:
            out.append(f"    frame: {int(b['frame'])}")
        ball = sorted(b.get("ball") or [], key=lambda q: int(q[0]))
        out.append(f"    ball: [{', '.join(f'[{int(f)}, {_num(u)}, {_num(v)}]' for f, u, v in ball)}]")
        if b.get("mark_call") is not None:
            out.append(f"    mark_call: {b['mark_call']}")
    return "\n".join(out) + "\n"


# ---- the one safe write -----------------------------------------------------------------------------------------

def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _create(p: Path, data: bytes) -> None:
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


def backup(target: Path, data: bytes) -> Path:
    """A new file beside target holding data (exclusive create; never overwrites one)."""
    stamp = _stamp()
    for k in range(1, 100):
        p = target.with_name(f"{target.name}.bak-{stamp}" + ("" if k == 1 else f"-{k}"))
        try:
            _create(p, data)
            return p
        except FileExistsError:
            continue
    raise InputError(f"could not make a new backup name beside {target}")


def write_hand_file(target: Path, text: str, *, replace: bool, before: bytes | None,
                    verify: Callable[[Path], Any]) -> dict[str, Any]:
    """Write text to target by the module's rules. before: the file's bytes when the page read it (None: there was no
    file then). Returns what was done: path, backup, new_file."""
    if target.is_symlink():
        raise InputError(f"{target} is a link: rallytrack never writes through one")
    old = target.read_bytes() if target.exists() else None
    if old is not None and before is not None and old != before:
        raise InputError(f"{target.name} changed on disk while the page was open: nothing was written. Stop the page "
                         "and start it again to load the new file")
    if old is not None and before is None:
        raise InputError(f"{target.name} appeared on disk while the page was open: nothing was written. Stop the "
                         "page and start it again to load it")
    if old is None and before is not None:
        raise InputError(f"{target.name} was removed while the page was open: nothing was written")
    if old is not None and not replace:
        raise InputError(f"{target.name} already exists: nothing was written. Use 'Back up and replace' to keep the "
                         "old file as a backup and write the new one")
    data = text.encode("utf-8")
    out: dict[str, Any] = {"path": str(target), "backup": None, "new_file": old is None}
    target.parent.mkdir(parents=True, exist_ok=True)
    if old is None:
        _create(target, data)
    else:
        out["backup"] = str(backup(target, old))
        tmp = target.with_name(f".{target.name}.tmp-{_stamp()}-{os.getpid()}")
        try:
            _create(tmp, data)
            if target.read_bytes() != old:
                raise InputError(f"{target.name} changed while saving: nothing was written; the backup is "
                                 f"{out['backup']}")
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()
    try:
        out["read_back"] = verify(target)
    except Exception as exc:  # noqa: BLE001 - any failure to read it back puts the old state back
        if old is None:
            target.unlink()
        else:
            tmp = target.with_name(f".{target.name}.undo-{_stamp()}-{os.getpid()}")
            _create(tmp, old)
            os.replace(tmp, target)
        raise InputError(f"the saved {target.name} did not read back through rallytrack's reader ({exc}): the old "
                         "state was put back") from exc
    return out
