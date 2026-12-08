"""Every file balltrack reads or writes: hand clicks and frames of real sessions (read only), and reports. Owner: aryan.

Reads (--real only): a session's hand clicks from data/processed/sessions/<name>/fixes.jsonl through
measure.fixes (read_records, in_force), its session.yaml, pilot_eye.yaml and phone clips through measure.session,
measure.pilot and measure.fixes, each clip's frame times through measure/frames.py (frame_clock), and the frames
around each clicked wall frame through measure.wall_point.read_windows, cropped to wall_point's own wall crop.
Nothing is written into any of them.

What is never opened, even read-only: data/processed/trials/ and anything a blind trial writes. A session is
refused before anything inside its folder is touched when its name is not a data or pilot session's
(measure/session_name.py; a trial's name has the role trial), or holds a path separator or "..". Every path is
resolved (symlinks followed, the last part included) before it is opened, and refused when it lands in a trials
folder (data/processed/trials or trials-dryrun) or in a folder whose name is a trial session's, in any letter case
(aryan's Mac disk ignores case). A session folder holding any symlink into such a place is refused whole.

Writes: one JSON report, only where --json points; by default a new file under data/processed/frontier/balltrack/
(git-ignored). The write guard resolves the path (symlinks, the final file itself included), refuses anything
under data/raw, docs/showcase or data/processed other than data/processed/frontier/balltrack (compared case-folded
against (root/"data"/"processed").resolve()/"frontier"/"balltrack"), and never overwrites: the file is created
with O_CREAT | O_EXCL.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from balltrack.core import REPORT_ONLY, InputError
from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS, REPO_ROOT
from measure.session_name import role_of

READABLE_ROLES = ("data", "pilot")
COURT_ROLE = "data"  # sessions listed by default: the data days
REPORT_DIR = REPO_ROOT / "data" / "processed" / "frontier" / "balltrack"


# ---- paths -------------------------------------------------------------------------------------------------------

def folded(p: Path | str) -> str:
    """A path as compared: resolved (symlinks followed, the last part included) and case-folded."""
    return os.path.normcase(str(Path(p).resolve())).casefold()


def is_under(path: Path | str, folder: Path | str) -> bool:
    """Is path the folder or inside it, comparing resolved, case-folded paths?"""
    p, f = folded(path), folded(folder).rstrip(os.sep)
    return p == f or p.startswith(f + os.sep)


def _trial_part(path: Path, inside: Path) -> str | None:
    """The first part of a resolved path, below the resolved folder `inside` when it is there, that is a trials
    folder or a trial session's name, or None."""
    full, top = Path(path).resolve(), Path(inside).resolve()
    try:
        parts = full.relative_to(top).parts
    except ValueError:
        parts = full.parts
    for part in parts:
        low = part.casefold()
        if low == "trials" or low.startswith("trials-") or role_of(part) == "trial" or role_of(low) == "trial":
            return part
    return None


def forbidden_reads(processed_root: Path) -> tuple[Path, ...]:
    """The blind trials' folders: the real log and the dry runs' (scripts/blind_trial.py)."""
    return tuple(base / name for base in (REPO_ROOT / "data" / "processed", Path(processed_root) / "..")
                 for name in ("trials", "trials-dryrun"))


def check_tree(folder: Path, processed_root: Path) -> None:
    """Refuse a session folder holding anything (a file or a folder, symlinked or not, at any depth) that leads into
    a blind trial's folder. Symlinked folders are not walked into; their targets are checked instead."""
    for here, dirs, files in os.walk(folder, followlinks=False):
        for n in dirs + files:
            p = Path(here) / n
            full = p.resolve()
            if any(is_under(full, bad) for bad in forbidden_reads(processed_root)) or _trial_part(full, folder):
                raise InputError(f"{p} leads into a blind trial's folder, which this package never opens")


def check_name(name: str) -> str:
    """A session name this package may read: a data or pilot session's, with no path in it."""
    if not isinstance(name, str) or not name or name != name.strip():
        raise InputError(f"session name {name!r} is empty or has spaces around it; name a data session, for "
                         "example 2026-12-05-data1")
    if "/" in name or "\\" in name or ".." in name or name.startswith("."):
        raise InputError(f"session name {name!r} holds a path; give the session's folder name only")
    role = role_of(name)
    if role not in READABLE_ROLES:
        raise InputError(f"{name!r} has the role {role or 'none'}; only data or pilot sessions are read, never a "
                         "trial's (measure/session_name.py)")
    return name


def safe_path(path: Path, inside: Path, processed_root: Path) -> Path:
    """The resolved path, after refusing one that leaves `inside` or lands in a trials folder (any case, through
    symlinks and .. alike). Nothing is opened."""
    full = Path(path).resolve()
    for bad in forbidden_reads(processed_root):
        if is_under(full, bad):
            raise InputError(f"{path} leads into a trials folder, which this package never opens")
    part = _trial_part(full, inside)
    if part is not None:
        raise InputError(f"{path} leads into {part!r}, a blind trial's folder, which this package never opens")
    if not is_under(full, inside):
        raise InputError(f"{path} leads outside {inside} (a symlink?); it is not opened")
    return full


def data_sessions(processed_root: Path | None = None) -> list[str]:
    """The data sessions (role data in the name) with a fixes.jsonl, oldest first. Names are filtered by role
    before any folder is looked inside, so no trial session's folder is touched."""
    from measure.fixes import FIXES_FILE

    root = PROCESSED_SESSIONS if processed_root is None else Path(processed_root)
    if not root.is_dir():
        return []
    out = []
    for n in sorted(os.listdir(root)):
        if role_of(n) != COURT_ROLE:
            continue
        p = root / n / FIXES_FILE
        try:
            safe_path(p, root, root)
        except InputError:
            continue
        if p.is_file():
            out.append(n)
    return out


# ---- real hand clicks and their frames ---------------------------------------------------------------------------

@dataclass
class RealWindow:
    """The frames around one hand-clicked wall frame, cropped to wall_point.py's wall crop."""

    session: str
    clip: str
    hit_id: str
    frames: np.ndarray  # n x h x w grey
    times: np.ndarray
    k: int  # the clicked frame's place in the window
    click: np.ndarray  # the hand click in crop pixels (x, y): a label, not a MEASURED ball position
    ball_px: float
    mask: np.ndarray  # the wall quad inside the crop


@dataclass
class Gathered:
    windows: list[RealWindow] = field(default_factory=list)
    clicks: int = 0  # wall clicks in force, over every session read
    skipped: dict[str, int] = field(default_factory=dict)
    sessions: list[str] = field(default_factory=list)

    def skip(self, why: str, n: int = 1) -> None:
        self.skipped[why] = self.skipped.get(why, 0) + n


MediaInfo = Callable[[Path], dict[str, Any]]


def _default_media(clip: Path) -> dict[str, Any]:
    from sync.run import media_info

    return media_info(clip)


def read_clicks(path: Path) -> list[dict[str, Any]]:
    """The wall clicks in force in one fixes.jsonl. A line that can't be read is an input error."""
    from measure.fixes import in_force, read_records

    if not path.is_file():
        return []
    try:
        records, bad = read_records(path)
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"can't read {path}: {exc}") from exc
    if bad:
        raise InputError(f"{path}: {bad} line(s) are not readable fixes; mend or remove them, then run again")
    walls = [f for f in in_force(records) if f.get("wall")]
    for f in walls:
        size = f["wall"].get("frame_size")
        if size is not None and not _frame_size_ok(size):
            raise InputError(f"{path}: wall click {f.get('id')!r} has frame_size {size!r}, not [width, height] in "
                             "pixels; mend or remove it, then run again")
    return walls


def _frame_size_ok(size: Any) -> bool:
    """A wall click's frame_size: two positive whole pixel counts (checked after the review: a null exited 1)."""
    return (isinstance(size, (list, tuple)) and len(size) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                    and float(v).is_integer() for v in size))


def gather(names: list[str], raw_root: Path | None = None, processed_root: Path | None = None,
           media: MediaInfo | None = None, window: int | None = None) -> Gathered:
    """Every hand-clicked wall frame of the sessions, with its window of frames, read only."""
    import yaml

    from measure.fixes import FIXES_FILE, spot_for, wall_map
    from measure.frames import frame_clock
    from measure.pilot import load_eye
    from measure.session import load_session
    from measure.wall_point import WINDOW_FRAMES, _roi, read_windows, wall_view

    raw_root = RAW_SESSIONS if raw_root is None else Path(raw_root)
    processed_root = PROCESSED_SESSIONS if processed_root is None else Path(processed_root)
    media = media or _default_media
    half = WINDOW_FRAMES if window is None else int(window)
    out = Gathered()
    for name in names:
        check_name(name)
        proc = safe_path(processed_root / name, processed_root, processed_root)
        if not proc.is_dir():
            raise InputError(f"no folder {processed_root / name}: build the session (python -m measure.build) and "
                             "click its wall frames on /ghost/fix first")
        fixes_path = safe_path(proc / FIXES_FILE, proc, processed_root)
        clicks = read_clicks(fixes_path)
        out.sessions.append(name)
        out.clicks += len(clicks)
        if not clicks:
            continue
        raw = safe_path(raw_root / name, raw_root, processed_root)
        if not raw.is_dir():
            raise InputError(f"no folder {raw_root / name}: the session's recordings are needed for its frames")
        for p in [raw / "session.yaml", raw / "pilot_eye.yaml", raw / "phone"]:
            safe_path(p, raw, processed_root)
        check_tree(raw, processed_root)
        phone = raw / "phone"
        if phone.is_dir():
            for p in phone.iterdir():
                safe_path(p, raw, processed_root)
        try:
            session = load_session(raw)
            eye = load_eye(raw)
        except yaml.YAMLError as exc:
            raise InputError(f"{name}: a YAML file can't be parsed ({exc})") from exc
        except (OSError, ValueError) as exc:
            raise InputError(f"{name}: {exc}") from exc
        takes = {t.clip.name.lower(): t for t in session.takes}
        by_clip: dict[str, list[dict[str, Any]]] = {}
        for c in clicks:
            by_clip.setdefault(str(c["clip"]), []).append(c)
        for clip_name, cs in sorted(by_clip.items()):
            take = takes.get(clip_name.lower())
            if take is None:
                out.skip("clip not in the session's phone folder", len(cs))
                continue
            try:
                fc = frame_clock(take.clip, take.sidecar, media(take.clip))
            except (OSError, ValueError) as exc:
                out.skip(f"frame times unreadable ({type(exc).__name__})", len(cs))
                continue
            if fc is None:
                out.skip("sound only clip", len(cs))
                continue
            spot = spot_for(session.raw, clip_name, session.cam_spot)
            wm, why = wall_map(eye, spot)
            if wm is None:
                out.skip("no wall mapping for the clip's phone spot", len(cs))
                continue
            view = wall_view(wm, session.geo, eye)
            n = int(fc.t.size)
            jobs, wins = [], []
            for c in cs:
                f = int(c["wall"]["frame"])
                if not 0 <= f < n:
                    out.skip("clicked frame outside the clip", 1)
                    continue
                jobs.append(c)
                wins.append((max(0, f - half), min(n - 1, f + half)))
            if not jobs:
                continue
            try:
                got = list(read_windows(take.clip, wins, n))
            except (OSError, ValueError) as exc:
                out.skip(f"frames unreadable ({type(exc).__name__})", len(jobs))
                continue
            for w, fidx, grey in got:
                c = jobs[w]
                f = int(c["wall"]["frame"])
                if grey.ndim != 3 or grey.shape[0] < 3 or f not in set(int(i) for i in fidx):
                    out.skip("frames unreadable", 1)
                    continue
                size = c["wall"].get("frame_size")
                if isinstance(size, list) and len(size) == 2 and [int(size[0]), int(size[1])] != [grey.shape[2],
                                                                                                    grey.shape[1]]:
                    out.skip("clicked frame size differs from the clip's", 1)
                    continue
                try:
                    (x0, y0, x1, y1), mask = _roi(view, (grey.shape[2], grey.shape[1]))
                except ValueError:
                    out.skip("wall crop outside the frame", 1)
                    continue
                click = np.asarray(c["wall"]["ball_px"], float) - [x0, y0]
                if not (0 <= click[0] < x1 - x0 and 0 <= click[1] < y1 - y0) or not math.isfinite(view.ball_px):
                    out.skip("click outside the wall crop", 1)
                    continue
                k = int(np.nonzero(fidx == f)[0][0])
                out.windows.append(RealWindow(session=name, clip=clip_name, hit_id=str(c.get("hit_id")),
                                              frames=grey[:, y0:y1, x0:x1], times=fc.t[fidx], k=k, click=click,
                                              ball_px=float(view.ball_px), mask=mask))
    return out


# ---- reports -----------------------------------------------------------------------------------------------------

def plain(obj: Any) -> Any:
    """Plain JSON: numpy numbers become Python ones, NaN and infinity become null."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def check_json_path(path: Path | str, root: Path | None = None) -> Path:
    """The write guard alone, without writing: validate calls it before a run, write_json again before writing.
    Refused: anything under data/raw, docs/showcase, or data/processed other than data/processed/frontier/balltrack,
    through symlinks and in any letter case, and any path that already exists."""
    root = REPO_ROOT if root is None else Path(root)
    given = Path(path)
    full = given.resolve()  # follows every symlink, the final file itself included
    processed = (root / "data" / "processed").resolve()
    own = processed / "frontier" / "balltrack"
    for bad in (root / "data" / "raw", root / "docs" / "showcase"):
        if is_under(full, bad):
            raise InputError(f"{given} is under {bad.relative_to(root)}, where this package never writes; "
                             "give another --json path")
    if is_under(full, processed) and not is_under(full, own):
        raise InputError(f"{given} is under data/processed but not data/processed/frontier/balltrack; give another "
                         "--json path")
    if os.path.lexists(given) or full.exists():
        raise InputError(f"{given} already exists and is never overwritten; give a new --json path")
    return given


def write_json(path: Path | str, payload: dict[str, Any], root: Path | None = None) -> Path:
    """Write one report, never over an existing file, after the write guard (check_json_path)."""
    if payload.get("report_only") is not REPORT_ONLY:
        raise InputError('every output of this package carries "report_only": true; this one does not')
    given = check_json_path(path, root)
    full = given.resolve()
    full.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(full, flags, 0o644)
    except FileExistsError as exc:
        raise InputError(f"{given} already exists and is never overwritten; give a new --json path") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(plain(payload), f, indent=1, ensure_ascii=False)
        f.write("\n")
    return given


__all__ = ["COURT_ROLE", "Gathered", "READABLE_ROLES", "REPORT_DIR", "RealWindow", "check_json_path", "check_name",
           "check_tree",
           "data_sessions",
           "folded", "gather", "is_under", "plain", "read_clicks", "safe_path", "write_json"]
