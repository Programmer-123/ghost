"""Every file mapclick reads or writes, and the guards around them. Owner: aryan.

Reads (read only): the session's session.yaml and pilot_eye.yaml, the clip's frames (cv2, one frame when the page
asks for it). Nothing under data/processed/trials is ever opened or listed: any path with a folder named trials
is refused.

Writes, and nothing else:
1. data/processed/mapclick/<session>/pilot_eye_clicks.yaml (the default): a new file, or, when it is already there,
   the new spot merged into it under the same rules as 2.
2. With --apply, data/raw/sessions/<session>/pilot_eye.yaml: a timestamped backup of it first
   (pilot_eye.yaml.bak-<UTC time>, never overwriting one), then the spot's wall_px and floor_px blocks merged in.
   Every other key, every comment and every line outside the spot's two blocks stays exactly as it was; an existing
   block for the spot is refused unless --replace. The merged text must read back (yaml) as the old content with
   only those two blocks changed, or nothing is written.
Both are refused when the session folder, the target file or a folder between them is a symlink, or when the
target is not exactly where it should be. The new text goes to a temporary file beside the target, then replaces
it in one step; if the file changed on disk while the page was open, nothing is written.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from coach.hits import RAW_SESSIONS
from measure.pilot import EYE_FILE

REPO = Path(__file__).resolve().parents[2]
PROCESSED = REPO / "data" / "processed"
OUT_DIR = "mapclick"
OUT_FILE = "pilot_eye_clicks.yaml"
VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".avi")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
SPOT_RE = re.compile(r"^[A-Z0-9]{1,3}$")
JPEG_QUALITY = 92
YAML_WORDS = {"y", "n", "yes", "no", "on", "off", "true", "false", "null", "~"}


class MapClickError(ValueError):
    """Something mapclick will not do, in plain words with what to do instead."""


class UnsafePathError(MapClickError):
    """A path mapclick refuses to read or write (trials, a symlink, outside where it belongs)."""


# ---- names and paths --------------------------------------------------------------------------------------------

def check_spot(spot: str) -> str:
    s = str(spot or "").strip().upper()
    if not SPOT_RE.match(s):
        raise MapClickError(f"--spot {spot!r}: give the phone spot as a letter, such as A or B")
    return s


def check_by(by: str) -> str:
    b = " ".join(str(by or "").split())
    if not b or len(b) > 60 or any(not ch.isprintable() for ch in b):
        raise MapClickError("--by: give the name of the person clicking (up to 60 characters), such as --by aryan")
    return b


def no_trials(p: Path) -> Path:
    """p, refused when any folder in it (as given or resolved) is named trials."""
    for parts in (Path(p).expanduser().absolute().parts, Path(p).expanduser().resolve().parts):
        if any(x.lower() == "trials" for x in parts):
            raise UnsafePathError(f"{p}: mapclick never opens anything in a trials folder (data/processed/trials "
                                  "holds the blind trials' order)")
    return Path(p)


def _no_links(root: Path, *names: str) -> Path:
    """root/names..., refused when any part below root is a symlink or the result is not exactly there."""
    cur = root
    for n in names:
        cur = cur / n
        if cur.is_symlink():
            raise UnsafePathError(f"{cur} is a symlink: mapclick never reads or writes through one")
    if cur.resolve() != root.resolve().joinpath(*names):
        raise UnsafePathError(f"{cur} is not inside {root}: mapclick refuses it")
    return cur


def session_folder(arg: str | Path, raw_root: Path = RAW_SESSIONS) -> Path:
    """The session folder: a name in data/raw/sessions, or a path to one there (nothing else)."""
    raw_root = Path(raw_root)
    text = str(arg)
    p = no_trials(Path(text).expanduser())
    if len(p.parts) == 1 and NAME_RE.match(text):  # a bare name
        name = text
    else:
        if not p.is_dir():
            raise MapClickError(f"{arg}: no such session folder")
        if p.absolute().parent.resolve() != raw_root.resolve():
            raise UnsafePathError(f"{arg}: mapclick works only on session folders in {raw_root}, so --apply knows "
                                  "which pilot_eye.yaml is the session's")
        name = p.name
    if not NAME_RE.match(name):
        raise MapClickError(f"{arg!r} is not a session name such as 2026-12-11-data1-back")
    folder = _no_links(raw_root, name)
    if not folder.is_dir():
        raise MapClickError(f"no session folder {folder}: give a session name from {raw_root}")
    return folder


def eye_path(folder: Path, raw_root: Path = RAW_SESSIONS) -> Path:
    return _no_links(Path(raw_root), folder.name, EYE_FILE)


def out_path(name: str, processed_root: Path = PROCESSED) -> Path:
    return _no_links(Path(processed_root), OUT_DIR, name, OUT_FILE)


def find_video(arg: str | Path, folder: Path) -> Path:
    """The clip: a path to a video file, or a clip's name in the session folder (phone/ first)."""
    p = no_trials(Path(str(arg)).expanduser())
    if p.is_file():
        if p.suffix.lower() not in VIDEO_SUFFIXES:
            raise MapClickError(f"{p}: not a video (expected {', '.join(VIDEO_SUFFIXES)})")
        return p
    stem = p.stem.lower()
    for sub in (folder / "phone", folder):
        if sub.is_dir() and not sub.is_symlink():
            for c in sorted(sub.iterdir()):
                if c.is_file() and c.suffix.lower() in VIDEO_SUFFIXES and c.stem.lower() == stem:
                    return no_trials(c)
    raise MapClickError(f"--video {arg}: no such file, and no clip of that name in {folder}/phone or {folder}")


# ---- reading ----------------------------------------------------------------------------------------------------

def read_yaml_text(path: Path) -> tuple[str, dict[str, Any]]:
    """A yaml file's text and its top-level mapping ('' and {} when there is no file)."""
    import yaml

    if path.is_symlink():
        raise UnsafePathError(f"{path} is a symlink: mapclick never reads or writes through one")
    if not path.exists():
        return "", {}
    text = no_trials(path).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise MapClickError(f"{path} is not valid yaml ({exc}): fix it by hand first") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise MapClickError(f"{path}: expected a mapping at the top level")
    return text, data


def read_session(folder: Path) -> dict[str, Any]:
    """session.yaml as a mapping ({} when the session has none yet)."""
    return read_yaml_text(folder / "session.yaml")[1]


class Frames:
    """One clip's frames by number, read with cv2 only when asked for (the next frame is read in order; any other
    is a seek, which on iPhone HEVC can land a frame off: harmless here, as the phone does not move)."""

    def __init__(self, path: Path):
        import cv2

        self._cv2 = cv2
        self.path = no_trials(Path(path))
        self._cap: Any = None
        self._next = 0
        self._lock = threading.Lock()
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        cap = self._open()
        try:
            ok, img = cap.read()
            if not ok or img is None:
                raise MapClickError(f"{self.path.name}: cv2 cannot read its frames")
            self.size = (int(img.shape[1]), int(img.shape[0]))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            self.n_frames = n if n > 0 else 1
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        finally:
            cap.release()

    def _open(self) -> Any:
        cap = self._cv2.VideoCapture(str(self.path))
        auto = getattr(self._cv2, "CAP_PROP_ORIENTATION_AUTO", None)
        if auto is not None:  # pixels as the video plays, as measure and bounce read them
            cap.set(auto, 1)
        if not cap.isOpened():
            raise MapClickError(f"{self.path}: cv2 cannot open it")
        return cap

    def image(self, i: int) -> np.ndarray:
        if not 0 <= i < self.n_frames:
            raise MapClickError(f"frame {i} is outside the clip (0 to {self.n_frames - 1})")
        if self._cap is None:
            self._cap, self._next = self._open(), 0
        if i != self._next:
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = self._cap.read()
        if not ok or img is None:
            self._next = -1
            raise MapClickError(f"frame {i} of {self.path.name} could not be read")
        self._next = i + 1
        return img

    def jpeg(self, i: int) -> bytes:
        with self._lock:
            if i in self._cache:
                self._cache.move_to_end(i)
                return self._cache[i]
            ok, buf = self._cv2.imencode(".jpg", self.image(int(i)), [self._cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                raise MapClickError(f"frame {i} could not be encoded")
            data = buf.tobytes()
            self._cache[i] = data
            while len(self._cache) > 24:
                self._cache.popitem(last=False)
            return data

    def close(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


# ---- yaml text for one spot -------------------------------------------------------------------------------------

def _scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return "null" if not math.isfinite(f) else repr(round(f, 4))
    return json.dumps(str(v))


def _plain(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return round(f, 4) if math.isfinite(f) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _key(k: str) -> str:
    k = str(k)
    if re.match(r"^[A-Za-z_][A-Za-z0-9_\-]*$", k) and k.lower() not in YAML_WORDS:
        return k
    return json.dumps(k)


def emit(key: str, value: Any, indent: int) -> list[str]:
    """Block-style yaml lines for key: value (mappings as blocks, lists in flow style, strings double-quoted)."""
    pad = " " * indent
    if isinstance(value, dict):
        lines = [f"{pad}{_key(key)}:\n"]
        for k, v in value.items():
            lines += emit(k, v, indent + 2)
        return lines
    if isinstance(value, (list, tuple, np.ndarray)):
        return [f"{pad}{_key(key)}: {json.dumps(_plain(value))}\n"]
    return [f"{pad}{_key(key)}: {_scalar(value)}\n"]


# ---- merging one spot into a pilot_eye-shaped file ---------------------------------------------------------------

def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_blank_or_comment(line: str) -> bool:
    s = line.strip()
    return not s or s.startswith("#")


_KEY_RE = re.compile(r"""^(?P<pad> *)(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<pl>[^\s#'"][^:#]*?))\s*:(?:\s|$)""")


def _key_of(line: str) -> str | None:
    m = _KEY_RE.match(line)
    if not m:
        return None
    return next(g for g in (m.group("dq"), m.group("sq"), m.group("pl")) if g is not None)


def same_spot(k: Any, spot: str) -> bool:
    return str(k).strip().upper() == spot


def expected(old: dict[str, Any], spot: str, blocks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The content the merged file must read back as: the old content with only the spot's blocks set."""
    out = copy.deepcopy(old)
    for top, block in blocks.items():
        cur = out.get(top)
        cur = {} if cur is None else cur
        if not isinstance(cur, dict):
            raise MapClickError(f"{top} in the file is not a mapping of phone spots: fix it by hand first")
        cur = {k: v for k, v in cur.items() if not same_spot(k, spot)}
        cur[spot] = _plain(block)
        out[top] = cur
    return out


def existing_spots(data: dict[str, Any], spot: str, tops: list[str]) -> list[str]:
    return [t for t in tops if isinstance(data.get(t), dict) and any(same_spot(k, spot) for k in data[t])]


def merge_text(text: str, spot: str, blocks: dict[str, dict[str, Any]]) -> str:
    """text with each blocks[top] set as top: <spot>: ..., touching no other line (module doc). Raises
    MapClickError when the file's layout is one this cannot edit line by line (flow style, tabs)."""
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    if "\t" in text:
        raise MapClickError("the file has tab characters, so mapclick cannot edit it line by line")
    for top, block in blocks.items():
        heads = [i for i, ln in enumerate(lines) if _indent(ln) == 0 and _key_of(ln) == top]
        if len(heads) > 1:
            raise MapClickError(f"the file has {top} twice: fix it by hand first")
        if not heads:
            if lines and lines[-1].strip():
                lines.append("\n")
            lines += [f"{top}:\n"] + emit(spot, block, 2)
            continue
        i = heads[0]
        rest = lines[i].split(":", 1)[1].strip()
        if rest and not rest.startswith("#"):
            raise MapClickError(f"{top} is written on one line (flow style), so mapclick cannot edit it line by line")
        end = i + 1  # the block's extent: up to the next top-level key
        while end < len(lines) and (_is_blank_or_comment(lines[end]) or _indent(lines[end]) > 0):
            end += 1
        last = i  # the block's last indented line that is not a comment at column 0
        for j in range(i + 1, end):
            if lines[j].strip() and _indent(lines[j]) > 0:
                last = j
        kids = [j for j in range(i + 1, last + 1) if not _is_blank_or_comment(lines[j])]
        ci = _indent(lines[kids[0]]) if kids else 2
        mine = [j for j in kids if _indent(lines[j]) == ci and _key_of(lines[j]) is not None
                and same_spot(_key_of(lines[j]), spot)]
        new = emit(spot, block, ci)
        if mine:
            a = mine[0]
            b = a + 1
            while b <= last and (not lines[b].strip() or _indent(lines[b]) > ci):
                b += 1
            while b - 1 > a and not lines[b - 1].strip():  # keep trailing blank lines outside the old block
                b -= 1
            lines[a:b] = new
        else:
            lines[last + 1:last + 1] = new
    return "".join(lines)


def merged(text: str, old: dict[str, Any], spot: str, blocks: dict[str, dict[str, Any]]) -> str:
    """The merged text, checked to read back as expected(); falls back to a full rewrite only for a file with no
    '#' anywhere (so no comment is ever lost)."""
    import yaml

    want = expected(old, spot, blocks)
    try:
        new = merge_text(text, spot, blocks)
    except MapClickError as exc:
        if "#" in text:
            raise MapClickError(f"{exc}; the file has comments, which a rewrite would lose, so nothing was written")
        new = yaml.safe_dump(want, sort_keys=False, default_flow_style=None, allow_unicode=False)
    if yaml.safe_load(new) != want:
        raise MapClickError("the merged file did not read back as the old content plus this spot's blocks, so "
                            "nothing was written")
    return new


def comments(text: str) -> list[str]:
    """The file's comments (whole-line ones, and those after a value), as text."""
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if s.startswith("#"):
            out.append(s)
        elif " #" in ln:
            out.append(ln[ln.index(" #") + 1:].strip())
    return out


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def backup(target: Path, data: bytes) -> Path:
    """A new file beside target holding data (never overwrites one)."""
    stamp = _stamp()
    for k in range(1, 100):
        p = target.with_name(f"{target.name}.bak-{stamp}" + ("" if k == 1 else f"-{k}"))
        try:
            with open(p, "xb") as f:
                f.write(data)
            return p
        except FileExistsError:
            continue
    raise MapClickError(f"could not make a new backup name beside {target}")


def _replace(target: Path, data: bytes) -> None:
    """target's content becomes data in one step (a temporary file beside it, then os.replace)."""
    tmp = target.with_name(f".{target.name}.mapclick-tmp-{_stamp()}-{os.getpid()}")
    try:
        with open(tmp, "xb") as f:
            f.write(data)
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_spot(target: Path, spot: str, blocks: dict[str, dict[str, Any]], *, replace: bool,
               verify: Callable[[Path], dict[str, Any]], before: bytes | None = None) -> dict[str, Any]:
    """Merge the spot's blocks into target (module doc), then re-read it with verify (measure's and bounce's own
    readers). When verify fails the old file is put back. before: the file's bytes when the page opened; a file
    that has changed since is refused."""
    if target.is_symlink():
        raise UnsafePathError(f"{target} is a symlink: mapclick never writes through one")
    old_bytes = target.read_bytes() if target.exists() else None
    if before is not None and old_bytes is not None and old_bytes != before:
        raise MapClickError(f"{target} changed on disk while the page was open: nothing was written; stop the page "
                            "and start it again to see the new file")
    text, old = read_yaml_text(target)
    there = existing_spots(old, spot, list(blocks))
    if there and not replace:
        raise MapClickError(f"{target} already has spot {spot} in {', '.join(there)}: nothing was written. Pass "
                            "--replace to replace it (a backup is written first)")
    new = merged(text, old, spot, blocks)
    target.parent.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {"path": str(target), "backup": None, "replaced": there, "new_file": old_bytes is None,
                           "comments_kept": comments(new)}
    if old_bytes is not None:
        out["backup"] = str(backup(target, old_bytes))
        if target.read_bytes() != old_bytes:
            raise MapClickError(f"{target} changed while saving: nothing was written; the backup is {out['backup']}")
        _replace(target, new.encode("utf-8"))
    else:
        with open(target, "xb") as f:
            f.write(new.encode("utf-8"))
    try:
        out["read_back"] = verify(target)
    except Exception as exc:  # noqa: BLE001 - any failure to read it back means the old file goes back
        if old_bytes is None:
            target.unlink()
        else:
            _replace(target, old_bytes)
        raise MapClickError(f"the saved file did not read back through measure and bounce ({exc}): the old file was "
                            "put back, nothing changed") from exc
    return out
