"""Live hit rows: each clip that PUT /capture measures goes into its session's hits.parquet at once. Owner: aryan.

aryan's decision 3 (3 Dec 2026): live uploads join the hit table, tagged live, keyed so that a clip sent again
is never counted twice. pipeline/capture_route.py calls add_clip inside its measuring lock as soon as a clip
has hit rows, complete or not (a full build keeps an incomplete clip's rows too, with their flags). So the
coach, the trial tool and the model see the hits seconds after the phone sends them, not after the next
`python -m measure.build`.

What add_clip does to data/processed/sessions/<session>/hits.parquet:

- Keyed by session and clip. The clip's new rows replace every row of the same clip already in the table,
  whether from an earlier send of that clip or from a measure.build run. The clip is matched by file name,
  in any case, with or without its extension: GC_..._B01.mov, gc_..._b01.MP4 and GC_..._B01 are one clip.
  A hit is never counted twice.
- hit_id. A live row's id is <session>-<clip stem>-NNN, NNN its number within the clip in time order. It is
  the same whatever order the clips arrive in, and when the clip is sent again. It never looks like a build
  id (<session>-NNN), whose skeleton files measure.build tidies away. No existing row's hit_id is changed.
- hit_no stays unique. A clip already in the table gives its old hit_nos to its new rows, in time order; any
  other new row continues after the table's highest hit_no. So live rows stand in arrival order, not time
  order, until the next full build. The coach, the trial tool and the fix page order rows by hit_no.
- row_source is "live" and ready_utc is when the clip's rows were ready (ISO 8601, UTC). measure.build's
  rows say "build" and have no ready_utc (build.write_table).
- minutes_since_warmup: a live clip measured on its own only knows its own warm-up. When its rows have none,
  the clip's start is known and an earlier clip in the table was a warm-up block, the end of the last
  warm-up clip is used, as measure.build does. Rows already in the table are never worked out again.
- MOCK never mixes with real rows: a MOCK clip is not added to a MEASURED table, nor a real clip to a MOCK
  one (nothing is written, and the reply says why). A table's label is its summary.json `label`, which
  measure.build writes; a table with no summary.json counts as MEASURED, as the fix page reads it.
- summary.json is kept in step, because the fix page reads its label and measure.pilot its recordings. The
  clip's report replaces its old one in `recordings`, and the counts (hits, clean, by_block, top_reasons,
  empty_columns, label) are worked out again from the whole table, as measure.build does. `live` lists the
  clips that came in live and when.
- When a clip sent again finds fewer hits, or different ones, some of its old ids go (removed_hit_ids) or
  now name a different hit (changed_hit_ids: its contact moved more than measure.fixes.MATCH_S), and rows
  from a build that a clip replaces lose their build ids. The reply lists them, and warns when fixes.jsonl,
  the trial log, pilot_eye.yaml's wall_frames or a per-hit file (overlays/, swings/) still names one.
- Written at once: build.write_table and build.write_summary each write a temporary file in the same folder
  and os.replace it, under the session's lock file (LOCK_FILE), so a reader never sees half a table and two
  writers never interleave. The table is checked with coach.hits.check_columns first, with the dtypes
  measure.build writes.
- Skeleton files: write_skeletons puts each posed hit's skeleton (measure/hit_files.py, for the ghost) in
  swings/<live id>.json, after add_clip has given the rows their live ids. The capture route asks for them
  (build_session(..., swings=...), about 15% more posed frames) unless GHOST_CAPTURE_SKELETONS=off. A clip
  sent again rewrites its files, and a live id it no longer has loses its file. measure.build's own files
  (<session>-NNN.json) are never touched here: hit_files.write_swings looks after those. No overlays/ files.

A full `python -m measure.build` of the session still replaces the whole table. It numbers every hit in time
order again (<session>-NNN), so build rows replace the live rows and their ids. The build applies the hand
fixes again by clip and racket-sound time, so a fixed number carries over, but anything that named a live
row's id no longer finds it: fixes.jsonl lines and the fix page's lookup of a hand-moved contact, the trial
log's hit ids, pilot_eye.yaml's wall_frames. measure.build doesn't take this module's lock, so don't run it
(or scripts/blind_trial.py --build) on a session while the phone is uploading to it: a clip measured while the
build runs can be missing from the table the build writes, until the next build.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import threading
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from coach.hit_table import ROW_SOURCE_VALUES
from coach.hits import REPO_ROOT, check_columns, read_parquet
from measure.build import TABLE_COLUMNS, finite, summarise, warmup_end, write_summary, write_table
from measure.fixes import FIXES_FILE, MATCH_S, read_records
from measure.session import CLIP_SUFFIXES
from measure.session_name import warning as name_warning

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows: this process's lock only
    fcntl = None  # type: ignore[assignment]

TABLE_FILE = "hits.parquet"
SUMMARY_FILE = "summary.json"
LOCK_FILE = ".hits.lock"
TRIAL_LOG = Path("trials") / "predictions.jsonl"  # coach/tools.py TRIALS_DIR / PREDICTIONS_FILE, beside sessions/
BUILD, LIVE = ROW_SOURCE_VALUES
MAX_ID_CHARS = 96  # the coach's and the wall clocks' routes refuse a longer hit_id
STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")  # the capture route's clip names, so an id is a safe file name
LOCK_WAIT_S = 120.0
NAMED_NOTE = ("the fix page, the trial tool, the pilot report and the coach's per-hit files find a hit by its id "
              "(a build still applies a hand fix by clip and sound time)")

_THREAD_LOCK = threading.Lock()


class LiveRowsError(ValueError):
    """A clip's rows that can't go into the table: why is the message."""


# ---- names ----------------------------------------------------------------------------------------------

def clip_stem(name: Any) -> str:
    """A clip's file name without a clip extension (.mov, .mp4, .m4v, .wav), as given."""
    base = Path(str(name or "")).name
    stem, dot, ext = base.rpartition(".")
    return stem if dot and f".{ext.lower()}" in CLIP_SUFFIXES else base


def clip_key(name: Any) -> str:
    """What makes two clip names the same clip: the name in lower case, with or without its extension."""
    return clip_stem(name).lower()


def live_hit_id(session: str, clip: str, n: int) -> str:
    """A live row's hit_id: <session>-<clip stem>-NNN, NNN the hit's number within its clip."""
    return f"{session}-{clip_stem(clip)}-{n:03d}"


def is_build_id(session: str, hit_id: Any) -> bool:
    """True for measure.build's own id, <session>-NNN, whose skeleton file hit_files.write_swings looks after."""
    return re.fullmatch(re.escape(session) + r"-\d+", str(hit_id)) is not None


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---- the lock ---------------------------------------------------------------------------------------------

@contextlib.contextmanager
def table_lock(session_dir: Path, wait_s: float = LOCK_WAIT_S) -> Iterator[None]:
    """Hold the session's table lock: LOCK_FILE in its folder, locked by the operating system where it can."""
    session_dir.mkdir(parents=True, exist_ok=True)
    if not _THREAD_LOCK.acquire(timeout=wait_s):
        raise LiveRowsError(f"another clip held the hit table for {wait_s:.0f} s")
    try:
        with open(session_dir / LOCK_FILE, "a+b") as handle:
            if fcntl is not None:
                deadline = time.monotonic() + wait_s
                while True:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() > deadline:
                            raise LiveRowsError(f"{LOCK_FILE} stayed locked for {wait_s:.0f} s") from None
                        time.sleep(0.05)
            yield  # closing the file lets the lock go
    finally:
        _THREAD_LOCK.release()


# ---- what else names a hit ---------------------------------------------------------------------------------

def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def _trial_refs(log: Path, session: str, ids: set[str]) -> dict[str, list[str]]:
    """{hit id: the trials whose lines name it} from the trial log (coach/trial_log.py), this session only."""
    found: dict[str, list[str]] = {}
    if not log.is_file():
        return found
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("session") != session:
            continue
        trial = str(entry.get("trial") or entry.get("kind") or "?")
        for h in set(_strings(entry)) & ids:
            if trial not in found.setdefault(h, []):
                found[h].append(trial)
    return found


def named_elsewhere(session_dir: Path, session: str, ids: list[str], *, raw_folder: Path | None = None,
                    trials_log: Path | None = None, managed: tuple[str, ...] = ()) -> dict[str, list[str]]:
    """{hit id: where it is still named} for the ids given: fixes.jsonl, the trial log, pilot_eye.yaml's
    wall_frames, and the per-hit files overlays/<id>.json and swings/<id>.json. A per-hit folder in `managed`
    is left out for live ids: the caller rewrites or removes those files itself (write_skeletons)."""
    want = set(ids)
    found: dict[str, list[str]] = {h: [] for h in ids}
    if not want:
        return {}
    records, _ = read_records(session_dir / FIXES_FILE)
    for h in sorted({str(r.get("hit_id")) for r in records} & want):
        found[h].append(FIXES_FILE)
    log = trials_log if trials_log is not None else session_dir.parent.parent / TRIAL_LOG
    for h, trials in _trial_refs(log, session, want).items():
        found[h].append(f"the trial log ({', '.join(trials)})")
    if raw_folder is not None:
        from measure.pilot import EYE_FILE, load_eye

        try:
            eye = load_eye(raw_folder)
        except Exception:  # noqa: BLE001 - a broken pilot_eye.yaml only means nothing found in it
            eye = {}
        frames = eye.get("wall_frames") if isinstance(eye, dict) else None
        for h in sorted({str(k) for k in frames} & want) if isinstance(frames, dict) else []:
            found[h].append(f"{EYE_FILE} wall_frames")
    for h in ids:
        for sub in ("overlays", "swings"):
            if sub in managed and not is_build_id(session, h):
                continue
            if (session_dir / sub / f"{h}.json").is_file():
                found[h].append(f"{sub}/{h}.json")
    return {h: where for h, where in found.items() if where}


# ---- adding a clip -------------------------------------------------------------------------------------------

def _read_summary(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _label(summary: dict[str, Any]) -> str:
    return "MOCK" if str(summary.get("label", "")).upper() == "MOCK" else "MEASURED"


def _same_hit(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ta, tb = a.get("t_contact_s"), b.get("t_contact_s")
    return finite(ta) and finite(tb) and abs(float(ta) - float(tb)) <= MATCH_S


def _time(row: dict[str, Any]) -> float:
    return float(row["t_contact_s"]) if finite(row.get("t_contact_s")) else math.inf


def _not_written(session_dir: Path, why: str, ids: list[str]) -> dict[str, Any]:
    return {"written": False, "why": why, "path": _shown(session_dir / TABLE_FILE), "rows_added": 0,
            "rows_replaced": 0, "hit_ids": ids, "removed_hit_ids": [], "changed_hit_ids": [],
            "warnings": [f"hit table not updated: {why}"]}


def add_clip(session_dir: Path, rows: list[dict[str, Any]], clip_summary: dict[str, Any], *,
             raw_folder: Path | None = None, trials_log: Path | None = None,
             ready_utc: str | None = None, managed: tuple[str, ...] = ()) -> dict[str, Any]:
    """Put one clip's measured rows into session_dir/hits.parquet (see the module doc); the reply's `table` entry.

    rows: measure.build.build_session's rows for this one clip; clip_summary: its summary. The rows are numbered
    in place (their live hit_id, row_source and ready_utc, and their hit_no once the table is read), so the
    capture route's reply and saved result carry the ids the table holds. It never raises: whatever stops the write comes back as
    written False with why, and the clip's reply and log line still go out. managed: per-hit folders the
    caller writes for live ids itself ("swings" with write_skeletons), so no warning names their files.
    """
    ids: list[str] = []
    try:
        ids = _number(session_dir, rows, ready_utc or now_utc())
        return _merge(session_dir, rows, clip_summary, raw_folder=raw_folder, trials_log=trials_log,
                      managed=managed)
    except LiveRowsError as exc:
        return _not_written(session_dir, str(exc), ids)
    except Exception as exc:  # noqa: BLE001 - a table problem must never cost the clip its reply or log line
        return _not_written(session_dir, f"{type(exc).__name__}: {exc}", ids)


def _number(session_dir: Path, rows: list[dict[str, Any]], ready: str) -> list[str]:
    """Give the clip's rows their live ids, in time order, with row_source and ready_utc. Returns the ids."""
    if not rows:
        raise LiveRowsError("no hit rows to add")
    clips = {clip_key(r.get("clip")) for r in rows}
    if len(clips) != 1 or not next(iter(clips)):
        raise LiveRowsError("the rows aren't all from one named clip")
    session = str(rows[0].get("session") or "")
    if session != session_dir.name or any(str(r.get("session")) != session for r in rows):
        raise LiveRowsError(f"the rows are for session {session!r}, not {session_dir.name!r}")
    stem = clip_stem(rows[0]["clip"])
    if not STEM_RE.match(stem):
        raise LiveRowsError(f"the clip name {stem!r} can't be part of a hit id: letters, digits, _ and - only")
    rows.sort(key=_time)
    ids = [live_hit_id(session, str(rows[0]["clip"]), n) for n in range(1, len(rows) + 1)]
    if len(ids[-1]) > MAX_ID_CHARS:
        raise LiveRowsError(f"hit id {ids[-1]!r} is over {MAX_ID_CHARS} characters, which the coach's routes "
                            "refuse: use a shorter session or clip name")
    for row, hid in zip(rows, ids):
        row.update(hit_id=hid, row_source=LIVE, ready_utc=ready)
    return ids


def _merge(session_dir: Path, new: list[dict[str, Any]], clip_summary: dict[str, Any], *,
           raw_folder: Path | None, trials_log: Path | None, managed: tuple[str, ...] = ()) -> dict[str, Any]:
    session, clip, key = session_dir.name, str(new[0]["clip"]), clip_key(new[0]["clip"])
    label = "MOCK" if str(clip_summary.get("label", "")).upper() == "MOCK" else "MEASURED"
    table_path, summary_path = session_dir / TABLE_FILE, session_dir / SUMMARY_FILE
    with table_lock(session_dir):
        old = read_parquet(table_path) if table_path.is_file() else []
        old_summary = _read_summary(summary_path)
        if old and _label(old_summary) != label:
            raise LiveRowsError(f"this clip is {label} and the session's table is {_label(old_summary)}: MOCK and "
                                "real rows never share a table")
        if not old and _label(old_summary) != label:
            old_summary = {}  # a build that found no hits: its recordings are the other kind, so start afresh
        mine = [r for r in old if clip_key(r.get("clip")) == key]
        keep = [r for r in old if clip_key(r.get("clip")) != key]

        # hit_no: the clip's old numbers first, in time order, then on from the table's highest.
        reuse = sorted(int(r["hit_no"]) for r in mine if isinstance(r.get("hit_no"), int))
        top = max((int(r["hit_no"]) for r in old if isinstance(r.get("hit_no"), int)), default=0)
        for row in new:
            if row.get("event", "drive") != "drive":
                row["hit_no"] = None  # as measure.build: only drives take a number
            elif reuse:
                row["hit_no"] = reuse.pop(0)
            else:
                top += 1
                row["hit_no"] = top

        reports = [r for r in old_summary.get("recordings") or [] if clip_key(r.get("clip")) != key]
        reports += list(clip_summary.get("recordings") or [])
        reports.sort(key=lambda r: (float(r["start_utc_s"]) if finite(r.get("start_utc_s")) else math.inf,
                                    str(r.get("clip"))))
        basis = str(clip_summary.get("warmup_end") or old_summary.get("warmup_end") or "")
        start = next((r.get("start_utc_s") for r in clip_summary.get("recordings") or []
                      if clip_key(r.get("clip")) == key), None)
        if finite(start) and any(r.get("minutes_since_warmup") is None for r in new):
            # session.yaml has no warmup_end (or the clip's rows would have it): the last warm-up clip's end.
            w_end, w_basis = warmup_end(SimpleNamespace(warmup_end_utc_s=None, warmup_end_basis=""), reports)
            if w_end is not None:
                basis = w_basis
                for row in new:
                    if row.get("minutes_since_warmup") is None and finite(row.get("t_contact_s")):
                        row["minutes_since_warmup"] = round((start + row["t_contact_s"] - w_end) / 60.0, 3)

        merged = [{c: r.get(c) for c in TABLE_COLUMNS} for r in keep + new]
        for row in merged:
            row["row_source"] = row["row_source"] or BUILD
        merged.sort(key=lambda r: (r["hit_no"] if isinstance(r["hit_no"], int) else math.inf, _time(r),
                                   str(r["hit_id"])))
        check_columns(merged, str(table_path))
        all_ids = [str(r["hit_id"]) for r in merged]
        if len(set(all_ids)) != len(all_ids):
            raise LiveRowsError("two rows would share a hit_id")
        write_table(merged, table_path)

        summary = {**old_summary, **summarise(SimpleNamespace(name=session, name_warning=name_warning(session)), merged, reports, basis)}
        ready = new[0]["ready_utc"]
        live = [c for c in (old_summary.get("live") or {}).get("clips") or []
                if isinstance(c, dict) and clip_key(c.get("clip")) != key]
        live.append({"clip": clip, "ready_utc": ready, "rows": len(new), "replaced": len(mine)})
        summary["live"] = {"updated_utc": ready, "clips": live,
                           "note": "rows added by PUT /capture (measure/live_rows.py), in arrival order; a full "
                                   "measure.build numbers every hit in time order again and replaces them"}
        summary_warnings = []
        try:
            write_summary(summary, summary_path)
        except OSError as exc:
            summary_warnings.append(f"summary.json not updated: {exc}")

    old_by_id = {str(r["hit_id"]): r for r in mine}
    new_by_id = {str(r["hit_id"]): r for r in new}
    removed = [h for h in old_by_id if h not in new_by_id]
    changed = [h for h in new_by_id if h in old_by_id and not _same_hit(old_by_id[h], new_by_id[h])]
    warnings = summary_warnings
    try:
        named = named_elsewhere(session_dir, session, removed + changed, raw_folder=raw_folder, trials_log=trials_log,
                                managed=managed)
    except Exception as exc:  # noqa: BLE001 - the table is written; only the check of other files failed
        named, warnings = {}, warnings + [f"could not check what else names the replaced hits: {exc}"]
    for h, where in named.items():
        state = "is no longer in the hit table" if h in removed else "now names a different hit of this clip"
        warnings.append(f"hit {h} {state}, but {', '.join(where)} still names it: {NAMED_NOTE}")
    return {"written": True, "path": _shown(table_path), "rows_added": len(new), "rows_replaced": len(mine),
            "hit_ids": [str(r["hit_id"]) for r in new], "removed_hit_ids": removed, "changed_hit_ids": changed,
            "rows_in_table": len(merged), "row_source": LIVE, "ready_utc": ready, "label": label,
            "warnings": warnings}


# ---- skeleton files -------------------------------------------------------------------------------------------

def write_skeletons(session_dir: Path, rows: list[dict[str, Any]], build_ids: dict[int, str],
                    swings: dict[str, dict[str, Any]], table: dict[str, Any],
                    skeleton_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    """The clip's skeleton files under its live ids, swings/<live id>.json (measure/hit_files.py), once add_clip
    has written the table; the reply's table["skeletons"].

    build_session(..., swings=swings) made one record per posed hit under the id measure.build gave it for this
    clip alone (<session>-NNN); add_clip then gave the same row objects their live ids. build_ids maps each
    row's id() to its build id. A record holds its hit id in two places, its "id" and metadata.hit_id: both
    become the live id, and hit_files.write_swing writes it. A hit with no record this time (not posed, or the
    frames couldn't make one: skeleton_summary's not_written says why) loses any file an earlier send of the
    clip left, and so does a live id the clip no longer has (table["removed_hit_ids"]), so a stale skeleton is
    never read as another hit's. Build ids' files are never touched. It never raises: a failure comes back as
    `why`, with whatever was written before it.
    """
    from measure.hit_files import swing_path, write_swing

    session, sessions_dir = session_dir.name, session_dir.parent
    out: dict[str, Any] = {"written": 0, "hit_ids": [], "not_written": [], "removed": []}
    why_not = {str(p.get("hit_id")): str(p.get("why")) for p in (skeleton_summary or {}).get("not_written") or []}

    def drop(hid: str) -> None:
        if is_build_id(session, hid):
            return
        path = swing_path(session, hid, sessions_dir)
        if path.is_file():
            path.unlink()
            out["removed"].append(hid)

    try:
        for row in rows:
            old, new = build_ids.get(id(row)), str(row["hit_id"])
            record = swings.get(old) if old is not None else None
            if record is None:
                out["not_written"].append({"hit_id": new, "why": why_not.get(str(old), "not posed")})
                drop(new)
                continue
            record = {**record, "id": new, "metadata": {**record["metadata"], "hit_id": new}}
            write_swing(session, record, sessions_dir)
            out["written"] += 1
            out["hit_ids"].append(new)
        for hid in table.get("removed_hit_ids") or []:
            drop(str(hid))
    except Exception as exc:  # noqa: BLE001 - a skeleton file must never cost the clip its reply or log line
        out["why"] = f"{type(exc).__name__}: {exc}"
    return out


__all__ = ["LOCK_FILE", "LiveRowsError", "add_clip", "clip_key", "clip_stem", "is_build_id", "live_hit_id",
           "named_elsewhere", "table_lock", "write_skeletons"]
