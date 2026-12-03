"""PUT /capture/{file}: the phone sends a clip and its sidecar, and gets that clip's hit rows back. Owner: aryan.

Plan v3 Prompt 11 (claim C6): from stopping a recording on the phone to finished hit rows on the laptop in
under 60 seconds, and an honest count of how often that works. GhostCapture's Upload button
(apps/GhostCapture/GhostCapture/Uploader.swift) already sends exactly this: one PUT per file, the sidecar
first and then the clip, with the shared token in the X-Ghost-Token header.

    PUT /capture/GC_20261205T101500Z_B01.json   the sidecar: checked, saved beside where the clip will go
    PUT /capture/GC_20261205T101500Z_B01.mov    the clip: saved, measured on its own, hit rows returned
    PUT /capture/GC_20261205T101500Z_B01.mov?played=12   the same, with the hits a person says were played

Where the files go: data/raw/sessions/<session>/phone/, the folder measure.build reads. The session is the
`session` query parameter, else the X-Ghost-Session header, else GHOST_CAPTURE_SESSION, else the newest
session folder that has a session.yaml (folder names start with the date, so the newest sorts last; the
coach picks its session the same way). Make the day's session folder and its session.yaml first. A session
is named by the rule in measure/session_name.py, such as 2026-12-05-data1: a named session that breaks it
is refused (422, stage "session"), and the newest is picked only from folders named by it.

What happens to a clip (stages in order; the first that fails is the one the reliability log names):

1. upload   the token, the file name (letters, digits, _ and -, then .mov, .mp4, .m4v or .json), the size
            (8 GB for a clip, 5 MB for a sidecar), room on the disk, and the whole body. The file is written
            under a temporary name and only renamed when complete, and an existing file is never replaced.
2. sidecar  the clip's GhostCapture sidecar must already be there. Its frame times are trusted, so its frame
            rate is the real one, and no slow-motion factor is ever guessed (measure/frames.py). A clip that
            comes without one is kept but not measured: the phone sends the .json first.
3. measure  services/measure for this one clip (measure.build.build_session with only=[clip]): the session's
            hand for that block (session.yaml `hand` and `hands:`, reference/hands.py), the racket sounds,
            the watch clock, and pose only on the frames around each contact (measure/body.py). The stroke
            is session.yaml's `stroke` (forehand when it doesn't say, the showcase's scope), never detected.
            The clip's stages are frames, sound, hits, watch (only when session.yaml has a `watch:` entry),
            and pose.
4. numbers  every hit row has its numbers (measure/coverage.py, the one place that says which): contact
            (contact_frame, so stage "frames"), wall (t_wall_s and the wall point, stage "wall"), watch (only
            with a `watch:` entry, stage "watch") and body (stage "pose"), checked in that order. The wall
            point is found in the video only when session.yaml says `wall_points: auto` (off until it is
            checked on the pilot footage), and until then the reason says so in plain words: no clip can be
            complete before that.
5. played   the row count equals the hits played (stage "hits"). Hits played is the `played` query
            parameter on the clip's PUT (a whole number from 1 to 500, else 422 at upload), else
            session.yaml's `played:` entry for the clip's block or clip, matched like `feeds:` and `hands:`.
            It is checked last because it is the one input that may come after the upload: with no count the
            clip is complete as far as the route can tell (`played_checked` false, and a warning says C6
            counts it only once session.yaml has `played:` for it), and scripts/reliability_count.py checks
            the count again from session.yaml when it counts C6.

The reply is 201 with the rows when the clip is complete, and 422 with the rows found so far and the
reason when a stage failed. Beside the rows it gives `played`, `played_source` ("upload", "session.yaml" or
null), `played_checked`, `rows_match_played` (true, false or null), and `coverage`: the counts, the hit
numbers missing each group, and each hit's missing groups and columns (`per_hit`). The phone's Upload button
(apps/GhostCapture/GhostCapture/Uploader.swift) reads only the status code. With "Send to Mac after Stop" on,
the phone reads the whole reply and sends `played` (RemoteClient.swift), then asks for the coach's cue
(pipeline/remote_route.py: POST /remote/coach, which never coaches a trial). Every clip, complete or not,
adds one line to data/processed/reliability.jsonl (pipeline/reliability.py: the counts and the hit numbers
missing each group, not per_hit) before the reply goes out, and its result is kept in
data/processed/sessions/<session>/live/<clip stem>.json.

The hit table: a clip with hit rows, complete or not, adds them to data/processed/sessions/<session>/hits.parquet
straight away, inside the measuring lock (measure/live_rows.py), so the coach, the trial tool and the model see
them at once. Each row says row_source "live" and ready_utc, the time its rows were ready, and its hit_id is
<session>-<clip stem>-NNN, numbered within the clip in time order, so the reply's rows carry the ids the table
holds. The clip's rows replace any rows of the same clip already there, so a clip sent again is never counted
twice, and summary.json is kept in step. The reply's `table` says what happened: path, rows_added,
rows_replaced, the clip's hit_ids, any removed_hit_ids or changed_hit_ids, and warnings (null when the clip gave
no rows). A full `python -m measure.build` still numbers every hit in time order and replaces the live rows and
their ids; don't run it on a session while the phone is uploading to it (measure/live_rows.py says why).

Skeleton files: each posed hit also gets swings/<live hit_id>.json, its skeleton for the ghost
(measure/hit_files.py), written after the table under the same lock (live_rows.write_skeletons). They pose
each hit's follow-through too, about 15% more posed frames, which counts towards the 60 s. The reply's
table["skeletons"] says how many were written and why any hit has none. GHOST_CAPTURE_SKELETONS=off leaves
them out (table["skeletons"] is then null).

Time: each reply says how long each stage took (`stages`, seconds on this laptop) and, from the sidecar's
clock, how long since the phone stopped recording (`since_stop_s`).

Security: the service has no other login. With GHOST_CAPTURE_TOKEN unset every upload is refused, and the
phone can only reach the laptop if the service listens on the network (`--host 0.0.0.0`): do that only on
your own Wi-Fi, with the token set.
"""

from __future__ import annotations

import hmac
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Header, Query, Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from pipeline import reliability

router = APIRouter()

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,119}\.(mov|mp4|m4v|json)$", re.IGNORECASE)
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
MAX_CLIP_BYTES = 8 * 1024 ** 3  # a 4-minute 240 fps block is about 2 GB
MAX_SIDECAR_BYTES = 5 * 1024 ** 2
FREE_MARGIN_BYTES = 1024 ** 3  # keep this much disk free after the upload
TARGET_S = 60.0  # Prompt 11: stop recording to finished rows
DEFAULT_STROKE = "forehand"  # docs/showcase/SHOWCASE.md: forehand straight drive only
STROKES = ("forehand", "backhand")

# measure.build's own stand-ins, for tests: None = the real sound analysis, ffprobe, watch clock fit and pose model.
ANALYSE_FN: Callable[..., dict] | None = None
MEDIA_FN: Callable[[Path], dict] | None = None
SYNC_FN: Callable[..., dict] | None = None
POSE_FN: Callable[..., list] | None = None

_MEASURE_LOCK = threading.Lock()  # one clip measured at a time; the next upload waits its turn


class Refused(Exception):
    """A clip that stops at a stage: the HTTP status, the stage, and why."""

    def __init__(self, status: int, stage: str, reason: str):
        super().__init__(reason)
        self.status, self.stage, self.reason = status, stage, reason


def token_refusal(given: str | None) -> Refused | None:
    """Why a request's X-Ghost-Token is refused, or None when it is the laptop's GHOST_CAPTURE_TOKEN. The one
    token check for everything the phone may ask: this route and POST /remote/coach (pipeline/remote_route.py).
    With GHOST_CAPTURE_TOKEN unset every request is refused."""
    token = os.environ.get("GHOST_CAPTURE_TOKEN") or ""
    if not token:
        return Refused(503, "upload", "uploads are off: set GHOST_CAPTURE_TOKEN on the laptop and in the app")
    if not given or not hmac.compare_digest(given.encode(), token.encode()):
        return Refused(401, "upload", "the upload token doesn't match GHOST_CAPTURE_TOKEN")
    return None


def raw_sessions() -> Path:
    from coach.hits import RAW_SESSIONS

    return Path(os.environ.get("GHOST_CAPTURE_SESSIONS") or RAW_SESSIONS)


def out_sessions() -> Path:
    from coach.hits import PROCESSED_SESSIONS

    return Path(os.environ.get("GHOST_CAPTURE_OUT") or PROCESSED_SESSIONS)


def pick_session(root: Path, wanted: str | None) -> Path:
    """The session folder the upload goes into (see the module doc)."""
    from measure.session_name import SessionNameError, parse, role_of

    if wanted:
        if not SESSION_RE.match(wanted):
            raise Refused(422, "session", "a session is named by its folder, such as 2026-12-05-data1")
        try:
            parse(wanted)
        except SessionNameError as exc:
            raise Refused(422, "session", str(exc)) from None
        folder = root / wanted
        if not (folder / "session.yaml").is_file():
            raise Refused(404, "session", f"no session.yaml in data/raw/sessions/{wanted}: make the session first")
        return folder
    found = sorted(p for p in (root.iterdir() if root.is_dir() else [])
                   if p.is_dir() and role_of(p.name) and (p / "session.yaml").is_file())  # well named only
    if not found:
        raise Refused(409, "session", "no session folder named like 2026-12-05-data1 (the date, then pilot, data or "
                                      "trial) with a session.yaml in data/raw/sessions: make today's first")
    return found[-1]


def phone_dir(folder: Path) -> Path:
    """Where measure.session looks for clips: phone/ when it exists, else the session folder itself."""
    return folder / "phone" if (folder / "phone").is_dir() else folder


def session_stroke(folder: Path) -> tuple[str, str]:
    """(stroke, where it came from): session.yaml `stroke`, else the showcase's scope."""
    import yaml

    try:
        raw = yaml.safe_load((folder / "session.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        raw = {}
    value = str(raw.get("stroke") or "").strip().lower() if isinstance(raw, dict) else ""
    if value in STROKES:
        return value, "session.yaml stroke"
    return DEFAULT_STROKE, "not in session.yaml: forehand, the showcase's scope"


def expects_watch(folder: Path) -> bool:
    """True when session.yaml has a `watch:` entry, so every clip is meant to have its watch data."""
    import yaml

    try:
        raw = yaml.safe_load((folder / "session.yaml").read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(raw, dict) and raw.get("watch") is not None


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def since_stop_s(sidecar: dict[str, Any] | None, now_unix_s: float) -> float | None:
    """Seconds since the phone stopped recording: now minus (first sound sample + recording length)."""
    from capture.sidecar import first_audio_utc_ms

    if not sidecar:
        return None
    start_ms = first_audio_utc_ms(sidecar)
    duration = (sidecar.get("recording") or {}).get("duration_s")
    if start_ms is None or not _finite(duration):
        return None
    return now_unix_s - (start_ms / 1000.0 + float(duration))


def judge(report: dict[str, Any], n_rows: int, watch_expected: bool, *, cover: dict[str, Any] | None = None,
          played: int | None = None) -> tuple[str | None, str | None]:
    """(stage that failed, why) from measure.build's report for the clip; (None, None) when complete.

    After the clip-wide checks: given the clip's coverage (measure/coverage.py clip_coverage), the first group
    of numbers some hit is missing; then, given hits played, the row count against it ("hits"). With no count
    the clip passes as far as this can tell."""
    if report.get("frames_problem"):
        return "frames", f"frame times can't be used: {report['frames_problem']}"
    if report.get("problem"):
        return "sound", str(report["problem"])
    if n_rows == 0:
        return "hits", "no racket hits found in the sound"
    if watch_expected and report.get("watch_problem"):
        return "watch", str(report["watch_problem"])
    body = report.get("body")
    if not body:
        return "pose", "pose did not run: no frames to pose"
    if body.get("problem"):
        return "pose", f"pose not run: {body['problem']}"
    measured, hits = int(body.get("measured") or 0), int(body.get("hits") or n_rows)
    if measured < hits:
        return "pose", f"pose found no body at {hits - measured} of {hits} contacts"
    if cover is not None:
        from measure.coverage import first_gap

        gap = first_gap(cover)
        if gap is not None:
            return gap
    if played is not None and n_rows != played:
        return "hits", f"hit count does not match hits played: {n_rows} rows, {played} played"
    return None, None


def clip_numbers(folder: Path, clip: Path, sidecar: dict[str, Any] | None, report: dict[str, Any],
                 rows: list[dict[str, Any]], played: int | None) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """(the clip's coverage, or None when it stopped before measuring; hits played: {played, source,
    warnings, block}) from measure/coverage.py and session.yaml."""
    from measure.coverage import clip_coverage, hits_played, session_raw, wall_points_mode
    from measure.session import SessionError, _block

    raw = session_raw(folder)
    try:
        block = report.get("block") or _block(raw, clip, sidecar)[0]
    except SessionError:  # a broken blocks: entry; the session stage has already said so
        block = None
    count = hits_played(raw, block, clip, played)
    count["block"] = block
    if not report:
        return None, count
    return clip_coverage(rows, watch_required=expects_watch(folder), wall_points=wall_points_mode(raw)), count


def _timer(times: dict[str, float], stage: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    def timed(*args: Any, **kwargs: Any) -> Any:
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            times[stage] = times.get(stage, 0.0) + time.monotonic() - t0
    return timed


def skeletons_on() -> bool:
    """Skeleton files for live hits (the module doc): on unless GHOST_CAPTURE_SKELETONS is off, 0, false or no."""
    return os.environ.get("GHOST_CAPTURE_SKELETONS", "on").strip().lower() not in ("off", "0", "false", "no")


def _measure(folder: Path, clip: Path, times: dict[str, float],
             swings: dict[str, dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """measure.build for this clip only, with each injectable step timed. Given a dict as swings, build_session
    also poses each hit's follow-through and puts its skeleton record there by its build hit_id."""
    from measure.build import build_session

    if ANALYSE_FN is None:
        from acoustic.run import analyse
    if MEDIA_FN is None:
        from sync.run import media_info
    if SYNC_FN is None:
        from sync.run import sync_files
    if POSE_FN is None:
        from measure.body import pose_clip

    return build_session(
        folder, only=[clip.name],
        analyse_fn=_timer(times, "sound", ANALYSE_FN or analyse),
        media_fn=_timer(times, "media", MEDIA_FN or media_info),
        sync_fn=_timer(times, "watch", SYNC_FN or sync_files),
        pose_fn=_timer(times, "pose", POSE_FN or (lambda c, p, t: pose_clip(c, p, t))),
        swings=swings,
    )


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=1, ensure_ascii=False)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def measure_clip(folder: Path, clip: Path, *, started: float, upload_s: float,
                 played: int | None = None) -> tuple[int, dict[str, Any]]:
    """(HTTP status, reply) for a clip already saved in the session's phone folder. Appends its log line.
    played: the hits played from the upload's query parameter, already checked (None = see session.yaml)."""
    from capture.sidecar import SCHEMA, check
    from measure.coverage import small_coverage

    session, stages, warnings = folder.name, {"upload": upload_s}, []
    sidecar, rows, report, stage, reason = None, [], {}, None, None
    stroke, stroke_source = session_stroke(folder)
    side_path = clip.with_suffix(".json")
    try:
        sidecar = json.loads(side_path.read_text(encoding="utf-8")) if side_path.is_file() else None
    except (OSError, ValueError):
        sidecar = None
    if sidecar is None or not isinstance(sidecar, dict):
        stage, reason = "sidecar", ("no sidecar: the phone sends the .json before the clip" if not side_path.is_file()
                                    else "the sidecar can't be read")
        sidecar = None
    elif sidecar.get("schema") != SCHEMA:
        stage, reason = "sidecar", f"not a GhostCapture sidecar (schema {sidecar.get('schema')!r})"
    else:
        warnings += [f"sidecar: {p}" for p in check(sidecar)]
    times: dict[str, float] = {}
    table: dict[str, Any] | None = None
    swings: dict[str, dict[str, Any]] | None = {} if skeletons_on() else None
    if stage is None:
        with _MEASURE_LOCK:
            t0 = time.monotonic()
            try:
                rows, summary = _measure(folder, clip, times, swings)
                report = summary["recordings"][0] if summary.get("recordings") else {}
                mock = summary.get("label") == "MOCK"
            except Exception as exc:  # noqa: BLE001 - every clip gets its line, whatever went wrong
                from measure.session import SessionError

                stage = "session" if isinstance(exc, SessionError) else "measure"
                reason = (f"the session can't be read: {exc}" if stage == "session"
                          else f"measure stopped: {type(exc).__name__}: {exc}")
                mock = False
            if rows and stage is None:  # the clip's rows go into the session's hits.parquet now (measure/live_rows.py)
                from measure.live_rows import add_clip, write_skeletons

                build_ids = {id(r): str(r.get("hit_id")) for r in rows}  # add_clip renames these rows to live ids
                table = _timer(times, "table", add_clip)(out_sessions() / session, rows, summary, raw_folder=folder,
                                                        managed=("swings",) if swings is not None else ())
                warnings += table["warnings"]
                table["skeletons"] = None
                if swings is not None and table.get("written"):
                    sk = _timer(times, "skeletons", write_skeletons)(out_sessions() / session, rows, build_ids,
                                                                     swings, table, summary.get("skeletons"))
                    table["skeletons"] = sk
                    if sk.get("why"):
                        warnings.append(f"skeleton files not written: {sk['why']}")
                    elif sk["not_written"]:
                        warnings.append(f"skeleton files: {len(sk['not_written'])} of {len(rows)} hits have none "
                                        f"({sk['not_written'][0]['why']})")
            measured_s = time.monotonic() - t0
        stages.update(times)
        stages["other"] = max(0.0, measured_s - sum(times.values()))
    else:
        mock = False
    cover, count = clip_numbers(folder, clip, sidecar, report, rows, played)
    warnings += count["warnings"]
    numbers_ok = False
    if stage is None:
        watch_expected = expects_watch(folder)
        numbers_ok = judge(report, len(rows), watch_expected, cover=cover) == (None, None)
        stage, reason = judge(report, len(rows), watch_expected, cover=cover, played=count["played"])
    match = None if count["played"] is None else len(rows) == count["played"]
    seconds = time.monotonic() - started
    since = since_stop_s(sidecar, time.time())
    reply = {
        "ok": stage is None, "complete": stage is None, "stage_failed": stage, "reason": reason,
        "session": session, "clip": clip.name,
        "hand": report.get("hand"), "stroke": stroke, "stroke_source": stroke_source,
        "fps_real": report.get("fps_real"), "frames_source": report.get("frames_source"),
        "hits": len(rows), "body_measured": int((report.get("body") or {}).get("measured") or 0),
        "rows": rows, "seconds": round(seconds, 3), "since_stop_s": None if since is None else round(since, 3),
        "target_s": TARGET_S, "stages": {k: round(v, 3) for k, v in stages.items()},
        "warnings": warnings, "label": "MOCK" if mock else "MEASURED",
        "block": count["block"], "played": count["played"], "played_source": count["source"],
        "played_checked": count["played"] is not None, "rows_match_played": match, "coverage": cover,
    }
    if report:
        reply["measure_report"] = {k: v for k, v in report.items() if k != "_sync"}
    reply["table"] = table
    reply = _jsonable(reply)
    entry = reliability.line(
        clip=clip.name, session=session, stage_failed=stage, reason=reason, hits=len(rows),
        body_measured=reply["body_measured"], seconds=seconds, since_stop_s=since, stages=stages,
        fps_real=report.get("fps_real"), frames_source=report.get("frames_source"),
        sidecar_app=(sidecar or {}).get("app") if sidecar else None, mock=mock, warnings=warnings,
        block=count["block"], played=count["played"], played_source=count["source"], rows_match_played=match,
        numbers_complete=numbers_ok, coverage=small_coverage(cover))
    try:
        _write_json(out_sessions() / session / "live" / f"{clip.stem}.json", reply)
        reply["saved"] = f"data/processed/sessions/{session}/live/{clip.stem}.json"
    except OSError as exc:
        reply["warnings"].append(f"the result could not be saved: {exc}")
    reliability.append(entry)
    return (201 if stage is None else 422), reply


# ---- the route ---------------------------------------------------------------------------------------

def _refuse(exc: Refused, *, name: str | None, session: str | None, started: float,
            authenticated: bool = True) -> JSONResponse:
    """Log the refused upload (one line) and answer the phone."""
    stem_name = name if name and NAME_RE.match(name) else None
    reliability.append(reliability.line(
        clip=stem_name, session=session, stage_failed=exc.stage, reason=exc.reason,
        seconds=time.monotonic() - started, authenticated=authenticated))
    return JSONResponse({"ok": False, "stage_failed": exc.stage, "detail": exc.reason}, status_code=exc.status)


async def _receive(request: Request, folder: Path, name: str, limit: int) -> tuple[Path, int]:
    """Stream the body to a temporary file in folder; (its path, its size)."""
    declared = request.headers.get("content-length")
    if declared is not None:
        if not declared.isdigit():
            raise Refused(400, "upload", "the Content-Length header is not a number")
        if int(declared) > limit:
            raise Refused(413, "upload", f"the file is over the {limit // 1024 ** 2} MB limit")
    need = int(declared or 0) + FREE_MARGIN_BYTES
    if shutil.disk_usage(folder).free < need:
        raise Refused(507, "upload", "the laptop's disk is nearly full: free some space, then send it again")
    tmp = folder / f".{name}.part-{uuid.uuid4().hex[:12]}"
    size = 0
    try:
        with tmp.open("wb") as stream:
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise Refused(413, "upload", f"the file is over the {limit // 1024 ** 2} MB limit")
                stream.write(chunk)
    except ClientDisconnect:
        tmp.unlink(missing_ok=True)
        raise Refused(400, "upload", "the phone stopped sending before the end of the file") from None
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise Refused(422, "upload", "the file is empty")
    return tmp, size


def _place(tmp: Path, dest: Path) -> bool:
    """Move the finished upload to its name without ever replacing a file. False when the name is taken."""
    try:
        os.link(tmp, dest)
    except FileExistsError:
        return False
    except OSError:  # a disk without hard links
        if dest.exists():
            return False
        os.replace(tmp, dest)
        return True
    tmp.unlink(missing_ok=True)
    return True


@router.put("/capture/{name}")
async def put_capture(name: str, request: Request,
                      session: str | None = Query(None, description="session folder name; default the newest"),
                      played: str | None = Query(None, description="hits played in the clip, 1 to 500; default "
                                                 "session.yaml's played: for its block or clip"),
                      x_ghost_token: str | None = Header(None),
                      x_ghost_session: str | None = Header(None)) -> JSONResponse:
    started = time.monotonic()
    bad_token = token_refusal(x_ghost_token)
    if bad_token is not None:
        return _refuse(bad_token, name=name, session=None, started=started, authenticated=False)
    if not NAME_RE.match(name):
        return _refuse(Refused(422, "upload", "file names are letters, digits, _ and -, then .mov, .mp4, .m4v or .json"),
                       name=None, session=None, started=started)
    folder: Path | None = None
    played_n: int | None = None
    try:
        if played is not None and not name.lower().endswith(".json"):
            from measure.coverage import PLAYED_RULE, parse_played

            played_n = parse_played(played)
            if played_n is None:
                raise Refused(422, "upload", f"played must be {PLAYED_RULE}, not {played!r}")
        folder = pick_session(raw_sessions(), session or x_ghost_session or os.environ.get("GHOST_CAPTURE_SESSION"))
        phone = phone_dir(folder)
        is_sidecar = name.lower().endswith(".json")
        tmp, _ = await _receive(request, phone, name, MAX_SIDECAR_BYTES if is_sidecar else MAX_CLIP_BYTES)
        dest = phone / name
        if is_sidecar:
            return _take_sidecar(tmp, dest, folder.name)
        upload_s = time.monotonic() - started
        if not _place(tmp, dest):
            tmp.unlink(missing_ok=True)
            raise Refused(409, "upload", "this clip is already here, so it was not measured again")
    except Refused as exc:
        return _refuse(exc, name=name, session=None if folder is None else folder.name, started=started)
    status, reply = await run_in_threadpool(measure_clip, folder, dest, started=started, upload_s=upload_s,
                                            played=played_n)
    if status != 201:
        reply["detail"] = f"{reply['stage_failed']}: {reply['reason']}"
    return JSONResponse(reply, status_code=status)


def _take_sidecar(tmp: Path, dest: Path, session: str) -> JSONResponse:
    """Check a received sidecar and put it in place. A sidecar is never measured on its own, so a good one adds
    no log line; a bad one is refused (and logged) and never left where measure.session would trip over it."""
    from capture.sidecar import SCHEMA, check, missing_fields

    try:
        data = json.loads(tmp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        tmp.unlink(missing_ok=True)
        raise Refused(422, "sidecar", "the sidecar is not readable JSON") from None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        tmp.unlink(missing_ok=True)
        raise Refused(422, "sidecar", "not a GhostCapture sidecar (wrong schema)")
    if dest.exists():
        same = dest.read_bytes() == tmp.read_bytes()
        tmp.unlink(missing_ok=True)
        if not same:
            raise Refused(409, "upload", "a different sidecar with this name is already here")
        return JSONResponse({"ok": True, "file": dest.name, "session": session, "already_here": True}, status_code=200)
    if not _place(tmp, dest):
        tmp.unlink(missing_ok=True)
        raise Refused(409, "upload", "a sidecar with this name is already here")
    return JSONResponse({"ok": True, "file": dest.name, "session": session, "missing": missing_fields(data),
                         "problems": check(data)}, status_code=201)
