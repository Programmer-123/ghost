"""Claim C6, "It works every time": how many of the last 40 consecutive real session clips were complete
within 60 s of the phone stopping the recording, how many were complete at all, and why the rest weren't.
Writes `c6` in docs/showcase/results.json.

Run from the repo root, with the Python environment active (session.yaml is read with PyYAML):

  python3 scripts/reliability_count.py              # read data/processed/reliability.jsonl, write c6
  python3 scripts/reliability_count.py --dry-run    # print c6, write nothing

Windows (PowerShell): py scripts\\reliability_count.py

The log has one line per clip the phone sent to the service's PUT /capture route, success or failure
(services/pipeline/reliability.py writes it; services/pipeline/capture_route.py says what each stage
checks). This script only reads it, and the sessions' session.yaml. What counts:

  - only real session clips: lines the service marked `real` (an upload that passed the token check, not
    MOCK, with a GhostCapture sidecar, or a GhostCapture file name when it failed before any sidecar could
    be read, so a real clip's early failure still counts). Every other line is listed under `not_counted`
    with why, so an old recording, a test clip or a refused stranger never reaches c6;
  - each clip once, by its first try: a clip sent again after a failure still counts as that failure,
    and the later tries are only counted (`retries`);
  - only lines written under the complete-clip rule (ghost-reliability/2, from 3 Dec 2026). A
    ghost-reliability/1 line was written before the route checked each hit's numbers or the hits played,
    so it can't show whether its clip was complete. It is listed under `not_counted`, and a later try of
    the same clip is still a later try (left out), so sending a clip again never turns an old failure into
    a counted success;
  - the last 40 of those, in the order they arrived, failures included. Fewer than 40 gives the count so
    far, and the result says the claim needs 40;
  - complete (docs/showcase/CLAIMS.md, C6): every stage ran, the clip gave at least one hit row, every row has
    its contact, wall and body numbers, plus its watch numbers when session.yaml has a `watch:` entry
    (services/measure/coverage.py), and its row count equals the hits played. The service's line says
    whether everything but the count passed (`numbers_complete`). Hits played is the count given with the
    upload (`played` on the PUT); else session.yaml's `played:` entry for the clip's block or clip, read
    now, so a count added after the upload counts (the line's own copy from upload time is used only when
    session.yaml can't be read here). A clip with no count anywhere is not complete ("hits: hits played not
    given"). The rest are counted by the stage that failed and by reason;
  - the headline: complete within 60 s, a complete clip whose reply came within 60 s of stopping the
    recording (the sidecar's clock against the laptop's). `met` is whether that reaches 36 of 40.
    Plain complete, at any time, is reported beside it, with the seconds per stage.

c6 is written only when the log has at least one real session clip; otherwise nothing is written and the
script exits 2. --since YYYY-MM-DD leaves out clips sent before that day. --sessions DIR reads session.yaml
from DIR/<session>/ instead of data/raw/sessions (tests). Standard library only, except reading session.yaml,
which goes through services/measure/coverage.py (PyYAML, the same matcher as `feeds:` and `hands:`).

The hackathon's older count, single-swing clips through POST /process with a coach call and a ghost, is
still here as a subcommand (it writes nothing):

  python3 scripts/reliability_count.py upload data/raw/reliability --service http://localhost:8014

UPLOAD COUNT (the subcommand):
Reliability count: how many single-swing clips run end to end through the upload path.

Sends every clip in a folder, one at a time, to the local service's POST /process (the endpoint
/upload uses). Prints one row per clip, then one summary line:

  N of M uploads ran end to end with a coach call and ghost

"ran ok?" is yes when the service answered 201 with a coach result and a compare result, and both
balls (yours and the ghost's) are PREDICTED paths. A refused upload shows the service's own error
text in the error column.

The summary counts an upload only when all of these hold:
  - it ran ok;
  - the coach named a fault (its call, the top fault);
  - the ghost makes the coach's ghost_fix: the compare's fix id equals coach.ghost_fix, the amount
    is above 0, and compare.noCorrection is false.
When the top fault can't be animated, the coach's ghost shows its worst fault that can be
(ghost_fault, whose fix is ghost_fix). The coach call column then reads
"<top fault> (ghost shows <ghost_fault>)", and the row counts only if the compare made that fix.
A clean swing runs ok, but the coach finds no fault and the ghost doesn't change, so it isn't
counted. Its error column says "not counted: ..." and why. The line above the summary gives the
plain ran-ok count.

Read-only. Clips are only opened for reading, and the script writes no files. It snapshots this
repo's public/swings before the first upload and again after every clip, and stops with exit 1 if
anything there changed.

The service saves each upload under its GHOST_SWINGS_DIR (default data/processed, git-ignored), and
/ghost lists what it saved. To keep the count out of the demo's swing list, run a second service with
a temp folder. Start it from services/:

  GHOST_SWINGS_DIR="$(mktemp -d)" python -m uvicorn pipeline.server:app --port 8014

then, from the repo root in a second terminal:

  python3 scripts/reliability_count.py upload data/raw/reliability --service http://localhost:8014

Windows (PowerShell): py scripts\\reliability_count.py upload data\\raw\\reliability --service http://localhost:8014

Which files count as clips:
  - .mov, .mp4, .m4v or .avi (any case), directly inside the folder, in name order;
  - hidden files and everything else are skipped and listed;
  - a clip over the service's 250 MB limit is not sent, and counts as not end to end.
--slowdown, --hand and --stroke go with every clip. Without them the service detects each one, as
/upload's Auto does.

Exit 0 when the count finished, whatever N is. Exit 1 when the service isn't answering, stops
answering mid-run, or public/swings changed. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PUBLIC_SWINGS = REPO / "public" / "swings"
VIDEO_SUFFIXES = (".mov", ".mp4", ".m4v", ".avi")  # what POST /process accepts
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # services/pipeline/server.py MAX_UPLOAD_BYTES
CHUNK_BYTES = 1024 * 1024
TIMEOUT_S = 900.0     # one clip: the service answers only when pose, coach and ghost are done
BUSY_WAIT_S = 600.0   # how long to keep retrying while the service is busy with another clip (429)
BUSY_RETRY_S = 15.0
HEALTH_TIMEOUT_S = 5.0
SUMMARY = "{n} of {m} uploads ran end to end with a coach call and ghost"
HEADERS = ("#", "clip", "ran ok?", "stroke detected", "coach call", "ghost_fix",
           "front wall you→ghost (PREDICTED)", "time", "error")


@dataclass
class Row:
    clip: str
    ran: bool = False  # 201, coach and compare results, both balls PREDICTED
    ok: bool = False   # ran, the coach named a fault, and the ghost makes the coach's ghost_fix: counted
    stroke: str = "-"
    call: str = "-"
    ghost_fix: str = "-"
    wall: str = "-"
    seconds: float | None = None
    error: str = ""


class ServiceDown(Exception):
    """The service stopped answering, so the rest of the count would say nothing about the clips."""


def list_clips(folder: Path) -> tuple[list[Path], list[str]]:
    """The clips directly inside folder in name order, and the names of everything else skipped."""
    clips, skipped = [], []
    for path in sorted(folder.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in VIDEO_SUFFIXES:
            clips.append(path)
        else:
            skipped.append(path.name)
    return clips, skipped


def snapshot(folder: Path) -> dict[str, tuple[int, int]]:
    """Every file under folder with its size and modification time, to tell whether anything changed."""
    if not folder.is_dir():
        return {}
    files = {}
    for path in folder.rglob("*"):
        if path.is_file():
            stat = path.stat()
            files[path.relative_to(folder).as_posix()] = (stat.st_size, stat.st_mtime_ns)
    return files


def changes(before: dict[str, tuple[int, int]], after: dict[str, tuple[int, int]]) -> list[str]:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in set(before) & set(after) if before[k] != after[k])
    return ([f"added {k}" for k in added] + [f"removed {k}" for k in removed]
            + [f"changed {k}" for k in changed])


def multipart(clip: Path, fields: dict[str, str]) -> tuple[str, int, Callable[[], Iterator[bytes]]]:
    """A streamed multipart body: the form fields, then the clip read in 1 MB chunks (never all at once)."""
    boundary = f"ghost-reliability-{uuid.uuid4().hex}"
    name = re.sub(r"[^A-Za-z0-9._-]", "_", clip.name)  # the service only reads the suffix
    head = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
                    for key, value in fields.items())
    head += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
             "Content-Type: application/octet-stream\r\n\r\n").encode()
    tail = f"\r\n--{boundary}--\r\n".encode()

    def body() -> Iterator[bytes]:
        yield head
        with clip.open("rb") as stream:
            while chunk := stream.read(CHUNK_BYTES):
                yield chunk
        yield tail

    return f"multipart/form-data; boundary={boundary}", len(head) + clip.stat().st_size + len(tail), body


def _json(raw: bytes) -> object:
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return raw.decode("utf-8", "replace").strip()[:300]


def post_clip(service: str, clip: Path, fields: dict[str, str], timeout: float) -> tuple[int, object]:
    """POST one clip to /process. Returns (HTTP status, parsed body); connection errors are raised."""
    content_type, length, body = multipart(clip, fields)
    request = urllib.request.Request(f"{service}/process", data=body(), method="POST", headers={
        "Content-Type": content_type, "Content-Length": str(length), "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, _json(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, _json(exc.read())


def healthy(service: str) -> str | None:
    """None when GET /health answers {"ok": true}, else what went wrong."""
    try:
        with urllib.request.urlopen(f"{service}/health", timeout=HEALTH_TIMEOUT_S) as response:
            body = _json(response.read())
    except urllib.error.HTTPError as exc:
        return f"/health answered HTTP {exc.code}"
    except (urllib.error.URLError, OSError) as exc:
        return f"no answer ({getattr(exc, 'reason', exc)})"
    return None if isinstance(body, dict) and body.get("ok") is True else f"/health answered {body!r}"


def _get(data: object, *keys: str) -> object:
    for key in keys:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _number(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _metres(value: object) -> str:
    number = _number(value)
    return "none" if number is None else f"{number:.2f}"


def judge(row: Row, status: int, body: object) -> Row:
    """Fill the row from the service's answer and decide whether the upload ran end to end."""
    if status != 201:
        detail = _get(body, "detail") if isinstance(body, dict) else body
        row.error = f"HTTP {status}: {detail if isinstance(detail, str) else json.dumps(detail)[:300]}"
        return row
    coach, comparison = _get(body, "coach"), _get(body, "compare")
    if not isinstance(coach, dict) or not isinstance(comparison, dict):
        row.error = "the service answered 201 without a coach or compare result"
        return row
    broken, uncounted, notes = [], [], []

    stroke = coach.get("stroke") or _get(comparison, "assumptions", "stroke", "value")
    source = _get(comparison, "you", "swing", "metadata", "strokeSource") or coach.get("stroke_source")
    row.stroke = f"{stroke} ({source})" if stroke and source else str(stroke or "none")

    # The call is the coach's top fault. The ghost animates ghost_fault (the worst fault it can show,
    # services/coach/agent.py), whose fix is ghost_fix: the one the compare must have made to count.
    top_id, ghost_id = _get(coach, "fault", "id"), _get(coach, "ghost_fault", "id")
    if top_id:
        row.call = str(top_id) + (f" (ghost shows {ghost_id})" if ghost_id and ghost_id != top_id else "")
    else:
        row.call = "no fault"
        uncounted.append("the coach named no fault")

    fix_id, amount = _get(comparison, "fix", "id"), _number(_get(comparison, "fix", "amount"))
    coach_fix = coach.get("ghost_fix")
    if comparison.get("noCorrection") is True or not fix_id or amount is None or amount <= 0:
        row.ghost_fix = "none (unchanged ghost)"
        note = coach.get("ghost_note")
        uncounted.append("the ghost makes no fix" + (f": {note}" if isinstance(note, str) and note else ""))
    else:
        row.ghost_fix = f"{fix_id} {amount:g} {_get(comparison, 'fix', 'unit') or ''}".rstrip()
        if fix_id != coach_fix:
            uncounted.append(f"the ghost makes {fix_id}, but the coach's ghost_fix is {coach_fix or 'none'}")

    balls = {side: _get(comparison, side, "ball") for side in ("you", "ghost")}
    for side, ball in balls.items():
        if not (isinstance(ball, dict) and ball.get("predicted") is True and ball.get("label") == "PREDICTED"):
            broken.append(f"no PREDICTED ball for {side}")
    row.wall = f"{_metres(_get(balls['you'], 'frontWallHeightM'))} → {_metres(_get(balls['ghost'], 'frontWallHeightM'))} m"

    written, rejected = _number(body.get("written")), body.get("rejected")
    if written is not None and written > 1:
        notes.append(f"note: {written:g} swings found; this row is the first")
    if isinstance(rejected, list) and rejected:
        notes.append(f"note: {len(rejected)} candidate swing(s) rejected")
    row.ran = not broken
    row.ok = row.ran and not uncounted
    if row.ran and uncounted:
        broken = [f"not counted: {'; '.join(uncounted)}"]
    else:
        broken += uncounted
    row.error = "; ".join(broken + notes)
    return row


def run_clip(service: str, clip: Path, fields: dict[str, str], timeout: float, busy_wait: float,
             say: Callable[[str], None]) -> Row:
    row = Row(clip.name)
    size = clip.stat().st_size
    if size == 0:
        row.error = "empty file; not sent"
        return row
    if size > MAX_UPLOAD_BYTES:
        row.error = f"{size / 1048576:.0f} MB is over the service's 250 MB upload limit; not sent"
        return row
    start, deadline = time.monotonic(), time.monotonic() + busy_wait
    try:
        while True:
            status, body = post_clip(service, clip, fields, timeout)
            if status != 429 or time.monotonic() >= deadline:
                break
            say(f"  the service is busy with another clip (429); retrying in {BUSY_RETRY_S:g} s")
            time.sleep(BUSY_RETRY_S)
    except TimeoutError:
        row.error = f"no answer within {timeout:g} s"
    except (urllib.error.URLError, OSError) as exc:
        down = healthy(service)
        if down:
            row.error = f"the service stopped answering during this clip ({down})"
            row.seconds = time.monotonic() - start
            raise ServiceDown(row.error) from None
        row.error = f"upload failed: {getattr(exc, 'reason', exc)}"
    else:
        judge(row, status, body)
    row.seconds = time.monotonic() - start
    return row


def table(rows: list[Row]) -> list[str]:
    cells = [[str(i), r.clip, "yes" if r.ran else "no", r.stroke, r.call, r.ghost_fix, r.wall,
              "-" if r.seconds is None else f"{r.seconds:.0f} s", r.error or "-"]
             for i, r in enumerate(rows, 1)]
    widths = [max(len(line[c]) for line in [list(HEADERS), *cells]) for c in range(len(HEADERS) - 1)]

    def line(values: list[str]) -> str:
        return "  ".join(v.ljust(w) for v, w in zip(values, widths)) + "  " + values[-1]

    return [line(list(HEADERS)), line(["-" * w for w in widths] + ["-" * len(HEADERS[-1])])] + [line(c) for c in cells]


def summary(rows: list[Row]) -> str:
    return SUMMARY.format(n=sum(r.ok for r in rows), m=len(rows))


def ran_line(rows: list[Row]) -> str:
    return (f"Ran ok (201, coach and compare results, both balls PREDICTED): {sum(r.ran for r in rows)} of "
            f"{len(rows)}; the coach named a fault the ghost fixes: {sum(r.ok for r in rows)} of {len(rows)}.")


def upload_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reliability_count.py upload",
                                     description="Count how many single-swing clips run end to end "
                                     "through the service's POST /process (read-only on the clips).")
    parser.add_argument("folder", type=Path, help="folder of single-swing clips (copy them out of Downloads first)")
    parser.add_argument("--service", default="http://localhost:8000", help="the Python service (default %(default)s)")
    parser.add_argument("--slowdown", type=float, help="send this slowdown with every clip (default: detected)")
    parser.add_argument("--hand", choices=("R", "L", "auto"), help="send this hand with every clip")
    parser.add_argument("--stroke", choices=("forehand", "backhand", "auto"), help="send this stroke with every clip")
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S, help="seconds to wait for one clip (default %(default)g)")
    parser.add_argument("--busy-wait", type=float, default=BUSY_WAIT_S,
                        help="seconds to keep retrying while the service is busy, 429 (default %(default)g)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")

    def say(text: str) -> None:
        print(text, file=sys.stderr, flush=True)

    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")
    service = args.service.rstrip("/")
    fields = {key: str(value) for key, value in
              (("slowdown", args.slowdown), ("hand", args.hand), ("stroke", args.stroke)) if value is not None}
    clips, skipped = list_clips(args.folder)
    if not clips:
        parser.error(f"no .mov, .mp4, .m4v or .avi clips directly inside {args.folder}")
    down = healthy(service)
    if down:
        print(f"FAIL  the service at {service} isn't answering: {down}. Start it first (see the top of this script).")
        return 1

    print(f"Service {service}; {len(clips)} clip(s) from {args.folder}"
          + (f"; sent with {fields}" if fields else "; slowdown, hand and stroke detected by the service"))
    if skipped:
        print(f"Skipped (not a clip): {', '.join(skipped)}")
    before, rows, stop = snapshot(PUBLIC_SWINGS), [], None
    try:
        for i, clip in enumerate(clips, 1):
            say(f"[{i}/{len(clips)}] {clip.name} ({clip.stat().st_size / 1048576:.1f} MB) ...")
            try:
                rows.append(run_clip(service, clip, fields, args.timeout, args.busy_wait, say))
            except ServiceDown as exc:
                rows.append(Row(clip.name, error=str(exc)))
                stop = f"INCOMPLETE: the service stopped answering; {len(clips) - i} clip(s) not sent"
                break
            say(f"  {'counted' if rows[-1].ok else 'ran, not counted' if rows[-1].ran else 'failed'} "
                f"in {rows[-1].seconds or 0:.0f} s")
            changed = changes(before, snapshot(PUBLIC_SWINGS))
            if changed:
                stop = (f"FAIL  public/swings changed after {clip.name} ({', '.join(changed[:5])}): the service "
                        "is saving uploads there. Restart it with GHOST_SWINGS_DIR set to a temp folder.")
                break
    except KeyboardInterrupt:
        stop = f"INCOMPLETE: stopped by Ctrl-C; {len(clips) - len(rows)} clip(s) not sent"

    print()
    print("\n".join(table(rows)))
    print()
    print(ran_line(rows))
    print(summary(rows))
    if stop:
        print(stop)
        return 1
    return 0


# ---- claim C6, from the reliability log ------------------------------------------------------------

LOG = REPO / "data" / "processed" / "reliability.jsonl"
RESULTS = REPO / "docs" / "showcase" / "results.json"
SESSIONS = REPO / "data" / "raw" / "sessions"  # services/coach/hits.py RAW_SESSIONS
LOG_SCHEMA = "ghost-reliability/2"  # services/pipeline/reliability.py SCHEMA
OLD_SCHEMAS = ("ghost-reliability/1",)
OLD_LINE = ("written before the complete-clip rule of 3 Dec 2026 (ghost-reliability/1): no numbers per hit "
            "or hits played")
WINDOW = 40
TARGET = 36
TARGET_S = 60.0  # services/pipeline/capture_route.py TARGET_S
STAGE_ORDER = ("upload", "sidecar", "session", "frames", "sound", "hits", "wall", "watch", "pose", "measure")
MAX_PLAYED = 500  # services/measure/coverage.py MAX_PLAYED
NOT_GIVEN = "hits played not given"
MISMATCH = "hit count does not match hits played"  # services/pipeline/capture_route.py judge


def read_log(path: Path) -> tuple[list[dict], int]:
    """(every parsed line in file order, how many lines could not be read)."""
    lines, unreadable = [], 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for text in stream:
            if not text.strip():
                continue
            try:
                entry = json.loads(text)
            except ValueError:
                unreadable += 1
                continue
            if isinstance(entry, dict):
                lines.append(entry)
            else:
                unreadable += 1
    return lines, unreadable


def reason_key(reason: object) -> str:
    """The countable part of a reason: the words before any ':' detail."""
    return str(reason or "no reason given").split(":", 1)[0].strip()


def _stats(values: list[float]) -> dict:
    values = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not values:
        return {"n": 0, "median": None, "max": None}
    mid = len(values) // 2
    median = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2
    return {"n": len(values), "median": round(median, 2), "max": round(values[-1], 2)}


def choose(lines: list[dict], since: str | None = None) -> tuple[list[dict], dict, int]:
    """(the clips that count, first tries of real session clips in log order; why other lines don't count;
    how many later tries were left out)."""
    not_counted: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    chosen, retries = [], 0

    def skip(why: str) -> None:
        not_counted[why] = not_counted.get(why, 0) + 1

    for entry in lines:
        if entry.get("schema") not in (LOG_SCHEMA, *OLD_SCHEMAS) or entry.get("source") != "capture":
            skip("not a line from the capture route")
            continue
        if since and str(entry.get("at_utc") or "")[:10] < since:
            skip(f"sent before {since}")
            continue
        if entry.get("real") is not True:
            for why in entry.get("not_real") or ["not marked real"]:
                skip(str(why))
            continue
        key = (str(entry.get("session")), Path(str(entry.get("clip"))).stem)
        if key in seen:
            retries += 1
            continue
        seen.add(key)
        if entry.get("schema") != LOG_SCHEMA:  # its first try can't be judged, and later tries stay later tries
            skip(OLD_LINE)
            continue
        chosen.append(entry)
    return chosen, not_counted, retries


def _count(value: object) -> int | None:
    """A count of hits played as the service logs it (a whole number from 1 to MAX_PLAYED), else None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 1 <= value <= MAX_PLAYED else None


class SessionCounts:
    """session.yaml's `played:` entries, read once per session from the sessions folder."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._raw: dict[str, dict | None] = {}

    def raw(self, session: str) -> dict | None:
        if session not in self._raw:
            folder = self.root / session
            if not (folder / "session.yaml").is_file():
                self._raw[session] = None
            else:
                _services_on_path()
                from measure.coverage import session_raw

                self._raw[session] = session_raw(folder)
        return self._raw[session]

    def played(self, session: str, block: object, clip: object) -> tuple[int | None, str | None]:
        """(session.yaml's count for this clip, or None; why none, or None when session.yaml can't be read)."""
        raw = self.raw(session)
        if raw is None:
            return None, None
        from measure.coverage import played_entry

        n, problem = played_entry(raw, str(block) if block else None, str(clip or ""))
        return n, problem or "no played: entry for it in session.yaml"


def _services_on_path() -> None:
    services = str(REPO / "services")
    if services not in sys.path:
        sys.path.insert(0, services)


def hits_played_now(entry: dict, counts: SessionCounts) -> tuple[int | None, str | None, str | None]:
    """(hits played, where from, why none) for one line: the upload's count, else session.yaml now, else the
    line's copy of session.yaml's count from upload time (only when session.yaml can't be read here)."""
    own = _count(entry.get("played"))
    if own is not None and entry.get("played_source") == "upload":
        return own, "upload", None
    n, why = counts.played(str(entry.get("session")), entry.get("block"), entry.get("clip"))
    if n is not None:
        return n, "session.yaml", None
    if own is not None and why is None:
        return own, "session.yaml at upload", None
    return None, None, why or "session.yaml not found for this session"


def verdict(entry: dict, counts: SessionCounts) -> dict:
    """Whether one counted clip is complete for C6, within 60 s, and if not the stage and reason."""
    played, source, why = hits_played_now(entry, counts)
    out = {"played": played, "played_from": source, "complete": False, "within": False, "stage": None,
           "reason": None}
    if entry.get("numbers_complete") is not True:
        out.update(stage=str(entry.get("stage_failed") or "unknown"), reason=entry.get("reason"))
    elif played is None:
        out.update(stage="hits", reason=f"{NOT_GIVEN}: {why}")
    elif entry.get("hits") != played:
        out.update(stage="hits", reason=f"{MISMATCH}: {entry.get('hits')} rows, {played} played ({source})")
    else:
        since = entry.get("since_stop_s")
        out["complete"] = True
        out["within"] = isinstance(since, (int, float)) and not isinstance(since, bool) and since <= TARGET_S
    return out


def c6_entry(lines: list[dict], unreadable: int, log: str, since: str | None = None,
             sessions: Path | None = None) -> dict | None:
    """The c6 entry, or None when the log has no real session clip. sessions: where each session's
    session.yaml is (default data/raw/sessions)."""
    chosen, not_counted, retries = choose(lines, since)
    if not chosen:
        return None
    counts = SessionCounts(SESSIONS if sessions is None else sessions)
    window = chosen[-WINDOW:]
    n = len(window)
    judged = [(e, verdict(e, counts)) for e in window]
    done = [e for e, v in judged if v["complete"]]
    quick = [e for e, v in judged if v["within"]]
    by_stage: dict[str, int] = {}
    reasons: dict[str, int] = {}
    played_from: dict[str, int] = {}
    for e, v in judged:
        where = v["played_from"] or "not given"
        played_from[where] = played_from.get(where, 0) + 1
        if v["complete"]:
            continue
        by_stage[v["stage"]] = by_stage.get(v["stage"], 0) + 1
        key = f"{v['stage']}: {reason_key(v['reason'])}"
        reasons[key] = reasons.get(key, 0) + 1
    order = {s: i for i, s in enumerate(STAGE_ORDER)}
    stage_names = sorted({k for e in window for k in (e.get("stages") or {})})
    if n == WINDOW:
        result = (f"{len(quick)} of {WINDOW} consecutive clips complete within {TARGET_S:g} s "
                  f"({len(done)} complete at any time)")
    else:
        result = (f"{len(quick)} of {n} so far complete within {TARGET_S:g} s ({len(done)} complete at any time); "
                  f"the claim needs {WINDOW} consecutive clips")
    if unreadable:
        result += f"; {unreadable} log line(s) could not be read"
    return {
        "claim": "C6 It works every time",
        "target": (f"{TARGET} of {WINDOW} consecutive clips or better complete within {TARGET_S:g} s of stopping "
                   "the recording, failures included (the hackathon live test on 15 Nov was 18 of 43)"),
        "result": result,
        "met": (len(quick) >= TARGET) if n == WINDOW else None,
        "label": "MEASURED",
        "clips": n,
        "complete_within_60_s": len(quick),
        "complete": len(done),
        "complete_after_60_s": len(done) - len(quick),
        "played_from": dict(sorted(played_from.items(), key=lambda kv: -kv[1])),
        "failed_by_stage": dict(sorted(by_stage.items(), key=lambda kv: order.get(kv[0], 99))),
        "reasons": sorted(([k, v] for k, v in reasons.items()), key=lambda kv: (-kv[1], kv[0])),
        "failed_clips": [{"session": e.get("session"), "clip": e.get("clip"), "stage": v["stage"],
                          "reason": v["reason"]} for e, v in judged if not v["complete"]],
        "seconds_on_laptop": _stats([e.get("seconds") for e in done]),
        "since_stop_s": _stats([e.get("since_stop_s") for e in done]),
        "stage_seconds_median": {s: _stats([(e.get("stages") or {}).get(s) for e in done])["median"]
                                 for s in stage_names},
        "first": {k: window[0].get(k) for k in ("session", "clip", "at_utc")},
        "last": {k: window[-1].get(k) for k in ("session", "clip", "at_utc")},
        "measured_at": window[-1].get("at_utc"),
        "retries_left_out": retries,
        "not_counted": dict(sorted(not_counted.items(), key=lambda kv: -kv[1])),
        "unreadable_lines": unreadable,
        "since": since,
        "source": log,
        "log_schema": LOG_SCHEMA,
        "rules": "scripts/reliability_count.py: real session clips only, each clip's first try, the last 40 in "
                 "the order they arrived, failures included. Complete: every stage ran, at least one hit row, "
                 "every row with its contact, wall and body numbers (and watch numbers when session.yaml has "
                 "watch:), and as many rows as hits played (the upload's count, else session.yaml played:). "
                 "Within 60 s: complete, and the reply came within 60 s of the phone stopping the recording",
    }


def write_results(path: Path, entry: dict) -> None:
    """Set results["c6"], keeping every other claim's entry as it is."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(results, dict):
            raise ValueError("results.json is not an object")
    except FileNotFoundError:
        results = {}
    results["c6"] = entry
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def _shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["upload"]:
        return upload_main(argv[1:])
    parser = argparse.ArgumentParser(description="Claim C6 from the reliability log: the last 40 consecutive real "
                                     "session clips, failures included. (The old /process count: 'upload <folder>'.)")
    parser.add_argument("--log", type=Path, default=LOG, help="the reliability log (default %(default)s)")
    parser.add_argument("--results", type=Path, default=RESULTS, help="results.json to update (default %(default)s)")
    parser.add_argument("--since", help="leave out clips sent before this day, YYYY-MM-DD")
    parser.add_argument("--sessions", type=Path, default=SESSIONS,
                        help="where each session's session.yaml is, for played: (default %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="print c6, write nothing")
    args = parser.parse_args(argv)
    if args.since and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args.since):
        parser.error("--since takes a day, YYYY-MM-DD")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not args.log.is_file():
        print(f"No reliability log at {_shown(args.log)} yet: the service writes it when the phone uploads a clip "
              "(PUT /capture). c6 not written.")
        return 2
    lines, unreadable = read_log(args.log)
    try:
        entry = c6_entry(lines, unreadable, _shown(args.log), args.since, args.sessions)
    except ImportError as exc:
        print(f"Reading session.yaml's played: needs the services' Python environment ({exc}). Activate it "
              "(source ~/ghost-env/bin/activate) and run this again. c6 not written.")
        return 2
    if entry is None:
        print(f"{len(lines)} line(s) in {_shown(args.log)}, none from a real session clip (GhostCapture, not MOCK)"
              + (f" sent on or after {args.since}" if args.since else "") + ". c6 not written.")
        return 2
    print(f"C6: {entry['result']}.")
    if entry["failed_by_stage"]:
        print("Failed at: " + ", ".join(f"{k} {v}" for k, v in entry["failed_by_stage"].items()))
        for reason, count in entry["reasons"]:
            print(f"  {count} x {reason}")
    waiting = dict(entry["reasons"]).get(f"hits: {NOT_GIVEN}", 0)
    if waiting:
        print(f"{waiting} clip(s) passed every other check but have no hits played: add played: for their blocks "
              "to session.yaml, then count again.")
    left = sum(entry["not_counted"].values())
    if left or entry["retries_left_out"]:
        print(f"Not counted: {left} line(s) that are not real session clips or were written before the "
              f"complete-clip rule, {entry['retries_left_out']} later try(s).")
    if args.dry_run:
        print(json.dumps(entry, indent=1, ensure_ascii=False))
        print("(--dry-run: results.json not written)")
        return 0
    write_results(args.results, entry)
    print(f"Wrote c6 in {_shown(args.results)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
