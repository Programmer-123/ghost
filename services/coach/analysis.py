"""Claude runs its own statistics on the hit table (showcase add-on 2, claims C4 and C5). Owner: aryan.

    run_analysis(code, purpose)  ->  {"hash", "result", "stdout", ...}

Claude writes a short Python script; the code runs it on the player's hits and hands back what it
computed. Every number the script puts in `result` carries the SHA-256 of the script that made it,
so any number in the model card can be traced to the exact code. Claude still never works a number
out itself: the number checker (coach/numbers.py) accepts a number only when a tool returned it in
the same turn, and a run_analysis result counts as one.

How the script runs
- A fresh `python -I` subprocess with a RUN_TIMEOUT_S limit, in an empty scratch folder.
- The hits are a pandas DataFrame named `hits`: the player's rows of the hit table contract, a copy
  in memory. numpy (np), pandas (pd), scipy and scikit-learn are importable.
- The script must set `result` to a dict of plain numbers, strings, lists and dicts. Name keys with
  their unit (wall_y_m, speed_mps, share_pct) so the number checker can match units.
- No network: an audit hook refuses every socket connection, name lookup and new process, and the
  environment has no proxy settings. No writes outside the scratch folder: the same hook refuses
  them. This guards against mistakes, not against a determined attacker: it is Claude's own code
  on aryan's own data, on his own machine.
- Saved under runs/analysis/<time>-<hash12>/ (code.py and run.json); MOCK runs go to
  data/processed/mock/analysis/ and are never committed.

Held-out day (C4: train on Saturday, test on Sunday)
- The held-out sessions' rows are NOT in `hits` unless include_held_out=True, and that is refused
  until the held-out test has been run. Which sessions are held out, and whether the test has run,
  live in data/processed/heldout.json: {"sessions": ["2026-12-06-sun"], "test_run": false}. With no
  file, sessions dated 2026-12-06 (the plan's test day) are held out and the test counts as not run.
  Set it from services/:

      python -m coach.analysis heldout 2026-12-06-sun          # which sessions are held out
      python -m coach.analysis heldout --test-run               # after the held-out test is logged

- Blind trial sessions (coach/tools.py) are never in `hits`, and the tool is off in a blind trial.

Try it from services/ (MOCK table):

    python -m coach.analysis run --mock "result = {'drives': int(len(hits))}"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from coach.hits import PROCESSED_SESSIONS, REPO_ROOT, HitTable, HitTableError, load_mock, load_table

RUN_TIMEOUT_S = 60.0
MAX_CODE_CHARS = 20_000
MAX_STDOUT_CHARS = 6_000
MAX_RESULT_CHARS = 20_000
RUNS_DIR = REPO_ROOT / "runs" / "analysis"
MOCK_RUNS_DIR = REPO_ROOT / "data" / "processed" / "mock" / "analysis"
HELDOUT_FILE = REPO_ROOT / "data" / "processed" / "heldout.json"
DEFAULT_HELDOUT_DATES = ("2026-12-06",)  # the plan's test day (SHOWCASE.md, C4)
MEMORY_LIMIT_BYTES = 3 * 1024 ** 3  # Linux only; macOS ignores address-space limits

# The child process: load the hits, lock the sandbox, run Claude's code, print one JSON line.
_RUNNER = r'''
import contextlib, io, json, math, os, sys, traceback
scratch = os.getcwd()
with open("hits.json", encoding="utf-8") as f:
    rows = json.load(f)
code = open("code.py", encoding="utf-8").read()
import numpy as np
import pandas as pd
hits = pd.DataFrame(rows)
del rows

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_BLOCKED = ("socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
            "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo", "subprocess.Popen", "os.system",
            "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "pty.spawn", "os.kill",
            "urllib.Request", "http.client.connect", "ftplib.connect", "smtplib.connect", "webbrowser.open")
_PATH_EVENTS = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.truncate",
                "os.symlink", "os.link", "shutil.rmtree", "shutil.move", "shutil.copyfile", "os.utime")

def _inside(path):
    try:
        p = os.path.realpath(os.fsdecode(path))
    except Exception:
        return False
    return p == scratch or p.startswith(scratch + os.sep)

def _hook(event, args):
    if event in _BLOCKED or event.startswith("socket.") and event not in ("socket.__new__",):
        raise PermissionError(f"blocked in the analysis sandbox: {event} (no network, no new processes)")
    if event == "open":
        path, mode, flags = (list(args) + [None, None, None])[:3]
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or \
                  (isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing and not (isinstance(path, (str, bytes, os.PathLike)) and _inside(path)):
            raise PermissionError(f"blocked in the analysis sandbox: writing {path!r}")
    elif event in _PATH_EVENTS:
        for a in args[:2]:
            if isinstance(a, (str, bytes, os.PathLike)) and not _inside(a):
                raise PermissionError(f"blocked in the analysis sandbox: {event} {a!r}")

sys.addaudithook(_hook)

def _plain(x, depth=0):
    if depth > 20:
        raise ValueError("result is nested too deeply")
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (int, float)):
        return x if not isinstance(x, float) or math.isfinite(x) else None
    if isinstance(x, np.generic):
        return _plain(x.item(), depth)
    if isinstance(x, np.ndarray):
        return [_plain(v, depth + 1) for v in x.tolist()]
    if isinstance(x, pd.Series):
        return {str(k): _plain(v, depth + 1) for k, v in x.items()}
    if isinstance(x, pd.DataFrame):
        return {str(k): _plain(v, depth + 1) for k, v in x.to_dict(orient="index").items()}
    if isinstance(x, dict):
        return {str(k): _plain(v, depth + 1) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_plain(v, depth + 1) for v in x]
    raise TypeError(f"result holds a {type(x).__name__}; use numbers, strings, lists and dicts")

out = io.StringIO()
ns = {"hits": hits, "np": np, "pd": pd, "__name__": "__analysis__"}
error = None
try:
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        exec(compile(code, "analysis.py", "exec"), ns)
except BaseException:
    error = traceback.format_exc(limit=6)
result = None
if error is None:
    if "result" not in ns:
        error = "the code must set `result` to a dict"
    elif not isinstance(ns["result"], dict):
        error = f"`result` must be a dict, not {type(ns['result']).__name__}"
    else:
        try:
            result = _plain(ns["result"])
        except (TypeError, ValueError) as exc:
            error = str(exc)
sys.__stdout__.write("\n@@RESULT@@" + json.dumps({"stdout": out.getvalue(), "result": result, "error": error}) + "\n")
sys.__stdout__.flush()
'''


class AnalysisError(ValueError):
    """The analysis can't run or failed. The message goes back to Claude."""


def code_hash(code: str) -> str:
    """SHA-256 of the script exactly as given: the same code always gets the same hash."""
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


# ---- the held-out day ------------------------------------------------------------------------------

@dataclass(frozen=True)
class HeldOut:
    sessions: tuple[str, ...]
    dates: tuple[str, ...]
    test_run: bool
    source: str

    def holds(self, session: str) -> bool:
        return session in self.sessions or any(session.startswith(d) for d in self.dates)


def read_heldout(path: Path = HELDOUT_FILE) -> HeldOut:
    if path.is_file():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            return HeldOut(tuple(str(s) for s in d.get("sessions", [])), tuple(str(s) for s in d.get("dates", [])),
                           bool(d.get("test_run", False)), str(path))
        except (json.JSONDecodeError, AttributeError, TypeError) as exc:
            raise AnalysisError(f"{path} is not readable: {exc}. Fix it before running an analysis.") from None
    return HeldOut((), DEFAULT_HELDOUT_DATES, False, "default: the plan's test day")


def write_heldout(sessions: list[str] | None, test_run: bool | None, path: Path = HELDOUT_FILE) -> HeldOut:
    cur = read_heldout(path) if path.is_file() else HeldOut((), (), False, str(path))
    new = {"sessions": list(sessions) if sessions is not None else list(cur.sessions),
           "dates": list(cur.dates), "test_run": cur.test_run if test_run is None else bool(test_run),
           "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
    return read_heldout(path)


# ---- which rows the script sees ---------------------------------------------------------------------

@dataclass
class AnalysisData:
    rows: list[dict[str, Any]]
    sessions: list[str]
    held_out: list[str]  # sessions left out (or, with include_held_out, put in) as the held-out day
    held_out_included: bool
    mock: bool
    player: str


def _is_blind(table: HitTable) -> bool:
    from coach.tools import is_blind_table  # late import: tools imports this module's users
    return is_blind_table(table)


def gather(table: HitTable, *, include_held_out: bool = False, sessions_dir: Path = PROCESSED_SESSIONS,
           heldout_path: Path = HELDOUT_FILE) -> AnalysisData:
    """The player's rows for an analysis: the MOCK table alone, or every real session of theirs that is not
    a blind trial, without the held-out day unless its test has been run and it is asked for."""
    held = read_heldout(heldout_path)
    if include_held_out and not held.test_run:
        raise AnalysisError("the held-out day's rows stay out until its test has been run (C4): train on Saturday, "
                            "test on Sunday, then `python -m coach.analysis heldout --test-run`. Run without "
                            "include_held_out.")
    if table.mock:
        return AnalysisData(rows=list(table.rows), sessions=[table.session], held_out=[], held_out_included=False,
                            mock=True, player=table.player)
    tables: list[HitTable] = []
    names = sorted(p.name for p in sessions_dir.iterdir() if (p / "hits.parquet").is_file()) \
        if sessions_dir.is_dir() else []
    for name in names or [table.session]:
        try:
            t = table if name == table.session else load_table(name, sessions_dir=sessions_dir, player=table.player)
        except HitTableError:
            continue  # another player's session, or one this player has no rows in
        if not _is_blind(t):
            tables.append(t)
    keep, held_names = [], []
    for t in tables:
        if held.holds(t.session):
            held_names.append(t.session)
            if not include_held_out:
                continue
        keep.append(t)
    if not keep:
        raise AnalysisError("no hits to analyse: every session is a blind trial or the held-out day")
    rows = [r for t in keep for r in t.rows]
    return AnalysisData(rows=rows, sessions=[t.session for t in keep], held_out=held_names,
                        held_out_included=include_held_out, mock=False, player=table.player)


# ---- running a script ------------------------------------------------------------------------------

def _limits() -> None:  # pragma: no cover - runs in the child
    try:
        import resource
        if sys.platform.startswith("linux"):
            resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (int(RUN_TIMEOUT_S) + 5, int(RUN_TIMEOUT_S) + 5))
    except (ImportError, ValueError, OSError):
        pass


def _env(scratch: str) -> dict[str, str]:
    """A bare environment: no proxies, no keys, no Python path tricks."""
    keep = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if k in os.environ}
    return {**keep, "HOME": scratch, "TMPDIR": scratch, "MPLBACKEND": "Agg", "MPLCONFIGDIR": scratch,
            "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "PYTHONHASHSEED": "0", "NO_PROXY": "*"}


def execute(code: str, rows: list[dict[str, Any]], timeout_s: float = RUN_TIMEOUT_S) -> dict[str, Any]:
    """Run one script on these rows in the sandbox. Returns {"stdout", "result", "error", "seconds"}."""
    if not isinstance(code, str) or not code.strip():
        raise AnalysisError("the code is empty")
    if len(code) > MAX_CODE_CHARS:
        raise AnalysisError(f"the code has {len(code)} characters; the limit is {MAX_CODE_CHARS}")
    with tempfile.TemporaryDirectory(prefix="ghost-analysis-") as scratch:
        scratch = os.path.realpath(scratch)
        Path(scratch, "hits.json").write_text(json.dumps(rows, default=str), encoding="utf-8")
        Path(scratch, "code.py").write_text(code, encoding="utf-8")
        Path(scratch, "runner.py").write_text(_RUNNER, encoding="utf-8")
        start = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "runner.py"], cwd=scratch, env=_env(scratch), capture_output=True,
                text=True, timeout=timeout_s, stdin=subprocess.DEVNULL,
                preexec_fn=_limits if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            raise AnalysisError(f"the code ran past the {timeout_s:g} s limit and was stopped. Make it smaller "
                                f"(fewer shuffles, fewer folds).") from None
        seconds = time.monotonic() - start
    out = proc.stdout or ""
    marker = out.rfind("\n@@RESULT@@")
    if marker < 0:
        tail = (proc.stderr or out)[-1500:]
        raise AnalysisError(f"the analysis process stopped without a result (exit code {proc.returncode}): {tail}")
    try:
        payload = json.loads(out[marker + len("\n@@RESULT@@"):].strip())
    except json.JSONDecodeError as exc:
        raise AnalysisError(f"the analysis result was not readable: {exc}") from None
    payload["seconds"] = round(seconds, 2)
    return payload


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n... ({len(text) - limit} more characters cut)"


def run_analysis(code: str, purpose: str, table: HitTable, *, include_held_out: bool = False,
                 sessions_dir: Path = PROCESSED_SESSIONS, heldout_path: Path = HELDOUT_FILE,
                 runs_dir: Path | None = None, timeout_s: float = RUN_TIMEOUT_S) -> dict[str, Any]:
    """Run Claude's script on the player's hits, save the code, its hash and its result, and return them."""
    purpose = " ".join(str(purpose or "").split())
    if not purpose:
        raise AnalysisError("say what the analysis is for in purpose (one line)")
    data = gather(table, include_held_out=include_held_out, sessions_dir=sessions_dir, heldout_path=heldout_path)
    sha = code_hash(code)
    payload = execute(code, data.rows, timeout_s=timeout_s)
    if payload.get("error"):
        raise AnalysisError(f"the code failed (hash {sha[:12]}):\n{_clip(str(payload['error']), 3000)}\n"
                            f"stdout:\n{_clip(str(payload.get('stdout') or ''), 1500)}")
    result = payload["result"]
    text = json.dumps(result)
    if len(text) > MAX_RESULT_CHARS:
        raise AnalysisError(f"result has {len(text)} characters; keep it under {MAX_RESULT_CHARS}: summary numbers, "
                            "not rows")
    label = "MOCK" if data.mock else "MEASURED"
    record = {
        "hash": sha, "purpose": purpose, "label": label, "player": data.player, "sessions": data.sessions,
        "held_out_sessions": data.held_out, "held_out_included": data.held_out_included, "rows": len(data.rows),
        "seconds": payload["seconds"], "result": result, "stdout": _clip(str(payload.get("stdout") or ""), MAX_STDOUT_CHARS),
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    base = runs_dir if runs_dir is not None else (MOCK_RUNS_DIR if data.mock else RUNS_DIR)
    folder = base / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{sha[:12]}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "code.py").write_text(code, encoding="utf-8")
    (folder / "run.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    record["saved"] = str(folder.relative_to(REPO_ROOT)) if folder.is_relative_to(REPO_ROOT) else str(folder)
    return record


# A run's own bookkeeping: how long the script took and when it ran. They are not measurements, so the number
# checker never takes them as a source. A run that happened to take 0.41 s must not vouch for a quoted 0.41, nor be
# cited as where it came from (it made a model card test fail whenever the Mac was busy enough).
BOOKKEEPING_KEYS = ("seconds", "ran_at")


def quotable(record: dict[str, Any]) -> dict[str, Any]:
    """A run_analysis record without its bookkeeping, for the number checker (AllowedNumbers.add_result)."""
    return {k: v for k, v in record.items() if k not in BOOKKEEPING_KEYS}


def run_hashes(record: dict[str, Any]) -> str:
    return str(record["hash"])[:12]


# ---- command line --------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claude's statistics sandbox (add-on 2).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one script on the hits and print its result")
    r.add_argument("code", help="Python that sets `result` (a dict); the hits are the DataFrame `hits`")
    r.add_argument("--purpose", default="a manual check")
    r.add_argument("--mock", action="store_true", help="use the MOCK table")
    r.add_argument("--session", default=None)
    h = sub.add_parser("heldout", help="set which sessions are the held-out day, or mark its test as run")
    h.add_argument("sessions", nargs="*")
    h.add_argument("--test-run", action="store_true", help="the held-out test has been run and logged")
    args = ap.parse_args(argv)
    if args.cmd == "heldout":
        held = write_heldout(args.sessions or None, True if args.test_run else None)
        print(f"held-out sessions: {', '.join(held.sessions) or '(none listed)'}; test run: {held.test_run} "
              f"({held.source})")
        return 0
    table = load_mock() if args.mock else load_table(args.session)
    try:
        rec = run_analysis(args.code, args.purpose, table)
    except AnalysisError as exc:
        print(f"failed: {exc}")
        return 1
    print(json.dumps({k: rec[k] for k in ("hash", "label", "sessions", "rows", "result", "saved")}, indent=1))
    if rec["stdout"]:
        print(rec["stdout"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AnalysisError", "HELDOUT_FILE", "HeldOut", "RUN_TIMEOUT_S", "RUNS_DIR", "code_hash", "execute", "gather",
    "read_heldout", "run_analysis", "write_heldout",
]
