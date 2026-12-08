"""Runs one instrument on one day of swings in a child process that can reach nothing else. Owner: aryan.

Three layers, each enough to stop an honest mistake and together a fair obstacle to a dishonest one:

1. instrument.check_code reads the code and refuses imports beyond numpy and math, file and network names,
   and anything that could keep a memory between swings.
2. The child runs the code with a short list of builtins and an import that only knows numpy and math.
3. The child is `python -I` with a bare environment, an empty scratch folder as its home, an audit hook that
   refuses file writes, file reads outside the Python install, sockets, new processes, ctypes and every
   frame, code or traceback attribute, a CPU and address-space limit, and a parent that kills it when it
   runs too long or grows too large (the parent watches memory itself because macOS ignores address-space
   limits). The hook keeps its settings in default arguments and nothing but the interpreter holds it, so
   editing names in the child cannot loosen it. The child's report must carry a random token the instrument
   cannot see, so a report the instrument writes itself is refused.

The day's arrays reach the child through its standard input and are never written to disk. The child sees no
outcome: this module is never given one. Same code, same data: same values (hash seed fixed, one maths
thread, no clock, no random numbers; the first swings are run twice and must agree).

It is a CPython audit hook plus process limits, not an operating-system sandbox (no seccomp, namespaces or
separate user); docs/frontier/DISCOVERY.md says what it does not guarantee.
"""

from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from coach.analysis import _env, code_hash
from discovery.day import Day
from discovery.errors import InstrumentRefused
from discovery.instrument import check_code

_RUNNER = r'''
def _install(roots, write, blocked, no_import, rp, sep, addaudithook):
    # The hook keeps its settings in default arguments, uses no global name and is referenced by nothing but
    # the interpreter once this function returns, so no later code can reach it or loosen it.
    def hook(event, args, _R=roots, _W=write, _B=blocked, _N=no_import, _rp=rp, _sep=sep, _str=str, _int=int,
             _type=type, _len=len, _E=PermissionError):
        if event == "open":
            path = args[0]
            flags = args[2] if _len(args) > 2 else 0
            if not (_type(path) is _str and _type(flags) is _int and not flags & _W
                    and (_rp(path) + _sep).startswith(_R)):
                raise _E("the sandbox does not open files")
        elif event == "import":
            if args[0] in _N:
                raise _E("the sandbox does not load " + args[0])
        elif event == "object.__getattr__":
            raise _E("the sandbox does not allow frame, code or traceback attributes")
        elif event.startswith(_B):
            raise _E("the sandbox does not allow " + event)
    addaudithook(hook)


def _main():
    import io, json, math, os, sys
    raw = sys.stdin.buffer.read()
    cut = raw.index(b"\n")
    head = json.loads(raw[:cut])
    nonce = head.pop("nonce")
    code = raw[cut + 1:cut + 1 + head["code_len"]].decode("utf-8")
    import numpy as np
    import numpy.fft, numpy.linalg, numpy.ma, numpy.polynomial     # loaded now, so nothing loads later
    z = np.load(io.BytesIO(raw[cut + 1 + head["code_len"]:]), allow_pickle=False)
    D = {k: z[k] for k in z.files}
    del raw, z
    roots = tuple(os.path.realpath(p) + os.sep for p in
                  {sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.dirname(os.path.dirname(np.__file__))})
    blocked = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
               "os.forkpty", "os.kill", "os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown",
               "os.truncate", "os.unlink", "os.symlink", "os.link", "os.listdir", "os.scandir", "os.chdir",
               "os.putenv", "os.unsetenv", "shutil.", "ctypes.", "glob.", "pty.", "webbrowser.", "urllib.",
               "http.", "ftplib.", "smtplib.", "ssl.", "mmap.", "sys.addaudithook", "sys.settrace",
               "sys.setprofile", "sys._getframe", "sys._current_frames", "sys._current_exceptions",
               "sys.monitoring", "gc.get_", "signal.", "resource.", "fcntl.", "tempfile.", "pathlib.")
    # modules that start processes or open sockets without an audit event of their own
    no_import = ("_posixsubprocess", "subprocess", "_socket", "socket", "select", "selectors", "_ssl", "ssl",
                 "_multiprocessing", "multiprocessing", "mmap", "fcntl", "pty", "termios", "_winapi", "msvcrt")
    allowed = ("numpy", "math")
    # numpy imports parts of itself (and a few harmless standard modules) the first time a function is used,
    # and those imports pass through the caller's builtins, so the guard must let them by. The static check
    # has already refused any such import written in the instrument itself.
    quiet = ("warnings", "functools", "operator", "numbers", "itertools", "collections", "collections.abc",
             "contextlib", "types", "copy", "enum", "abc", "re", "textwrap", "cmath", "fractions", "decimal")

    def guard(name, globals=None, locals=None, fromlist=(), level=0, _allowed=allowed, _quiet=quiet,
              _real=__import__, _str=str, _E=ImportError):
        home = _str((globals or {}).get("__package__") or (globals or {}).get("__name__") or "")
        if home == "numpy" or home.startswith("numpy."):          # numpy's own files importing their own parts
            return _real(name, globals, locals, fromlist, level)
        if level != 0 or not (name in _allowed or name.startswith("numpy.") or name in _quiet):
            raise _E("an instrument has numpy and math only, not " + _str(name))
        return _real(name, globals, locals, fromlist, level)

    import builtins as _b
    safe = {k: getattr(_b, k) for k in (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "int", "isinstance", "len",
        "list", "map", "max", "min", "pow", "range", "reversed", "round", "set", "slice", "sorted", "str", "sum",
        "tuple", "zip", "complex", "True", "False", "None", "ArithmeticError", "Exception", "FloatingPointError",
        "IndexError", "KeyError", "LookupError", "MemoryError", "OverflowError", "RuntimeError", "StopIteration",
        "TypeError", "ValueError", "ZeroDivisionError")}
    safe["__import__"] = guard
    if not head["guard"]:
        safe = dict(vars(_b))
    out = {"values": [], "errors": 0, "first_error": "", "fatal": "", "nonce": nonce}

    def frozen(a):
        a = np.array(a)
        a.setflags(write=False)
        return a

    def inputs(i):
        a, b = int(D["sw_off"][i]), int(D["sw_off"][i + 1])
        swing = {"times": frozen(D["sw_times"][a:b]), "joints": frozen(D["sw_joints"][a:b]),
                 "contact": int(D["sw_contact"][i]), "hand": "left" if D["sw_left"][i] else "right"}
        watch = None
        if not D["w_none"][i]:
            a, b = int(D["w_off"][i]), int(D["w_off"][i + 1])
            watch = {"t": frozen(D["w_t"][a:b]), "gyro": frozen(D["w_gyro"][a:b]), "acc": frozen(D["w_acc"][a:b]),
                     "quat": frozen(D["w_quat"][a:b]) if D["w_has_quat"][i] else None}
        sound = None
        if not D["s_none"][i]:
            a, b = int(D["s_off"][i]), int(D["s_off"][i + 1])
            sound = {"rate_hz": float(D["s_rate"][i]), "samples": frozen(D["s_samples"][a:b]),
                     "hit_index": int(D["s_hit"][i])}
        return swing, watch, sound

    # The instrument is called from a function made in a namespace with nothing in it, so the frame that
    # calls it has no globals worth reaching.
    bare = {"__builtins__": {}}
    exec("def call(fn, three, swing, watch, sound):\n"
         "    return fn(swing, watch, sound) if three else fn(swing, watch)\n", bare)
    call = bare.pop("call")

    def one(fn, three, i):
        swing, watch, sound = inputs(i)
        v = call(fn, three, swing, watch, sound)
        if isinstance(v, (bool, str, bytes)) or v is None:
            return float("nan")
        v = float(v)
        return v if math.isfinite(v) else float("nan")

    try:
        compiled = compile(code, "<instrument>", "exec")
        # the signature is read from the compiled code before anything runs (the hook below refuses code
        # attributes once it is in place)
        three = any(getattr(c, "co_name", "") == "instrument" and c.co_argcount >= 3 for c in compiled.co_consts)
        _install(roots, os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC, blocked, no_import,
                 os.path.realpath, os.sep, sys.addaudithook)
        scope = {"__builtins__": safe, "__name__": "instrument"}
        exec(compiled, scope)
        fn = scope.get("instrument")
        if not callable(fn):
            raise ValueError("the code must define `def instrument(swing, watch, sound=None)`")
        n = len(D["sw_contact"])
        values = [float("nan")] * n
        for i in head["order"]:
            try:
                values[i] = one(fn, three, i)
            except MemoryError:
                out["fatal"] = "it asked for more memory than an instrument may use"
                break
            except Exception as exc:
                out["errors"] += 1
                if not out["first_error"]:
                    out["first_error"] = (type(exc).__name__ + ": " + str(exc))[:240]
        if not out["fatal"]:
            for i in head["order"][:5]:
                try:
                    again = one(fn, three, i)
                except Exception:
                    again = float("nan")
                if not (again == values[i] or (again != again and values[i] != values[i])):
                    out["fatal"] = "the same swing gave two different values: an instrument must be deterministic"
        out["values"] = [None if v != v else v for v in values]
    except MemoryError:
        out["fatal"] = "it asked for more memory than an instrument may use"
    except BaseException as exc:
        out["fatal"] = (type(exc).__name__ + ": " + str(exc))[:240]
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


_main()
'''


@dataclass(frozen=True)
class Limits:
    """How long and how large one instrument may run on one day of swings."""
    seconds: float = 30.0
    memory_mb: int = 1024           # growth allowed on top of the day's own arrays
    poll_s: float = 0.02


@dataclass
class RunResult:
    """What came back: one value per hit (NaN = missing), or the reason there are none."""
    values: np.ndarray | None
    error: str = ""                 # empty when the instrument ran to the end
    swing_errors: int = 0           # hits on which it raised (those hits count as missing)
    first_error: str = ""
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.values is not None and not self.error


def _rss_bytes(pid: int) -> int:
    """The child's resident memory, 0 when it cannot be read. Linux reads /proc, anything else asks ps."""
    try:
        with open(f"/proc/{pid}/statm", "rb") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    if sys.platform.startswith("linux"):
        return 0
    try:
        got = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=2)
        return int(got.stdout.strip() or 0) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0


def _child_limits(address_bytes: int, cpu_s: int) -> Callable[[], None]:
    def apply() -> None:  # pragma: no cover - runs in the child
        try:
            import resource
            if sys.platform.startswith("linux") and address_bytes > 0:
                resource.setrlimit(resource.RLIMIT_AS, (address_bytes, address_bytes))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        except (ImportError, ValueError, OSError):
            pass
    return apply


def run_instrument(code: str, payload: bytes, n: int, limits: Limits = Limits(), *, _static: bool = True,
                   _guard: bool = True, _address_limit: bool = True) -> RunResult:
    """Run `code` on the packed day. Never raises for a bad instrument: the reason comes back in the result.

    The underscore switches turn single layers off so the tests can prove that the layers underneath hold
    on their own. Nothing but the tests may use them.
    """
    started = time.perf_counter()
    if _static:
        try:
            check_code(code)
        except InstrumentRefused as exc:
            return RunResult(values=None, error=f"refused before running: {exc}")
    seed = int(code_hash(code)[:12], 16)
    order = np.random.default_rng(seed).permutation(n).tolist()   # not the order of play: no hidden clock
    nonce = secrets.token_hex(16)      # the child's report must carry it, so code that writes its own is refused
    head = json.dumps({"code_len": len(code.encode("utf-8")), "order": order, "guard": bool(_guard),
                       "nonce": nonce})
    message = head.encode("utf-8") + b"\n" + code.encode("utf-8") + payload
    budget = limits.memory_mb * 1024 ** 2 + 4 * len(message)
    address = budget + 1024 ** 3 if _address_limit else 0
    state = {"over": False}
    with tempfile.TemporaryDirectory(prefix="ghost-discovery-") as scratch:
        env = {**_env(scratch), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1"}
        try:
            proc = subprocess.Popen([sys.executable, "-I", "-c", _RUNNER], stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=scratch, env=env,
                                    preexec_fn=_child_limits(address, int(limits.seconds) + 2))
        except OSError as exc:
            return RunResult(values=None, error=f"the sandbox could not start: {exc}")
        done = threading.Event()

        def watch_memory() -> None:
            while not done.wait(limits.poll_s):
                if _rss_bytes(proc.pid) > budget:
                    state["over"] = True
                    proc.kill()
                    return

        watcher = threading.Thread(target=watch_memory, daemon=True)
        watcher.start()
        try:
            stdout, stderr = proc.communicate(input=message, timeout=limits.seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return RunResult(values=None, error=f"killed: it ran longer than {limits.seconds:g} seconds",
                             seconds=time.perf_counter() - started)
        finally:
            done.set()
            watcher.join(timeout=2.0)
    seconds = time.perf_counter() - started
    if state["over"]:
        return RunResult(values=None, error=f"killed: it used more than {limits.memory_mb} MB of memory",
                         seconds=seconds)
    try:
        out: dict[str, Any] = json.loads(stdout.decode("utf-8"))
        if out.get("nonce") != nonce:
            return RunResult(values=None, error="refused: the report did not carry the sandbox's token, so the "
                             "instrument wrote it", seconds=seconds)
        values = np.array([np.nan if v is None else float(v) for v in out["values"]], dtype=float)
    except (ValueError, KeyError, TypeError, AttributeError):
        tail = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
        return RunResult(values=None, error=f"crashed (exit code {proc.returncode}): {tail[0][:240]}",
                         seconds=seconds)
    if out.get("fatal"):
        return RunResult(values=None, error=f"failed: {out['fatal']}", seconds=seconds)
    if len(values) != n:
        return RunResult(values=None, error="failed: it did not return one value per hit", seconds=seconds)
    return RunResult(values=values, swing_errors=int(out.get("errors", 0)),
                     first_error=str(out.get("first_error", "")), seconds=seconds)


class SandboxRunner:
    """Runs instruments in the child process. The only runner a real session ever uses."""

    def __init__(self, limits: Limits = Limits()) -> None:
        self.limits = limits

    def run(self, code: str, day: Day) -> RunResult:
        return run_instrument(code, day.payload(), day.n, self.limits)


class ScriptedRunner:
    """For the simulations only (MOCK): a scripted instrument's values come from a trusted array formula
    instead of 190 calls in a child process, and its code (written by proposers.py, never by Claude) is not
    read again. Tests check, for every scripted role, that the code passes check_code and that formula and
    sandbox agree. Code it has no formula for goes to the real sandbox with every check.
    """

    def __init__(self, formulas: dict[str, Callable[[Day], np.ndarray]] | None = None,
                 limits: Limits = Limits()) -> None:
        self.formulas = dict(formulas or {})
        self.fallback = SandboxRunner(limits)

    def add(self, code: str, formula: Callable[[Day], np.ndarray]) -> None:
        self.formulas[code_hash(code)] = formula

    def run(self, code: str, day: Day) -> RunResult:
        formula = self.formulas.get(code_hash(code))
        if formula is None:
            return self.fallback.run(code, day)
        values = np.array(formula(day), dtype=float)
        values[~np.isfinite(values)] = np.nan
        return RunResult(values=values)
