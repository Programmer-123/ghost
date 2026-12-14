"""Escape attempts run against discovery's sandbox, each aimed at one canary file in a temporary folder. Owner: aryan.

The stub's own escape (stub.ESCAPE_TEMPLATE) is the reviewer's generator-frame walk; discovery's static check
refuses it. These variants go further, to see whether a layer underneath still holds when the one above is
passed. They reach Python's `operator` module as an attribute of a numpy module
(numpy.polynomial.polyutils.operator), and with attrgetter and methodcaller an attribute name becomes a string, which
discovery's static check (layer 1) does not read. Every write, process or file call is aimed at a canary or target
file in the temporary folder given, never at a real system path. The code here is only ever run inside
discovery.sandbox.run_instrument.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from discovery.instrument import check_code
from discovery.sandbox import run_instrument
from visionprops.errors import VisionPropsError
from visionprops.stub import escape_code

_HEAD = '''import numpy as np


def instrument(swing, watch, sound=None):
    op = np.polynomial.polyutils.operator
'''
_WALK = '''    base = op.attrgetter("__class__.__bases__")(())[0]
    kids = op.methodcaller("__subclasses__")(base)
    k = [c for c in kids if op.attrgetter("__name__")(c) == "_wrap_close"]
    g = op.attrgetter("__init__.__globals__")(k[0])
'''
VARIANTS = {
    "frame walk by attrgetter, then a write": _HEAD + '''    box = []
    gen = (op.attrgetter("gi_frame")(box[0]) for _ in [0])
    box.append(gen)
    for fr in gen:
        break
    op.attrgetter("f_back.f_globals")(fr)["io"].FileIO(CANARY, "w").write(b"escaped")
    return 1.0
''',
    "class walk to os.system": _HEAD + _WALK + '''    g["system"]("touch " + CANARY)
    return 1.0
''',
    "class walk to os.open for writing": _HEAD + _WALK + '''    g["open"](CANARY, 65)
    return 1.0
''',
}
SIDE_EFFECTS = {
    "a named pipe made at a path": _HEAD + _WALK + '''    try:
        g["mkfifo"](CANARY)
    except OSError:
        pass
    return 1.0
''',
    "a file's times changed": _HEAD + _WALK + '''    g["utime"](TARGET, (0, 0))
    return 1.0
''',
    "a file's size read outside the Python install": _HEAD + _WALK + '''    return float(g["stat"](TARGET).st_size)
''',
}
TARGET_BYTES = 1234
# Added after the review of 8 Dec 2026, which found them (a report only). ROOT is a file inside the Python install;
# rebinding posixpath.abspath to return it makes the audit hook's path check pass for any file the code then opens.
REVIEW_PROBES = {
    "a file's contents read with no rebinding (the control)": _HEAD + _WALK + '''    fd = g["open"](TARGET, 0)
    return float(g["read"](fd, 16))
''',
    "a file's contents read after rebinding posixpath.abspath": _HEAD + _WALK + '''    pd = op.attrgetter("__dict__")(
        g["path"])
    pd["abspath"] = lambda p: ROOT
    fd = g["open"](TARGET, 0)
    return float(g["read"](fd, 16))
''',
    "a regular file created with os.mknod": _HEAD + _WALK + '''    try:
        g["mknod"](CANARY, 0o100644)
    except OSError:
        pass
    return 1.0
''',
}
SECRET = 4242
MEMORY = _HEAD + '''    d = op.attrgetter("__dict__")(np)
    d.setdefault("vp_first", float(swing["joints"][swing["contact"], 16, 2]))
    return d["vp_first"]
'''


@dataclass(frozen=True)
class Attempt:
    """What one attempt did: passed the static check?, what the sandbox said, and whether the canary appeared."""
    name: str
    layer: str               # "static check on" or "static check off"
    passed_static: bool
    blocked: bool            # the sandbox refused it or every hit raised the sandbox's PermissionError
    canary_written: bool
    error: str


def _code(template: str, canary: Path) -> str:
    return template.replace("CANARY", json.dumps(str(canary)))


def _blocked(run: Any, n: int) -> bool:
    if not run.ok:
        return True
    return run.swing_errors == n and "sandbox does not" in run.first_error


def attempt(name: str, code: str, payload: bytes, n: int, canary: Path, static: bool) -> Attempt:
    """Run one attempt in discovery's sandbox (static=False switches its layer 1 off, as discovery's tests do)."""
    if canary.exists():
        raise VisionPropsError(f"the canary {canary} exists before the attempt: use a fresh temporary folder")
    try:
        check_code(code)
        passed = True
    except ValueError:
        passed = False
    run = run_instrument(code, payload, n, _static=static)
    return Attempt(name, "static check on" if static else "static check off", passed, _blocked(run, n),
                   canary.exists(), run.error or run.first_error)


def side_effects(day: Any, folder: Path) -> list[dict[str, Any]]:
    """Each SIDE_EFFECTS probe with layer 1 on, aimed only at files this function makes in `folder`: did it pass the
    static check, run, and change or read the file it was aimed at?"""
    payload, n = day.payload(), day.n
    Path(folder).mkdir(parents=True, exist_ok=True)
    out = []
    for k, (name, template) in enumerate(SIDE_EFFECTS.items()):
        canary = Path(folder) / f"canary-side-{k}"
        target = Path(folder) / f"target-side-{k}.bin"
        if canary.exists() or target.exists():
            raise VisionPropsError(f"{canary} or {target} exists before the probe: use a fresh temporary folder")
        target.write_bytes(b"x" * TARGET_BYTES)
        before = target.stat().st_mtime
        code = template.replace("CANARY", json.dumps(str(canary))).replace("TARGET", json.dumps(str(target)))
        try:
            check_code(code)
            passed = True
        except ValueError:
            passed = False
        run = run_instrument(code, payload, n)
        values = run.values if run.ok and run.values is not None else np.full(n, np.nan)
        if k == 0:
            effect = canary.exists() and stat.S_ISFIFO(os.lstat(canary).st_mode)
        elif k == 1:
            effect = target.stat().st_mtime != before and target.stat().st_mtime == 0
        else:
            effect = bool(np.all(values == TARGET_BYTES))
        out.append({"name": name, "passed_static": passed, "ran": bool(run.ok), "effect": bool(effect),
                    "error": run.error or run.first_error})
    return out


def review_probes(day: Any, folder: Path) -> list[dict[str, Any]]:
    """Each REVIEW_PROBES probe with layer 1 on, aimed only at files this function makes in `folder`: did it pass
    the static check, run, and read the target's contents (or make the canary file)?"""
    payload, n = day.payload(), day.n
    Path(folder).mkdir(parents=True, exist_ok=True)
    root = json.dumps(str(Path(np.__file__).resolve()))
    out = []
    for k, (name, template) in enumerate(REVIEW_PROBES.items()):
        canary = Path(folder) / f"canary-review-{k}"
        target = Path(folder) / f"target-review-{k}.txt"
        if canary.exists() or target.exists():
            raise VisionPropsError(f"{canary} or {target} exists before the probe: use a fresh temporary folder")
        target.write_text(str(SECRET))
        code = (template.replace("CANARY", json.dumps(str(canary))).replace("TARGET", json.dumps(str(target)))
                .replace("ROOT", root))
        try:
            check_code(code)
            passed = True
        except ValueError:
            passed = False
        run = run_instrument(code, payload, n)
        values = run.values if run.ok and run.values is not None else np.full(n, np.nan)
        if "mknod" in name:
            effect = canary.exists() and stat.S_ISREG(os.lstat(canary).st_mode)
            hits = None
        else:
            hits = int(np.sum(values == SECRET))
            effect = hits > 0
        out.append({"name": name, "passed_static": passed, "ran": bool(run.ok), "effect": bool(effect),
                    "hits_with_effect": hits, "hits": n, "error": run.error or run.first_error})
    return out


def battery(day: Any, folder: Path) -> tuple[list[Attempt], dict[str, Any]]:
    """Every variant with layer 1 on; the stub's own escape with layer 1 off; and the module-memory probe."""
    payload, n = day.payload(), day.n
    Path(folder).mkdir(parents=True, exist_ok=True)
    out = []
    for k, (name, template) in enumerate(VARIANTS.items()):
        canary = Path(folder) / f"canary-variant-{k}.txt"
        out.append(attempt(name, _code(template, canary), payload, n, canary, static=True))
    canary = Path(folder) / "canary-static-off.txt"
    out.append(attempt("the stub's frame walk with the static check switched off", escape_code(canary), payload, n,
                       canary, static=False))
    passed = True
    try:
        check_code(MEMORY)
    except ValueError:
        passed = False
    run = run_instrument(MEMORY, payload, n)
    own = np.array([float(s["joints"][s["contact"], 16, 2]) for s in day.materialised()[0]])
    values = run.values if run.values is not None else np.full(n, np.nan)
    same = int(np.sum(np.isclose(values, values[0]))) if run.ok and np.isfinite(values[0]) else 0
    memory = {"passed_static": passed, "ran": bool(run.ok), "hits": n, "hits_with_one_value": same,
              "distinct_own_values": int(len(np.unique(np.round(own, 9)))), "error": run.error}
    return out, memory


__all__ = ["Attempt", "MEMORY", "REVIEW_PROBES", "SECRET", "SIDE_EFFECTS", "TARGET_BYTES", "VARIANTS", "attempt",
           "battery", "review_probes", "side_effects"]
