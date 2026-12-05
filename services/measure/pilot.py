"""The court pilot's paperwork: session.yaml asked one question at a time, and every measured number
for docs/showcase/pilot-report.md. Owner: aryan. (Plan v3 Prompt 7.)

Run from services/:

    python -m measure.pilot ask ../data/raw/sessions/2026-12-03-pilot              # in a terminal: every question in turn
    python -m measure.pilot ask ../data/raw/sessions/2026-12-03-pilot --next       # print the next question only
    python -m measure.pilot ask ../data/raw/sessions/2026-12-03-pilot --answer 9.5 # answer it, print the one after
    python -m measure.build ../data/raw/sessions/2026-12-03-pilot                  # the hit table (Prompt 8)
    python -m measure.pilot numbers 2026-12-03-pilot --report ../docs/showcase/pilot-report.md

Why "one at a time": the answers are tape-measure readings written on the pilot sheet, and one wrong
line in session.yaml moves every ball speed. Each answer is checked as it is given (a phone 40 m from
the front wall is refused), and session.yaml is written after every answer, so stopping halfway keeps
what was said. --next and --answer let Claude Code ask the questions in a chat, one per message. A new
session.yaml is written only in a folder named by the rule in measure/session_name.py, such as
2026-12-03-pilot; any other name is refused with the name to use.

`numbers` reads only what the code measured: data/processed/sessions/<name>/hits.parquet and
summary.json from measure.build, the session.yaml answers, and, for questions 1 and 2, the clips'
own sound and frame times. Hand checks (a frame read by eye, four clicked wall points) come from
data/raw/sessions/<name>/pilot_eye.yaml and are labelled hand-checked wherever they appear. It writes
pilot_numbers.json beside hits.parquet and, with --report, replaces the blocks between
<!-- numbers:<part> --> and <!-- /numbers:<part> --> in the report, leaving the hand-written text alone.
Input that is MOCK (summary.json says so, session.yaml has mock: true, or --mock) is labelled MOCK in
every block and every plot.

session.yaml keys this module adds, under `pilot:` (only measure.pilot reads them):

    pilot:
      recordings: {1: IMG_0101.MOV, 2: IMG_0102.MOV, ...}   # which clip is which pilot recording
      spot_b: {from_front_wall_m: 9.6, from_forehand_wall_m: 0.4, height_m: 1.3}   # the phone at spot B
      spot_rest: A          # where the phone stood for recordings 3 to 7
      groups:               # optional: the hits of recording 3, 4 or 5 one by one, in time order,
        3: [soft, soft, skip, soft, ...]   # when the plan's 5 + 5 (+ 5) order doesn't fit ("skip" leaves one out)
      skipped: [temperature_c]

It also writes the keys measure.build reads: `blocks:` (P1 to P7 for clips with no GhostCapture sidecar)
and `feeds:` (recording 7 has no feed).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

from coach.hits import PROCESSED_SESSIONS, RAW_SESSIONS

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT = REPO_ROOT / "docs" / "showcase" / "pilot-report.md"
IMG_DIR = REPO_ROOT / "docs" / "showcase" / "img"
EYE_FILE = "pilot_eye.yaml"
NUMBERS_FILE = "pilot_numbers.json"
REHEARSAL = "2026-12-02-home"  # Prompt 6's session, for the court-against-home comparison

CLIP_SUFFIXES = (".mov", ".mp4", ".m4v", ".wav")
COURT_WIDTH_M, COURT_LENGTH_M = 6.40, 9.75
TIN_M, SERVICE_LINE_M = 0.48, 1.78  # the four known wall points: both ends of the tin and of the service line
OUT_LINE_M = 4.57  # the front wall's out line (its top line): two more known points when the tin is out of shot

# The seven pilot recordings (plan v3, "Thu 3 Dec, pilot").
RECORDINGS: dict[int, str] = {
    1: "phone at spot A (back wall, centre): 3 claps, then 10 normal forehand drives",
    2: "phone at spot B (back corner on your hitting side): the same again",
    3: "5 soft, 5 medium, 5 hard",
    4: "5 early contact, 5 late contact",
    5: "5 open racket face, 5 closed racket face",
    6: "recording 1 again with the GhostCapture app",
    7: "60 seconds of continuous drives (no feed)",
}
# The plan's order within a recording; session.yaml's pilot.groups overrides it.
PLAN_GROUPS: dict[int, list[tuple[str, int]]] = {
    3: [("soft", 5), ("medium", 5), ("hard", 5)],
    4: [("early", 5), ("late", 5)],
    5: [("open", 5), ("closed", 5)],
}
SKIP = "skip"
SEPARATE_D = 2.0  # the same line as scripts/rehearsal_report.py, so court and home compare like for like
FLAT_TOL = 0.003  # scripts/bench_report.py: within 0.3% of the largest value counts as "at the top"


class PilotError(ValueError):
    """A session folder, an answer or an input file the pilot code can't use."""


# ---- the questions ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Question:
    key: str  # where the answer goes in session.yaml, dotted (pilot.recordings.3 for recording 3's clip)
    ask: str
    kind: str  # "metres", "number", "choice", "clip"
    lo: float | None = None
    hi: float | None = None
    choices: tuple[str, ...] = ()
    optional: bool = False  # Enter skips it
    why: str = ""


def _metres(key: str, ask: str, lo: float, hi: float, why: str = "", optional: bool = False) -> Question:
    return Question(key, ask, "metres", lo, hi, optional=optional, why=why)


QUESTIONS: tuple[Question, ...] = (
    Question("hand", "Which hand did you hit with: right or left?", "choice", choices=("right", "left"),
             why="sets which side wall is your forehand wall"),
    _metres("player_height_m", "How tall are you, standing, in metres? (Enter to skip)", 1.0, 2.3, optional=True,
            why="sets the skeleton's size; without it body distances use the pose model's own scale"),
    _metres("phone.from_front_wall_m", "Spot A (back wall, centre): how far was the phone from the front wall?", 5.0, 10.75,
            why="the sound's travel time from racket and wall to the phone"),
    _metres("phone.from_forehand_wall_m", "Spot A: how far was the phone from the side wall on your forehand side?", 0.0, 6.4),
    _metres("phone.height_m", "Spot A: how high was the phone's lens above the floor?", 0.1, 3.0),
    _metres("pilot.spot_b.from_front_wall_m", "Spot B (back corner, your hitting side): how far was the phone from the "
            "front wall?", 5.0, 10.75),
    _metres("pilot.spot_b.from_forehand_wall_m", "Spot B: how far was the phone from the side wall on your forehand side?",
            0.0, 6.4),
    _metres("pilot.spot_b.height_m", "Spot B: how high was the phone's lens above the floor?", 0.1, 3.0),
    Question("pilot.spot_rest", "Where was the phone for recordings 3, 4, 5 and 7: spot A or spot B? "
             "(Recording 6 repeats recording 1 at spot A.)", "choice", choices=("A", "B")),
    _metres("hitting_spot.from_front_wall_m", "Your hitting spot: how far from the front wall?", 1.0, 9.75,
            why="the contact point every ball speed starts from until the video gives each hit's own"),
    _metres("hitting_spot.from_forehand_wall_m", "Your hitting spot: how far from the side wall on your forehand side?",
            0.0, 6.4),
    _metres("cross.height_m", "The taped cross on the front wall: how high above the floor is its centre?", 0.2, 4.5,
            why="question 4 checks the wall mapping against it"),
    _metres("cross.from_forehand_wall_m", "The taped cross: how far is it from the side wall on your forehand side?",
            0.0, 6.4),
    Question("temperature_c", "Court temperature in degrees C, if you know it (Enter to skip)", "number", -5.0, 40.0,
             optional=True, why="sound speed; 343 m/s (about 20 C) without it"),
    Question("feed", "How did the ball reach you in recordings 1 to 6: tap, drop or none?", "choice",
             choices=("tap", "drop", "none"), why="which sounds are feeds and never become hits"),
    *(Question(f"pilot.recordings.{n}", f"Which file is recording {n}, {desc}? (Enter if you didn't record it)", "clip",
               optional=True) for n, desc in RECORDINGS.items()),
)
KEYS = tuple(q.key for q in QUESTIONS)


def _get(d: dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(int(part), cur.get(part)) if part.isdigit() else cur.get(part)
    return cur


def _set(d: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for part in parts[:-1]:
        if not isinstance(cur.get(part), dict):
            cur[part] = {}
        cur = cur[part]
    last = parts[-1]
    if last.isdigit():
        cur.pop(last, None)  # one key per recording number, always the int
        cur[int(last)] = value
    else:
        cur[last] = value


def _clips(folder: Path) -> list[Path]:
    phone = folder / "phone" if (folder / "phone").is_dir() else folder
    if not phone.is_dir():
        return []
    return sorted(p for p in phone.iterdir()
                  if p.is_file() and p.suffix.lower() in CLIP_SUFFIXES and not p.name.startswith("."))


def parse_answer(q: Question, text: str, clips: list[str] | None = None) -> Any:
    """The value an answer gives, or PilotError saying why it can't be used. "" skips an optional question."""
    t = text.strip()
    if not t:
        if q.optional:
            return None
        raise PilotError("this one needs an answer")
    if q.kind in ("metres", "number"):
        t2 = re.sub(r"\s*(m|metres|meters|c|°c|deg)$", "", t.lower())
        try:
            v = float(t2.replace(",", "."))
        except ValueError as exc:
            raise PilotError(f"{t!r} is not a number") from exc
        if not math.isfinite(v):
            raise PilotError(f"{t!r} is not a number")
        if q.lo is not None and q.hi is not None and not q.lo <= v <= q.hi:
            unit = " m" if q.kind == "metres" else ""
            raise PilotError(f"{v:g}{unit} is outside {q.lo:g} to {q.hi:g}{unit}: check the tape and try again")
        return round(v, 3)
    if q.kind == "choice":
        for c in q.choices:
            if t.lower() == c.lower():
                return c
        raise PilotError(f"answer one of: {', '.join(q.choices)}")
    if q.kind == "clip":
        names = clips or []
        exact = [n for n in names if n.lower() == t.lower()]
        stem = [n for n in names if Path(n).stem.lower() == Path(t).stem.lower()]
        hit = exact or stem
        if not names:
            return Path(t).name  # no clips copied yet: keep the name and check it later
        if len(hit) != 1:
            raise PilotError(f"{t!r} is not one of the clips in phone/: {', '.join(names)}")
        return hit[0]
    raise PilotError(f"unknown question kind {q.kind}")


def load_answers(folder: Path) -> dict[str, Any]:
    path = folder / "session.yaml"
    if not path.is_file():
        return {}
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise PilotError(f"{path}: expected a mapping at the top level")
    return data


def answered(raw: dict[str, Any], q: Question) -> bool:
    if _get(raw, q.key) is not None:
        return True
    return q.optional and q.key in ((raw.get("pilot") or {}).get("skipped") or [])


def next_question(raw: dict[str, Any]) -> tuple[int, Question] | None:
    """(index, question) of the first question with no answer yet, or None when all are answered."""
    for i, q in enumerate(QUESTIONS):
        if not answered(raw, q):
            return i, q
    return None


def apply_answer(raw: dict[str, Any], q: Question, value: Any) -> dict[str, Any]:
    """session.yaml's data with this answer in it (a new dict), and the keys measure.build reads kept in step."""
    out = copy.deepcopy(raw)
    pilot = out.setdefault("pilot", {})
    skipped = [k for k in (pilot.get("skipped") or []) if k != q.key]
    if value is None:
        skipped.append(q.key)
        _set(out, q.key, None)
    else:
        _set(out, q.key, value)
    pilot["skipped"] = skipped
    return derive_keys(out)


def derive_keys(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill the keys measure.build reads from the pilot answers: phone.spot, blocks: and feeds:."""
    out = raw
    if not isinstance(out.get("phone"), dict):
        out["phone"] = {}
    out["phone"]["spot"] = "A"
    recs = {int(k): v for k, v in ((out.get("pilot") or {}).get("recordings") or {}).items() if v}
    old = out.get("blocks") or {}
    ours = {str(k) for k, v in old.items() if re.fullmatch(r"P[1-7]", str(v))}  # written here before
    blocks = {k: v for k, v in old.items() if str(k) not in ours}
    for n, clip in sorted(recs.items()):
        blocks[Path(str(clip)).stem] = f"P{n}"
    if blocks:
        out["blocks"] = blocks
    else:
        out.pop("blocks", None)
    feeds = {k: v for k, v in (out.get("feeds") or {}).items() if str(k) not in ours}
    if 7 in recs:
        feeds[Path(str(recs[7])).stem] = "none"  # continuous drives: no sound is ever a feed
    if feeds:
        out["feeds"] = feeds
    else:
        out.pop("feeds", None)
    return out


def _yaml_value(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return f"{v:g}"
    s = str(v)
    return s if re.fullmatch(r"[A-Za-z0-9_.\-]+", s) and s.lower() not in ("yes", "no", "on", "off", "null", "true", "false") \
        else json.dumps(s)


def render_yaml(raw: dict[str, Any], name: str) -> str:
    """session.yaml as text, in tape-measure language with a comment per block. Unanswered keys are null + ASK."""
    def val(key: str) -> str:
        v = _get(raw, key)
        q = next((q for q in QUESTIONS if q.key == key), None)
        tag = ""
        if v is None and q is not None:
            tag = "  # skipped" if answered(raw, q) else "  # ASK"
        return _yaml_value(v) + tag

    pilot = raw.get("pilot") or {}
    lines = [
        "# Court pilot. Written by python -m measure.pilot ask, one answer per question; edit a value by",
        "# answering again (--redo KEY) or here by hand. Distances are tape-measured, in metres.",
        "# services/acoustic/geometry.py and services/measure/session.py say what each key means.",
        f"session: {_yaml_value(raw.get('session') or name)}",
    ]
    if raw.get("mock"):
        lines.append("mock: true                   # made-up input: every number from this session is MOCK")
    lines += [
        f"hand: {val('hand')}",
        f"player_height_m: {val('player_height_m')}",
        f"temperature_c: {val('temperature_c')}",
        f"feed: {val('feed')}                   # recordings 1 to 6 (recording 7 is in feeds: below)",
        "phone:                       # spot A, back wall centre: recording 1, and the geometry measure.build uses",
        "  spot: A",
        f"  from_front_wall_m: {val('phone.from_front_wall_m')}",
        f"  from_forehand_wall_m: {val('phone.from_forehand_wall_m')}",
        f"  height_m: {val('phone.height_m')}",
        "hitting_spot:",
        f"  from_front_wall_m: {val('hitting_spot.from_front_wall_m')}",
        f"  from_forehand_wall_m: {val('hitting_spot.from_forehand_wall_m')}",
    ]
    if _get(raw, "hitting_spot.contact_height_m") is not None:
        lines.append(f"  contact_height_m: {val('hitting_spot.contact_height_m')}")
    if raw.get("target"):
        lines += ["target:"] + [f"  {k}: {_yaml_value(v)}" for k, v in raw["target"].items()]
    lines += [
        "cross:                       # the taped cross on the front wall (question 4)",
        f"  from_forehand_wall_m: {val('cross.from_forehand_wall_m')}",
        f"  height_m: {val('cross.height_m')}",
    ]
    for key in ("blocks", "feeds"):
        if raw.get(key):
            note = {"blocks": "  # which pilot recording each clip is (a GhostCapture sidecar's block wins)",
                    "feeds": ""}[key]
            lines.append(f"{key}:{note}")
            lines += [f"  {_yaml_value(k)}: {_yaml_value(v)}" for k, v in raw[key].items()]
    known = {"session", "mock", "hand", "player_height_m", "temperature_c", "feed", "phone", "hitting_spot", "target",
             "cross", "blocks", "feeds", "pilot"}
    extra = {k: v for k, v in raw.items() if k not in known}
    if extra:
        import yaml

        lines.append("# other keys, kept as they were")
        lines += yaml.safe_dump(extra, sort_keys=False, default_flow_style=False).rstrip().splitlines()
    lines += [
        "pilot:                       # read only by measure.pilot (the pilot report)",
        "  recordings:",
    ]
    for n, desc in RECORDINGS.items():
        v = val(f"pilot.recordings.{n}")
        lines.append(f"    {n}: {v}: {desc}" if "#" in v else f"    {n}: {v}  # {desc}")
    lines += [
        "  spot_b:                    # the phone at spot B, back corner on your hitting side (recording 2)",
        f"    from_front_wall_m: {val('pilot.spot_b.from_front_wall_m')}",
        f"    from_forehand_wall_m: {val('pilot.spot_b.from_forehand_wall_m')}",
        f"    height_m: {val('pilot.spot_b.height_m')}",
        f"  spot_rest: {val('pilot.spot_rest')}               # the phone's spot for recordings 3, 4, 5 and 7",
    ]
    groups = pilot.get("groups") or {}
    if groups:
        lines.append("  groups:")
        lines += [f"    {k}: [{', '.join(_yaml_value(x) for x in v)}]" for k, v in groups.items()]
    lines.append(f"  skipped: [{', '.join(pilot.get('skipped') or [])}]")
    return "\n".join(lines) + "\n"


def check_new_name(folder: Path) -> None:
    """A new session.yaml goes only in a folder named by the rule in measure/session_name.py (2026-12-03-pilot).
    A session.yaml already there keeps its folder's name: measure.build warns about an old one."""
    from measure.session_name import SessionNameError, parse

    if (folder / "session.yaml").is_file():
        return
    try:
        parse(folder.resolve().name)
    except SessionNameError as exc:
        raise PilotError(f"{exc} (rename the folder, then ask again)") from None


def write_answers(folder: Path, raw: dict[str, Any]) -> Path:
    import yaml

    check_new_name(folder)
    text = render_yaml(raw, folder.name)
    parsed = yaml.safe_load(text)  # what we wrote must read back as what we meant
    for q in QUESTIONS:
        if _get(parsed, q.key) != _get(raw, q.key):
            raise PilotError(f"session.yaml would not read back {q.key} as {_get(raw, q.key)!r}")
    path = folder / "session.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def check_complete(folder: Path, raw: dict[str, Any]) -> list[str]:
    """What is still wrong once every question is answered: the court geometry and the clips."""
    from acoustic.geometry import geometry_from_dict

    problems = []
    try:
        geometry_from_dict(raw)
    except ValueError as exc:
        problems.append(str(exc))
    names = {c.name.lower() for c in _clips(folder)}
    recs = (raw.get("pilot") or {}).get("recordings") or {}
    for n, clip in sorted((int(k), v) for k, v in recs.items() if v):
        if names and str(clip).lower() not in names:
            problems.append(f"recording {n} is {clip}, which is not in phone/")
    seen: dict[str, int] = {}
    for n, clip in sorted((int(k), v) for k, v in recs.items() if v):
        if str(clip).lower() in seen:
            problems.append(f"recordings {seen[str(clip).lower()]} and {n} are both {clip}")
        seen[str(clip).lower()] = n
    if not any(recs.values()):
        problems.append("no recording has a file yet")
    return problems


def _question_text(i: int, q: Question, raw: dict[str, Any], clips: list[str]) -> str:
    cur = _get(raw, q.key)
    lines = [f"Question {i + 1} of {len(QUESTIONS)}: {q.ask}"]
    if q.why:
        lines.append(f"  (why: {q.why})")
    if q.kind == "clip" and clips:
        lines.append("  clips in phone/: " + ", ".join(clips))
    if cur is not None:
        lines.append(f"  current answer: {cur} (Enter keeps it)")
    return "\n".join(lines)


def ask(folder: str | Path, *, input_fn: Callable[[str], str] = input, print_fn: Callable[[str], None] = print,
        redo: list[str] | None = None, all_questions: bool = False) -> dict[str, Any]:
    """Ask every unanswered question in turn (or all of them), writing session.yaml after each answer."""
    folder = Path(folder)
    if not folder.is_dir():
        raise PilotError(f"{folder}: no such session folder (make it with phone/ and watch/ inside)")
    check_new_name(folder)
    raw = load_answers(folder)
    for key in redo or []:
        if key not in KEYS:
            raise PilotError(f"--redo {key}: not a question (the keys are {', '.join(KEYS)})")
        raw = clear_answer(raw, key)
    clips = [c.name for c in _clips(folder)]
    for i, q in enumerate(QUESTIONS):
        if answered(raw, q) and not all_questions:
            continue
        while True:
            print_fn(_question_text(i, q, raw, clips))
            text = input_fn("> ")
            if not text.strip() and _get(raw, q.key) is not None:
                break  # keep the current answer
            try:
                value = parse_answer(q, text, clips)
            except PilotError as exc:
                print_fn(f"  Not used: {exc}.")
                continue
            raw = apply_answer(raw, q, value)
            write_answers(folder, raw)
            break
    raw = derive_keys(raw)
    write_answers(folder, raw)
    problems = check_complete(folder, raw)
    print_fn("All questions answered." if not problems else "Answered, but:\n" + "\n".join(f"  - {p}" for p in problems))
    return raw


def clear_answer(raw: dict[str, Any], key: str) -> dict[str, Any]:
    out = copy.deepcopy(raw)
    _set(out, key, None)
    pilot = out.setdefault("pilot", {})
    pilot["skipped"] = [k for k in (pilot.get("skipped") or []) if k != key]
    return derive_keys(out)


def ask_one(folder: str | Path, answer: str | None = None, redo: list[str] | None = None) -> tuple[str, int]:
    """For a chat: answer the next question (when `answer` is given), then say what comes next. (text, exit code)"""
    folder = Path(folder)
    if not folder.is_dir():
        raise PilotError(f"{folder}: no such session folder")
    check_new_name(folder)
    raw = load_answers(folder)
    for key in redo or []:
        if key not in KEYS:
            raise PilotError(f"--redo {key}: not a question")
        raw = clear_answer(raw, key)
    clips = [c.name for c in _clips(folder)]
    out = []
    nxt = next_question(raw)
    if answer is not None:
        if nxt is None:
            return "Every question is already answered (use --redo KEY to change one).", 1
        i, q = nxt
        try:
            value = parse_answer(q, answer, clips)
        except PilotError as exc:
            return f"Not used: {exc}.\n" + _question_text(i, q, raw, clips), 1
        raw = apply_answer(raw, q, value)
        out.append(f"Saved {q.key}: {value if value is not None else 'skipped'}")
    raw = derive_keys(raw)
    write_answers(folder, raw)
    nxt = next_question(raw)
    if nxt is None:
        problems = check_complete(folder, raw)
        out.append("All questions answered." if not problems
                   else "All questions answered, but:\n" + "\n".join(f"  - {p}" for p in problems))
        return "\n".join(out), 0 if not problems else 1
    out.append(_question_text(*nxt, raw, clips))
    return "\n".join(out), 0


# ---- small statistics -----------------------------------------------------------------------------

def _f(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def stats(values: list[Any]) -> dict[str, Any]:
    v = np.array([x for x in (_f(x) for x in values) if x is not None])
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90)), "min": float(v.min()), "max": float(v.max())}


def separation(a: list[Any], b: list[Any]) -> dict[str, Any]:
    """Do two groups separate? scripts/rehearsal_report.py's test: the gap between the means against the
    pooled spread (d), and whether the ranges overlap. Separate = no overlap and d >= 2."""
    x = np.array([v for v in (_f(v) for v in a) if v is not None])
    y = np.array([v for v in (_f(v) for v in b) if v is not None])
    out: dict[str, Any] = {"n": [int(x.size), int(y.size)]}
    if x.size < 2 or y.size < 2:
        return out | {"separate": None}
    sx, sy = float(x.std(ddof=1)), float(y.std(ddof=1))
    sp = math.sqrt(((x.size - 1) * sx ** 2 + (y.size - 1) * sy ** 2) / (x.size + y.size - 2))
    gap = float(y.mean() - x.mean())
    overlap = not (x.min() > y.max() or y.min() > x.max())
    d = abs(gap) / sp if sp > 0 else (math.inf if gap else 0.0)  # two identical constant groups don't separate
    return out | {"mean": [float(x.mean()), float(y.mean())], "sd": [sx, sy], "gap": gap, "pooled_sd": sp, "d": d,
                  "overlap": bool(overlap), "separate": bool(not overlap and d >= SEPARATE_D)}


def spearman(x: list[float], y: list[float]) -> float | None:
    """Rank correlation (ties get their mean rank), or None with fewer than 3 pairs or no spread."""
    if len(x) < 3 or len(x) != len(y):
        return None

    def ranks(v: list[float]) -> np.ndarray:
        a = np.asarray(v, float)
        order = a.argsort()
        r = np.empty(len(a))
        r[order] = np.arange(len(a), dtype=float)
        for val in np.unique(a):
            m = a == val
            r[m] = r[m].mean()
        return r

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ---- wall mapping (question 4) -------------------------------------------------------------------

WALL_POINTS = {  # name -> (metres from the LEFT wall as the camera sees it, height): both ends of the tin and service line
    "tin_left": (0.0, TIN_M), "tin_right": (COURT_WIDTH_M, TIN_M),
    "service_left": (0.0, SERVICE_LINE_M), "service_right": (COURT_WIDTH_M, SERVICE_LINE_M),
}
KNOWN_WALL_POINTS = {  # WALL_POINTS plus both ends of the front wall's out line (5 Dec 2026 pilot: a phone tilted up
    **WALL_POINTS,     # had the tin's right end out of shot)
    "out_left": (0.0, OUT_LINE_M), "out_right": (COURT_WIDTH_M, OUT_LINE_M),
}


def wall_homography(clicks: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """The pixel-to-metre map of the front wall from whichever known wall points were clicked, and their names.

    Every point of KNOWN_WALL_POINTS given as [x, y] pixels is used (least squares when more than 4). At least
    two must be on each side wall's corner line, at different heights, so no three of four are in a line: the
    usual four (tin and service line ends), or the service line and out line ends when the tin is cut off.
    """
    names = [k for k in KNOWN_WALL_POINTS if isinstance(clicks.get(k), (list, tuple)) and len(clicks[k]) == 2]
    left = [k for k in names if k.endswith("_left")]
    right = [k for k in names if k.endswith("_right")]
    if len(left) < 2 or len(right) < 2:
        raise PilotError("wall_px needs two of tin, service and out on each side (tin_left, tin_right, "
                         "service_left, service_right, out_left, out_right) as [x, y] pixels; has "
                         + (", ".join(names) or "none"))
    src = np.array([clicks[k] for k in names], float)
    dst = np.array([KNOWN_WALL_POINTS[k] for k in names], float)
    return homography(src, dst), names


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 3x3 plane-to-plane map taking each src point to its dst point (4 or more pairs, direct linear transform)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise PilotError("a wall mapping needs 4 or more [x, y] pairs")
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, s, vt = np.linalg.svd(np.asarray(rows))
    if s[-2] < 1e-9 * s[0]:
        raise PilotError("the clicked points are in a line, so they can't map the wall")
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply_h(h: np.ndarray, pts: Any) -> np.ndarray:
    p = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[p, np.ones(len(p))] @ h.T
    return q[:, :2] / q[:, 2:3]


def wall_mapping_check(clicks: dict[str, Any], cross_from_forehand_m: float, cross_height_m: float,
                       hand: str = "right") -> dict[str, Any]:
    """Map pixels to metres on the front wall from the clicked points, then say how far off it puts the
    taped cross. clicks: tin_left, tin_right, service_left, service_right (or out_left and out_right in
    place of a tin end out of shot, see wall_homography) and cross, each [x, y] pixels, with
    left and right as seen in the frame (the camera faces the front wall, so left is the left wall)."""
    if not isinstance(clicks.get("cross"), (list, tuple)) or len(clicks["cross"]) != 2:
        raise PilotError("wall_px needs cross as [x, y] pixels")
    h, _ = wall_homography(clicks)
    x, y = apply_h(h, clicks["cross"])[0]
    from_fh = COURT_WIDTH_M - x if hand == "right" else x
    err = math.hypot(from_fh - cross_from_forehand_m, y - cross_height_m)
    return {"cross_mapped_from_forehand_m": round(float(from_fh), 4), "cross_mapped_height_m": round(float(y), 4),
            "cross_taped_from_forehand_m": cross_from_forehand_m, "cross_taped_height_m": cross_height_m,
            "error_cm": round(100 * err, 1), "within_5_cm": bool(err <= 0.05), "source": "hand-clicked points"}


# ---- reading the session ---------------------------------------------------------------------------

def load_eye(raw_folder: Path) -> dict[str, Any]:
    path = raw_folder / EYE_FILE
    if not path.is_file():
        return {}
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise PilotError(f"{path}: expected a mapping at the top level")
    return data


def recording_rows(rows: list[dict[str, Any]], recs: dict[int, str]) -> dict[int, list[dict[str, Any]]]:
    """Each recording's rows in time order, matched by the clip's file name (any case, with or without extension)."""
    out: dict[int, list[dict[str, Any]]] = {}
    for n, clip in recs.items():
        stem = Path(str(clip)).stem.lower()
        mine = [r for r in rows if Path(str(r.get("clip") or "")).stem.lower() == stem]
        out[n] = sorted(mine, key=lambda r: (_f(r.get("t_contact_s")) or math.inf))
    return out


def groups_for(n: int, rows: list[dict[str, Any]], given: list[str] | None) -> tuple[dict[str, list[dict[str, Any]]], str]:
    """The hits of recording n split into the plan's groups, and how (or why not)."""
    if given:
        if len(given) != len(rows):
            return {}, (f"session.yaml pilot.groups.{n} lists {len(given)} hits but the table has {len(rows)}: "
                        "fix the list")
        out: dict[str, list[dict[str, Any]]] = {}
        for label, r in zip(given, rows):
            if str(label).lower() != SKIP:
                out.setdefault(str(label).lower(), []).append(r)
        return out, "from session.yaml pilot.groups"
    plan = PLAN_GROUPS.get(n)
    if not plan:
        return {}, "no groups"
    want = sum(k for _, k in plan)
    if len(rows) != want:
        return {}, (f"the table has {len(rows)} hits where the plan has {want}, so the groups can't be taken in order: "
                    f"list each hit's group in session.yaml pilot.groups.{n}")
    out, i = {}, 0
    for label, k in plan:
        out[label] = rows[i:i + k]
        i += k
    return out, "in time order, as the plan's sheet"


def spot_of(n: int, raw: dict[str, Any]) -> str:
    if n in (1, 6):  # recording 6 repeats recording 1
        return "A"
    if n == 2:
        return "B"
    return str(_get(raw, "pilot.spot_rest") or "A").upper()


def _col(rows: list[dict[str, Any]], c: str) -> list[float]:
    return [v for v in (_f(r.get(c)) for r in rows) if v is not None]


def _gap_ms(r: dict[str, Any]) -> float | None:
    """The racket-to-wall flight time, ms: flight_time_s (sound travel taken off) when there, else the raw gap."""
    ft = _f(r.get("flight_time_s"))
    if ft is not None:
        return 1000 * ft
    tc, tw = _f(r.get("t_contact_s")), _f(r.get("t_wall_s"))
    return None if tc is None or tw is None else 1000 * (tw - tc)


def spot_delay_ms(raw: dict[str, Any]) -> dict[str, Any] | None:
    """How much the sound's travel differs between spot A and spot B for the session's hitting spot and target,
    in ms of flight time. measure.build puts the phone at spot A for every clip, so a spot B clip's flight time
    is off by about this much."""
    from acoustic.geometry import geometry_from_dict

    b = _get(raw, "pilot.spot_b") or {}
    if any(_f(b.get(k)) is None for k in ("from_front_wall_m", "from_forehand_wall_m", "height_m")):
        return None
    try:
        ga = geometry_from_dict(raw)
        rb = copy.deepcopy(raw)
        rb["phone"] = {k: b[k] for k in ("from_front_wall_m", "from_forehand_wall_m", "height_m")}
        gb = geometry_from_dict(rb)
    except ValueError:
        return None
    da, db = ga.distances(), gb.distances()
    delay_a = (da["d3_m"] - da["d2_m"]) / ga.c
    delay_b = (db["d3_m"] - db["d2_m"]) / gb.c
    return {"ms": round(1000 * (delay_b - delay_a), 2), "basis": "session.yaml's hitting spot and target, spot A against spot B"}


# ---- the numbers ------------------------------------------------------------------------------------

def _clip_path(raw_folder: Path, clip: str) -> Path | None:
    for c in _clips(raw_folder):
        if c.name.lower() == str(clip).lower() or c.stem.lower() == Path(str(clip)).stem.lower():
            return c
    return None


def default_frame_clock(clip: Path) -> Any:
    from capture.sidecar import load_sidecar, sidecar_for
    from measure.frames import frame_clock
    from sync.run import media_info

    sc_path = sidecar_for(clip)
    sidecar = load_sidecar(sc_path) if sc_path is not None else None
    return frame_clock(clip, sidecar, media_info(clip))


def default_audio(clip: Path) -> Any:
    from acoustic.audio import load_audio

    return load_audio(clip)


def dip_check(clip: Path | None, rows: list[dict[str, Any]], audio_fn: Callable[[Path], Any]) -> dict[str, Any]:
    """How many of the recording's wall sounds have the level dip before them (acoustic.onsets.dip_near)."""
    from acoustic.onsets import dip_near

    walls = [r for r in rows if _f(r.get("t_wall_s")) is not None]
    if clip is None:
        return {"checked": 0, "why": "clip not in phone/"}
    if not walls:
        return {"checked": 0, "why": "no wall sounds"}
    try:
        audio = audio_fn(clip)
    except Exception as exc:  # noqa: BLE001 - any unreadable clip is reported, not fatal
        return {"checked": 0, "why": f"sound not read: {type(exc).__name__}: {exc}"}
    if audio is None:
        return {"checked": 0, "why": "sound not read"}
    depths = []
    for r in walls:
        d = dip_near(audio, float(r["t_wall_s"]))
        depths.append(None if d is None else float(d["depth_db"]))
    found = [d for d in depths if d is not None]
    return {"checked": len(walls), "with_dip": len(found), "depth_db": stats(found)}


PHONE_KEYS = ("from_front_wall_m", "from_forehand_wall_m", "height_m")


def wall_travel_s(raw: dict[str, Any], spot: str, row: dict[str, Any]) -> tuple[float | None, str]:
    """The front wall sound's travel time to the phone for one hit (measure/timing.py), and what it used: the
    session.yaml geometry for the hand that hit the block, with the phone at spot B (pilot.spot_b) when the hit
    was filmed from there, and the hit's own wall point when it has one, else the target."""
    from acoustic.geometry import geometry_from_dict
    from measure.timing import row_wall_point, travel_s
    from reference.hands import geometry_for, hand_for

    d, phone = raw, "the phone in session.yaml"
    b = _get(raw, "pilot.spot_b") or {}
    if spot == "B" and all(_f(b.get(k)) is not None for k in PHONE_KEYS):
        d = copy.deepcopy(raw)
        d["phone"] = {k: b[k] for k in PHONE_KEYS}
        phone = "the phone at spot B (pilot.spot_b)"
    try:
        geo = geometry_from_dict(d)
        g = geometry_for(geo, hand_for(geo, row.get("block"), str(row.get("clip"))))
    except ValueError as exc:
        return None, f"no geometry: {exc}"
    point = row_wall_point(g, row)
    _, t3 = travel_s(g, point)
    what = "the hit's wall point" if point is not None else "the target"
    return t3, f"{phone} to {what}"


def eye_check(rows: list[dict[str, Any]], raw_folder: Path, recs: dict[int, str], eye: dict[str, Any],
              clock_fn: Callable[[Path], Any], want: int = 10, raw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Question 2: ten hits with a wall sound, the frame the sound says the ball reached the wall, and, for each
    one read by eye (pilot_eye.yaml wall_frames), the difference in frames.

    The sound's wall frame is the frame nearest the wall sound's onset less its travel to the phone
    (wall_travel_s), the moment the ball struck the wall. The frame nearest the onset itself, when the phone
    heard it, is kept beside it (wall_frame_heard), about 7 frames later at 240 fps from the back wall, so the
    eye-read frames also check the travel time."""
    if raw is None:
        raw = load_answers(raw_folder)
    order = [n for n in (1, 2, 6, 3, 4, 5, 7) if n in recs]
    by_rec = recording_rows(rows, recs)
    queues = {n: [r for r in by_rec.get(n, []) if _f(r.get("t_wall_s")) is not None] for n in order}
    picked: list[tuple[int, dict[str, Any]]] = []
    # Recordings 1 and 2 in turn first, so both phone spots are checked; then the rest in order.
    for group in ([n for n in order if n in (1, 2)], [n for n in order if n not in (1, 2)]):
        while len(picked) < want and any(queues[n] for n in group):
            for n in group:
                if queues[n] and len(picked) < want:
                    picked.append((n, queues[n].pop(0)))
    picked.sort(key=lambda p: (order.index(p[0]), _f(p[1].get("t_contact_s")) or 0.0))
    clocks: dict[str, Any] = {}
    eye_frames = {str(k): v for k, v in (eye.get("wall_frames") or {}).items()}
    out_rows = []
    for n, r in picked:
        clip = str(r.get("clip"))
        if clip not in clocks:
            path = _clip_path(raw_folder, clip)
            try:
                clocks[clip] = None if path is None else clock_fn(path)
            except Exception:  # noqa: BLE001
                clocks[clip] = None
        fc = clocks[clip]
        t3, travel_basis = wall_travel_s(raw, spot_of(n, raw), r)
        heard_frame = None if fc is None else fc.index_of(float(r["t_wall_s"]))
        sound_frame = None if (fc is None or t3 is None) else fc.index_of(float(r["t_wall_s"]) - t3)
        e = eye_frames.get(str(r["hit_id"]))
        diff = None if (e is None or sound_frame is None) else int(e) - int(sound_frame)
        diff_heard = None if (e is None or heard_frame is None) else int(e) - int(heard_frame)
        fps = _f(r.get("fps_real")) or (None if fc is None else float(fc.fps))
        out_rows.append({"hit_id": r["hit_id"], "recording": n, "clip": clip, "contact_frame": r.get("contact_frame"),
                         "t_wall_s": r["t_wall_s"], "wall_travel_ms": None if t3 is None else round(1000 * t3, 2),
                         "wall_travel_basis": travel_basis, "wall_frame_sound": sound_frame,
                         "wall_frame_heard": heard_frame, "wall_frame_eye": e, "diff_frames": diff,
                         "diff_ms": None if diff is None or not fps else round(1000 * diff / fps, 2),
                         "diff_frames_heard": diff_heard})
    judged = [x for x in out_rows if x["diff_frames"] is not None]
    judged_heard = [x for x in out_rows if x["diff_frames_heard"] is not None]
    return {"hits": out_rows, "judged": len(judged), "within_one_frame": sum(abs(x["diff_frames"]) <= 1 for x in judged),
            "within_one_frame_heard": sum(abs(x["diff_frames_heard"]) <= 1 for x in judged_heard),
            "source": "wall_frame_eye is hand-checked (pilot_eye.yaml); wall_frame_sound is the frame nearest the wall "
                      "sound's onset less its travel to the phone (measure/timing.py), wall_frame_heard the frame nearest "
                      "the onset itself"}


def _is_mock(summary: dict[str, Any], raw: dict[str, Any], forced: bool) -> bool:
    return bool(forced or raw.get("mock") or str(summary.get("label", "")).upper() == "MOCK"
                or any(rec.get("mock") for rec in summary.get("recordings", [])))


def pilot_numbers(session: str, *, processed: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS,
                  mock: bool = False, clock_fn: Callable[[Path], Any] = default_frame_clock,
                  audio_fn: Callable[[Path], Any] = default_audio,
                  rehearsal: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every number the pilot report quotes, from the code's own outputs. Nothing here is typed by hand."""
    from coach.hits import check_columns, read_parquet

    base, raw_folder = processed / session, raw_dir / session
    table, summ = base / "hits.parquet", base / "summary.json"
    if not table.is_file() or not summ.is_file():
        raise PilotError(f"no hits.parquet and summary.json in {base}: run python -m measure.build "
                         f"../data/raw/sessions/{session} first")
    summary = json.loads(summ.read_text(encoding="utf-8"))
    rows = read_parquet(table)
    check_columns(rows, str(table))
    raw = load_answers(raw_folder)
    eye = load_eye(raw_folder)
    label = "MOCK" if _is_mock(summary, raw, mock) else "MEASURED"
    recs = {int(k): str(v) for k, v in ((raw.get("pilot") or {}).get("recordings") or {}).items() if v}
    by_rec = recording_rows(rows, recs)
    given_groups = {int(k): v for k, v in ((raw.get("pilot") or {}).get("groups") or {}).items()}
    hand = str(raw.get("hand") or "right")

    res: dict[str, Any] = {
        "session": session, "label": label,
        "built_at": summary.get("built_at"), "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {"hits": str(table), "summary": str(summ), "session_yaml": str(raw_folder / "session.yaml"),
                   "hand_checks": str(raw_folder / EYE_FILE) if eye else None},
        "hits": len(rows), "clean": sum(bool(r.get("clean")) for r in rows),
        "top_reasons": summary.get("top_reasons", []),
        "recordings": {},
    }
    for n in RECORDINGS:
        rr = by_rec.get(n, [])
        res["recordings"][n] = {"clip": recs.get(n), "spot": spot_of(n, raw), "hits": len(rr),
                                "with_wall_sound": sum(_f(r.get("t_wall_s")) is not None for r in rr)}
    unmatched = sorted({str(r.get("clip")) for r in rows} - {str(r.get("clip")) for rr in by_rec.values() for r in rr})
    res["clips_not_in_recordings"] = unmatched

    # 1. Sound.
    q1: dict[str, Any] = {"per_recording": {n: {"hits": v["hits"], "with_wall_sound": v["with_wall_sound"]}
                                            for n, v in res["recordings"].items() if v["clip"]}}
    q1["all"] = {"hits": len(rows), "with_wall_sound": sum(_f(r.get("t_wall_s")) is not None for r in rows)}
    groups3, how3 = groups_for(3, by_rec.get(3, []), given_groups.get(3))
    pace = {}
    xs, ys = [], []
    for rank, g in enumerate(("soft", "medium", "hard")):
        gaps = [x for x in (_gap_ms(r) for r in groups3.get(g, [])) if x is not None]
        pace[g] = {"gap_ms": stats(gaps), "speed_launch_mps": stats(_col(groups3.get(g, []), "speed_launch_mps"))}
        xs += [rank] * len(gaps)
        ys += gaps
    meds = [pace[g]["gap_ms"].get("median") for g in ("soft", "medium", "hard")]
    q1["pace_test"] = {"groups": how3, "by_pace": pace if groups3 else {},
                       "gap_shrinks_with_pace": (None if any(m is None for m in meds) else bool(meds[0] > meds[1] > meds[2])),
                       "rank_correlation": spearman(xs, ys) if groups3 else None,
                       "rule": "the second sound is the front wall only if the gap shrinks from soft to medium to hard"}
    q1["dip"] = {}
    for n in (1, 6):
        if n in recs:
            q1["dip"][n] = dip_check(_clip_path(raw_folder, recs[n]), by_rec.get(n, []), audio_fn)
    res["q1"] = q1

    # 2. Sound against video.
    res["q2"] = eye_check(rows, raw_folder, recs, eye, clock_fn, raw=raw)

    # 3. Ball on the wall.
    q3: dict[str, Any] = {}
    for spot in ("A", "B"):
        rr = [r for n, v in by_rec.items() if spot_of(n, raw) == spot for r in v]
        q3[spot] = {"hits": len(rr), **{s: sum(r.get("src_wall_point") == s for r in rr) for s in ("auto", "hand", "failed")},
                    "wall_unc_m": stats(_col(rr, "wall_unc_m")),
                    "ball_px_across": (eye.get("ball_px_across") or {}).get(spot)}
    q3["note"] = "ball_px_across is hand-checked (pilot_eye.yaml); the src_wall_point counts are measure.build's"
    res["q3"] = q3

    # 4. Wall mapping.
    q4: dict[str, Any] = {}
    cross = raw.get("cross") or {}
    for spot, clicks in (eye.get("wall_px") or {}).items():
        try:
            q4[str(spot).upper()] = wall_mapping_check(clicks, float(cross["from_forehand_wall_m"]), float(cross["height_m"]),
                                                       hand)
        except (PilotError, KeyError, TypeError, ValueError) as exc:
            q4[str(spot).upper()] = {"error": str(exc) or "session.yaml has no cross"}
    res["q4"] = q4

    # 5. Body.
    q5: dict[str, Any] = {}
    for spot in ("A", "B"):
        rr = [r for n, v in by_rec.items() if spot_of(n, raw) == spot for r in v]
        video = [r for r in rr if r.get("contact_frame") is not None]
        tracked = [r for r in video if _f(r.get("elbow_deg")) is not None and _f(r.get("hand_vs_front_foot_m")) is not None]
        q5[spot] = {"hits": len(rr), "with_video": len(video), "arm_at_contact": len(tracked),
                    "not_measured_yet": sum("body not measured yet" in str(r.get("flags") or "") for r in rr)}
    q5["rule"] = "arm at contact = the elbow angle and the hand against the front foot both measured at the contact frame"
    res["q5"] = q5

    # 6. Watch.
    q6: dict[str, Any] = {"sync_unc_ms": stats(_col(rows, "sync_unc_ms")), "per_recording_sync": [
        {"clip": rec.get("clip"), **(rec.get("watch_sync") or {})} for rec in summary.get("recordings", []) if rec.get("watch_sync")]}
    peaks = _col(rows, "peak_rot_dps")
    if peaks:
        top = max(abs(p) for p in peaks)
        at_top = sum(abs(p) >= top * (1 - FLAT_TOL) for p in peaks)
        q6["flat_top"] = {"largest_peak_dps": top, "hits_at_the_top": at_top, "hits": len(peaks),
                          "suspected": bool(at_top >= 3),
                          "rule": "3 or more hits whose peak turn rate sits within 0.3% of the largest one (a sensor limit)"}
    else:
        q6["flat_top"] = {"hits": 0}
    g5, how5 = groups_for(5, by_rec.get(5, []), given_groups.get(5))
    q6["open_closed"] = {"groups": how5, **{c: separation(_col(g5.get("open", []), c), _col(g5.get("closed", []), c))
                                             for c in ("forearm_roll_deg", "roll_rate_dps", "wall_y_m", "launch_elev_deg")}}
    g4, how4 = groups_for(4, by_rec.get(4, []), given_groups.get(4))
    q6["early_late"] = {"groups": how4, **{c: separation(_col(g4.get("early", []), c), _col(g4.get("late", []), c))
                                           for c in ("hand_vs_front_foot_m", "heading_change_deg", "forearm_roll_deg",
                                                     "contact_z_m", "shoulder_turn_deg", "elbow_deg")}}
    if rehearsal:
        q6["home"] = {"open_closed_roll": rehearsal.get("open_closed"),
                      "early_late": rehearsal.get("early_late"), "source": f"data/processed/sessions/{REHEARSAL}/rehearsal.json"}
    res["q6"] = q6

    # The table: how often each quantity was found automatically, per phone spot.
    quantities = {
        "contact time": lambda r: r.get("src_contact") == "auto",
        "ball speed": lambda r: _f(r.get("speed_launch_mps")) is not None,
        "wall point": lambda r: r.get("src_wall_point") == "auto",
        "launch angle": lambda r: r.get("src_wall_point") == "auto" and _f(r.get("launch_elev_deg")) is not None,
        "forearm roll": lambda r: _f(r.get("forearm_roll_deg")) is not None,
        "body pose": lambda r: _f(r.get("elbow_deg")) is not None,
    }
    table_rows: dict[str, dict[str, Any]] = {}
    for q, ok in quantities.items():
        table_rows[q] = {}
        for spot in ("A", "B"):
            rr = [r for n, v in by_rec.items() if spot_of(n, raw) == spot for r in v]
            table_rows[q][spot] = {"auto": sum(bool(ok(r)) for r in rr), "of": len(rr)}
    speed_rel = [100 * _f(r["speed_launch_unc_mps"]) / _f(r["speed_launch_mps"]) for r in rows
                 if _f(r.get("speed_launch_unc_mps")) is not None and (_f(r.get("speed_launch_mps")) or 0) > 0]
    res["table"] = {"found_automatically": table_rows, "errors": {
        "ball speed (% of speed, median)": stats(speed_rel).get("median"),
        "wall point (m, median wall_unc_m)": stats(_col(rows, "wall_unc_m")).get("median"),
        "watch clock (ms, median sync_unc_ms)": q6["sync_unc_ms"].get("median"),
        "spot B sound delay against spot A (ms)": (spot_delay_ms(raw) or {}).get("ms"),
    }, "early or late best separation": _best(q6["early_late"])}
    return res


def _best(groups: dict[str, Any]) -> dict[str, Any] | None:
    best = None
    for c, s in groups.items():
        if isinstance(s, dict) and s.get("d") is not None and (best is None or s["d"] > best["d"]):
            best = {"column": c, "d": s["d"], "separate": s["separate"]}
    return best


# ---- the report blocks -----------------------------------------------------------------------------

def _n(x: Any, nd: int = 1, unit: str = "") -> str:
    v = _f(x)
    if v is None:
        return "-"
    s = f"{round(v, nd):.{nd}f}"
    return (s if s.strip("-0.") else s.lstrip("-")) + unit


def _sep(s: dict[str, Any], unit: str, nd: int = 1) -> str:
    if not s or s.get("separate") is None:
        n = s.get("n") if s else None
        return f"not enough hits ({n[0]} and {n[1]})" if n else "not measured"
    verdict = "separate" if s["separate"] else ("overlap" if s["overlap"] else "apart but d < 2")
    return (f"{_n(s['mean'][0], nd)} against {_n(s['mean'][1], nd)} {unit} (n {s['n'][0]} and {s['n'][1]}), "
            f"d {_n(s['d'], 1)}: {verdict}")


def _stat(s: dict[str, Any], unit: str, nd: int = 1) -> str:
    if not s or not s.get("n"):
        return "none"
    return f"median {_n(s['median'], nd)} {unit} (10th to 90th percentile {_n(s['p10'], nd)} to {_n(s['p90'], nd)}, n {s['n']})"


def blocks(res: dict[str, Any], plots: dict[str, str] | None = None) -> dict[str, str]:
    """The markdown for each <!-- numbers:<part> --> block."""
    plots = plots or {}
    mock = res["label"] == "MOCK"
    head = (f"**MOCK: made-up input, not the pilot. Nothing in this block is a result.**\n\n" if mock else "")
    src = (f"_Written by `python -m measure.pilot numbers {res['session']}` from hits.parquet built "
           f"{res.get('built_at') or 'at an unknown time'}. Label: {res['label']}._")

    def pic(key: str, alt: str) -> str:
        return f"\n\n![{alt}](img/{plots[key]})" if key in plots else ""

    out: dict[str, str] = {}
    recs = [(n, v) for n, v in res["recordings"].items() if v["clip"]]
    lines = [head + src, "", "| # | Recording | Clip | Phone spot | Hits | With a wall sound |", "|---|---|---|---|---|---|"]
    lines += [f"| {n} | {RECORDINGS[n]} | {v['clip']} | {v['spot']} | {v['hits']} | {v['with_wall_sound']} |" for n, v in recs]
    if not recs:
        lines.append("| - | no recording is named in session.yaml (pilot.recordings) yet | | | | |")
    lines.append("")
    lines.append(f"{res['hits']} hits in the table, {res['clean']} clean.")
    if res.get("clips_not_in_recordings"):
        lines.append(f"Clips in the table but in no recording: {', '.join(res['clips_not_in_recordings'])}.")
    if res.get("top_reasons"):
        lines.append("Top reasons a hit isn't clean: " + "; ".join(f"{k} ({n})" for k, n in res["top_reasons"][:6]) + ".")
    out["session"] = "\n".join(lines)

    q1 = res["q1"]
    pt = q1["pace_test"]
    lines = [head + f"Racket sounds with a second sound: {q1['all']['with_wall_sound']} of {q1['all']['hits']} hits."]
    for n, v in q1["per_recording"].items():
        lines.append(f"- Recording {n}: {v['with_wall_sound']} of {v['hits']}.")
    lines.append("")
    lines.append(f"Recording 3, pace test ({pt['groups']}):")
    for g, v in (pt.get("by_pace") or {}).items():
        lines.append(f"- {g}: gap {_stat(v['gap_ms'], 'ms')}; launch speed {_stat(v['speed_launch_mps'], 'm/s')}.")
    shr = pt["gap_shrinks_with_pace"]
    lines.append(f"- Gap shrinks from soft to medium to hard: {'-' if shr is None else ('yes' if shr else 'no')}. "
                 f"Rank correlation of pace with gap: {_n(pt['rank_correlation'], 2)} (negative = shorter when harder).")
    for n, d in q1["dip"].items():
        app = "stock Camera app" if n == 1 else "GhostCapture"
        if d.get("checked"):
            lines.append(f"- Level dip before the second sound, recording {n} ({app}): {d['with_dip']} of {d['checked']} "
                         f"wall sounds, depth {_stat(d['depth_db'], 'dB', 0)}.")
        else:
            lines.append(f"- Level dip, recording {n} ({app}): not checked ({d.get('why')}).")
    out["q1"] = "\n".join(lines) + pic("q1", "Gap between the racket sound and the second sound by pace")

    q2 = res["q2"]
    travel = [h["wall_travel_ms"] for h in q2["hits"] if h.get("wall_travel_ms") is not None]
    travel_txt = f"about {_n(stats(travel)['median'], 1)} ms" if travel else "not known"
    lines = [head + f"{q2['judged']} hits read by eye so far; {q2['within_one_frame']} agree with the sound within one frame "
             f"once the wall sound's travel to the phone ({travel_txt}) is taken off, and "
             f"{q2.get('within_one_frame_heard', 0)} without taking it off.",
             "", "| Hit | Rec | Clip | Contact frame | Wall frame from sound (heard) | Wall frame by eye (hand) | Difference |",
             "|---|---|---|---|---|---|---|"]
    for h in q2["hits"]:
        diff = "-" if h["diff_frames"] is None else f"{h['diff_frames']:+d} frames ({_n(h['diff_ms'], 1)} ms)"
        heard = "" if h.get("wall_frame_heard") is None else f" ({h['wall_frame_heard']})"
        lines.append(f"| {h['hit_id']} | {h['recording']} | {h['clip']} | {h['contact_frame'] if h['contact_frame'] is not None else '-'} "
                     f"| {h['wall_frame_sound'] if h['wall_frame_sound'] is not None else '-'}{heard} | "
                     f"{h['wall_frame_eye'] if h['wall_frame_eye'] is not None else 'to read'} | {diff} |")
    if not q2["hits"]:
        lines.append("| - | | no hit with a wall sound | | | | |")
    out["q2"] = "\n".join(lines)

    q3 = res["q3"]
    lines = [head.rstrip()] if head else []
    for spot in ("A", "B"):
        v = q3[spot]
        lines.append(f"- Spot {spot}: wall point found automatically in {v['auto']} of {v['hits']} hits "
                     f"(by hand {v['hand']}, failed {v['failed']}); ball across at the wall: "
                     f"{v['ball_px_across'] if v['ball_px_across'] is not None else 'to measure'} px (hand-checked).")
    out["q3"] = "\n".join(lines)

    q4 = res["q4"]
    lines = [head.rstrip()] if head else []
    if not q4:
        lines.append("No wall clicks yet (pilot_eye.yaml wall_px).")
    for spot, v in sorted(q4.items()):
        if "error" in v:
            lines.append(f"- Spot {spot}: not mapped ({v['error']}).")
        else:
            lines.append(f"- Spot {spot}: the cross maps to {_n(v['cross_mapped_from_forehand_m'], 3)} m from the forehand wall, "
                         f"{_n(v['cross_mapped_height_m'], 3)} m high; taped at {_n(v['cross_taped_from_forehand_m'], 3)} m and "
                         f"{_n(v['cross_taped_height_m'], 3)} m. Off by {_n(v['error_cm'], 1)} cm "
                         f"({'within' if v['within_5_cm'] else 'outside'} C2's 5 cm). From hand-clicked points.")
    out["q4"] = "\n".join(lines)

    q5 = res["q5"]
    lines = [head.rstrip()] if head else []
    for spot in ("A", "B"):
        v = q5[spot]
        extra = f" ({v['not_measured_yet']} hits say body not measured yet)" if v["not_measured_yet"] else ""
        lines.append(f"- Spot {spot}: hitting arm measured at contact in {v['arm_at_contact']} of {v['with_video']} hits "
                     f"with video ({v['hits']} hits){extra}.")
    out["q5"] = "\n".join(lines)

    q6 = res["q6"]
    ft = q6["flat_top"]
    lines = [head + f"Watch clock uncertainty per hit: {_stat(q6['sync_unc_ms'], 'ms')}."]
    for s in q6["per_recording_sync"]:
        lines.append(f"- {s.get('clip')}: rms {_n(s.get('rms_ms'), 1)} ms, worst {_n(s.get('worst_ms'), 1)} ms, "
                     f"{s.get('n_impacts')} matched sounds, drift {s.get('drift_ppm')} ppm ({s.get('label')}).")
    if ft.get("hits"):
        lines.append(f"- Flat top: {ft['hits_at_the_top']} of {ft['hits']} hits sit within 0.3% of the largest peak "
                     f"({_n(ft['largest_peak_dps'], 0)} deg/s): {'suspected' if ft['suspected'] else 'not seen'}.")
    oc, el = q6["open_closed"], q6["early_late"]
    lines.append(f"- Open against closed ({oc['groups']}): forearm roll {_sep(oc['forearm_roll_deg'], 'deg')}; "
                 f"roll rate {_sep(oc['roll_rate_dps'], 'deg/s', 0)}; wall height {_sep(oc['wall_y_m'], 'm', 2)}.")
    lines.append(f"- Early against late ({el['groups']}): hand against front foot {_sep(el['hand_vs_front_foot_m'], 'm', 3)}; "
                 f"heading change {_sep(el['heading_change_deg'], 'deg')}; forearm roll {_sep(el['forearm_roll_deg'], 'deg')}; "
                 f"contact depth {_sep(el['contact_z_m'], 'm', 2)}.")
    if q6.get("home"):
        h = q6["home"]
        roll = (h.get("open_closed_roll") or {})
        lines.append(f"- At home (Prompt 6): open against closed roll d {_n(roll.get('d'), 1)}, separate {roll.get('separate')}; "
                     + "; ".join(f"early against late {k} d {_n((v or {}).get('d'), 1)}"
                                 for k, v in (h.get("early_late") or {}).items()) + ".")
    out["q6"] = "\n".join(lines) + pic("q6", "Open against closed and early against late")

    t = res["table"]
    lines = [head + "How often the code found each quantity by itself (automatic, of all hits at that spot):", "",
             "| Quantity | Spot A | Spot B |", "|---|---|---|"]
    for q, v in t["found_automatically"].items():
        lines.append(f"| {q} | {v['A']['auto']} of {v['A']['of']} | {v['B']['auto']} of {v['B']['of']} |")
    best = t.get("early or late best separation")
    lines.append(f"| early or late contact | best: {best['column']} d {_n(best['d'], 1)} | (both spots) |" if best
                 else "| early or late contact | not measured | |")
    lines.append("")
    lines += [f"- {k}: {_n(v, 2)}" for k, v in t["errors"].items()]
    out["table"] = "\n".join(lines)
    return out


MARK = re.compile(r"(<!-- numbers:(?P<key>[a-z0-9]+) -->)(?P<body>.*?)(<!-- /numbers:(?P=key) -->)", re.S)


def fill_report(text: str, parts: dict[str, str]) -> tuple[str, list[str]]:
    """The report with each numbers block replaced; (text, keys that had no block)."""
    seen: set[str] = set()

    def sub(m: re.Match) -> str:
        key = m.group("key")
        if key not in parts:
            return m.group(0)
        seen.add(key)
        return f"{m.group(1)}\n{parts[key]}\n{m.group(4)}"

    new = MARK.sub(sub, text)
    return new, sorted(set(parts) - seen)


def plot(res: dict[str, Any], img_dir: Path, rows: list[dict[str, Any]], raw: dict[str, Any]) -> dict[str, str]:
    """Two plots: the pace test (question 1) and the watch and camera groups (question 6). MOCK ones say so."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mock = res["label"] == "MOCK"
    prefix = "pilot-mock-" if mock else "pilot-"
    tag = " (MOCK)" if mock else ""
    recs = {int(k): str(v) for k, v in ((raw.get("pilot") or {}).get("recordings") or {}).items() if v}
    by_rec = recording_rows(rows, recs)
    given = {int(k): v for k, v in ((raw.get("pilot") or {}).get("groups") or {}).items()}
    img_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    orange, cyan = "#FF8A3D", "#1BA9B5"

    g3, _ = groups_for(3, by_rec.get(3, []), given.get(3))
    if g3:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for i, g in enumerate(("soft", "medium", "hard")):
            ys = [x for x in (_gap_ms(r) for r in g3.get(g, [])) if x is not None]
            ax.scatter([i] * len(ys), ys, color=orange, alpha=0.8)
        ax.set_xticks([0, 1, 2], ["soft", "medium", "hard"])
        ax.set_ylabel("racket to second sound, ms")
        ax.set_title("Recording 3: does the gap shrink as the hit gets harder?" + tag, fontsize=10)
        fig.tight_layout()
        fig.savefig(img_dir / f"{prefix}q1-pace.png", dpi=120)
        plt.close(fig)
        out["q1"] = f"{prefix}q1-pace.png"

    g5, _ = groups_for(5, by_rec.get(5, []), given.get(5))
    g4, _ = groups_for(4, by_rec.get(4, []), given.get(4))
    panels = [(g5, ("open", "closed"), "forearm_roll_deg", "forearm roll at contact, deg"),
              (g4, ("early", "late"), "hand_vs_front_foot_m", "hand against front foot, m"),
              (g4, ("early", "late"), "heading_change_deg", "watch heading change, deg")]
    panels = [p for p in panels if p[0] and any(_col(p[0].get(k, []), p[2]) for k in p[1])]
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), squeeze=False)
        for ax, (g, names, col, lab) in zip(axes[0], panels):
            for i, (name, colour) in enumerate(zip(names, (orange, cyan))):
                ys = _col(g.get(name, []), col)
                ax.scatter([i] * len(ys), ys, color=colour, alpha=0.8)
            ax.set_xticks([0, 1], list(names))
            ax.set_ylabel(lab, fontsize=9)
        fig.suptitle("Recordings 4 and 5: do the groups separate?" + tag, fontsize=10)
        fig.tight_layout()
        fig.savefig(img_dir / f"{prefix}q6-groups.png", dpi=120)
        plt.close(fig)
        out["q6"] = f"{prefix}q6-groups.png"
    return out


def _plain(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def run_numbers(session: str, *, processed: Path = PROCESSED_SESSIONS, raw_dir: Path = RAW_SESSIONS,
                report: Path | None = None, img_dir: Path | None = None, mock: bool = False,
                clock_fn: Callable[[Path], Any] = default_frame_clock,
                audio_fn: Callable[[Path], Any] = default_audio) -> dict[str, Any]:
    """Work out the numbers, write pilot_numbers.json, and (with report) fill the report's blocks."""
    from coach.hits import read_parquet

    home = processed / REHEARSAL / "rehearsal.json"
    rehearsal = json.loads(home.read_text(encoding="utf-8")) if home.is_file() else None
    res = pilot_numbers(session, processed=processed, raw_dir=raw_dir, mock=mock, clock_fn=clock_fn,
                        audio_fn=audio_fn, rehearsal=rehearsal)
    plots: dict[str, str] = {}
    if img_dir is not None:
        plots = plot(res, img_dir, read_parquet(processed / session / "hits.parquet"), load_answers(raw_dir / session))
    res["plots"] = plots
    path = processed / session / NUMBERS_FILE
    path.write_text(json.dumps(_plain(res), indent=1) + "\n", encoding="utf-8")
    res["written"] = [str(path)]
    if report is not None:
        if res["label"] == "MOCK" and report.resolve() == REPORT.resolve():
            raise PilotError("MOCK numbers never go into docs/showcase/pilot-report.md: pass --report with another file")
        text = report.read_text(encoding="utf-8")
        new, missing = fill_report(text, blocks(res, plots))
        if missing:
            raise PilotError(f"{report} has no block for {', '.join(missing)} (<!-- numbers:KEY --> ... <!-- /numbers:KEY -->)")
        report.write_text(new, encoding="utf-8")
        res["written"].append(str(report))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m measure.pilot", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="session.yaml, one question at a time")
    a.add_argument("folder", help="the session folder, data/raw/sessions/<date>-<name>")
    a.add_argument("--next", action="store_true", help="print the next unanswered question and stop")
    a.add_argument("--answer", help="answer the next question, then print the one after")
    a.add_argument("--redo", nargs="+", metavar="KEY", help="ask these again (keys as in the questions, e.g. phone.height_m)")
    a.add_argument("--all", action="store_true", help="go through every question, showing the current answers")
    a.add_argument("--list", action="store_true", help="list every question and its key")
    n = sub.add_parser("numbers", help="every measured number for the pilot report")
    n.add_argument("session", help="folder name in data/processed/sessions, e.g. 2026-12-03-pilot")
    n.add_argument("--report", type=Path, help="fill the numbers blocks of this report (e.g. ../docs/showcase/pilot-report.md)")
    n.add_argument("--img", type=Path, default=None, help=f"write the plots here (e.g. {IMG_DIR})")
    n.add_argument("--mock", action="store_true", help="label everything MOCK (made-up input)")
    n.add_argument("--processed", type=Path, default=PROCESSED_SESSIONS)
    n.add_argument("--raw", type=Path, default=RAW_SESSIONS)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "ask":
            if args.list:
                for i, q in enumerate(QUESTIONS):
                    print(f"{i + 1:2d}. {q.key}: {q.ask}")
                return 0
            if args.next or args.answer is not None:
                text, code = ask_one(args.folder, args.answer, args.redo)
                print(text)
                return code
            try:
                ask(args.folder, redo=args.redo, all_questions=args.all)
            except EOFError:  # run from a chat or a script: no terminal to type into, nothing was changed
                print("measure.pilot: no answer could be read (no terminal). In a chat use --next, then --answer VALUE "
                      "(add --redo KEY to ask one again)", file=sys.stderr)
                return 2
            return 0
        res = run_numbers(args.session, processed=args.processed, raw_dir=args.raw, report=args.report,
                          img_dir=args.img, mock=args.mock)
    except PilotError as exc:
        print(f"measure.pilot: {exc}", file=sys.stderr)
        return 2
    print(f"{res['label']}: {res['hits']} hits, {res['clean']} clean. Wrote " + ", ".join(res["written"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
