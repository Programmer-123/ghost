"""Fail when a number in README.md or docs/showcase/submission/ can't be traced to results.json (Prompt 13, A4).

From the repo root (or anywhere: the paths are the repo's), with the Python environment active:

    python scripts/check_numbers.py                    # README.md, plus docs/showcase/submission/ when present
    python scripts/check_numbers.py FILE...            # these files instead
    python scripts/check_numbers.py --explain FILE     # also say what every number matched

Every number shown in the README, the submission texts or the video comes from docs/showcase/results.json, and
only scripts write that file (CLAUDE.md). This script finds the numbers in the prose and fails on any that is
neither in results.json nor a fixed fact in the allow-list (scripts/number_allowlist.txt). It reads; it never
writes.

Each failure names the file, the line and the number, and says why it failed, for example:

    README.md:23: "1.17 m": no number in results.json rounds to 1.17 in m

What is checked: the prose. These are blanked out first, so their digits are never read:
- fenced code blocks (``` or ~~~), inline code spans, HTML comments and HTML tags;
- link targets ("[text](target)" keeps only the text), reference link lines ("[x]: url"), bare URLs and
  localhost:port addresses;
- the generated results table, the text between <!-- results-table:start --> and <!-- results-table:end -->.
  scripts/results_table.py --check compares that table with results.json, so it is checked there, not here.

What is not a quantity, and is skipped:
- dates: ISO dates, "10 Dec 2026", "Dec 10", "December 2026", and a bare year from 1900 to 2100 written with no
  unit, no count word and no decimals; clock times ("20:00"); ids and hashes (C1, T01, IMG_2115, REF-1,
  7178110a0b06, Qwen3.5-2B, a user name like 5quiwyrm);
- version numbers: anything like 16.4.6, and a number right after a product name (Node.js 22, Python 3.11 or
  3.12, React 19, watchOS 10, iPhone 15);
- numbering and references: heading numbers ("## 2. Install"), ordered-list markers ("1. "), "#38", and a
  number right after Prompt, Step, Section, Phase, Part, Figure, Table, Gate, Rule, Item, Option, Chapter, Round,
  Level, Claim, PR, Issue, Line, Row, Column, Page, Slide, Week, Day, HTTP, status, port or version (the plural,
  "Prompts 10, 11 and 12", covers the whole list), unless a unit follows it ("the out line 4.57 m" is a length);
- "3D", "2D", and spelled-out numbers without a unit ("one fix").
Number finding is the coach's own number checker's (services/coach/numbers.py numbers_in): units, count words,
ranges ("5-18 cm" gives 5 cm and 18 cm), signs and spelled-out numbers next to a unit ("twelve degrees").

How a number in the text matches a number in results.json:
1. Every number in results.json counts, at any depth: plain values (not true/false), list items, and the
   numbers written inside its text values (a writer's "result" sentence, "rms 1.23 ms over 10 matched events").
   Keys are not numbers.
2. Precision: the text's number is the result rounded to the digits shown. "1.2" matches 1.23 and 1.15; "1.25"
   does not match 1.23. A whole number ending in zeros may be rounded at its last non-zero digit when two
   significant figures remain ("150" for 152), as in the coach's checker.
3. Unit: the same unit, never converted. A result's unit is its key's unit part (_m, _cm, _mm, _ms, _s, _mps,
   _kmh, _deg, _dps, _pct, _hz, _fps, _min, _seconds, _minutes, _ppm; anywhere in the key, so sync_rms_ms_bench is
   in ms), else the "unit" beside it in the same object (c1.error's "unit": "cm"; a whole number there may also
   be a count, like its "trials"), else none. A number in a text value has the unit written with it. A number
   written with no unit (a count, "8 of 16", or a bare number) matches only a result with no unit: a measurement
   is quoted with its unit.
4. Percent against fraction: "66%" matches a result in % (a _pct key) at 66, or a result with no unit between 0
   and 1 at 0.66 ("2.7%" matches p_value_at_bar 0.0271). A bare 0.66 matches a % result at 66 the same way.
5. "1 in 4" is a ratio: it matches a result with no unit that agrees with 1/4 to two significant figures (chance
   0.25; "1 in 37" for 0.0271).
6. Sign: a number written with a sign ("-13.5") needs a result with that sign. One written without a sign
   matches either, since prose says "to the left" rather than "-".
7. The allow-list: a fixed fact that is not a result (240 fps, 48 kHz, Series 4, the court sizes from
   services/physics/ball.py) passes when its value (same precision rule), its unit and, when the entry names one,
   a word within three words of it all agree. Every entry needs a reason; an entry without one stops the check.

Exit 0 when every number is traced, 1 when any is not, 2 when an input can't be read or the allow-list is wrong.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import json
import math
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from coach.numbers import Found, canonical_unit, numbers_in  # noqa: E402

RESULTS = ROOT / "docs" / "showcase" / "results.json"
ALLOW = ROOT / "scripts" / "number_allowlist.txt"
README = ROOT / "README.md"
SUBMISSION = ROOT / "docs" / "showcase" / "submission"
PHYSICS = {"physics.ball": ROOT / "services" / "physics" / "ball.py"}
TABLE_START = "<!-- results-table:start -->"  # scripts/results_table.py's markers
TABLE_END = "<!-- results-table:end -->"
TEXT_SUFFIXES = (".md", ".txt")
NEAR_WORDS = 3

# A result key's unit part (anywhere in the key, the last one wins) -> the unit as numbers_in names it.
KEY_UNITS = {"m": "m", "cm": "cm", "mm": "mm", "ms": "ms", "s": "s", "sec": "s", "seconds": "s", "mps": "m/s",
             "kmh": "km/h", "deg": "deg", "dps": "deg/s", "pct": "%", "percent": "%", "hz": "hz", "fps": "fps",
             "min": "min", "minutes": "min", "ppm": "ppm"}
# Units numbers_in doesn't know, read right after a number it found with none.
EXTRA_UNIT = re.compile(r"\s*(kHz|MHz|GB|MB|KB|kB|px|ppm|h|hours?|hrs?)(?![A-Za-z])")
UNIT_NAMES = {"khz", "mhz", "gb", "mb", "kb", "px", "ppm", "h"}
UNIT_SPELLINGS = {"hour": "h", "hours": "h", "hr": "h", "hrs": "h"}

# ---- what is not a quantity ------------------------------------------------------------------------------

FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
LINK_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*\S+")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
LINK = re.compile(r"(!?\[)([^\]]*)(\]\([^)]*\))")
URL = re.compile(r"<https?://[^>]*>|\bhttps?://\S+|\bwww\.\S+")
LOCALHOST = re.compile(r"\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0)(?::\d+)?(?:/\S*)?")
TAG = re.compile(r"</?[A-Za-z][^>]*>")
FOOTNOTE = re.compile(r"\[\^\d+\]")
HEADING_NUMBER = re.compile(r"^(\s{0,3}#{1,6}\s+)(\d+(?:\.\d+)*[.)]?)(?=\s)")
LIST_NUMBER = re.compile(r"^(\s*)(\d+[.)])(?=\s)")
VERSION = re.compile(r"(?<![\w.])v?\d+(?:\.\d+){2,}(?!\w)(?!\.\d)")
PRODUCTS = (r"Node\.js|Node|Next\.js|React|Python|TypeScript|JavaScript|Tailwind(?:\s+CSS)?|watchOS|iOS|iPadOS|"
            r"macOS|Windows|Ubuntu|Debian|Xcode|Swift|MediaPipe|OpenCV|NumPy|FastAPI|Three\.js|three\.js|"
            r"Playwright|Chromium|Chrome|Safari|Firefox|Edge|ESLint|npm|pip|Qwen|GPT|Opus|Sonnet|Haiku|iPhone|"
            r"iPad|Pixel|Android|Unicode|HTML|CSS|ES|ECMAScript|PostgreSQL|Postgres|SQLite|Docker")
VERSION_LIST = r"v?\d+(?:\.\d+)*(?:\s*(?:,|or|and|to|/|-|–)\s*v?\d+(?:\.\d+)*)*"
PRODUCT_VERSION = re.compile(rf"(?<![\w.])(?:{PRODUCTS})\s+(?P<n>{VERSION_LIST})(?!\w)(?!\.\d)")
ISSUE = re.compile(r"(?<![\w&])#\d+\b")
REF_ONE = re.compile(r"\b(?:prompt|step|section|phase|part|figure|fig\.|table|gate|rule|item|option|chapter|"
                     r"appendix|round|level|claim|pr|issue|line|row|column|page|slide|week|day|http|status|port|"
                     r"version)\s+(?P<n>\d+[a-z]?)(?!\w)(?!\.\d)", re.IGNORECASE)
REF_MANY = re.compile(r"\b(?:prompts|steps|sections|phases|parts|figures|tables|gates|rules|items|options|chapters|"
                      r"rounds|levels|claims|prs|issues|lines|rows|columns|pages|slides|weeks|days|ports|versions)"
                      r"\s+(?P<n>\d+(?:\s*(?:,|and|or|to|-|–|&)\s*\d+)*)(?!\w)(?!\.\d)", re.IGNORECASE)
MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|"
         r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
DAY = r"\d{1,2}(?:st|nd|rd|th)?"
DATES = [re.compile(rf"\b{DAY}\s+{MONTH}\b\.?(?:,?\s+\d{{4}}\b)?"),
         re.compile(rf"\b{MONTH}\.?\s+{DAY}\b(?:,?\s+\d{{4}}\b)?"),
         re.compile(rf"\b{MONTH}\.?\s+\d{{4}}\b")]
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
TIME = re.compile(r"(?<![\w:.])\d{1,2}:\d{2}(?::\d{2})?(?!\d)")  # also "15:00:" at the start of a list item
GLUED = re.compile(r"(?<![\w.])\d+[A-Za-z][\w-]*")  # 5quiwyrm: digits glued to letters that are not a unit
RATIO = re.compile(r"(?<![\w.\-])(?<!\d,)(?P<a>\d+)\s+in\s+(?P<b>\d+)(?![\w])(?![.,]\d)")


class CheckError(Exception):
    """An input can't be read, or the allow-list is wrong."""


@dataclass(frozen=True)
class Value:
    """A number in results.json."""

    value: float
    units: frozenset[str | None]
    path: str


@dataclass(frozen=True)
class Allowed:
    value: float
    unit: str | None
    near: str | None
    reason: str
    line: int


@dataclass(frozen=True)
class Seen:
    """One number in the text and what became of it."""

    file: str
    line: int
    number: str
    ok: bool
    why: str  # where it matched, or why it failed
    col: int = 0


# ---- results.json ---------------------------------------------------------------------------------------

def key_unit(key: str) -> str | None:
    """The unit part of a result key, anywhere in it: sync_rms_ms_bench -> ms, speed_launch_mps -> m/s."""
    for part in reversed(key.lower().split("_")):
        if part in KEY_UNITS:
            return KEY_UNITS[part]
    return None


def index_results(data: Any) -> list[Value]:
    """Every number in results.json with its possible units and its path."""
    out: list[Value] = []

    def walk(node: Any, path: str, unit: str | None, beside: str | None) -> None:
        if node is None or isinstance(node, bool):
            return
        if isinstance(node, (int, float)):
            if math.isfinite(node):
                # A whole number beside a "unit" may be a count (c1.error's "trials"); one with decimals never is.
                if unit:
                    units: set[str | None] = {unit}
                elif beside and node != int(node):
                    units = {beside}
                else:
                    units = {None, beside} if beside else {None}
                out.append(Value(float(node), frozenset(units), path))
        elif isinstance(node, str):
            for f in numbers_in(node):
                out.append(Value(-f.value if f.sign < 0 else f.value, frozenset({f.unit}), f"{path} (in its text)"))
        elif isinstance(node, dict):
            here = canonical_unit(node["unit"]) if isinstance(node.get("unit"), str) else None
            for k, v in node.items():
                walk(v, f"{path}.{k}" if path else str(k), key_unit(str(k)), here)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]", unit, beside)

    walk(data, "", None, None)
    return out


def load_results(path: Path = RESULTS) -> list[Value]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckError(f"can't read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckError(f"{path} is not a JSON object")
    return index_results(data)


# ---- the allow-list -------------------------------------------------------------------------------------

def physics_constant(ref: str, physics: dict[str, Path] = PHYSICS) -> float:
    """physics.ball:COURT_LENGTH_M -> 9.75, read from the source file without importing it."""
    module, _, name = ref.partition(":")
    path = physics.get(module)
    if path is None or not name:
        raise CheckError(f"unknown constant {ref!r}: use one of {', '.join(f'{m}:NAME' for m in physics)}")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = ast.literal_eval(node.value)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
    raise CheckError(f"{path} has no number constant {name}")


def text_unit(unit: str) -> str | None:
    unit = unit.strip()
    if unit.lower() in ("count", ""):
        return None
    if unit.lower() in UNIT_NAMES:
        return unit.lower()
    return canonical_unit(unit)


def load_allow(path: Path = ALLOW, physics: dict[str, Path] = PHYSICS) -> list[Allowed]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CheckError(f"can't read the allow-list {path}: {exc}") from exc
    out = []
    for n, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 4:
            raise CheckError(f"{path.name}:{n}: expected 'number | unit | near word | reason', got {line!r}")
        number, unit, near, reason = parts
        if len(reason.split()) < 3:
            raise CheckError(f"{path.name}:{n}: every entry needs a reason (a few words on why it is not a result)")
        value = float(number) if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", number) else physics_constant(number, physics)
        if " " in near:
            raise CheckError(f"{path.name}:{n}: the near word must be one word, not {near!r}")
        out.append(Allowed(value, text_unit(unit), near.lower() or None, reason, n))
    return out


# ---- the text -------------------------------------------------------------------------------------------

def _blank(m: re.Match[str], group: int | str = 0) -> str:
    s, e = m.span(group)
    whole = m.group(0)
    return whole[: s - m.start()] + " " * (e - s) + whole[e - m.start():]


def _glued_id(m: re.Match[str]) -> str:
    """Blank a word that starts with digits unless numbers_in reads it whole as a number and its unit ("18cm",
    "2nd"); "5quiwyrm" (a user name) and "3D" are not quantities."""
    word = m.group(0)
    found = numbers_in(word)
    keep = bool(found) and found[0].start == 0 and found[0].end == len(word) and (found[0].unit or found[0].count)
    return word if keep else " " * len(word)


def _reference(m: re.Match[str]) -> str:
    """Blank a version or reference number, unless a unit follows it: "the out line 4.57 m" is a length."""
    last = numbers_in(m.string[m.start("n"):m.end("n") + 12])
    if last and last[-1].start < m.end("n") - m.start("n") and last[-1].unit:
        return m.group(0)
    return _blank(m, "n")


def blank_line(line: str) -> str:
    """The line with everything that isn't a quantity blanked to spaces (same length, so columns still match)."""
    line = CODE_SPAN.sub(lambda m: " " * len(m.group(0)), line)
    line = LINK.sub(lambda m: m.group(1) + m.group(2) + " " * len(m.group(3)), line)
    for rx in (URL, LOCALHOST, TAG, FOOTNOTE, ISO_DATE, VERSION, ISSUE, TIME, *DATES):
        line = rx.sub(lambda m: " " * len(m.group(0)), line)
    line = GLUED.sub(_glued_id, line)
    line = HEADING_NUMBER.sub(lambda m: _blank(m, 2), line)
    line = LIST_NUMBER.sub(lambda m: _blank(m, 2), line)
    for rx in (PRODUCT_VERSION, REF_ONE, REF_MANY):
        line = rx.sub(_reference, line)
    return line


def prose_lines(text: str) -> Iterator[tuple[int, str, str]]:
    """(line number, the line, the line with code, comments, links and the generated table blanked)."""
    fence: str | None = None
    in_comment = in_table = False
    for n, line in enumerate(text.splitlines(), 1):
        if in_table:
            if TABLE_END in line:
                in_table = False
            continue
        if TABLE_START in line:
            in_table = TABLE_END not in line.split(TABLE_START, 1)[1]
            continue
        m = FENCE.match(line)
        if fence is not None:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
                fence = None
            continue
        if m:
            fence = m.group(1)
            continue
        if LINK_DEF.match(line):
            continue
        out, i = [], 0
        while i < len(line):  # HTML comments, which can run over several lines
            if in_comment:
                j = line.find("-->", i)
                if j < 0:
                    out.append(" " * (len(line) - i))
                    i = len(line)
                else:
                    out.append(" " * (j + 3 - i))
                    i, in_comment = j + 3, False
            else:
                j = line.find("<!--", i)
                if j < 0:
                    out.append(line[i:])
                    i = len(line)
                else:
                    out.append(line[i:j])
                    i, in_comment = j, True
        yield n, line, blank_line("".join(out))


def _near_words(line: str, start: int, end: int, k: int = NEAR_WORDS) -> set[str]:
    before = re.findall(r"[A-Za-z][\w'-]*", line[:start])[-k:]
    after = re.findall(r"[A-Za-z][\w'-]*", line[end:])[:k]
    return {w.lower() for w in before + after}


def _is_year(f: Found) -> bool:
    return (f.unit is None and not f.count and f.sign == 0 and re.fullmatch(r"\d{4}", f.text or "") is not None
            and 1900 <= f.value <= 2100)


def _fits(text_value: float, tol: float, x: float) -> bool:
    return abs(abs(x) - text_value) <= tol


def _sign_ok(sign: int, x: float) -> bool:
    return sign == 0 or x == 0 or (x > 0) == (sign > 0)


def match(f: Found, unit: str | None, values: list[Value]) -> Value | None:
    """The first result this number can be (rules 2 to 4 and 6 in the module docstring), or None."""
    for v in values:
        if not _sign_ok(f.sign, v.value):
            continue
        if unit == "%":
            if "%" in v.units and _fits(f.value, f.tol, v.value):
                return v
            if None in v.units and abs(v.value) <= 1 and _fits(f.value, f.tol, v.value * 100):
                return v
        elif unit is None:
            if None in v.units and _fits(f.value, f.tol, v.value):
                return v
            if "%" in v.units and f.value <= 1 and _fits(f.value, f.tol, v.value / 100):
                return v
        elif unit in v.units and _fits(f.value, f.tol, v.value):
            return v
    return None


def _two_figures(x: float) -> float:
    return float(f"{x:.2g}")


def match_ratio(a: int, b: int, values: list[Value]) -> Value | None:
    """'a in b' against a result with no unit that agrees with a/b to two significant figures (rule 5)."""
    if b == 0:
        return None
    want = _two_figures(a / b)
    return next((v for v in values if None in v.units and 0 < v.value <= 1 and _two_figures(v.value) == want), None)


def allowed(f: Found, unit: str | None, line: str, allow: list[Allowed]) -> Allowed | None:
    near = _near_words(line, f.start, f.end)
    for a in allow:
        if a.unit == unit and _fits(f.value, f.tol, a.value) and (a.near is None or a.near in near):
            return a
    return None


def why_not(f: Found, unit: str | None, values: list[Value]) -> str:
    if unit == "%":
        shown = f"{f.text}%"
    else:
        shown = f"{f.text} in {unit}" if unit else f"{f.text} with no unit"
    if unit == "%":
        reason = f"no % result rounds to {f.text} and no fraction rounds to {f.text}%"
    else:
        reason = f"no number in results.json rounds to {shown}"
    same = [v for v in values if abs(abs(v.value) - f.value) < f.tol - 2e-9]  # the same number, not a rounding
    if same:
        units = sorted({u or "no unit" for v in same for u in v.units})
        reason += f" (results.json has it only as {', '.join(units)}, at {same[0].path})"
    return reason


def check_text(text: str, name: str, values: list[Value], allow: list[Allowed]) -> list[Seen]:
    """Every number in the prose of one file, each traced or not."""
    seen: list[Seen] = []
    for n, line, masked in prose_lines(text):
        for m in list(RATIO.finditer(masked)):
            rest = numbers_in(masked[m.start("b"):])
            if rest and rest[0].unit is not None:
                continue  # "20 in 30 minutes" is not a ratio
            a, b = int(m.group("a")), int(m.group("b"))
            hit = match_ratio(a, b, values)
            written = line[m.start():m.end()]
            seen.append(Seen(name, n, written, hit is not None,
                             f"ratio {a}/{b} matches {hit.path}" if hit else
                             f"no result with no unit agrees with {a}/{b} to two significant figures", m.start()))
            masked = masked[:m.start()] + " " * (m.end() - m.start()) + masked[m.end():]
        for f in numbers_in(masked):
            if _is_year(f):
                continue
            unit = f.unit
            if unit is None and not f.count:
                extra = EXTRA_UNIT.match(masked, f.end)
                if extra:
                    unit = UNIT_SPELLINGS.get(extra.group(1).lower(), extra.group(1).lower())
                    f = dataclasses.replace(f, end=extra.end())
            written = " ".join(line[f.start:f.end].split()) or f.text
            a = allowed(f, unit, line, allow)
            if a is not None:
                seen.append(Seen(name, n, written, True, f"allow-list line {a.line}: {a.reason}", f.start))
                continue
            hit = match(f, unit, values)
            seen.append(Seen(name, n, written, hit is not None,
                             f"matches {hit.path}" if hit else why_not(f, unit, values), f.start))
    return sorted(seen, key=lambda s: (s.line, s.col))


def default_files(readme: Path = README, submission: Path = SUBMISSION) -> list[Path]:
    files = [readme]
    if submission.is_dir():
        files += sorted(p for p in submission.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES)
    return files


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail when a number in the README or the submission texts is not in "
                                             "results.json.")
    ap.add_argument("files", nargs="*", type=Path, help="files to check (default: README.md and "
                                                        "docs/showcase/submission/)")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--allow", type=Path, default=ALLOW)
    ap.add_argument("--explain", action="store_true", help="print every number and what it matched")
    args = ap.parse_args(argv)
    files = args.files or default_files()
    try:
        values = load_results(args.results)
        allow = load_allow(args.allow)
        texts = []
        for p in files:
            try:
                texts.append((_shown(p), p.read_text(encoding="utf-8")))
            except OSError as exc:
                raise CheckError(f"can't read {p}: {exc}") from exc
    except CheckError as exc:
        print(f"Not checked: {exc}", file=sys.stderr)
        return 2
    seen = [s for name, text in texts for s in check_text(text, name, values, allow)]
    bad = [s for s in seen if not s.ok]
    for s in seen if args.explain else bad:
        print(f"{s.file}:{s.line}: \"{s.number}\": {'ok, ' if s.ok else ''}{s.why}")
    tables = [name for name, text in texts if TABLE_START in text]
    traced = len(seen) - len(bad)
    print(f"{len(seen)} numbers in {len(texts)} file{'s' * (len(texts) != 1)}: {traced} traced to results.json or "
          f"the allow-list, {len(bad)} not.")
    if tables:
        print(f"The results table in {', '.join(tables)} is checked by: python scripts/results_table.py --check")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
