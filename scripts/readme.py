"""Write README.md from docs/showcase/README.template.md and docs/showcase/results.json.

From services/, with the Python environment active (the script needs nothing beyond Python itself):

    python ../scripts/readme.py            # write README.md
    python ../scripts/readme.py --check    # write nothing; fail when README.md is not what this would write

Why: every number shown in the README comes from docs/showcase/results.json, and only scripts write that file
(CLAUDE.md). So nobody types a result into README.md. The words live in the template, each result is a placeholder
in it, and this script fills the placeholders in. Run it again whenever a script has written a new result, and
whenever the template changes. It reads results.json and never writes it.

The template is the README's own text. Edit it like any Markdown file. It has three special things:

- A notes block at the very top, an HTML comment that starts "<!-- TEMPLATE NOTES". It is left out of README.md.
- Placeholders for results. "c1" here can be any key in results.json, with dots for a nested one
  (c3.virtual_watch):

      {{result c1}}

- Nothing else may hold two curly brackets together. If something does, the script stops and names the line, so
  a mistyped placeholder never reaches README.md.

What a placeholder becomes, one line of Markdown that is safe inside a table cell:

- "not measured yet", and no number, when the key is missing, when it holds no "result" text, or when its
  "result" starts with "not measured yet". A writer's progress note after those words ("3 of 20 turns so far") is
  left out, because it is not a result. The evidence page reads "not measured yet" the same way
  (app/ghost/evidence/results.ts).
- "not measured yet" and a note that says the entry is MOCK, and no number, when the entry is MOCK. An entry is
  MOCK when the file or the entry says "mock": true, when its "label" holds the word MOCK, or when its "result"
  starts with MOCK. A dry run ("dry_run": true, or a result that starts with DRY RUN) is treated the same way.
  Made-up data is never shown as a result.
- Otherwise the writer's own result line, as written, followed by its key in code font: (`c1.result`). The line
  is put on one line, and the characters that mean something in Markdown are made harmless. No number in it is
  changed, rounded or left out.

For C1, C5 and C6 a few more figures follow the result line, each from its own key and each followed by that key.
They are the ones the evidence page picks out (app/ghost/evidence/c1-section.tsx and cards.ts), under the same
key names. A figure is left out when its value is not in the file.

- c1: miss shrank (c1.miss_shrank.right, .of, .bar), the prediction error against the naive guess's
  (c1.error.agent_mae_paired, .naive_mae_paired, .paired_trials, in c1.error.unit, and whether it is claimed),
  and the play-normally trials (c1.play_normally.declined, .of).
- c5: the turns counted (c5.turns), the check by hand (c5.blind_check.wrong, .checked, .sentences), how often the
  number checker sent back a first draft (c5.first_draft.catch_rate, as a percent the way the evidence page
  writes it) and the declines (c5.declines.declined_when_nothing_backed, .nothing_backed).
- c6: "target met" or "target missed" from c6.met, because its result line gives the count and no verdict.

Every number written here is a value from results.json, or a number inside one of its result lines, so the number
check (scripts/check_numbers.py) can trace each one. The targets in the template are fixed facts, not results:
they are in that check's allow-list (scripts/number_allowlist.txt).

--check compares README.md with what the script would write and changes nothing. It fails after a hand edit to
README.md, after a change to the template, and after a script has written a new result, until README.md is
written again. scripts/submission_check.sh runs it.

Exit 0 when README.md was written (or the check passed), 1 when --check found a difference, 2 when the template
or results.json can't be read or the template has a placeholder the script can't fill.
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "showcase" / "results.json"
TEMPLATE = ROOT / "docs" / "showcase" / "README.template.md"
README = ROOT / "README.md"

NOT_YET = "not measured yet"
HEADER = ("<!-- Written by scripts/readme.py from docs/showcase/README.template.md and docs/showcase/results.json. "
          "Don't edit this file: edit the template, then run the script. -->\n")
NOTES = re.compile(r"\A\s*<!--\s*TEMPLATE NOTES.*?-->[ \t]*\n?", re.DOTALL)
PLACEHOLDER = re.compile(r"\{\{\s*result\s+([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)\s*\}\}")
MOCK_WORD = re.compile(r"\bMOCK\b", re.IGNORECASE)
VERDICT = re.compile(r"(met|missed)\b", re.IGNORECASE)
DIFF_LINES = 40  # how much of the difference --check prints


class ReadmeError(Exception):
    """The template or results.json can't be read, or the template has a placeholder the script can't fill."""


@dataclass(frozen=True)
class Part:
    """One piece of a result as the README shows it: the words, then the results.json key or keys they came from."""

    text: str
    keys: str


# ---- small readers -----------------------------------------------------------------------------------

def is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def shown(x: float) -> str:
    """A number exactly as results.json holds it. Nothing is rounded here."""
    return str(x) if isinstance(x, int) else repr(float(x))


def percent(share: float) -> str:
    """A share between 0 and 1 as a percent, the way the evidence page writes it (results.ts, percent): a whole
    percent, or one decimal below 10%."""
    p = share * 100
    if p != 0 and abs(p) < 10:
        return f"{p:.1f}".rstrip("0").rstrip(".") + "%"
    return f"{math.floor(p + 0.5)}%"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def clean(text: str) -> str:
    """A text from results.json put on one line and made safe for Markdown, in a table cell or in a sentence. The
    words and the numbers stay the writer's own."""
    text = " ".join(text.split()).replace("\\", "\\\\")
    for ch in "*_~[]|":
        text = text.replace(ch, "\\" + ch)
    # A backtick would pair up with the code font of the key that follows, so it is shown as a plain quote mark.
    return text.replace("&", "&amp;").replace("<", "&lt;").replace("`", "'")


def is_mock(node: Any) -> bool:
    """True when an object says it is MOCK: "mock": true, a "label" that holds the word MOCK, or a "result" that
    starts with MOCK."""
    if not isinstance(node, dict):
        return False
    label, result = node.get("label"), node.get("result")
    return (node.get("mock") is True
            or (isinstance(label, str) and MOCK_WORD.search(label) is not None)
            or (isinstance(result, str) and result.strip().upper().startswith("MOCK")))


def is_dry_run(node: Any) -> bool:
    """True when an object says it is a dry run: "dry_run": true, or a "result" that starts with DRY RUN."""
    if not isinstance(node, dict):
        return False
    result = node.get("result")
    return node.get("dry_run") is True or (isinstance(result, str) and result.strip().upper().startswith("DRY RUN"))


def part_of(entry: dict[str, Any], name: str) -> dict[str, Any]:
    """An object inside an entry ("miss_shrank"), or {} when it is missing, MOCK or a dry run."""
    node = entry.get(name)
    return node if isinstance(node, dict) and not is_mock(node) and not is_dry_run(node) else {}


# ---- the extra figures, one reader per writer -----------------------------------------------------------

def c1_figures(key: str, entry: dict[str, Any]) -> list[Part]:
    """scripts/trial_report.py: what CLAIMS.md reports beside "named the injected fault", never instead of it."""
    out: list[Part] = []
    shrank = part_of(entry, "miss_shrank")
    if is_int(shrank.get("right")) and is_int(shrank.get("of")) and shrank["of"] > 0:
        text, keys = f"miss shrank in {shrank['right']} of {shrank['of']} fault trials", f"{key}.miss_shrank.right, .of"
        if is_int(shrank.get("bar")):
            text, keys = f"{text}, bar {shrank['bar']}", f"{keys}, .bar"
        out.append(Part(text, keys))
    err = part_of(entry, "error")
    agent, naive = err.get("agent_mae_paired"), err.get("naive_mae_paired")
    if is_num(agent) and is_num(naive):
        unit = f" {clean(err['unit'])}" if isinstance(err.get("unit"), str) and err["unit"].strip() else ""
        text = f"prediction error {shown(agent)}{unit} against the naive guess's {shown(naive)}{unit}"
        keys = f"{key}.error.agent_mae_paired, .naive_mae_paired"
        if is_int(err.get("paired_trials")):
            text, keys = f"{text} over {plural(err['paired_trials'], 'trial')}", f"{keys}, .paired_trials"
        if isinstance(err.get("claimed"), bool):
            text, keys = f"{text}, {'claimed' if err['claimed'] else 'not claimed'}", f"{keys}, .claimed"
        out.append(Part(text, keys))
    normal = part_of(entry, "play_normally")
    if is_int(normal.get("declined")) and is_int(normal.get("of")) and normal["of"] > 0:
        out.append(Part(f"offered no fix in {normal['declined']} of {normal['of']} play-normally trials",
                        f"{key}.play_normally.declined, .of"))
    return out


def c5_figures(key: str, entry: dict[str, Any]) -> list[Part]:
    """scripts/agent_eval.py: the turns, the check by hand, the first-draft catch rate and the declines."""
    out: list[Part] = []
    if is_int(entry.get("turns")):
        out.append(Part(f"{plural(entry['turns'], 'turn')} counted", f"{key}.turns"))
    blind = part_of(entry, "blind_check")
    wrong, checked, sentences = blind.get("wrong"), blind.get("checked"), blind.get("sentences")
    if is_int(wrong) and is_int(checked) and is_int(sentences):
        out.append(Part(f"{plural(wrong, 'wrong number')} found in {checked} of {sentences} sentences checked by hand",
                        f"{key}.blind_check.wrong, .checked, .sentences"))
    rate = part_of(entry, "first_draft").get("catch_rate")
    if is_num(rate) and 0 <= rate <= 1:
        out.append(Part(f"the number checker sent back {percent(rate)} of first drafts",
                        f"{key}.first_draft.catch_rate"))
    declines = part_of(entry, "declines")
    backed, declined = declines.get("nothing_backed"), declines.get("declined_when_nothing_backed")
    if is_int(backed) and backed > 0 and is_int(declined):
        out.append(Part(f"offered no fix in {declined} of {backed} turns where no change was backed",
                        f"{key}.declines.declined_when_nothing_backed, .nothing_backed"))
    return out


def c6_figures(key: str, entry: dict[str, Any]) -> list[Part]:
    """scripts/reliability_count.py: its result line gives the count, and "met" says whether that is the target."""
    met = entry.get("met")
    if isinstance(met, bool) and not VERDICT.match(str(entry.get("result", "")).strip()):
        return [Part("target met" if met else "target missed", f"{key}.met")]
    return []


FIGURES: dict[str, Callable[[str, dict[str, Any]], list[Part]]] = {"c1": c1_figures, "c5": c5_figures,
                                                                   "c6": c6_figures}


# ---- one result ---------------------------------------------------------------------------------------

def held_back(results: dict[str, Any], key: str) -> str | None:
    """None when the key's result may be shown. Otherwise why not: "" when nothing is measured, or the words that
    say its entry is MOCK or a dry run."""
    mock, dry, node = is_mock(results), False, results
    for part in key.split("."):
        node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            return ""  # no entry: nothing measured, and nothing held back
        mock, dry = mock or is_mock(node), dry or is_dry_run(node)
    if mock:
        return f"`{key}` in results.json is MOCK, and MOCK is never shown as a result"
    if dry:
        return f"`{key}` in results.json is a dry run, which is not a result"
    result = node.get("result")
    if not isinstance(result, str) or not result.strip() or result.strip().lower().startswith(NOT_YET):
        return ""
    return None


def result_parts(results: dict[str, Any], key: str) -> list[Part]:
    """The result line of a key that may be shown, then its extra figures. Empty when it is held back."""
    if held_back(results, key) is not None:
        return []
    entry: Any = results
    for part in key.split("."):
        entry = entry[part]
    line = clean(entry["result"])
    if line.endswith(".") and not line.endswith(".."):
        line = line[:-1]  # the key follows in brackets, and the template ends the sentence
    return [Part(line, f"{key}.result"), *FIGURES.get(key, lambda _key, _entry: [])(key, entry)]


def result_text(results: dict[str, Any], key: str) -> str:
    """What README.md shows for one key: one line of Markdown, safe inside a table cell."""
    why = held_back(results, key)
    if why is not None:
        return f"{NOT_YET} ({why})" if why else NOT_YET
    return "<br>".join(f"{p.text} (`{p.keys}`)" for p in result_parts(results, key))


# ---- the whole file -----------------------------------------------------------------------------------

def read_template(path: Path = TEMPLATE) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReadmeError(f"can't read the template {path}: {exc}") from exc


def read_results(path: Path = RESULTS) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReadmeError(f"can't read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReadmeError(f"{path} is not a JSON object")
    return data


def build(template: str, results: dict[str, Any]) -> str:
    """README.md's text: the template without its notes block, with every placeholder filled in."""
    notes = NOTES.match(template)
    first_line = template[:notes.end()].count("\n") + 1 if notes else 1
    body = template[notes.end():] if notes else template
    for n, line in enumerate(body.splitlines(), first_line):
        if "{{" in PLACEHOLDER.sub("", line) or "}}" in PLACEHOLDER.sub("", line):
            raise ReadmeError(f"line {n} of the template has curly brackets that are not a placeholder like "
                              f"{{{{result c1}}}}: {line.strip()[:120]}")
    body = PLACEHOLDER.sub(lambda m: result_text(results, m.group(1)), body)
    return HEADER + body.strip("\n") + "\n"


def placeholders(template: str) -> list[str]:
    """The keys the template asks for, in order."""
    notes = NOTES.match(template)
    return PLACEHOLDER.findall(template[notes.end():] if notes else template)


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write README.md from its template and results.json.")
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 when README.md is not what this script would write")
    ap.add_argument("--results", type=Path, default=RESULTS, help="the results file (default: the repo's)")
    ap.add_argument("--template", type=Path, default=TEMPLATE, help="the template (default: the repo's)")
    ap.add_argument("--out", type=Path, default=README, help="the file to write or check (default: README.md)")
    args = ap.parse_args(argv)
    out, template, results = _shown(args.out), _shown(args.template), _shown(args.results)
    try:
        built = build(read_template(args.template), read_results(args.results))
    except ReadmeError as exc:
        print(f"Not written: {exc}", file=sys.stderr)
        return 2
    try:
        current: str | None = args.out.read_text(encoding="utf-8")
    except OSError:
        current = None
    if args.check:
        if current == built:
            print(f"ok   {out} is what scripts/readme.py writes from {template} and {results}")
            return 0
        if current is None:
            print(f"FAIL {out} can't be read.")
        else:
            print(f"FAIL {out} is not what scripts/readme.py writes from {template} and {results}.")
            print(f"Either {out} was edited by hand, or the template or the results have changed since it was "
                  "written.")
            diff = list(difflib.unified_diff(current.splitlines(), built.splitlines(), f"{out} now",
                                             "what the script would write", lineterm="", n=0))
            print("\n".join(line[:240] for line in diff[:DIFF_LINES]))
            if len(diff) > DIFF_LINES:
                print(f"... and {len(diff) - DIFF_LINES} more lines")
        print(f"To fix it, put any change of wording in {template}, then from services/ run:\n"
              "  python ../scripts/readme.py")
        return 1
    if current == built:
        print(f"{out} was already up to date.")
        return 0
    try:
        args.out.write_text(built, encoding="utf-8")
    except OSError as exc:
        print(f"Not written: can't write {args.out}: {exc}", file=sys.stderr)
        return 2
    print(f"Wrote {out} ({len(built.splitlines())} lines) from {template} and {results}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
