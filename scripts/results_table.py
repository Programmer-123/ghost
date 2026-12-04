"""Build the claims table from docs/showcase/results.json and docs/showcase/CLAIMS.md (Prompt 13, A4).

From the repo root (or anywhere: the paths are the repo's), with the Python environment active:

    python scripts/results_table.py                # print the table
    python scripts/results_table.py --write FILE   # put it between the markers in FILE
    python scripts/results_table.py --check FILE   # fail if the table there is missing or out of date

FILE is a submission text under docs/showcase/submission/. README.md is not one of them: scripts/readme.py writes
the whole README, with its own claims table, from docs/showcase/README.template.md.

The table has one row per claim, in the order of the "## C1 ..." headings in CLAIMS.md:

- Claim: the heading's words, e.g. "C1 The ghost was right".
- Result: the claim's number with its unit and n, exactly as results.json holds it (rounded to the shown digits),
  or "not measured yet".
- Label: MEASURED, PREDICTED or MOCK, as the writer of that entry means it ("—" when there is no result yet).
- Measured on: the date (YYYY-MM-DD, UTC) of the measurement ("—" when there is no result yet).

Nothing here measures or rounds anything new: every number in the table is a value from results.json, so the
number checker (scripts/check_numbers.py) can trace each one. Only scripts write results.json, and this script
never writes it.

How each entry is read, the way its writer means it:

- C1 (scripts/trial_report.py, rules in services/coach/trial_score.py). "result" starts with "not measured yet"
  until fault trials are played, then with "met" or "missed". The number is named_fault.right of named_fault.of
  fault trials, with its p-value and bar, then miss_shrank right of of (reported beside it, never instead of it,
  CLAIMS.md), then the error (agent_mae_paired against naive_mae_paired, in error.unit) when both exist. c1's own
  "label" is the basis of the predictions ("RULES baseline", "learned", "mixed: ..."), not a provenance label: the
  trial count is measured on court and trial_report.py never writes MOCK (--mock never writes), so the label is
  MEASURED, with "(RULES baseline)" added when c1 says so (CLAIMS.md: "C1 is labelled RULES baseline"). The date
  is the trial session's date (c1.session starts YYYY-MM-DD), since trial_report.py writes no time stamp.
- C3 (scripts/sync_report.py writes the bench keys, scripts/rehearsal_report.py the home keys, Prompt 10's model
  "with_without_watch_result"). The claim's number is sync_rms_ms_bench with sync_worst_ms_bench over
  bench_events matched events (claps when bench_event_kind is "claps"). The home rehearsal's sync_rms_ms_home over
  home_claps follows when present, and the with/without-watch sentence when its writer has set it. Both writers
  refuse MOCK input, so any of these numbers is MEASURED. The date is bench_scored_at, else home_scored_at.
  c3.virtual_watch (scripts/virtual_watch_check.py) checks the skeleton's arm against the watch; it is not the
  claim's number and is not shown.
- C5 (scripts/agent_eval.py). "result" is "not measured yet" (with the turns so far after a colon) until 20 turns
  and the 50-sentence hand check are done, then "met" or "missed: ...". The number is blind_check.wrong of
  blind_check.checked hand-checked sentences over turns, then first_draft.turns_caught of turns (catch_rate), then
  declines.declined_when_nothing_backed of declines.nothing_backed when anything was not backed. Only turns on the
  real API and a real hit table count, so it is MEASURED. The date is scored_at. c5.vision
  (python -m coach.watch_both tally) is a separate result and is not shown.
- C6 (scripts/reliability_count.py) is read through the keys below: its "result" leads with the headline, "N of
  40 consecutive clips complete within 60 s (M complete at any time)", its label is MEASURED, and its date is
  measured_at, when the last counted clip was sent.
- C2 and C4 have no writer yet (measure.build and the pilot report, Prompt 10's scripts/model_report.py), and
  so does any claim this script doesn't know. Their entry is read through the keys every writer above uses:
  "result" (shown as written), "label" (or MOCK when "mock" is true; "not stated" otherwise) and the first time
  stamp among scored_at, written_at, measured_at, date and *_scored_at (else the date at the start of
  "session"). Give such a claim a reading of its own here when its writer lands.

A row with no entry, or whose "result" starts with "not measured yet", says "not measured yet" (with the writer's
progress note when it gives one) and has "—" for its label and date.

--write FILE replaces only the text between these two lines, which must already be in FILE, once each:

    <!-- results-table:start -->
    <!-- results-table:end -->

When they are missing it fails and says where to add them. It never adds them itself. --check FILE... fails when
a file has no markers or its table differs from what --write would put there.

Exit 0 when done (or the check passed), 1 when the markers are missing or a table is out of date, 2 when
results.json or CLAIMS.md can't be read.
"""

from __future__ import annotations

import argparse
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
CLAIMS = ROOT / "docs" / "showcase" / "CLAIMS.md"
START = "<!-- results-table:start -->"
END = "<!-- results-table:end -->"
LABELS = ("MEASURED", "PREDICTED", "MOCK")
NOT_YET = "not measured yet"
NO_RESULT = "—"
HEADER = ("Claim", "Result", "Label", "Measured on")
NOTE = ("_Built by `scripts/results_table.py` from `docs/showcase/results.json`. Don't edit it by hand: run "
        "`python scripts/results_table.py --write <file>`._")
DATE_KEYS = ("scored_at", "written_at", "measured_at", "date")
WITH_WITHOUT_NOT_YET = "with/without-watch prediction error not"  # scripts/sync_report.py's placeholder
CLAIM_HEADING = re.compile(r"^##\s+(C\d+)\s+(.+?)\s*$")
ISO_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


class TableError(Exception):
    """The markers are missing or out of place, or an input can't be read."""


@dataclass(frozen=True)
class Row:
    claim: str
    result: str
    label: str
    measured: str


# ---- small readers -----------------------------------------------------------------------------------

def is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def date_of(value: Any) -> str | None:
    """YYYY-MM-DD from an ISO time stamp or a session name that starts with a date, else None."""
    if not isinstance(value, str):
        return None
    m = ISO_DATE.match(value.strip())
    return m.group(1) if m else None


def first_date(entry: dict[str, Any], keys: tuple[str, ...] = DATE_KEYS) -> str | None:
    for k in keys:
        d = date_of(entry.get(k))
        if d:
            return d
    for k, v in entry.items():
        if k.endswith("_scored_at") and date_of(v):
            return date_of(v)
    return date_of(entry.get("session"))


def show(x: float, digits: int | None = None) -> str:
    """A results.json value as written there, or rounded to `digits` decimals. Never more digits than it has."""
    if digits is None:
        return f"{x:g}" if isinstance(x, float) else str(x)
    return f"{x:.{digits}f}"


def not_yet(result: Any) -> tuple[str, str, str]:
    """The row for a claim with no result: the writer's progress note when it gives one."""
    text = result.strip() if isinstance(result, str) and result.strip().startswith(NOT_YET) else NOT_YET
    return text, NO_RESULT, NO_RESULT


def unmeasured(result: Any) -> bool:
    return not isinstance(result, str) or not result.strip() or result.strip().startswith(NOT_YET)


def verdict(result: str) -> str | None:
    word = result.strip().split(":")[0].split(" ")[0].lower()
    return word if word in ("met", "missed") else None


def count(right: Any, of: Any) -> str | None:
    return f"{right} of {of}" if isinstance(right, int) and isinstance(of, int) else None


# ---- one reader per writer ------------------------------------------------------------------------------

def read_c1(entry: dict[str, Any]) -> tuple[str, str, str]:
    """scripts/trial_report.py: named the injected fault, then miss shrank and the error beside it."""
    result = entry.get("result")
    named = entry.get("named_fault") if isinstance(entry.get("named_fault"), dict) else {}
    main = count(named.get("right"), named.get("of"))
    if unmeasured(result) or main is None:
        return not_yet(result)
    parts = [f"named the injected fault in {main} fault trials"]
    extra = [f"bar {named['bar']}" if isinstance(named.get("bar"), int) else None,
             f"p = {show(named['p_value'])}" if is_num(named.get("p_value")) else None]
    if any(extra):
        parts[0] += " (" + ", ".join(e for e in extra if e) + ")"
    shrank = entry.get("miss_shrank") if isinstance(entry.get("miss_shrank"), dict) else {}
    s = count(shrank.get("right"), shrank.get("of"))
    if s and shrank.get("of"):
        parts.append(f"miss shrank in {s}" + (f" (bar {shrank['bar']})" if isinstance(shrank.get("bar"), int) else ""))
    err = entry.get("error") if isinstance(entry.get("error"), dict) else {}
    agent, naive, unit = err.get("agent_mae_paired"), err.get("naive_mae_paired"), err.get("unit") or ""
    if is_num(agent) and is_num(naive):
        parts.append(f"error {show(agent)} {unit} against the naive guess's {show(naive)} {unit} over "
                     f"{err.get('paired_trials')} trials".replace("  ", " "))
    played, planned = entry.get("trials_played"), entry.get("trials_planned")
    if isinstance(played, int) and isinstance(planned, int) and played < planned:
        parts.append(f"{played} of {planned} trials played")
    v = verdict(str(result))
    text = (f"{v}: " if v else "") + "; ".join(parts)
    label = "MEASURED" + (" (RULES baseline)" if entry.get("label") == "RULES baseline" else "")
    return text, label, date_of(entry.get("session")) or "not recorded"


def read_c3(entry: dict[str, Any]) -> tuple[str, str, str]:
    """scripts/sync_report.py (bench) and scripts/rehearsal_report.py (home); the model's with/without sentence."""
    parts: list[str] = []
    rms, worst, n = entry.get("sync_rms_ms_bench"), entry.get("sync_worst_ms_bench"), entry.get("bench_events")
    if is_num(rms):
        s = f"bench: rms {show(rms, 2)} ms"
        if is_num(worst):
            s += f", worst {show(worst, 2)} ms"
        if isinstance(n, int):
            s += f", over {n} matched {'claps' if entry.get('bench_event_kind') == 'claps' else 'events'}"
        parts.append(s)
    home, claps = entry.get("sync_rms_ms_home"), entry.get("home_claps")
    if is_num(home):
        over = f" over {claps} claps" if isinstance(claps, int) else ""
        parts.append(f"home rehearsal: rms {show(home, 2)} ms{over}")
    if not parts:
        return not_yet(entry.get("result"))
    ww = entry.get("with_without_watch_result")
    if isinstance(ww, str) and ww.strip() and not ww.strip().lower().startswith(WITH_WITHOUT_NOT_YET):
        parts.append(ww.strip())
    if not is_num(rms):
        parts.insert(0, "bench: not measured yet")
    date = date_of(entry.get("bench_scored_at")) if is_num(rms) else date_of(entry.get("home_scored_at"))
    return "; ".join(parts), "MEASURED", date or "not recorded"


def read_c5(entry: dict[str, Any]) -> tuple[str, str, str]:
    """scripts/agent_eval.py: the hand check, then the first-draft catch rate and the declines."""
    result = entry.get("result")
    if unmeasured(result):
        return not_yet(result)
    turns = entry.get("turns")
    blind = entry.get("blind_check") if isinstance(entry.get("blind_check"), dict) else {}
    first = entry.get("first_draft") if isinstance(entry.get("first_draft"), dict) else {}
    parts = []
    b = count(blind.get("wrong"), blind.get("checked"))
    if b and blind.get("checked"):
        parts.append(f"{b} hand-checked sentences had a wrong number, over {turns} turns")
    c = count(first.get("turns_caught"), turns)
    if c:
        rate = first.get("catch_rate")
        parts.append(f"first draft sent back in {c} turns" + (f" ({rate:.0%})" if is_num(rate) else ""))
    d = entry.get("declines") if isinstance(entry.get("declines"), dict) else {}
    if isinstance(d.get("nothing_backed"), int) and d["nothing_backed"] > 0:
        parts.append(f"no fix offered in {d.get('declined_when_nothing_backed')} of {d['nothing_backed']} turns "
                     "where nothing was backed")
    v = verdict(str(result))
    text = (f"{v}: " if v else f"{str(result).strip()}: ") + "; ".join(parts) if parts else str(result).strip()
    return text, "MEASURED", date_of(entry.get("scored_at")) or "not recorded"


def read_generic(entry: dict[str, Any]) -> tuple[str, str, str]:
    """A writer this script doesn't know yet: its result, label and date keys."""
    result = entry.get("result")
    if unmeasured(result):
        return not_yet(result)
    label = entry.get("label")
    if label not in LABELS:
        label = "MOCK" if entry.get("mock") is True else "not stated"
    return " ".join(str(result).split()), str(label), first_date(entry) or "not recorded"


READERS: dict[str, Callable[[dict[str, Any]], tuple[str, str, str]]] = {"c1": read_c1, "c3": read_c3, "c5": read_c5}


# ---- the table ------------------------------------------------------------------------------------------

def read_claims(path: Path = CLAIMS) -> list[tuple[str, str]]:
    """[("C1", "The ghost was right"), ...] from the '## C1 ...' headings, in order."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TableError(f"can't read {path}: {exc}") from exc
    claims = [(m.group(1), m.group(2)) for line in text.splitlines() if (m := CLAIM_HEADING.match(line))]
    if not claims:
        raise TableError(f"{path} has no '## C1 ...' claim headings")
    return claims


def read_results(path: Path = RESULTS) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TableError(f"can't read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TableError(f"{path} is not a JSON object")
    return data


def rows(results: dict[str, Any], claims: list[tuple[str, str]]) -> list[Row]:
    out = []
    for cid, words in claims:
        entry = results.get(cid.lower())
        if not isinstance(entry, dict):
            result, label, measured = not_yet(None)
        else:
            result, label, measured = READERS.get(cid.lower(), read_generic)(entry)
            if entry.get("mock") is True or entry.get("label") == "MOCK":
                label = "MOCK"  # never shown as anything else, whatever the reader made of it
        out.append(Row(f"{cid} {words}", result, label, measured))
    return out


def cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def table(results: dict[str, Any], claims: list[tuple[str, str]]) -> str:
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(cell(x) for x in (r.claim, r.result, r.label, r.measured)) + " |"
              for r in rows(results, claims)]
    return "\n".join(lines) + "\n\n" + NOTE


def marker_span(text: str, name: str = "the file") -> tuple[int, int]:
    """(start, end) of the text between the two marker lines. Raises TableError saying where to add them."""
    starts, ends = text.count(START), text.count(END)
    if starts == 0 and ends == 0:
        raise TableError(
            f"{name} has no results table markers. Add these two lines, each on its own line, where the table "
            f"should go (for example under a '## Results' heading), then run this again:\n\n{START}\n{END}")
    if starts != 1 or ends != 1:
        raise TableError(f"{name} must have each marker exactly once: {START} appears {starts} times and {END} "
                         f"{ends} times")
    a, b = text.index(START) + len(START), text.index(END)
    if b < a:
        raise TableError(f"{name}: {END} comes before {START}; put the start marker first")
    return a, b


def put_table(text: str, built: str, name: str = "the file") -> str:
    a, b = marker_span(text, name)
    return text[:a] + "\n" + built + "\n" + text[b:]


def table_in(text: str, name: str = "the file") -> str:
    a, b = marker_span(text, name)
    return text[a:b].strip()


def _shown(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the claims table from results.json and CLAIMS.md.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--write", type=Path, metavar="FILE", help="replace the table between the markers in FILE")
    group.add_argument("--check", type=Path, nargs="+", metavar="FILE",
                       help="fail if a file's table is missing or differs from results.json")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--claims", type=Path, default=CLAIMS)
    args = ap.parse_args(argv)
    try:
        built = table(read_results(args.results), read_claims(args.claims))
    except TableError as exc:
        print(f"Not built: {exc}", file=sys.stderr)
        return 2
    if args.write:
        try:
            old = args.write.read_text(encoding="utf-8")
            new = put_table(old, built, _shown(args.write))
        except (OSError, TableError) as exc:
            print(f"Not written: {exc}", file=sys.stderr)
            return 1
        if new != old:
            args.write.write_text(new, encoding="utf-8")
            print(f"Wrote the results table into {_shown(args.write)}.")
        else:
            print(f"The results table in {_shown(args.write)} was already up to date.")
        return 0
    if args.check:
        bad = 0
        for path in args.check:
            try:
                current = table_in(path.read_text(encoding="utf-8"), _shown(path))
            except (OSError, TableError) as exc:
                print(f"FAIL {exc}")
                bad += 1
                continue
            if current != built.strip():
                print(f"FAIL {_shown(path)}: the results table is out of date with results.json. Run:\n"
                      f"  python scripts/results_table.py --write {_shown(path)}")
                bad += 1
            else:
                print(f"ok   {_shown(path)}: the results table matches results.json")
        return 1 if bad else 0
    print(built)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
