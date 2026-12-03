"""The "model card" session: Claude answers four questions about the hits by running its own code, then
writes docs/showcase/model-card.md from those results only (showcase add-on 2, claims C4 and C5).

    (a) Which of ball speed, wall height and wall side beat predict-the-average on leave-one-block-out,
        with a 1,000-shuffle test?
    (b) Camera only against watch only against both.
    (c) Does forearm roll rate at contact predict the size of the wall-height miss within a block?
    (d) Which blocks to repeat tomorrow to shrink the widest range?

Claude has two tools: run_analysis (coach/analysis.py) and write_model_card. write_model_card refuses a
card until there is a run for each of (a) to (d) (its purpose starts "(a)" and so on), until it has a
section on what the model cannot predict, and while any number in it matches no number a run returned
(the same checker as the coach, coach/numbers.py). Each number in the written card is followed by the
first 12 characters of the SHA-256 of the script that computed it, and the card lists every run.

The evidence page (/ghost/evidence, "Claude's own analysis") shows the card, and every number the app shows
comes from docs/showcase/results.json. So whenever the real card is written, the same content goes into
results.json under "model_card", keeping every other key as it is: each answer as Claude wrote it with the
numbers it quotes and each number's run hash, every run with the numbers it returned, the "What it cannot
predict" section and the number check's verdict (model_card_block below). Never from MOCK hits: with --mock,
or with --out somewhere else, the same JSON goes beside the card instead (model-card.json), shaped like a
small results file so the page can be pointed at it with GHOST_RESULTS_FILE.

Run from services/ (needs ANTHROPIC_API_KEY in .env.local):

    python -m coach.model_card                 # the newest real session's player; writes docs/showcase/model-card.md
                                               # and "model_card" in docs/showcase/results.json
    python -m coach.model_card --mock          # the MOCK table; writes data/processed/mock/model-card.md and
                                               # data/processed/mock/model-card.json, never results.json

Kill rule (blueprint): if the sandbox is not stable by Mon 7 Dec, the model card comes from the fixed
report in prompt P10 instead.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from anthropic import beta_tool
from anthropic.lib.tools import ToolError

from coach.analysis import quotable
from coach.hits import REPO_ROOT, load_mock, load_table
from coach.numbers import AllowedNumbers, Fact, Found, facts_from_tools
from coach.tools import MOCK_DIR, CoachTools, ToolContext, ToolInputError

MODEL = "claude-opus-5-5"
EFFORT = "high"
MAX_TOKENS = 32000
MAX_ITERATIONS = 40
BETAS = ["server-side-fallback-2026-07-01"]
FALLBACKS = "default"
CARD_PATH = REPO_ROOT / "docs" / "showcase" / "model-card.md"
MOCK_CARD_PATH = MOCK_DIR / "model-card.md"
MAX_CARD_CHARS = 12_000
RESULTS = REPO_ROOT / "docs" / "showcase" / "results.json"
RESULTS_KEY = "model_card"  # the card's entry in results.json, read by app/ghost/evidence/model-card.ts
SCRIPT = "services/coach/model_card.py"
MAX_RUN_NUMBERS = 40  # numbers kept for one run in results.json; its whole result stays in its run.json

QUESTIONS = {
    "a": "Which of ball speed (speed_launch_mps), wall height (wall_y_m) and wall side (wall_x_m) can the body and "
         "watch columns at contact predict better than predict-the-average, on leave-one-block-out (each block held "
         "out in turn)? Test each against a 1,000-shuffle null (shuffle the outcome, refit, same folds) and give "
         "the shuffle p-value.",
    "b": "Camera only (elbow_deg, shoulder_turn_deg, stance_deg, hand_vs_front_foot_m, hand_speed_mps, "
         "contact_height_m) against watch only (forearm_roll_deg, roll_rate_dps, heading_change_deg, peak_rot_dps) "
         "against both, on the same leave-one-block-out folds, for each outcome.",
    "c": "Within a block (subtract each block's mean from both), does roll_rate_dps at contact predict the size of "
         "the wall-height miss (|wall_y_m - the block's mean wall_y_m|)? Give the correlation, its shuffle p-value "
         "and the number of hits.",
    "d": "Which blocks to repeat tomorrow to shrink the widest range: which outcome's 80% prediction range is "
         "widest, and which blocks have the fewest clean hits or the largest spread for it?",
}
_QUESTION_TAG = re.compile(r"^\s*\(([a-d])\)", re.IGNORECASE)

SYSTEM_PROMPT = f"""\
You are writing the model card for Ghost, a squash coach that learns from one player's own forehand \
drives. You answer four questions about the player's hit table by writing and running your own Python \
with run_analysis, then you write the card with write_model_card. You decide the methods; the code \
computes every number.

The questions:
{chr(10).join(f"({k}) {q}" for k, q in QUESTIONS.items())}

Rules:
- Start each run's purpose with the question it answers: "(a) ...", "(b) ...", "(c) ...", "(d) ...". You \
may run as many scripts as you need; each must finish within 60 seconds, so keep shuffle loops lean \
(vectorise, or use a small model such as ridge regression).
- Use clean drives (hits[hits.clean & (hits.event == "drive")]) and say how many there were. If a column is \
mostly empty, say so instead of forcing an answer.
- Put every number you will quote in result, keyed with its unit (rmse_m, p_value, r, n_hits, width_m). \
Never work out a number yourself: no differences, ratios or roundings of your own beyond rounding a \
result's number as it is. Write counts in words where you can.
- The card is markdown, at most {MAX_CARD_CHARS} characters, with one section per question and a section \
headed "What it cannot predict" that names the outcomes and situations the data can't support, plainly. \
Head each question's section with its letter, "## (a) ...", so each answer can be shown under its question. \
A null result is a result: report it as one.
- If the data is MOCK (made up), say so at the top of the card.
- write_model_card refuses a card with a number no run returned, or with a question left unanswered; \
fix what it names and call it again. Every number in the written card is shown with its run's hash.\
"""


class ModelCardError(ValueError):
    """The card can't be written (the message goes back to Claude)."""


class ModelCardSession:
    """One model-card session: run_analysis plus write_model_card, every run's numbers kept for the checker."""

    def __init__(self, ctx: ToolContext | None = None, client: Any = None, out_path: Path | None = None,
                 clock: Callable[[], datetime] | None = None, results_path: Path | None = None) -> None:
        if ctx is None:
            table = load_table()
            ctx = ToolContext.for_table(table, analysis=True, vision=False)
        if ctx.blind:
            raise ModelCardError("the model card is never written from a blind trial session")
        if not ctx.analysis:
            raise ModelCardError("the model card needs run_analysis: make the context with analysis=True")
        self.ctx = ctx
        self.impl = CoachTools(ctx)
        self.client = client
        self.allowed = AllowedNumbers()  # every run of the session, never cleared: the card quotes them all
        self.out_path = out_path or (MOCK_CARD_PATH if ctx.table.mock else CARD_PATH)
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.written: Path | None = None
        # Where the card's JSON goes (see the module docstring): results.json for the real card, which is real hits
        # written to the card's own place (or with a results file named); else a file beside the card. Never
        # results.json from MOCK hits, whatever is asked for.
        real_card = not ctx.table.mock and (results_path is not None or self.out_path.resolve() == CARD_PATH.resolve())
        self.results_path: Path | None = (results_path or RESULTS) if real_card else None
        self.side_path = self.out_path.with_suffix(".json")
        self.written_json: Path | None = None
        self.sent_back: list[int] = []  # for each draft the number checker refused: how many numbers it refused

    # ---- the two tools -------------------------------------------------------------------------

    def run_analysis(self, code: str, purpose: str, include_held_out: bool = False) -> dict[str, Any]:
        result = self.impl.run_analysis(code, purpose, include_held_out)
        self.allowed.add_result(quotable(result), source=f"run {result['hash']}")
        return result

    def covered(self) -> set[str]:
        return {m.group(1).lower() for r in self.ctx.analysis_runs if (m := _QUESTION_TAG.match(r["purpose"]))}

    def write_model_card(self, markdown: str) -> dict[str, Any]:
        text = (markdown or "").strip()
        if not text:
            raise ToolInputError("the card is empty")
        if len(text) > MAX_CARD_CHARS:
            raise ToolInputError(f"the card has {len(text)} characters; the limit is {MAX_CARD_CHARS}")
        missing = sorted(set(QUESTIONS) - self.covered())
        if missing:
            raise ToolInputError("answer every question by running code first: no run yet whose purpose starts with "
                                 + ", ".join(f"({m})" for m in missing))
        if "cannot predict" not in text.lower():
            raise ToolInputError('add a section headed "What it cannot predict"')
        bad = self.allowed.unsourced(text)
        if bad:
            self.sent_back.append(len(bad))
            raise ToolInputError("these numbers match no number a run returned, with the same unit and direction: "
                                 + "; ".join(bad) + ". Quote the runs' numbers as they are, or run the code that "
                                 "gives the number you need.")
        sourced = self.allowed.run_sources(text)  # every number in the card (none was refused), with its runs
        body = _annotated(text, sourced, 0, len(text))
        where = (str(self.out_path.relative_to(REPO_ROOT)) if self.out_path.is_relative_to(REPO_ROOT)
                 else str(self.out_path))
        now = self.clock()
        block = model_card_block(text, sourced, self.ctx.analysis_runs, table=self.ctx.table, card=where,
                                 written_at=now, sent_back=self.sent_back)
        # Everything is worked out before the first write, so a results file that can't be read leaves no card.
        results = read_results(self.results_path) if self.results_path is not None else None
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(self._card(body, now), encoding="utf-8")
        self.written = self.out_path
        if results is not None and self.results_path is not None:
            write_results(block, self.results_path, results)
            self.written_json = self.results_path
        else:
            side = {"mock": True, RESULTS_KEY: block} if self.ctx.table.mock else {RESULTS_KEY: block}
            self.side_path.write_text(json.dumps(side, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            self.written_json = self.side_path
        return {"written": where, "runs": len(self.ctx.analysis_runs), "mock": self.ctx.table.mock}

    def _card(self, body: str, now: datetime | None = None) -> str:
        t = self.ctx.table
        runs = self.ctx.analysis_runs
        lines = ["<!-- Written by services/coach/model_card.py. Do not edit by hand: run it again. -->", ""]
        if t.mock:
            lines += ["> **MOCK data.** Made-up hits for building the tools, not measurements.", ""]
        lines += [body.rstrip(), "", "## Runs behind every number", "",
                  "Each number above is followed by the first 12 characters of the SHA-256 of the script that "
                  "computed it. The scripts and their full results are saved under "
                  f"`{'data/processed/mock/analysis' if t.mock else 'runs/analysis'}/`.", "",
                  "| Run | Purpose | Data | Sessions | Rows | Held-out day in |", "|---|---|---|---|---|---|"]
        for r in runs:
            purpose = r["purpose"].replace("|", "/")
            lines.append(f"| `{r['hash'][:12]}` | {purpose} | {r['label']} | {', '.join(r['sessions'])} | {r['rows']} | "
                         f"{'yes' if r['held_out_included'] else 'no'} |")
        lines += ["", f"Written {(now or self.clock()).isoformat(timespec='seconds')} by Claude ({MODEL}) from these "
                      "runs only.", ""]
        return "\n".join(lines)

    # ---- the API loop --------------------------------------------------------------------------------

    def tools(self) -> list[Any]:
        def guarded(call: Callable[[], dict[str, Any]]) -> str:
            try:
                return json.dumps(call(), ensure_ascii=False)
            except ToolInputError as exc:
                raise ToolError(str(exc)) from None

        @beta_tool
        def run_analysis(code: str, purpose: str, include_held_out: bool = False) -> str:
            """Run your own Python on the player's hits and get back what it computed, with the code's hash.

            The hits are a pandas DataFrame named `hits` with the hit table columns. np, pd, scipy and sklearn
            are available. Set `result` to a dict of numbers, strings, lists and dicts, each number keyed with
            its unit. 60 second limit, no network, no file writes. The held-out day is left out unless
            include_held_out is true, which is refused until its test has been run.

            Args:
                code: The Python to run.
                purpose: One line starting with the question it answers: "(a) ...", "(b) ...", "(c) ..." or "(d) ...".
                include_held_out: Put the held-out day's rows in (refused until its test has been run).
            """
            return guarded(lambda: self.run_analysis(code, purpose, include_held_out))

        @beta_tool
        def write_model_card(markdown: str) -> str:
            """Write the model card. Refused while a question has no run, a "What it cannot predict" section is
            missing, or a number matches no run's result.

            Args:
                markdown: The whole card in markdown.
            """
            return guarded(lambda: self.write_model_card(markdown))

        return [run_analysis, write_model_card]

    def run(self) -> Path:
        if self.results_path is not None:
            read_results(self.results_path)  # a results file that can't be read stops the session before it starts
        if self.client is None:
            from coach.env import load_env
            load_env()
            if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
                raise ModelCardError("ANTHROPIC_API_KEY is not set: add it to .env.local at the repo root")
            import anthropic
            self.client = anthropic.Anthropic()
        label = "MOCK (made-up hits)" if self.ctx.table.mock else "MEASURED"
        runner = self.client.beta.messages.tool_runner(
            model=MODEL, max_tokens=MAX_TOKENS, system=SYSTEM_PROMPT, tools=self.tools(),
            messages=[{"role": "user", "content": f"Write the model card for player {self.ctx.table.player}. The data "
                                                  f"is {label}. Answer (a) to (d) by running code, then write it."}],
            betas=BETAS, fallbacks=FALLBACKS, output_config={"effort": EFFORT}, max_iterations=MAX_ITERATIONS,
        )
        final = runner.until_done()
        if getattr(final, "stop_reason", None) == "refusal":
            raise ModelCardError("Claude declined to write the model card")
        if self.written is None:
            raise ModelCardError("the session ended without a model card being written")
        return self.written


Sourced = list[tuple[Found, list[str]]]  # AllowedNumbers.run_sources: each accepted number with its runs


def _annotated(text: str, sourced: Sourced, lo: int, hi: int) -> str:
    """text[lo:hi] with the run hash put after every number in it that a run holds."""
    out, last = [], lo
    for f, srcs in sourced:
        if not srcs or not lo <= f.start < hi:
            continue
        out.append(text[last:f.end])
        out.append(" `[" + ", ".join(srcs) + "]`")
        last = f.end
    out.append(text[last:hi])
    return "".join(out)


def annotate(text: str, allowed: AllowedNumbers) -> str:
    """Put the run hash after every number a run holds: "0.41 `[run 3fa2c1d09b7e]`"."""
    return _annotated(text, allowed.run_sources(text), 0, len(text))


# ---- the card as data: results.json's "model_card" ---------------------------------------------------

_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_HEADING = re.compile(r"^\s{0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")
# A heading that names its question: "(a) ...", "a) ...", "A. ...", "Question (b): ...", "1. (c) ...".
_HEADING_QUESTION = re.compile(r"^\W*(?:\d+[.)]\s*)?(?:question\s*|q\s*)?\(?([a-d])[).:]+(?=\s|$)", re.IGNORECASE)
_TAG_ANYWHERE = re.compile(r"\(([a-d])\)", re.IGNORECASE)
_CANNOT = re.compile(r"\bcan(?:not|\s+not|['’]t)\s+predict\b", re.IGNORECASE)


def _heading_question(title: str) -> str | None:
    """The question a heading names, or None: its letter at the start, else the one "(x)" anywhere in it. A
    heading that names two questions ("(a) and (b)") is neither's: its section is shown whole instead."""
    plain = re.sub(r"[*_`]", "", title)
    tags = {t.lower() for t in _TAG_ANYWHERE.findall(plain)}
    if len(tags) > 1:
        return None
    m = _HEADING_QUESTION.match(plain)
    if m:
        return m.group(1).lower()
    return tags.pop() if tags else None


def split_sections(text: str) -> list[dict[str, Any]]:
    """The card's sections, in order: {"heading", "question", "cannot", "start", "body", "end"}, where
    text[start:end] is the section with its heading line and text[body:end] is what is under it.

    Every markdown heading starts a section, except a deeper heading under a section that names a question or
    is the "cannot predict" one: that is a sub-heading and stays in its section's text. Text before the first
    heading is a section with no heading. A "#" line inside a code fence is not a heading."""
    heads: list[tuple[int, int, int, str]] = []  # line start, line end, level, title
    pos, fence = 0, None
    for line in text.splitlines(keepends=True):
        start, pos = pos, pos + len(line)
        f = _FENCE.match(line)
        if f:
            fence = None if fence == f.group(1) else (fence or f.group(1))
            continue
        m = None if fence else _HEADING.match(line.rstrip("\r\n"))
        if m and m.group(2).strip():
            heads.append((start, pos, len(m.group(1)), m.group(2).strip()))
    sections: list[dict[str, Any]] = [{"heading": None, "question": None, "cannot": False, "start": 0, "body": 0}]
    open_level: int | None = None  # the level of the question (or "cannot predict") heading we are under
    for start, end, level, title in heads:
        cannot = bool(_CANNOT.search(title))
        question = None if cannot else _heading_question(title)
        if not cannot and question is None and open_level is not None and level > open_level:
            continue
        open_level = level if cannot or question else None
        sections[-1]["end"] = start
        sections.append({"heading": title, "question": question, "cannot": cannot, "start": start, "body": end})
    sections[-1]["end"] = len(text)
    return [s for s in sections if s["heading"] is not None or text[s["body"]:s["end"]].strip()]


def _vouches(fact: Fact, f: Found) -> bool:
    """True when this one fact is enough for the number checker to accept the number f."""
    return AllowedNumbers(facts=[fact]).problem(f) is None


def _run_question(run: dict[str, Any]) -> str | None:
    """The question a run says it answers: its purpose starts "(a)" and so on."""
    m = _QUESTION_TAG.match(run["purpose"])
    return m.group(1).lower() if m else None


def model_card_block(text: str, sourced: Sourced, runs: list[dict[str, Any]], *, table: Any, card: str,
                     written_at: datetime, sent_back: list[int] | None = None) -> dict[str, Any]:
    """What results.json holds about a written card. Nothing here is worked out afresh: the words are the
    card's, the hashes are the ones the card shows, and the numbers are the runs' own.

    text is the card as Claude wrote it (already accepted by the number checker), sourced is
    AllowedNumbers.run_sources(text), and runs are the session's run_analysis records."""
    label = "MOCK" if table.mock else "MEASURED"

    def numbers(lo: int, hi: int) -> list[dict[str, Any]]:
        return [{"written": f.written or f.text, "runs": [s.removeprefix("run ") for s in srcs]}
                for f, srcs in sourced if lo <= f.start < hi]

    def part(s: dict[str, Any]) -> dict[str, Any]:
        return {"heading": s["heading"], "text": _annotated(text, sourced, s["body"], s["end"]).strip(),
                "numbers": numbers(s["start"], s["end"])}

    sections = split_sections(text)
    answers = []
    for key, asked in QUESTIONS.items():
        mine = [part(s) for s in sections if s["question"] == key]
        # More than one section headed with the same letter: all of them, in the card's order.
        pieces = [p for i, m in enumerate(mine)
                  for p in ([m["text"]] if i == 0 else [f"### {m['heading']}", m["text"]])]
        answers.append({
            "question": key, "asked": asked,
            "heading": mine[0]["heading"] if mine else None,
            "text": "\n\n".join(pieces) if mine else None,
            "numbers": [n for m in mine for n in m["numbers"]],
            "runs": [r["hash"][:12] for r in runs if _run_question(r) == key],
        })
    cannot = [s for s in sections if s["cannot"]]
    by = "heading"
    if not cannot:  # no such heading: the first other section that says it (write_model_card needs the words)
        cannot = [s for s in sections
                  if s["question"] is None and "cannot predict" in text[s["body"]:s["end"]].lower()][:1]
        by = "text"
    used = {id(s) for s in cannot} | {id(s) for s in sections if s["question"] is not None}

    run_rows = []
    for r in runs:
        h12 = r["hash"][:12]
        quoting = [f for f, srcs in sourced if f"run {h12}" in srcs]
        facts = [(x, any(_vouches(x, f) for f in quoting)) for x in facts_from_tools([quotable(r)])]
        keep = {i for i, (_, quoted) in enumerate(facts) if quoted}
        keep |= set([i for i in range(len(facts)) if i not in keep][:max(0, MAX_RUN_NUMBERS - len(keep))])
        run_rows.append({
            "sha12": h12, "sha256": r["hash"], "question": _run_question(r), "purpose": r["purpose"],
            "script": f"{r['saved']}/code.py" if r.get("saved") else None, "saved": r.get("saved"),
            "label": r["label"], "sessions": list(r["sessions"]), "rows": r["rows"],
            "held_out_included": bool(r["held_out_included"]),
            "held_out_sessions": list(r.get("held_out_sessions") or []), "ran_at": r.get("ran_at"),
            # Every number the checker holds from this run, under the key it came from: "result...." is what the
            # script returned, "rows" the rows it was given, and "purpose" or "stdout" a number written there with a
            # unit or a count word. "quoted" marks the ones that vouch for a number in the card.
            "numbers": [{"key": x.where, "value": int(x.value) if x.count and x.value.is_integer() else x.value,
                         "unit": x.unit, "quoted": quoted} for i, (x, quoted) in enumerate(facts) if i in keep],
            "numbers_returned": len(facts), "numbers_left_out": len(facts) - len(keep),
        })

    def union(key: str) -> list[str]:
        return list(dict.fromkeys(str(s) for r in runs for s in (r.get(key) or [])))

    no_hash = [f.written or f.text for f, srcs in sourced if not srcs]
    answered = sum(1 for a in answers if a["text"] is not None)
    refused = list(sent_back or [])
    result = (f"model card written from {len(runs)} runs: {answered} of {len(QUESTIONS)} questions have a section, "
              f"{len(sourced)} numbers quoted, "
              + ("each one returned by a run" if not no_hash else f"{len(no_hash)} with no run behind them"))
    return {
        "claim": "C4 and C5 (add-on 2: Claude's own analysis)",
        "result": f"MOCK: {result}" if table.mock else result,
        "label": label,
        "written_at": written_at.isoformat(timespec="seconds"),
        "player": table.player,
        "session": table.session,
        "sessions": union("sessions"),
        "held_out_sessions": union("held_out_sessions"),
        "model": MODEL,
        "effort": EFFORT,
        "card": card,
        "script": SCRIPT,
        "questions_asked": len(QUESTIONS),
        "questions_answered": answered,  # questions with a section of their own in the card
        "runs_made": len(runs),
        "answers": answers,
        "cannot_predict": {**part(cannot[0]), "found_by": by} if cannot else None,
        # The rest of the card (a title, an introduction): shown too, so nothing Claude wrote is left out.
        "other_sections": [p for p in (part(s) for s in sections if id(s) not in used)
                           if p["text"] or p["numbers"]],
        "runs": run_rows,
        "number_check": {
            # write_model_card refuses a card with a number no run returned, so a written card has passed.
            "verdict": "passed" if not no_hash else "passed, with numbers no run is behind",
            "numbers": len(sourced),
            "with_run_hash": len(sourced) - len(no_hash),
            "without_run_hash": no_hash,
            "drafts_sent_back": len(refused),
            "numbers_sent_back": sum(refused),
            "checker": "services/coach/numbers.py",
            "rule": "write_model_card refuses a card while any number in it matches no number a run returned, with "
                    "the same unit and direction; each number is then shown with its run's hash",
        },
    }


def read_results(path: Path = RESULTS) -> dict[str, Any]:
    """results.json as it stands ({} when it isn't there yet), or ModelCardError when it can't be used."""
    try:
        results = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelCardError(f"{path} can't be read ({exc}): fix it first, nothing was written") from None
    if not isinstance(results, dict):
        raise ModelCardError(f"{path} is not a JSON object: fix it first, nothing was written")
    return results


def write_results(block: dict[str, Any], path: Path = RESULTS, results: dict[str, Any] | None = None) -> None:
    """Set results["model_card"], keeping every other entry as it is."""
    results = read_results(path) if results is None else results
    results[RESULTS_KEY] = block
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claude writes the model card from its own runs (add-on 2).")
    ap.add_argument("--mock", action="store_true", help="the MOCK table; writes data/processed/mock/model-card.md "
                                                        "and model-card.json beside it, never results.json")
    ap.add_argument("--session", default=None, help="a session whose player the card is about (default: newest)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--results", type=Path, default=None,
                    help="the results file the real card's entry goes in (default docs/showcase/results.json)")
    args = ap.parse_args(argv)
    table = load_mock() if args.mock else load_table(args.session)
    ctx = ToolContext.for_table(table, analysis=True, vision=False)
    try:
        session = ModelCardSession(ctx, out_path=args.out, results_path=args.results)
        path = session.run()
    except ModelCardError as exc:
        print(f"no model card: {exc}")
        return 1
    print(f"wrote {path}")
    if session.written_json == session.results_path:
        print(f"wrote {RESULTS_KEY} in {session.written_json}")
    else:
        print(f"wrote {session.written_json} ({'MOCK hits' if table.mock else 'not the card in docs/showcase'}: "
              "results.json not touched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CARD_PATH", "ModelCardError", "ModelCardSession", "QUESTIONS", "RESULTS", "RESULTS_KEY", "SYSTEM_PROMPT",
           "annotate", "model_card_block", "read_results", "split_sections", "write_results"]
