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

Run from services/ (needs ANTHROPIC_API_KEY in .env.local):

    python -m coach.model_card                 # the newest real session's player; writes docs/showcase/model-card.md
    python -m coach.model_card --mock          # the MOCK table; writes data/processed/mock/model-card.md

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
from coach.numbers import AllowedNumbers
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
                 clock: Callable[[], datetime] | None = None) -> None:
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
            raise ToolInputError("these numbers match no number a run returned, with the same unit and direction: "
                                 + "; ".join(bad) + ". Quote the runs' numbers as they are, or run the code that "
                                 "gives the number you need.")
        body = annotate(text, self.allowed)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.out_path.write_text(self._card(body), encoding="utf-8")
        self.written = self.out_path
        where = (str(self.out_path.relative_to(REPO_ROOT)) if self.out_path.is_relative_to(REPO_ROOT)
                 else str(self.out_path))
        return {"written": where, "runs": len(self.ctx.analysis_runs), "mock": self.ctx.table.mock}

    def _card(self, body: str) -> str:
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
        lines += ["", f"Written {self.clock().isoformat(timespec='seconds')} by Claude ({MODEL}) from these runs only.",
                  ""]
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


def annotate(text: str, allowed: AllowedNumbers) -> str:
    """Put the run hash after every number a run holds: "0.41 `[run 3fa2c1d09b7e]`"."""
    out, last = [], 0
    for f, srcs in allowed.run_sources(text):
        if not srcs:
            continue
        out.append(text[last:f.end])
        out.append(" `[" + ", ".join(srcs) + "]`")
        last = f.end
    out.append(text[last:])
    return "".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claude writes the model card from its own runs (add-on 2).")
    ap.add_argument("--mock", action="store_true", help="the MOCK table; writes data/processed/mock/model-card.md")
    ap.add_argument("--session", default=None, help="a session whose player the card is about (default: newest)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    table = load_mock() if args.mock else load_table(args.session)
    ctx = ToolContext.for_table(table, analysis=True, vision=False)
    try:
        path = ModelCardSession(ctx, out_path=args.out).run()
    except ModelCardError as exc:
        print(f"no model card: {exc}")
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CARD_PATH", "ModelCardError", "ModelCardSession", "QUESTIONS", "SYSTEM_PROMPT", "annotate"]
