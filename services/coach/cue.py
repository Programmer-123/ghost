"""One fix plus a one-sentence cue from swing metrics. Owners: aryan and Dev.

Rule: code measures, Claude explains and decides. The metrics come from
physics/metrics.py; Claude only picks which one to fix and words the cue.
Any number Claude writes must be one of the measured numbers, or we reject it.

Try it (from inside services/, with ANTHROPIC_API_KEY in .env.local):

    python -m coach.cue            # MOCK metrics, prints the JSON
    python -m coach.cue --speak    # also reads the cue aloud with ElevenLabs
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Literal, Optional

import anthropic
from pydantic import BaseModel, Field

from coach.env import require_env
from coach.numbers import AllowedNumbers, cue_problems, numbers_in

MODEL = "claude-opus-5-5"

MetricName = Literal["elbow_bend", "shoulder_turn", "wrist_angle", "contact_point"]


class SwingMetrics(BaseModel):
    """Measured by code at the contact frame. Units are in the field names."""

    elbow_bend_deg: float = Field(description="Hitting-arm elbow angle; 180 = straight arm")
    shoulder_turn_deg: float = Field(description="Shoulder line rotation away from the front wall")
    wrist_angle_deg: float = Field(description="Forearm-to-racket angle; 180 = racket in line")
    # Optional: the pipeline doesn't measure contact point yet. When it's None it is left
    # out of the prompt entirely, so Claude can neither pick it nor quote it.
    contact_point_cm: Optional[float] = Field(
        default=None,
        description="Ball contact distance in front of the front foot; negative = behind it",
    )

    def measured(self) -> dict[str, float]:
        """Only the metrics that were actually measured (None left out)."""
        return self.model_dump(exclude_none=True)


# Which SwingMetrics field each choosable metric reads.
METRIC_FIELDS: dict[str, str] = {
    "elbow_bend": "elbow_bend_deg",
    "shoulder_turn": "shoulder_turn_deg",
    "wrist_angle": "wrist_angle_deg",
    "contact_point": "contact_point_cm",
}


class CoachCue(BaseModel):
    """What the coach returns. This is the JSON the rest of the app reads."""

    metric: MetricName = Field(description="The one metric to fix")
    fix: str = Field(description="One or two plain sentences: what to change and why, quoting only given numbers")
    cue: str = Field(description="One short spoken sentence the player can act on during the next swing")


SYSTEM_PROMPT = """You are a squash coach. A player has just hit one swing and the code has measured it.

Pick exactly ONE fix, the one that matters most. Coaching priority, highest first:
1. contact_point (where the ball is struck relative to the front foot)
2. shoulder_turn (preparation and rotation)
3. elbow_bend
4. wrist_angle
Only skip a higher-priority metric if its measured value already looks sound.
Some metrics may be missing because they weren't measured. Only pick a metric that appears in the measurements.

Rules:
- Never invent or calculate a number. You may only quote numbers exactly as they appear in the metrics.
- `fix`: one or two plain sentences saying what to change and why.
- `cue`: one short sentence, at most 12 words, spoken to the player before their next swing. No numbers in the cue.
"""

MAX_CUE_WORDS = 12


class CoachError(RuntimeError):
    """The coach could not produce a usable answer."""


# A whole numeric token: optional sign, then 148 / 148.5 / 148. / .148, then optional exponent (1e3).
# The lookbehind stops us reading a number out of the middle of a word or another number.
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


def _numbers_in(text: str) -> list[str]:
    return _NUMBER.findall(text)


def check_only_measured_numbers(result: CoachCue, metrics: SwingMetrics) -> None:
    """Enforce 'code measures, Claude explains': reject any number we did not measure.

    The rules live in coach/numbers.py, shared with the session agent: a number written with a unit
    needs a measured number in that unit (the unit is in the field name, so elbow_bend_deg is in
    degrees and "148 km/h" does not quote it), a written sign must agree ("18 cm behind your foot"
    quotes -18, "+18 cm" does not), rounding is allowed only to the precision written ("148.5"
    does not stand for 148), and spelled-out quantities ("ninety degrees") count. A bare number
    with no unit ("your elbow was 148") may quote any measured number of that size.
    """
    measured = metrics.measured()
    allowed = AllowedNumbers()
    allowed.add_result(measured)
    invented = []
    for found in numbers_in(result.fix + " " + result.cue):
        bare = found.unit is None and not found.count and not found.ratio
        if bare and any(abs(abs(v) - found.value) <= found.tol for v in measured.values()):
            continue
        problem = allowed.problem(found)
        if problem is not None:
            invented.append(problem)
    if invented:
        raise CoachError(f"Coach used numbers that were not measured: {invented}")


def check_metric_was_measured(result: CoachCue, metrics: SwingMetrics) -> None:
    """Claude may only pick a metric we actually measured."""
    if METRIC_FIELDS[result.metric] not in metrics.measured():
        raise CoachError(f"Coach picked {result.metric!r}, which wasn't measured for this swing.")


def check_cue_is_speakable(result: CoachCue) -> None:
    """The cue is said aloud mid-session: one non-empty sentence of at most MAX_CUE_WORDS words."""
    cue = result.cue.strip()
    if not cue:
        raise CoachError("Coach returned an empty cue.")
    # A sentence end (. ! ?) followed by more text means more than one sentence.
    if re.search(r"[.!?]+\s+\S", cue):
        raise CoachError(f"Cue must be one sentence: {cue!r}")
    words = len(cue.split())
    if words > MAX_CUE_WORDS:
        raise CoachError(f"Cue has {words} words; the limit is {MAX_CUE_WORDS}: {cue!r}")
    if any("number" in p for p in cue_problems(cue)):  # the same check as the session agent's cue
        raise CoachError(f"Cue must have no numbers in it: {cue!r}")


def get_cue(metrics: SwingMetrics, client: Optional[anthropic.Anthropic] = None) -> CoachCue:
    """Ask Claude for exactly one fix and a one-sentence cue for these metrics."""
    if client is None:
        client = anthropic.Anthropic(api_key=require_env("ANTHROPIC_API_KEY"))

    try:
        response = client.beta.messages.parse(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": "Measured metrics for this swing:\n"
                    + json.dumps(metrics.measured(), indent=2),
                }
            ],
            output_format=CoachCue,
            output_config={"effort": "low"},
            # If the main model declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.AuthenticationError as exc:
        raise CoachError("Claude rejected the API key. Check ANTHROPIC_API_KEY in .env.local.") from exc
    except anthropic.RateLimitError as exc:
        raise CoachError("Claude is rate limiting us. Wait a few seconds and try again.") from exc
    except anthropic.APIStatusError as exc:
        raise CoachError(f"Claude API error {exc.status_code}.") from exc
    except anthropic.APIConnectionError as exc:
        raise CoachError("Could not reach the Claude API. Check the internet connection.") from exc

    if response.stop_reason == "refusal":
        raise CoachError("Claude declined this request.")
    if response.parsed_output is None:
        raise CoachError(f"Claude returned no usable JSON (stop_reason={response.stop_reason}).")

    result = response.parsed_output
    check_metric_was_measured(result, metrics)
    check_cue_is_speakable(result)
    check_only_measured_numbers(result, metrics)
    return result


# MOCK numbers for trying this out. Not from a real swing.
MOCK_METRICS = SwingMetrics(
    elbow_bend_deg=148,
    shoulder_turn_deg=62,
    wrist_angle_deg=131,
    contact_point_cm=-18,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Get one fix and cue for MOCK swing metrics.")
    parser.add_argument("--speak", action="store_true", help="Read the cue aloud with ElevenLabs")
    args = parser.parse_args()

    print("Using MOCK metrics:", MOCK_METRICS.model_dump_json())
    result = get_cue(MOCK_METRICS)
    print(result.model_dump_json(indent=2))

    if args.speak:
        from coach.voice import VoiceError, play, speak_cue

        # If speech fails, the cue above still stands: report why and stop cleanly.
        try:
            path = speak_cue(result.cue)
        except (VoiceError, RuntimeError) as exc:
            raise SystemExit(f"Voice failed, cue shown above only. {exc}") from None
        print(f"Saved audio to {path}")
        play(path)


if __name__ == "__main__":
    main()
