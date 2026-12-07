"""Report only: how far does the contact point steer the ball? Owner: aryan.

coach/rules_fix.py CONTACT_AIM_DEG_PER_M is ASSUMED: meeting the ball a metre further in front turns the
launch 60 degrees cross-court (6 degrees for 10 cm). The hit table measures both ends of that on every
drive once the wall point exists: hand_vs_front_foot_m from the video, and the launch direction from the
contact point and the wall point. This sets the slope the hits show beside the assumption.

    python -m coach.contact_aim_check <session> [<session> ...] [--block P4]

It only prints. It writes no file (docs/showcase/results.json included) and nothing in the coach reads
it, so no constant, no prediction and no rule changes, whatever it prints. It refuses a trial session.

The method
----------
Rows: real hit tables read through coach.hits.load_table (the player's own rows). A row is used when it is
a clean drive outside a REF block (with --block, in one of those blocks) that has hand_vs_front_foot_m and
a measured launch direction. x is hand_vs_front_foot_m. y is the aim error the RULES aim rule reads
(rules_fix._aim_error_deg), signed so that + is towards the forehand wall, the way AIM_MODELS is.

Two straight lines, each by least squares:

- across the hits: one line through every used hit. With early and late contacts among them (pilot
  recording 4, or a late and an early block together) the contact point spreads wide, and the line reads
  what the instruction did to the ball. Anything else that changed with the instruction (the shoulder
  turn, for one) is in it too.
- within blocks: each block's mean is taken off both numbers first, so only the wander from ball to ball
  inside a block counts. Noise in the measured contact point pulls this slope towards zero.

A line is reported with MIN_HITS hits or more whose contact point spreads MIN_SPREAD_M or more (for the
second line, inside the blocks). Its 80% interval is the usual one for a least-squares slope: Student's t
on the scatter of the balls about the line. It holds the scatter of the balls and nothing else.

What the slope is not: a cause, or a reason to change the coach. A number in RULES changes only by a rule
written down before counted data (docs/showcase/TRIAL_RULES.md), and there is no such rule for this one.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from collections.abc import Iterable
from typing import Any

import numpy as np

from coach.hits import HitTable, HitTableError, finite, is_reference_block, load_mock, load_table
from coach.rules_fix import AIM_MODELS, _aim_error_deg, side_of
from coach.tools import is_blind_table
from measure.session_name import role_of

COLUMN = "hand_vs_front_foot_m"
ASSUMED_SLOPE = AIM_MODELS[COLUMN][0]  # -60 degrees of aim per metre; + aim is towards the forehand wall
ASSUMED_SOURCE = "services/coach/rules_fix.py CONTACT_AIM_DEG_PER_M"
MIN_HITS = 8
MIN_SPREAD_M = 0.03  # the contact point's standard deviation over the hits a line uses
INTERVAL = 0.80
REPORT_ONLY = "REPORT ONLY: nothing in the coach reads this, and no prediction changes"
NEVER_TRIALS = "this check never reads trial data"


class ContactAimError(ValueError):
    """The check can't be run on these hit tables."""


Hit = tuple[str, float, float]  # (block, contact point in m, aim error in degrees towards the forehand wall)


def refuse_trial(session: str) -> None:
    """Raise for a trial session's name, before its hit table is opened."""
    if role_of(session) == "trial" or "trial" in session.lower():
        raise ContactAimError(f"session {session} is a trial session, and {NEVER_TRIALS}")


def used_hits(tables: Iterable[HitTable], blocks: Iterable[str] | None = None) -> tuple[list[Hit], dict[str, Any]]:
    """(the used hits, how many rows were read and why the others were left out)."""
    wanted = {str(b) for b in blocks} if blocks else None
    hits: list[Hit] = []
    dropped: Counter = Counter()
    rows = 0
    for t in tables:
        side = side_of(t)
        for r in t.rows:
            rows += 1
            if is_reference_block(r.get("block")) or r.get("event", "drive") != "drive" or r.get("clean") is not True:
                dropped["not a clean drive of the player's"] += 1
            elif wanted is not None and str(r.get("block")) not in wanted:
                dropped["in another block"] += 1
            elif (x := finite(r.get(COLUMN))) is None or (error := _aim_error_deg(t, r)) is None:
                dropped[f"no {COLUMN} or no measured launch direction"] += 1
            else:
                hits.append((f"{t.session}/{r.get('block')}", x, side * error))
    return hits, {"rows": rows, "used": len(hits), "dropped": dict(dropped.most_common())}


def line(x: np.ndarray, y: np.ndarray, means_removed: int) -> dict[str, Any]:
    """The least-squares slope of y on x, both with their means already taken off (one mean, or one per
    block), and its 80% interval. Not reported with too few hits or too little spread in x."""
    n, df = int(x.size), int(x.size) - means_removed - 1
    if n < MIN_HITS or df < 2:
        return {"reported": False, "hits": n, "why": f"{n} hits with both numbers, and a line needs {MIN_HITS}"}
    spread = math.sqrt(float(x @ x) / (n - means_removed))
    if spread < MIN_SPREAD_M:
        return {"reported": False, "hits": n, "spread_m": spread,
                "why": f"the contact point spreads only {100 * spread:.1f} cm over these hits, and a line needs "
                       f"{100 * MIN_SPREAD_M:g} cm"}
    from scipy import stats  # noqa: PLC0415 - only this line needs it

    slope = float(x @ y) / float(x @ x)
    left = y - slope * x
    half = float(stats.t.ppf(0.5 + INTERVAL / 2.0, df)) * math.sqrt(float(left @ left) / df / float(x @ x))
    low, high = slope - half, slope + half
    return {"reported": True, "hits": n, "spread_m": spread, "slope_deg_per_m": slope, "interval": (low, high),
            "assumed_inside": bool(low <= ASSUMED_SLOPE <= high)}


def check(tables: list[HitTable], blocks: Iterable[str] | None = None) -> dict[str, Any]:
    """Both lines for these hit tables. Raises ContactAimError for a trial session or a mix of MOCK and real."""
    if not tables:
        raise ContactAimError("no hit table was given")
    for t in tables:
        refuse_trial(t.session)
        if is_blind_table(t):
            raise ContactAimError(f"session {t.session} is being run blind (trial blocks T01 to T99 in its table, "
                                  f"or GHOST_BLIND set), and {NEVER_TRIALS}")
    if len({t.mock for t in tables}) > 1:
        raise ContactAimError("MOCK and real hit tables can't be mixed")
    hits, counts = used_hits(tables, blocks)
    by_block: dict[str, list[tuple[float, float]]] = {}
    for b, x, y in hits:
        by_block.setdefault(b, []).append((x, y))
    xs, ys = (np.array([h[i] for h in hits], dtype=float) for i in (1, 2))
    across = (line(xs - xs.mean(), ys - ys.mean(), 1) if hits else
              {"reported": False, "hits": 0, "why": f"no hit has both numbers, and a line needs {MIN_HITS}"})
    inside = [np.array(v, dtype=float) for v in by_block.values() if len(v) >= 2]  # one hit has no wander
    if inside:
        centred = np.concatenate([v - v.mean(axis=0) for v in inside])
        within = line(centred[:, 0], centred[:, 1], len(inside))
    else:
        within = {"reported": False, "hits": 0, "why": f"no block has two hits with both numbers, and a line needs "
                                                       f"{MIN_HITS} hits"}
    return {"label": "MOCK" if tables[0].mock else "MEASURED", "sessions": [t.session for t in tables],
            "blocks": sorted(by_block), "rows": counts, "assumed_deg_per_m": ASSUMED_SLOPE, "across_hits": across,
            "within_blocks": within}


def _line_text(name: str, found: dict[str, Any]) -> str:
    if not found["reported"]:
        return f"{name}: not reported ({found['why']})."
    low, high = found["interval"]
    verdict = "inside" if found["assumed_inside"] else "outside"
    return (f"{name}: {found['slope_deg_per_m']:.0f} degrees of aim per metre, 80% interval {low:.0f} to {high:.0f}, "
            f"from {found['hits']} hits whose contact point spreads {100 * found['spread_m']:.1f} cm. "
            f"The ASSUMED {ASSUMED_SLOPE:g} is {verdict} that interval.")


def render(result: dict[str, Any]) -> str:
    rows = result["rows"]
    dropped = "; ".join(f"{n} {why}" for why, n in rows["dropped"].items()) or "none left out"
    return "\n".join([
        f"Contact point against aim. {REPORT_ONLY}.",
        f"Hits: {result['label']}, sessions {', '.join(result['sessions'])}. Used {rows['used']} of {rows['rows']} "
        f"rows ({dropped}), in {len(result['blocks'])} block{'' if len(result['blocks']) == 1 else 's'}.",
        f"ASSUMED: {ASSUMED_SLOPE:g} degrees of aim per metre of {COLUMN} ({ASSUMED_SOURCE}). + aim is towards the "
        "forehand wall, so a ball met further in front goes cross-court.",
        _line_text("Across the hits", result["across_hits"]),
        _line_text("Within blocks", result["within_blocks"]),
        "The interval holds the scatter of the balls only. Across the hits, anything else that changed with the "
        "instruction is in the slope too. Within blocks, noise in the measured contact point pulls it towards zero.",
    ])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("sessions", nargs="*", help="hit-table sessions to read, for example the pilot's or a data day's")
    ap.add_argument("--block", action="append", help="use only this block (give it again for more blocks)")
    ap.add_argument("--mock", action="store_true", help="read the MOCK hits, to see the printout (every number MOCK)")
    args = ap.parse_args(argv)
    try:
        if args.mock == bool(args.sessions):
            raise ContactAimError("name the sessions to read, or give --mock by itself")
        for name in args.sessions:
            refuse_trial(name)
        tables = [load_mock()] if args.mock else [load_table(name) for name in args.sessions]
        print(render(check(tables, args.block)))
    except (ContactAimError, HitTableError) as exc:
        print(f"contact_aim_check: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
