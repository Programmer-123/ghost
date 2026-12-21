"""Did the coaching work? The share of balls in the target, before against after, with the speed beside it.
Owner: aryan.

More balls in the target at a lower speed is not an improvement the coach was paid for, so the two are always read
together. The words are the coach page's: "more than luck" is Fisher's exact test at 5%, one sided, and a rise does
not prove that the coaching caused it.

A ball is judged by the film where the film saw it land, and by the coach's own mark otherwise: a ball in the net
never lands, so the film alone would leave it out. Where both exist and differ, the film wins and the difference is
counted out loud, which is also the first real check of the film. When more than one ball in five was judged by
neither, on either side, there is no verdict, because the ones that go missing are not random.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import hypergeom

from . import core

HELD = 0.95  # speed held: the after median is at least this share of the before median
MISSING_MAX = 0.20
MIN_BALLS = 15
XS = 8.23 / 2.0  # singles sideline from the middle (m)


@dataclass(frozen=True)
class Target:
    """A rectangle on the court in rallytrack's metres: x across from the middle, y along from the baseline the phone
    stands behind."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float

    def __post_init__(self) -> None:
        if not (self.x0 < self.x1 and self.y0 < self.y1):
            raise core.KitError("a target needs its left edge before its right one, and its near edge before its far")

    def holds(self, x: float, y: float) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


# As the phone sees them: its right is the hitter's left.
TARGETS = {
    "deep": Target("Deep, anywhere in the singles court", -XS, XS, 0.0, 2.75),
    "deep-left": Target("Deep, the phone's left corner", -XS, -XS + 2.75, 0.0, 2.75),
    "deep-right": Target("Deep, the phone's right corner", XS - 2.75, XS, 0.0, 2.75),
    "in": Target("Anywhere in the singles court", -XS, XS, 0.0, 11.885),
}
BY_HAND = Target("The coach's own target, marked by hand", -1.0, 1.0, 0.0, 1.0)  # no film: only the marks count


def luck(in_before: int, n_before: int, in_after: int, n_after: int) -> float:
    """The chance of an after count at least this good if nothing had changed (Fisher's exact test, one sided)."""
    return float(hypergeom.sf(in_after - 1, n_before + n_after, in_before + in_after, n_after))


def power(p_before: float, p_after: float, balls: int) -> float:
    """How often a real change from p_before to p_after would come out as more than luck with `balls` each time."""
    k = np.arange(balls + 1)
    logs = np.array([math.lgamma(balls + 1) - math.lgamma(i + 1) - math.lgamma(balls - i + 1) for i in k])

    def pmf(p: float) -> np.ndarray:
        p = min(max(p, 1e-9), 1 - 1e-9)
        return np.exp(logs + k * math.log(p) + (balls - k) * math.log(1 - p))

    a, b = pmf(p_before), pmf(p_after)
    good = np.array([[hypergeom.sf(j - 1, 2 * balls, i + j, balls) <= 0.05 for j in k] for i in k])
    return float(a @ good @ b)


def _side(rows: list[dict[str, Any]], target: Target) -> dict[str, Any]:
    land, inside, by_hand, differ = [], 0, 0, 0
    for r in rows:
        mark = r.get("mark") or ""
        if r.get("landing_x_m") is not None:
            good = target.holds(r["landing_x_m"], r["landing_y_m"])
            land.append((r["landing_x_m"], r["landing_y_m"]))
            differ += bool(mark) and good != (mark == "in")
        elif mark:
            good = mark == "in"
            by_hand += 1
        else:
            continue
        inside += good
    n, judged = len(rows), len(land) + by_hand
    v = np.array([r["speed_mps"] for r in rows if r["speed_mps"] is not None], float)
    return {"hits": n, "judged": judged, "by_film": len(land), "by_hand": by_hand, "film_and_hand_differ": differ,
            "in_target": int(inside), "share": round(inside / judged, 4) if judged else None,
            "not_judged": n - judged, "missing_share": round(1 - judged / n, 4) if n else None,
            "speeds_read": int(len(v)), "speed_median_mps": round(float(np.median(v)), 2) if len(v) else None,
            "speed_mph": round(float(np.median(v)) / core.MPH, 1) if len(v) else None,
            "spread_m": round(float(np.sqrt(np.trace(np.cov(np.array(land).T)))), 2) if len(land) > 2 else None}


def compare(rows: list[dict[str, Any]], target: Target, player: str | None = None) -> dict[str, Any]:
    """The before and after sets of one player's joined rows."""
    who = sorted({r["player"] for r in rows})
    if player is None and len(who) > 1:
        raise core.KitError(f"this session has several players ({', '.join(w or 'no name' for w in who)}): name one")
    mine = [r for r in rows if player is None or r["player"] == player]
    b, a = (_side([r for r in mine if r["set"] == s], target) for s in ("before", "after"))
    out: dict[str, Any] = {"schema": "coachkit-report-v1", "report_only": core.REPORT_ONLY,
                           "player": player if player is not None else who[0] if who else "", "target": target.name,
                           "before": b, "after": a}
    labels = {r["label"] for r in mine}
    out["label"] = core.MOCK if core.MOCK in labels else core.PREDICTED if core.PREDICTED in labels else core.MEASURED
    out["luck"] = out["speed_held"] = None
    if min(b["judged"], a["judged"]) < MIN_BALLS:
        out.update(verdict="NOT ENOUGH BALLS", words=f"Each side needs at least {MIN_BALLS} balls judged.")
        return out
    if max(b["missing_share"], a["missing_share"]) > MISSING_MAX:
        out.update(verdict="TOO MANY MISSED", words="More than one ball in five was judged neither by the film nor "
                   "by hand, so there is no verdict. Mark every ball, or move the phone higher and film again.")
        return out
    p = luck(b["in_target"], b["judged"], a["in_target"], a["judged"])
    out["luck"] = round(p, 4)
    if b["speeds_read"] >= MIN_BALLS and a["speeds_read"] >= MIN_BALLS:
        out["speed_held"] = bool(a["speed_median_mps"] >= HELD * b["speed_median_mps"])
    up = p <= 0.05
    count = f"{b['in_target']} of {b['judged']} before, {a['in_target']} of {a['judged']} after"
    if up and out["speed_held"]:
        out.update(verdict="BETTER", words=f"More in the target at the same speed: {count}. More than luck.")
    elif up and out["speed_held"] is False:
        out.update(verdict="MORE IN, SLOWER", words=f"More in the target, but hit slower: {count}. That may be the "
                   "easier ball, not the better swing.")
    elif up:
        out.update(verdict="MORE IN, SPEED UNKNOWN", words=f"More in the target: {count}. The radar did not read "
                   "enough balls to say whether the speed held.")
    else:
        out.update(verdict="NOT SHOWN", words=f"No rise that luck can't explain: {count}.")
    return out
