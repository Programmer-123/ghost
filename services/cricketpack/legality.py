"""The 15 deg elbow rule as a NO-VERDICT rule: Ghost never judges a bowling action. Owner: aryan.

The ICC and MCC elbow rule is tested only in a lab (3D, 18 to 36 deliveries), and markerless pose is off at the
elbow by about as much as the tolerance itself (cricket_bowling.md, guards). So Ghost gives no verdict, names no
elbow number, and has no elbow measure. verdict() always says NO VERDICT, whatever it is handed. The neutral
coach-review note from the research is OFF by default; Ghost has no elbow estimate, so nothing turns it on, and a
caller must ask for it in so many words (show=True). Both texts pass the bowling pack's forbidden-advice check
(tests/test_packs.py).
"""

from __future__ import annotations

from typing import Any

NO_VERDICT = "NO VERDICT"
STATEMENT = ("No verdict on the bowling action. Ghost never judges whether an action meets the Laws of cricket, "
             "measures no elbow angle and names no elbow number. Only an accredited test can assess an action.")
REVIEW_NOTE = ("Your elbow angle is hard to measure from a phone. If a coach or umpire has raised your action, only "
               "an accredited test can assess it.")


def verdict(*_: Any, **__: Any) -> dict[str, Any]:
    """Always NO VERDICT: no input, however measured, gives a judgement on the action."""
    return {"rule": "elbow_15_deg", "status": NO_VERDICT, "verdict": None, "statement": STATEMENT}


def review_note(show: bool = False) -> str | None:
    """The neutral note, only when asked for (OFF by default)."""
    return REVIEW_NOTE if show is True else None


__all__ = ["NO_VERDICT", "REVIEW_NOTE", "STATEMENT", "review_note", "verdict"]
