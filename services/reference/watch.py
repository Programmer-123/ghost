"""The sign of forearm roll on either wrist: the SHOWCASE contract's either-wrist rule, as code.

forearm_roll_deg grows with pronation (the palm turning down, which closes a forehand face)
whichever wrist the watch is on. The watch measures turning about its own x axis, which runs
across the face from 9 o'clock to 3 o'clock, towards the Digital Crown. Worn on the back of the
wrist, that axis lies along the forearm, so roll is turning about x. Which way pronation turns
the watch about x depends on the arm and on which way the crown points:

| wrist | Digital Crown setting | the crown points to | pronation about x |
|-------|-----------------------|---------------------|-------------------|
| right | right                 | the elbow           | +                 |
| right | left                  | the hand            | -                 |
| left  | right                 | the hand            | +                 |
| left  | left                  | the elbow           | -                 |

The setting is the one in the Watch app (General, Watch Orientation), as the wearer reads the
face. With the crown on "right" the sign is + on either wrist. That is aryan's own setting (right
wrist, crown right), so moving the watch to a left-hander's left wrist changes no sign, as long
as the crown points to their hand. Change nothing in the Watch app when moving it: strapped that
way, the face still reads the right way up, and with the settings untouched nothing can have
changed how the watch reports its axes.

A watch worn with the crown on "left" is refused for now. Whether watchOS turns its motion axes
round when the face is flipped hasn't been checked on this watch, and a wrong guess would flip
every roll without any error. To check it: wear the watch that way, hold the calibration pose
(forearm level, palm down), then turn the palm up slowly. The roll from pronation_deg must go down.

session.yaml says it once for the session (`watch: {crown: right}`). The wrist is the racket
wrist of whoever hit the block (hands.hand_for).
"""

from __future__ import annotations

from pathlib import Path

from acoustic.geometry import Geometry
from reference.hands import _raw, hand_for, normalise_hand

CROWN_SIDES = ("right", "left")


def pronation_sign(wrist: str, crown: str = "right") -> int:
    """+1 or -1: multiply the watch's turn about its x axis by this to get pronation as +.

    Raises ValueError for a crown-left watch until it has been checked (see the module docstring).
    """
    wrist = normalise_hand(wrist, "the watch's wrist")
    crown = str(crown).strip().lower()
    if crown not in CROWN_SIDES:
        raise ValueError(f"the watch's crown setting must be right or left, not {crown!r}")
    if crown == "left":
        raise ValueError(
            "a watch worn with the Digital Crown on the left isn't checked yet, so its roll sign is unknown. "
            "Turn it so the crown setting is right (on a left wrist the crown points to the hand), or check "
            "the sign first: calibration pose, then palm up slowly, and the roll must go down.")
    return 1


def pronation_deg(turn_about_x_deg: float, wrist: str, crown: str = "right") -> float:
    """Forearm roll with pronation as +, from the watch's turn about its own x axis."""
    return pronation_sign(wrist, crown) * float(turn_about_x_deg)


def watch_wear(session: Geometry | dict | None, block: str | None = None,
               clip: str | Path | None = None) -> tuple[str, str]:
    """(wrist, crown setting) for one block: the racket wrist of whoever hit it, and session.yaml's watch.crown."""
    watch = _raw(session).get("watch") or {}
    if not isinstance(watch, dict):
        raise ValueError("session.yaml: watch must be a mapping, for example {crown: right}")
    crown = str(watch.get("crown", "right")).strip().lower()
    if crown not in CROWN_SIDES:
        raise ValueError(f"session.yaml: watch.crown must be right or left, not {watch.get('crown')!r}")
    return hand_for(session, block=block, clip=clip), crown


__all__ = ["CROWN_SIDES", "pronation_deg", "pronation_sign", "watch_wear"]
