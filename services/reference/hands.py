"""Which hand hit each block, and the geometry a left-hander's blocks are measured with.

session.yaml already says `hand: right` or `hand: left` for the session's player
(services/acoustic/geometry.py reads it). A left-handed reference player hitting in a
right-hander's session gets their blocks named in `hands:`, the same way `feeds:` names
one block's feed:

    hand: right                 # the session's own player
    hands:                      # optional: blocks or clips hit with the other hand
      REF-L1: left              # a block name, or a clip's file name with or without its extension
      REF-L2: left
    watch:                      # optional, see watch.py
      crown: right              # the Watch app's Digital Crown setting (default right)

Name a left-hander's blocks REF-L1, REF-L2 and so on, so they read as reference blocks like the
plan's REF-1 and REF-2, and give their rows the left-hander's own player_id (a short id, never a
name). Every loader keeps one player's rows (services/coach/hits.py), so their swings never
enter the session player's range, folds or notebook.

geometry_for() gives the geometry one block is measured with. The phone and the taped cross
stay where they are in the room. The hitting spot and the target, which session.yaml gives from
the forehand side wall, move to the left-hander's forehand side (the left wall). Speeds are
solved in the real court with the real phone: mirroring the phone as well would change how far
each sound travelled. Only the results are mirrored, for display (mirror.py).

acoustic/geometry.py reads only the keys it knows, so `hands:` and `watch:` change nothing for
the session's own player.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from acoustic.geometry import Geometry
from physics.ball import COURT_WIDTH_M

HANDS = ("right", "left")
_CODES = {"right": "right", "left": "left", "r": "right", "l": "left"}


def normalise_hand(value: Any, where: str = "hand") -> str:
    """'right' or 'left' from right, left, R or L in any case (swings say R or L, session.yaml right or left)."""
    hand = _CODES.get(str(value).strip().lower())
    if hand is None:
        raise ValueError(f"{where} must be right or left, not {value!r}")
    return hand


def _session_hand(value: Any, where: str) -> str:
    """A hand written in session.yaml: right or left, spelt out, as acoustic/geometry.py requires."""
    hand = str(value).strip().lower()
    if hand not in HANDS:
        raise ValueError(f"session.yaml: {where} must be right or left, not {value!r}")
    return hand


def _raw(session: Geometry | dict | None) -> dict:
    return session.raw if isinstance(session, Geometry) else (session or {})


def block_hands(session: Geometry | dict | None) -> dict[str, str]:
    """session.yaml's `hands:` map, checked: block or clip name -> right or left. Empty when there is none."""
    per = _raw(session).get("hands") or {}
    if not isinstance(per, dict):
        raise ValueError("session.yaml: hands must map a block or clip name to right or left")
    return {str(k): _session_hand(v, f"hands.{k}") for k, v in per.items()}


def hand_for(session: Geometry | dict | None, block: str | None = None, clip: str | Path | None = None) -> str:
    """The hand that hit one block or clip: its `hands:` entry, else the session's `hand` (right when unsaid).

    A clip matches an entry by its file name, with or without the extension, in any case, or by a
    block name at the end of its name (GhostCapture writes GC_<time>_<block>.mov), as feeds: does.
    """
    per = block_hands(session)
    if block is not None:
        for k, v in per.items():
            if k.strip().lower() == str(block).strip().lower():
                return v
    if clip is not None:
        stem = Path(str(clip)).stem.lower()
        for k, v in per.items():
            if Path(k).stem.lower() == stem:
                return v
        for k, v in per.items():
            if stem.endswith("_" + k.lower()):
                return v
    return _session_hand(_raw(session).get("hand", "right"), "hand")


def _mirror_x(p: np.ndarray) -> np.ndarray:
    q = np.array(p, dtype=float)
    q[0] = COURT_WIDTH_M - q[0]
    return q


def geometry_for(geo: Geometry, hand: str) -> Geometry:
    """The geometry a block hit with `hand` is measured with, in the same session as `geo`.

    The same geometry when the hand is the session's own. For the other hand: the phone and the
    cross keep their places on the court, and the hitting spot and the target are mirrored across
    the court's long centre line (x -> 6.40 - x), because session.yaml gives both from the forehand
    side wall. forehand_x() then measures from the left wall, so a left-hander's wall_x_m and
    contact_x_m come out from their own forehand side, like the session player's.
    """
    hand = normalise_hand(hand)
    if hand == geo.hand:
        return geo
    return dataclasses.replace(geo, hand=hand, contact=_mirror_x(geo.contact), target=_mirror_x(geo.target))


__all__ = ["HANDS", "block_hands", "geometry_for", "hand_for", "normalise_hand"]
