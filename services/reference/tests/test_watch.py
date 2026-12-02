"""reference.watch: forearm roll's sign on either wrist, checked against the anatomy with vectors.

World axes for the arm: X forward (the forearm points forward, palm up to start), Y to the player's
left, Z up. Only two facts go in. Palm up, the thumb points away from the body, and pronation turns
the palm down by taking the thumb over the top towards the body's middle. Reading a watch, the
forearm lies across the chest and 3 o'clock on the face is on the wearer's right. Everything else
is worked out here.
"""

from __future__ import annotations

import numpy as np
import pytest

from reference.watch import pronation_deg, pronation_sign, watch_wear

FORWARD, LEFT, UP = np.eye(3)


def _rot(axis: np.ndarray, ang: float) -> np.ndarray:
    """Rotation matrix for a turn of `ang` radians about the unit vector `axis` (right-hand rule)."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(ang) * k + (1 - np.cos(ang)) * (k @ k)


def _pronation_axis(wrist: str) -> np.ndarray:
    """The direction of the forearm's turn vector during pronation, found from the thumb's path."""
    thumb_palm_up = -LEFT if wrist == "right" else LEFT  # away from the body's middle
    for axis in (FORWARD, -FORWARD):
        if np.allclose(_rot(axis, np.pi / 2) @ thumb_palm_up, UP):  # the quarter turn lifts it over the top
            return axis
    raise AssertionError("no quarter turn about the forearm lifts the thumb over the top")


def _crown_points_to(wrist: str, crown: str) -> str:
    """'hand' or 'elbow' for the Watch app's Digital Crown setting, as the wearer reads the face."""
    towards_hand = LEFT if wrist == "right" else -LEFT  # across the chest, the right hand points left
    crown_side = -LEFT if crown == "right" else LEFT  # 3 o'clock on the wearer's right
    return "hand" if crown_side @ towards_hand > 0 else "elbow"


def _turn_about_watch_x(wrist: str, crown: str) -> float:
    """What the watch reads about its x axis (towards the crown) while the forearm pronates."""
    watch_x = FORWARD if _crown_points_to(wrist, crown) == "hand" else -FORWARD
    omega = 5.0 * _pronation_axis(wrist)  # rad/s, pronating
    return float(omega @ watch_x)


def test_the_anatomy_behind_the_table():
    assert np.allclose(_pronation_axis("right"), -FORWARD)  # a right forearm pronates clockwise seen from the hand
    assert np.allclose(_pronation_axis("left"), FORWARD)
    assert {(w, c): _crown_points_to(w, c) for w in ("right", "left") for c in ("right", "left")} == {
        ("right", "right"): "elbow", ("right", "left"): "hand", ("left", "right"): "hand", ("left", "left"): "elbow"}


@pytest.mark.parametrize("wrist", ["right", "left"])
def test_crown_right_reads_pronation_as_plus_on_either_wrist(wrist):
    turn = _turn_about_watch_x(wrist, "right")
    assert turn > 0
    assert pronation_sign(wrist, "right") == 1
    assert pronation_deg(turn, wrist, "right") > 0


@pytest.mark.parametrize("wrist", ["right", "left"])
def test_crown_left_would_read_it_the_other_way_so_it_is_refused(wrist):
    assert _turn_about_watch_x(wrist, "left") < 0  # if watchOS keeps its axes when the face is flipped
    with pytest.raises(ValueError, match="isn't checked"):
        pronation_sign(wrist, "left")


def test_moving_the_watch_to_a_left_handers_wrist_keeps_the_sign():
    """aryan wears it on his right wrist with the crown setting on right; the left-hander on their left."""
    assert np.sign(_turn_about_watch_x("right", "right")) == np.sign(_turn_about_watch_x("left", "right"))
    assert pronation_deg(12.5, "left") == pronation_deg(12.5, "right") == 12.5


def test_bad_watch_settings_are_refused():
    assert pronation_sign("R") == pronation_sign("l") == 1
    with pytest.raises(ValueError):
        pronation_sign("both")
    with pytest.raises(ValueError, match="right or left"):
        pronation_sign("right", "top")


def test_watch_wear_takes_the_blocks_hand_and_the_sessions_crown():
    session = {"hand": "right", "hands": {"REF-L1": "left"}, "watch": {"crown": "right"}}
    assert watch_wear(session) == ("right", "right")
    assert watch_wear(session, block="REF-L1") == ("left", "right")
    assert watch_wear(session, clip="GC_20261205-1015_REF-L1.mov") == ("left", "right")
    assert watch_wear({"hand": "right"}) == ("right", "right")  # no watch: key means crown right
    assert watch_wear({"watch": {"crown": "Left"}}) == ("right", "left")  # read as written; pronation_sign refuses it
    with pytest.raises(ValueError, match="watch.crown"):
        watch_wear({"watch": {"crown": "up"}})
    with pytest.raises(ValueError, match="watch must be a mapping"):
        watch_wear({"watch": "right"})
