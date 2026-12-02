"""reference.hands: which hand hit each block, and a left-hander's geometry with the phone kept in place."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from acoustic.geometry import geometry_from_dict
from physics.ball import COURT_WIDTH_M
from reference.hands import block_hands, geometry_for, hand_for, normalise_hand

# A right-hander's session with a left-handed reference player's blocks. MOCK numbers. The phone
# stands in a back corner, so mirroring it would move it.
SESSION = {
    "session": "2026-12-05-data1",
    "hand": "right",
    "player": "player1",
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 0.6, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
    "target": {"from_forehand_wall_m": 0.8, "height_m": 1.78},
    "cross": {"from_forehand_wall_m": 1.5, "height_m": 1.0},
    "feed": "tap",
    "hands": {"REF-L1": "left", "GC_0930_REF-L2.mov": "left"},
    "watch": {"crown": "right"},
}


def test_a_block_takes_its_own_hand_and_everything_else_the_sessions():
    assert hand_for(SESSION) == "right"
    assert hand_for(SESSION, block="REF-L1") == "left"
    assert hand_for(SESSION, block=" ref-l1 ") == "left"
    assert hand_for(SESSION, block="REF-1") == "right"  # a right-handed reference player
    assert hand_for(SESSION, block="B03") == "right"
    assert hand_for(SESSION, clip="GC_20261205-101500_REF-L1.mov") == "left"  # a block name at the end
    assert hand_for(SESSION, clip="gc_0930_ref-l2") == "left"  # the file name, any case, no extension
    assert hand_for(SESSION, clip="GC_20261205-101500_B03.mov") == "right"
    assert hand_for(geometry_from_dict(SESSION), block="REF-L1") == "left"
    assert hand_for(None) == "right"
    assert hand_for({"hand": "left"}, block="B01") == "left"
    assert block_hands(SESSION) == {"REF-L1": "left", "GC_0930_REF-L2.mov": "left"}


def test_bad_hands_are_refused_when_read():
    with pytest.raises(ValueError, match="hands.REF-L1"):
        hand_for({"hands": {"REF-L1": "lefty"}})
    with pytest.raises(ValueError, match="hands.REF-L1"):
        hand_for({"hands": {"REF-L1": "L"}})  # session.yaml spells it out, as acoustic/geometry.py does
    with pytest.raises(ValueError, match="hands must map"):
        hand_for({"hands": ["REF-L1"]})
    with pytest.raises(ValueError, match="hand must be right or left"):
        hand_for({"hand": "both"})
    assert (normalise_hand("R"), normalise_hand(" l "), normalise_hand("Left")) == ("right", "left", "left")
    with pytest.raises(ValueError):
        normalise_hand("x")


def test_the_new_keys_change_nothing_for_the_sessions_own_player():
    plain = {k: v for k, v in SESSION.items() if k not in ("hands", "watch")}
    a, b = geometry_from_dict(SESSION), geometry_from_dict(plain)
    assert (a.hand, a.session, a.temperature_c, a.tape_unc_m) == (b.hand, b.session, b.temperature_c, b.tape_unc_m)
    for name in ("phone", "contact", "target", "cross"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_the_sessions_own_hand_keeps_its_geometry():
    geo = geometry_from_dict(SESSION)
    assert geometry_for(geo, "right") is geo
    assert geometry_for(geo, "R") is geo
    lefty_session = geometry_from_dict({**SESSION, "hand": "left"})
    assert geometry_for(lefty_session, "left") is lefty_session


def test_a_left_handers_block_keeps_the_phone_and_mirrors_the_drill():
    geo = geometry_from_dict(SESSION)
    before = copy.deepcopy((geo.contact, geo.target))
    lg = geometry_for(geo, "left")
    assert lg.hand == "left"
    np.testing.assert_array_equal(lg.phone, geo.phone)
    np.testing.assert_array_equal(lg.cross, geo.cross)
    np.testing.assert_allclose(lg.contact, [COURT_WIDTH_M - geo.contact[0], geo.contact[1], geo.contact[2]])
    np.testing.assert_allclose(lg.target, [COURT_WIDTH_M - geo.target[0], geo.target[1], 0.0])
    # The left-hander hits 1.0 m from their own forehand wall (the left wall) and aims 0.8 m from it.
    assert lg.contact[0] == pytest.approx(1.0) and lg.forehand_x(lg.contact[0]) == pytest.approx(1.0)
    assert lg.forehand_x(lg.target[0]) == pytest.approx(0.8)
    # A ball 0.5 m from the left wall is 0.5 m from their forehand wall: its wall_x_m equals the
    # right-hander's for the mirrored ball.
    assert lg.forehand_x(0.5) == pytest.approx(geo.forehand_x(COURT_WIDTH_M - 0.5)) == pytest.approx(0.5)
    np.testing.assert_array_equal(geo.contact, before[0])  # the session's own geometry is untouched
    np.testing.assert_array_equal(geo.target, before[1])


def test_a_separate_left_handed_session_gives_the_same_geometry():
    """Writing the left-hander's own session.yaml (tape from the left wall) gives what geometry_for gives."""
    own = copy.deepcopy({k: v for k, v in SESSION.items() if k != "hands"})
    own["hand"] = "left"
    own["phone"]["from_forehand_wall_m"] = COURT_WIDTH_M - SESSION["phone"]["from_forehand_wall_m"]
    own["cross"]["from_forehand_wall_m"] = COURT_WIDTH_M - SESSION["cross"]["from_forehand_wall_m"]
    a, b = geometry_from_dict(own), geometry_for(geometry_from_dict(SESSION), "left")
    assert a.hand == b.hand == "left"
    for name in ("phone", "contact", "target", "cross"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-12)


def test_speeds_are_solved_with_the_real_phone():
    """The drill is mirrored, so the ball's path is as long; the sound's path to the corner phone is not."""
    geo = geometry_from_dict(SESSION)
    right, left = geo.distances(), geometry_for(geo, "left").distances()
    assert left["d1_m"] == pytest.approx(right["d1_m"])  # contact to target
    assert left["d2_m"] - right["d2_m"] > 1.0  # contact to phone: the left-hander is across the court from it
    assert left["d3_m"] - right["d3_m"] > 1.0  # target to phone
