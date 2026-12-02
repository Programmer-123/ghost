"""The blind trial's fixes in the ghost: contact timing (contact_shift) and the racket face (wrist_roll).

The swing is mock data from swing_factory. On it the hitting wrist moves away from +z through
contact, so turned_swing() turns it half a turn about the vertical to make the hand move
towards the front wall (+z) through contact, the way a real drive does.
"""

import copy

import numpy as np
import pytest

from physics.ghost import CONTACT_MAX_SHIFT_MS, EDITS, FIXES, apply_fix, edit_swing
from physics.metrics import contact_frame, front_foot, hand_vs_front_foot
from physics.skeleton import ARM, L_ANKLE, R_ANKLE, bone_lengths, to_array, up_vector
from physics.tests.swing_factory import make_swing

WRIST = ARM["R"]["wr"]


@pytest.fixture(scope="module")
def good():
    return make_swing()


def turned_swing(y_up: bool = False) -> dict:
    """The mock swing turned 180 deg about the vertical: its hand now moves towards +z through contact."""
    s = copy.deepcopy(make_swing(y_up=y_up))
    flip = np.array([-1.0, 1.0, -1.0])
    for f in s["frames"]:
        f["joints"] = (np.asarray(f["joints"]) * flip).tolist()
        for key in ("racketTip", "racketThroat"):
            if f.get(key) is not None:
                f[key] = (np.asarray(f[key]) * flip).tolist()
    return s


def ahead(swing: dict) -> float:
    P = to_array(swing)
    return hand_vs_front_foot(P, "R", contact_frame(swing, P, "R"), up_vector(P))


# ---- the measurement --------------------------------------------------------------------

def test_front_foot_is_the_ankle_nearer_the_front_wall_and_level_feet_go_to_the_usual_foot(good):
    P = to_array(good)
    c, up = contact_frame(good, P, "R"), up_vector(P)
    assert front_foot(P, "R", c, up) == L_ANKLE  # level feet: a right-hander's left foot leads
    assert front_foot(P, "L", c, up) == R_ANKLE
    Q = P.copy()
    Q[c, R_ANKLE, 2] += 0.3  # the right foot steps towards the front wall
    assert front_foot(Q, "R", c, up) == R_ANKLE
    Q[c, R_ANKLE] = np.nan
    assert front_foot(Q, "R", c, up) == L_ANKLE


def test_hand_vs_front_foot_is_the_wrist_ahead_of_the_front_ankle_along_the_floor(good):
    P = to_array(good)
    c, up = contact_frame(good, P, "R"), up_vector(P)
    assert hand_vs_front_foot(P, "R", c, up) == pytest.approx(P[c, WRIST, 2] - P[c, L_ANKLE, 2])
    Q = P.copy()
    Q[:, :, 1] += 0.5  # height never counts
    assert hand_vs_front_foot(Q, "R", c, up) == pytest.approx(hand_vs_front_foot(P, "R", c, up))
    Q[c, WRIST] = np.nan
    assert np.isnan(hand_vs_front_foot(Q, "R", c, up))


# ---- contact_shift ------------------------------------------------------------------------

@pytest.mark.parametrize("y_up", [False, True], ids=["y-down", "y-up"])
@pytest.mark.parametrize("size", [0.05, 0.2, -0.1, -0.3])
def test_contact_shift_is_measured_at_its_exact_size(y_up, size):
    for swing in (make_swing(y_up=y_up), turned_swing(y_up)):
        assert ahead(edit_swing(swing, {"contact_shift": size})) == pytest.approx(ahead(swing) + size, abs=1e-6)


@pytest.mark.parametrize("fix,sign", [("contact_forward", +1), ("contact_back", -1)])
def test_contact_fixes_move_the_contact_point_their_way(good, fix, sign):
    assert ahead(apply_fix(good, fix, 0.12)) == pytest.approx(ahead(good) + sign * 0.12, abs=1e-6)


def test_meeting_the_ball_further_in_front_means_swinging_earlier_on_a_forward_moving_hand():
    swing = turned_swing()
    forward = apply_fix(swing, "contact_forward", 0.1)["edits"][-1]
    back = apply_fix(swing, "contact_back", 0.1)["edits"][-1]
    assert forward["id"] == "contact_shift" and forward["timeShiftMs"] > 0  # + = the ghost swings earlier
    assert back["timeShiftMs"] < 0
    assert abs(forward["timeShiftMs"]) < 30  # 10 cm is a few ms at drive speed


def test_the_ball_still_arrives_at_the_same_frame_and_the_replay_never_jumps(good):
    ghost = apply_fix(good, "contact_back", 0.3)
    assert ghost["contactFrame"] == good["contactFrame"] and len(ghost["frames"]) == len(good["frames"])
    P0, P1 = to_array(good), to_array(ghost)
    step0 = np.linalg.norm(np.diff(P0[:, WRIST], axis=0), axis=1).max()
    step1 = np.linalg.norm(np.diff(P1[:, WRIST], axis=0), axis=1).max()
    assert step1 <= 1.6 * step0  # the ramp may speed the replay up by at most half again: no jump
    assert np.abs(P1[0] - P0[0]).max() < 0.01  # the clip starts almost exactly as played


def test_contact_shift_never_stretches_a_bone(good):
    lengths = bone_lengths(to_array(good), "R")[0]  # the mock's bones are the same in every frame
    for size in (0.3, -0.45):
        L = bone_lengths(to_array(edit_swing(good, {"contact_shift": size})), "R")
        assert (L <= lengths + 1e-9).all()  # interpolating can only shorten a turning bone...
        assert (L >= 0.99 * lengths).all()  # ...and only by its chord in one frame


def test_a_fault_and_its_fix_bring_the_contact_point_back(good):
    late = edit_swing(good, {"contact_shift": -0.15})
    fixed = apply_fix(late, "contact_forward", 0.15)
    assert ahead(fixed) == pytest.approx(ahead(good), abs=1e-6)
    c = good["contactFrame"]
    assert np.abs(to_array(fixed)[c] - to_array(good)[c]).max() < 0.01  # the contact pose is back within 1 cm


def test_a_contact_point_the_hand_never_reaches_is_refused_with_its_reach(good):
    with pytest.raises(ValueError, match=f"can't move the contact point.*within {CONTACT_MAX_SHIFT_MS:g} ms"):
        apply_fix(good, "contact_forward", 0.49)
    with pytest.raises(ValueError, match="within"):
        apply_fix(good, "contact_forward", EDITS["contact_shift"]["max_abs"] + 0.01)


def test_contact_shift_needs_the_wrist_and_a_foot_at_contact(good):
    s = copy.deepcopy(good)
    c = good["contactFrame"]
    for j in (L_ANKLE, R_ANKLE):
        s["frames"][c]["joints"][j] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="isn't visible at contact"):
        apply_fix(s, "contact_forward", 0.1)


def test_a_lost_point_stays_lost_and_never_spreads(good):
    s = copy.deepcopy(good)
    s["frames"][40]["joints"][WRIST] = [0.0, 0.0, 0.0]  # in the fully shifted part of the swing
    out = edit_swing(s, {"contact_shift": 0.2})
    finite = np.isfinite(to_array(out)).all(axis=2)
    lost = np.argwhere(~finite)
    assert len(lost) <= 1 and all(j == WRIST for _, j in lost)  # at most the one moved frame
    if len(lost):
        assert abs(lost[0][0] - 40) <= 12  # moved by the time shift (under 50 ms), not elsewhere


def test_the_input_is_never_mutated(good):
    snapshot = copy.deepcopy(good)
    apply_fix(good, "contact_forward", 0.1)
    assert good == snapshot


# ---- the racket face ----------------------------------------------------------------------

@pytest.mark.parametrize("fix,sign", [("close_face", +1.0), ("open_face", -1.0), ("firm_wrist", -1.0)])
def test_face_fixes_roll_the_forearm_and_move_no_joint(good, fix, sign):
    out = apply_fix(good, fix, 10)
    assert FIXES[fix] == ("wrist_roll", sign)
    assert out["edits"] == [{"id": "wrist_roll", "size": sign * 10, "unit": "deg"}]
    np.testing.assert_array_equal(to_array(out), to_array(good))  # the camera can't see roll
