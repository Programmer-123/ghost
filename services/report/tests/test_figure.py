"""The skeleton figure shows the fix where it is visible (aryan, 15 Dec: the old figure drew the fix at contact,
where a shoulder-turn fix is zero, so the ghost hid under the swing). Owner: aryan."""

from physics.ghost import apply_fix
from physics.tests.swing_factory import make_swing
from report.page import figure_svg


def _sk(fix: str, amount: float) -> dict:
    s = make_swing(y_up=True)
    return {"typical": {"swing": s}, "best": {"swing": make_swing(y_up=True, lean=0.18)},
            "ghost": {"swing": apply_fix(s, fix, amount), "fix": fix}}


def test_a_turn_fix_is_drawn_from_above_in_the_backswing_with_its_size():
    svg = figure_svg(_sk("turn_shoulders_more", 8.0), "8.0°")
    assert "seen from above" in svg and "in your backswing" in svg
    assert "8.0° more shoulder turn" in svg and "marker-end" in svg
    assert "Your best shot, at contact" in svg


def test_an_elbow_fix_is_drawn_from_the_side_with_the_moved_joints_circled():
    svg = figure_svg(_sk("straighten_elbow", 12.0), "12.0°")
    assert "seen from the side" in svg and "<circle" in svg
    assert "12.0° change" in svg and "at the circled joints" in svg
