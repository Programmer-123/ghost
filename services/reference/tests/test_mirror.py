"""reference.mirror: a left-hander put into right-hand space measures, stands, flies and lands like a right-hander.

The left-handers here are made by mirroring right-handed swings (a MOCK factory swing and two real
pipeline swings), so the right-hander's own numbers are the answer each test checks against.
"""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from acoustic.flight import solve_launch
from coach.hit_table import HIT_TABLE_COLUMNS
from coach.measure_extra import stance_open_deg, stroke_side
from physics import metrics, skeleton
from physics.ball import COURT_WIDTH_M, predict_ball_path
from physics.tests.swing_factory import make_swing
from reference.mirror import (FLIP, MIRROR_RULES, MIRRORED, SAME, SWAP, main, mirror_ball_path, mirror_point,
                              mirror_swing, mirror_x, right_hand_row, right_hand_swing, swing_hand)

SERVICES = Path(__file__).resolve().parents[2]
REAL_SWINGS = [SERVICES.parent / "public" / "swings" / name
               for name in ("swing_fh_over_rotation.json", "swing_2116_bh_stereo.json")]


def _factory(y_up: bool = False) -> dict:
    swing = make_swing(y_up=y_up)
    swing["metadata"] = {"hand": "R"}
    return swing


def _sources() -> list[dict]:
    return [_factory(), _factory(y_up=True), *(json.loads(p.read_text(encoding="utf-8")) for p in REAL_SWINGS)]


def _same_number(a, b, tol: float = 1e-6) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return math.isclose(a, b, rel_tol=0, abs_tol=tol)


def test_swap_pairs_every_left_joint_with_its_right_partner():
    assert all(SWAP[SWAP[j]] == j for j in range(33))
    assert SWAP[skeleton.NOSE] == skeleton.NOSE
    pairs = [(skeleton.L_SH, skeleton.R_SH), (skeleton.L_EL, skeleton.R_EL), (skeleton.L_WR, skeleton.R_WR),
             (skeleton.L_PINKY, skeleton.R_PINKY), (skeleton.L_INDEX, skeleton.R_INDEX),
             (skeleton.L_THUMB, skeleton.R_THUMB), (skeleton.L_HIP, skeleton.R_HIP), (skeleton.L_KNEE, skeleton.R_KNEE),
             (skeleton.L_ANKLE, skeleton.R_ANKLE), (skeleton.L_HEEL, skeleton.R_HEEL), (skeleton.L_FOOT, skeleton.R_FOOT)]
    assert all(SWAP[left] == right for left, right in pairs)


def test_the_hitting_wrist_crosses_over_and_the_copy_says_mirrored():
    right = _factory()
    before = copy.deepcopy(right)
    left = mirror_swing(right)
    assert right == before  # the input is never changed
    for fr, fl in zip(right["frames"], left["frames"]):
        x, y, z = fr["joints"][skeleton.R_WR]
        assert fl["joints"][skeleton.L_WR] == [-x, y, z]
        assert fl["racketTip"] == [-fr["racketTip"][0], *fr["racketTip"][1:]]
    assert left["metadata"]["hand"] == "L"
    assert left["metadata"]["mirrored"]["label"] == MIRRORED
    assert left["id"] == "mock-forehand-mirrored"


@pytest.mark.parametrize("index", range(4))
def test_mirroring_twice_gives_the_swing_back(index):
    swing = _sources()[index]
    assert mirror_swing(mirror_swing(swing)) == swing


@pytest.mark.parametrize("index", range(4))
def test_bone_lengths_are_kept(index):
    swing = _sources()[index]
    P, Q = skeleton.to_array(swing), skeleton.to_array(mirror_swing(swing))
    for a, b in skeleton.BONES:
        before = np.linalg.norm(P[:, SWAP[a]] - P[:, SWAP[b]], axis=1)
        np.testing.assert_allclose(np.linalg.norm(Q[:, a] - Q[:, b], axis=1), before, atol=1e-12)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_a_left_hander_measures_like_the_right_hander_it_mirrors(index):
    """physics and the coach measure a left-hander with their left arm; mirrored, the numbers match."""
    right = _sources()[index]
    left = mirror_swing(right)
    mr, ml = metrics.measure(right), metrics.measure(left)
    assert (mr["hand"], ml["hand"]) == ("R", "L")
    for key, value in mr.items():
        if key != "hand":
            assert _same_number(ml[key], value), key
    assert _same_number(stance_open_deg(left), stance_open_deg(right))
    (stroke_r, offset_r), (stroke_l, offset_l) = stroke_side(right), stroke_side(left)
    assert stroke_l == stroke_r and _same_number(offset_l, offset_r)


@pytest.mark.parametrize("index", range(4))
def test_on_court_a_left_hander_stands_where_the_right_hander_does_mirrored(index):
    """Skeleton mirroring and court mirroring agree: placed at their own spot, a left-hander stands
    exactly where the right-hander stands, reflected across the court's centre line."""
    right = _sources()[index]
    left = mirror_swing(right)
    c = right["contactFrame"]
    on_court_r = skeleton.to_court(skeleton.to_array(right), "R", c, (5.4, 7.0))
    on_court_l = skeleton.to_court(skeleton.to_array(left), "L", c, (COURT_WIDTH_M - 5.4, 7.0))
    expected = on_court_r[:, list(SWAP) + [skeleton.RACKET_TIP, skeleton.RACKET_THROAT]].copy()
    expected[..., 0] = COURT_WIDTH_M - expected[..., 0]
    np.testing.assert_allclose(on_court_l, expected, atol=1e-9)


def test_right_hand_swing_leaves_a_right_hander_alone():
    right = _factory()
    assert right_hand_swing(right) is right
    left = mirror_swing(right)
    back = right_hand_swing(left)
    assert back == right and "mirrored" not in back["metadata"]
    shown = right_hand_swing(mirror_swing(mirror_swing(left)))  # a left-hander's swing as a right-hander's
    assert shown["metadata"]["hand"] == "R" and right_hand_swing(shown) is shown


def test_the_hand_given_wins_and_an_unknown_hand_is_refused():
    bare = make_swing()
    with pytest.raises(ValueError, match="which hand"):
        swing_hand(bare)
    assert swing_hand(bare, "left") == "L"
    assert mirror_swing(bare, "left")["metadata"]["hand"] == "R"
    guessed_wrong = _factory()  # the pipeline said R, session.yaml says this block was hit left-handed
    assert swing_hand(guessed_wrong, "left") == "L"
    assert right_hand_swing(guessed_wrong, "left")["metadata"]["hand"] == "R"


def test_lost_joints_flags_and_listed_joints_follow_their_joint():
    joints = [[0.01 * j + 0.1, 0.5, 0.2] for j in range(33)]
    joints[skeleton.L_ANKLE] = [0, 0, 0]  # the pipeline writes a lost joint as [0, 0, 0]
    frame = {"t": 0.0, "joints": joints, "filled": [j == skeleton.L_ANKLE for j in range(33)],
             "visibility": [j / 100 for j in range(33)], "racketTip": None}
    swing = {"id": "s", "fps": 240.0, "contactFrame": 0, "frames": [frame, copy.deepcopy(frame)],
             "metadata": {"hand": "L", "approximatedJoints": [skeleton.L_ANKLE, skeleton.L_FOOT, "racketTip"]}}
    out = mirror_swing(swing)
    f = out["frames"][0]
    assert f["joints"][skeleton.R_ANKLE] == [0.0, 0, 0] and math.copysign(1, f["joints"][skeleton.R_ANKLE][0]) == 1
    assert f["filled"][skeleton.R_ANKLE] and not f["filled"][skeleton.L_ANKLE]
    assert f["visibility"][skeleton.R_ANKLE] == skeleton.L_ANKLE / 100
    assert f["racketTip"] is None
    assert out["metadata"]["approximatedJoints"] == [skeleton.R_ANKLE, skeleton.R_FOOT, "racketTip"]
    broken = copy.deepcopy(swing)
    broken["frames"][1]["joints"].pop()
    with pytest.raises(ValueError, match="frame 1 must have 33 joints"):
        mirror_swing(broken)
    broken = copy.deepcopy(swing)
    broken["frames"][0]["filled"] = [False] * 30
    with pytest.raises(ValueError, match="filled must have 33"):
        mirror_swing(broken)


def test_court_points_and_landing_spots_mirror_across_the_centre_line():
    assert mirror_x(0.8) == 5.6
    assert mirror_point([0.8, 1.2, 0.0]) == [5.6, 1.2, 0.0]
    assert mirror_point((1.0, 7.5)) == [5.4, 7.5]  # a landing spot is [x, z]
    assert mirror_x(mirror_x(0.123)) == 0.123
    with pytest.raises(ValueError):
        mirror_point([1.0])


def test_a_left_handers_drive_mirrors_onto_the_right_handers():
    """The same drive hit from the left-hander's spot towards their wall, mirrored, is the right-hander's."""
    right = predict_ball_path(25.0, 8.0, 6.0, contact=(5.4, 0.6, 7.0))
    left = predict_ball_path(25.0, 8.0, -6.0, contact=(1.0, 0.6, 7.0))
    assert any(e["type"] == "right_wall" for e in right["events"])  # so the wall names really swap
    shown = mirror_ball_path(left)
    assert shown["label"] == "PREDICTED" and shown["mirrored"] is True
    assert (shown["outcome"], shown["frontWallHeightM"]) == (right["outcome"], right["frontWallHeightM"])
    np.testing.assert_allclose(shown["points"], right["points"], atol=2e-3)
    np.testing.assert_allclose(shown["landing"], right["landing"], atol=2e-3)
    assert [e["type"] for e in shown["events"]] == [e["type"] for e in right["events"]]
    np.testing.assert_allclose([e["point"] for e in shown["events"]], [e["point"] for e in right["events"]], atol=2e-3)
    assert mirror_ball_path(shown) == left


def test_every_hit_table_column_has_a_mirror_rule():
    assert set(MIRROR_RULES) == set(HIT_TABLE_COLUMNS)
    assert {rule for rule, _ in MIRROR_RULES.values()} == {SAME, FLIP}
    assert {c for c, (rule, _) in MIRROR_RULES.items() if rule == FLIP} == {"launch_dir_deg", "heading_change_deg"}
    assert all(reason for _, reason in MIRROR_RULES.values())


def test_launch_direction_flips_as_the_rule_says():
    """acoustic/flight.py solves the left-hander's launch in the real court: its direction is the
    right-hander's with the sign changed, and right_hand_row turns it back."""
    right = solve_launch(np.array([5.4, 0.6, 7.0]), np.array([5.9, 1.5, 0.0]), 0.35)
    left = solve_launch(np.array([1.0, 0.6, 7.0]), np.array([0.5, 1.5, 0.0]), 0.35)
    assert right["launch_dir_deg"] > 0 > left["launch_dir_deg"]
    assert left["launch_dir_deg"] == pytest.approx(-right["launch_dir_deg"], abs=1e-4)
    assert left["speed_launch_mps"] == pytest.approx(right["speed_launch_mps"], abs=1e-4)
    row = right_hand_row({"hit_id": "h1", "launch_dir_deg": left["launch_dir_deg"]}, "left")
    assert row["launch_dir_deg"] == pytest.approx(right["launch_dir_deg"], abs=1e-4)


def test_right_hand_row_changes_only_the_flip_columns():
    row = {"hit_id": "h7", "block": "REF-L1", "launch_dir_deg": -4.0, "heading_change_deg": np.float32(-30.0),
           "forearm_roll_deg": 12.0, "wall_x_m": 0.4, "contact_x_m": None, "roll_rate_dps": float("nan"),
           "side_wall_first": False}
    before = dict(row)
    out = right_hand_row(row, "left")
    assert row == before  # the input is never changed
    assert out["launch_dir_deg"] == 4.0 and out["heading_change_deg"] == 30.0
    assert (out["forearm_roll_deg"], out["wall_x_m"], out["contact_x_m"]) == (12.0, 0.4, None)
    assert math.isnan(out["roll_rate_dps"]) and out["side_wall_first"] is False
    assert out["mirrored"] is True
    assert right_hand_row(row, "right") is row
    with pytest.raises(ValueError, match="already in right-hand space"):
        right_hand_row(out, "left")


def test_the_command_writes_only_left_handers_copies(tmp_path, capsys):
    left, right = mirror_swing(_factory()), _factory()
    (tmp_path / "left.json").write_text(json.dumps(left), encoding="utf-8")
    (tmp_path / "right.json").write_text(json.dumps(right), encoding="utf-8")
    out = tmp_path / "out"
    assert main([str(tmp_path / "left.json"), str(tmp_path / "right.json"), "--out", str(out)]) == 0
    written = sorted(p.name for p in out.iterdir())
    assert written == ["left-mirrored.json"]
    assert json.loads((out / "left-mirrored.json").read_text(encoding="utf-8")) == right  # mirrored back exactly
    assert "right-handed already" in capsys.readouterr().out
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    assert main([str(tmp_path / "broken.json"), "--out", str(out)]) == 1


# The coach's one door into this package (Prompt 14's agent tools), and the modules that may open it. The door
# is imported only inside functions, and only when the reference tools are on, so nothing on the right-hand
# measuring path loads this package.
DOOR = Path("coach/reference_tools.py")
DOOR_USERS = {Path("coach/watch_both.py")}  # the watch-both mode, itself imported only when asked
# The measuring step's one exception (DECISIONS.md, 2 Dec): it reads the hand rules, which give a right-hander's
# data back unchanged, and only from inside its functions. Its tests may import them at the top.
HAND_RULES = {"reference.hands", "reference.watch"}


def test_nothing_in_the_right_hand_path_imports_this_package():
    importer = re.compile(r"^([ \t]*)(?:from|import)[ \t]+(reference(?:\.\w+)*)\b", re.M)
    users = {}
    for p in SERVICES.rglob("*.py"):
        rel = p.relative_to(SERVICES)
        if "reference" in rel.parts or ".venv" in p.parts:
            continue
        found = importer.findall(p.read_text(encoding="utf-8", errors="replace"))
        if found:
            users[rel] = found
    assert sorted(rel for rel in users if rel.parts[0] != "measure") == [DOOR]
    for rel, found in users.items():
        if rel.parts[0] != "measure":
            continue
        for indent, module in found:
            assert module in HAND_RULES, (rel, module)
            assert indent or "tests" in rel.parts, (rel, module)  # inside a function, except in its tests
    # Everyone else reaches the door only from inside a function: an indented import, never a top-level one.
    top_level = re.compile(r"^(from|import)\s+(coach\.reference_tools|coach\.watch_both)\b", re.M)
    openers = [p.relative_to(SERVICES) for p in SERVICES.rglob("*.py")
               if "reference" not in p.relative_to(SERVICES).parts and ".venv" not in p.parts
               and "tests" not in p.parts and p.relative_to(SERVICES) not in DOOR_USERS
               and top_level.search(p.read_text(encoding="utf-8", errors="replace"))]
    assert openers == []
