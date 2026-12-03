"""PRO SHAPE's pose on one of your swings for the Ghost 3D view (proshape/overlay.py). Synthetic swings only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from proshape import PHASES
from proshape.compare import compare
from proshape.overlay import SHOWN_AS, ProShapeUnavailable, overlay
from proshape.shape import load_sensitivity
from proshape.skeleton import from_swing_json
from proshape.swings import analyse
from proshape.template import MIN_GROUP_SWINGS, build, swing_record, template_path
from proshape.tests.test_proshape import raw_from_gl, swing_gl, swing_json, y_up_copy

FPS = 120
NOSE, L_SH, R_SH, L_HIP, R_HIP, L_AN = 0, 11, 12, 23, 24, 27


def _records(n: int, group: str, url: str = "https://example.com/clip") -> list[dict[str, Any]]:
    t = np.arange(int(1.4 * FPS)) / FPS
    sens = load_sensitivity()
    out = []
    for k in range(n):
        raw = raw_from_gl(swing_gl(t, contacts=(0.7,), elbow_drop=0.06 + 0.01 * (k % 4)), FPS)
        s = next(s for s in analyse(raw, sens, hand="R", slowdown=1.0, clip_id=f"{group}{k}")["swings"] if s.get("ok"))
        out.append(swing_record(s, {"id": f"{group}{k}", "url": url, "player": "P", "credit": "C", "title": f"Clip {k}",
                                    "group": group}))
    return out


@pytest.fixture(scope="module")
def templates(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An all-pros template from four men's swings and one other, plus a men's template too small to use."""
    folder = tmp_path_factory.mktemp("pro_shape")
    men = _records(4, "men")
    other = _records(1, "unknown", url="javascript:alert(1)")
    all_path = folder / "pro_template.json"
    all_path.write_text(json.dumps(build(men + other)))
    template_path(all_path, "men").write_text(json.dumps(build(men, group="men")))
    return all_path


def your_swing(shift: tuple[float, float, float] = (0.0, 0.0, 0.0), **extra: Any) -> dict[str, Any]:
    t = np.arange(int(1.4 * FPS)) / FPS
    swing = swing_json(swing_gl(t, contacts=(0.7,)), FPS)
    for f in swing["frames"]:
        f["joints"] = [[x + shift[0], y + shift[1], z + shift[2]] for x, y, z in f["joints"]]
    return {"id": "hit-0012", **swing, **extra}


def mid_hip(joints: list) -> np.ndarray:
    return (np.asarray(joints[L_HIP], dtype=float) + np.asarray(joints[R_HIP], dtype=float)) / 2


def test_one_pose_per_phase_at_the_frame_nearest_its_mark_standing_on_your_hips(templates: Path, tmp_path: Path) -> None:
    swing = your_swing()
    out = overlay(swing, "all", template_path=templates, compare_json=tmp_path / "none.json")
    assert out["label"] == SHOWN_AS == "PRO SHAPE · SHAPE ONLY" and out["made_from"] == "pro template"
    assert [p["phase"] for p in out["poses"]] == list(PHASES)
    times = [f["t"] for f in swing["frames"]]
    for pose in out["poses"]:
        assert len(pose["joints"]) == 33
        assert pose["frame"] == int(np.argmin([abs(t - pose["t"]) for t in times]))
        # The pro's hips sit on yours at that frame.
        assert np.allclose(mid_hip(pose["joints"]), mid_hip(swing["frames"][pose["frame"]]["joints"]), atol=2e-3)
    assert [p["frame"] for p in out["poses"]] == sorted(p["frame"] for p in out["poses"])
    assert "no speed, timing or ball flight" in out["note"]


def test_the_pose_moves_with_your_swing_in_the_swing_files_own_axes(templates: Path, tmp_path: Path) -> None:
    here = overlay(your_swing(), "all", template_path=templates, compare_json=tmp_path / "none.json")
    moved = overlay(your_swing(shift=(1.0, 0.0, -0.5)), "all", template_path=templates, compare_json=tmp_path / "none.json")
    for a, b in zip(here["poses"], moved["poses"]):
        assert a["frame"] == b["frame"]
        assert np.allclose(np.asarray(b["joints"]) - np.asarray(a["joints"]), [1.0, 0.0, -0.5], atol=1e-3)


def test_compare_me_with_falls_back_to_all_pros_and_says_why(templates: Path, tmp_path: Path) -> None:
    out = overlay(your_swing(), "men", template_path=templates, compare_json=tmp_path / "none.json")
    assert out["compare_me_with"] == "men" and out["group"] == "all"
    assert f"need {MIN_GROUP_SWINGS}" in out["group_note"] and "all 5 pro swings" in out["group_note"]
    assert overlay(your_swing(), "all", template_path=templates, compare_json=tmp_path / "none.json")["group_note"] == ""


def test_source_links_are_plain_https_only(templates: Path, tmp_path: Path) -> None:
    out = overlay(your_swing(), "all", template_path=templates, compare_json=tmp_path / "none.json")
    urls = [s.get("url") for s in out["sources"]]
    assert urls.count("https://example.com/clip") == 4 and None in urls  # the javascript: link is dropped
    assert all(set(s) <= {"id", "url", "player", "credit", "title", "channel", "license"} for s in out["sources"])


def test_without_the_template_a_compare_json_for_this_swing_is_used(templates: Path, tmp_path: Path) -> None:
    swing = your_swing()
    template = json.loads(templates.read_text())
    saved = compare(from_swing_json(swing, id="hit-0012"), template, load_sensitivity())
    saved_path = tmp_path / "compare.json"
    saved_path.write_text(json.dumps(saved))
    out = overlay(swing, "women", template_path=tmp_path / "missing.json", compare_json=saved_path)
    assert out["made_from"] == "compare.json" and len(out["poses"]) == len(PHASES)
    assert "made with all pros" in out["group_note"]
    assert overlay({**swing, "id": "hit-0012@session-b"}, "all", template_path=tmp_path / "missing.json",
                   compare_json=saved_path)["made_from"] == "compare.json"  # the catalogue's @folder is ignored
    with pytest.raises(ProShapeUnavailable):
        overlay({**swing, "id": "hit-0099"}, "all", template_path=tmp_path / "missing.json", compare_json=saved_path)


def test_a_joint_the_template_never_saw_is_left_out_not_drawn_at_zero(templates: Path, tmp_path: Path) -> None:
    template = json.loads(templates.read_text())
    for phase in PHASES:
        template["phases"][phase]["pose"][0] = [None, None, None]  # the nose, in no pro swing
    path = tmp_path / "pro_template.json"
    path.write_text(json.dumps(template))
    out = overlay(your_swing(), "all", template_path=path, compare_json=tmp_path / "none.json")
    assert all(p["joints"][0] is None and p["joints"][L_HIP] is not None for p in out["poses"])
    json.dumps(out, allow_nan=False)  # what the service sends: no NaN anywhere


def test_bad_group_or_a_backhand_is_refused(templates: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="group must be one of"):
        overlay(your_swing(), "juniors", template_path=templates)
    with pytest.raises(ValueError, match="forehand drives"):
        overlay(your_swing(side="backhand"), "all", template_path=templates)


def test_on_a_y_up_pipeline_swing_the_pro_stands_upright_on_your_hips(templates: Path, tmp_path: Path) -> None:
    """The pipeline writes swings y up. The pro must stand the way you stand there too, not upside down."""
    mp, up = your_swing(), y_up_copy(your_swing())
    a = overlay(mp, "all", template_path=templates, compare_json=tmp_path / "none.json")
    b = overlay(up, "all", template_path=templates, compare_json=tmp_path / "none.json")
    assert [p["frame"] for p in a["poses"]] == [p["frame"] for p in b["poses"]]
    for pa, pb in zip(a["poses"], b["poses"]):
        joints = np.asarray(pb["joints"], dtype=float)
        you = np.asarray(up["frames"][pb["frame"]]["joints"], dtype=float)
        assert np.allclose(mid_hip(pb["joints"]), mid_hip(you), atol=2e-3)
        assert joints[NOSE, 1] > mid_hip(pb["joints"])[1] > joints[L_AN, 1]          # head up, feet down
        assert np.sign(joints[NOSE, 1] - joints[L_AN, 1]) == np.sign(you[NOSE, 1] - you[L_AN, 1])
        # The very pose drawn on the MediaPipe copy, written in the y-up file's axes.
        assert np.allclose(joints, np.asarray(pa["joints"], dtype=float) * [-1, -1, 1], atol=1e-3)


def test_a_compare_json_made_from_a_y_up_swing_is_drawn_upright(templates: Path, tmp_path: Path) -> None:
    up = y_up_copy(your_swing())
    saved = compare(from_swing_json(up, id="hit-0012"), json.loads(templates.read_text()), load_sensitivity())
    assert saved["swing_axes"] == "y-up"
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(saved))
    from_saved = overlay(up, "all", template_path=tmp_path / "missing.json", compare_json=path)
    live = overlay(up, "all", template_path=templates, compare_json=tmp_path / "none.json")
    assert from_saved["made_from"] == "compare.json"
    for a, b in zip(from_saved["poses"], live["poses"]):
        assert np.allclose(np.asarray(a["joints"], dtype=float), np.asarray(b["joints"], dtype=float), atol=1e-3)


def test_a_pose_that_does_not_stand_like_you_is_refused_not_drawn(templates: Path, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """A compare.json made before PRO SHAPE read y-up files the right way up holds an upside-down pose, and one
    made from another copy of the swing faces the other way: neither is sent to the page."""
    import proshape.skeleton as skeleton

    up = y_up_copy(your_swing())
    template = json.loads(templates.read_text())
    with monkeypatch.context() as m:
        m.setattr(skeleton, "is_y_up", lambda world: False)       # the old reading: every file in MediaPipe's axes
        old = compare(from_swing_json(up, id="hit-0012"), template, load_sensitivity())
    old.pop("swing_axes")                                         # old files don't have it
    path = tmp_path / "compare.json"
    path.write_text(json.dumps(old))
    with pytest.raises(ProShapeUnavailable, match="run python -m proshape.compare on this swing again"):
        overlay(up, "all", template_path=tmp_path / "missing.json", compare_json=path)
    # Made from a copy turned half a turn about the vertical (a court copy): the hip lines run opposite ways.
    turned = compare(from_swing_json(y_up_copy(up, turn=(-1.0, 1.0, -1.0)), id="hit-0012"), template,
                     load_sensitivity())
    path.write_text(json.dumps(turned))
    with pytest.raises(ProShapeUnavailable, match="doesn't stand the way you stand"):
        overlay(up, "all", template_path=tmp_path / "missing.json", compare_json=path)
    assert overlay(up, "all", template_path=templates, compare_json=path)["made_from"] == "pro template"


def test_a_hand_checked_template_is_labelled_so_for_the_page(templates: Path, tmp_path: Path) -> None:
    assert overlay(your_swing(), "all", template_path=templates, compare_json=tmp_path / "none.json")["status"] is None
    path = tmp_path / "pro_template.json"
    path.write_text(json.dumps(dict(json.loads(templates.read_text()), hand_checked={"by": "a hand check"})))
    out = overlay(your_swing(), "all", template_path=path, compare_json=tmp_path / "none.json")
    assert out["status"] == "hand-checked, 5 pro swings, not independently validated"
