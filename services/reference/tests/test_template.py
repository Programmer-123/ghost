"""reference.template: the 15-hit minimum and its override, the bands, and the reference drawn at your size."""

from __future__ import annotations

import json

import numpy as np
import pytest

import reference.rows as rows_module
from physics.skeleton import L_HIP, R_HIP, to_array
from reference.features import FEATURE_NAMES, SKELETON_FEATURES, skeleton_features
from reference.mirror import mirror_swing
from reference.normalise import normalise
from reference.synth import synthetic_swing
from reference.template import (BONES, HIP_MID, MIN_FLOOR, MIN_HITS, SH_MID, TemplateError, bone_lengths,
                                build_template, load_template, main, template_path, template_span, template_swing)
from reference.tests.helpers import rows_with, swings_for

COLUMN_FEATURES = ("forearm_roll_at_contact_deg", "peak_rot_dps", "hand_vs_front_foot_m", "elbow_at_contact_deg",
                   "speed_launch_mps", "wall_x_m", "wall_y_m")


@pytest.fixture(scope="module")
def one_swing_template():
    """A template from 15 copies of the same made-up swing, and that swing (contact on the first row's time)."""
    rows = rows_with(15)
    tpl = build_template(rows, swings_for(rows))
    tc = float(rows[0]["t_contact_s"])
    return tpl, synthetic_swing(t_contact_s=tc), tc


def test_the_bones_make_one_tree_over_every_joint():
    children = [b for _, b in BONES]
    assert sorted(children) == sorted([L_HIP, R_HIP, SH_MID] + [j for j in range(33) if j not in (L_HIP, R_HIP)])
    seen = {HIP_MID}
    for a, b in BONES:
        assert a in seen, f"bone {a}-{b} comes before its parent"
        seen.add(b)


def test_fifteen_clean_hits_build_a_template_and_fourteen_are_refused():
    tpl = build_template(rows_with(15))
    assert tpl["clean_hits"] == 15 and tpl["min_hits"] == MIN_HITS == 15 and tpl["override"] is None
    assert tpl["label"] == "MEASURED" and tpl["shown_as"] == "REFERENCE" and tpl["player_id"] == "ref1"
    for name in COLUMN_FEATURES:
        f = tpl["features"][name]
        assert f["n"] == 15 and f["enough"] and f["p10"] <= f["median"] <= f["p90"]
        assert len(f["values"]) == len(f["hits"]) == 15
    assert set(tpl["features"]) == set(FEATURE_NAMES)
    with pytest.raises(TemplateError, match=r"only 14 clean reference hits.*--min 14 \(the override is recorded\)"):
        build_template(rows_with(14))


def test_a_lowered_minimum_is_recorded_and_has_a_floor():
    tpl = build_template(rows_with(12), min_hits=12)
    assert tpl["override"]["min_hits"] == 12 and tpl["override"]["default"] == MIN_HITS
    assert "lowered from 15 to 12" in tpl["override"]["note"]
    assert tpl["features"]["speed_launch_mps"]["enough"]
    for bad in (MIN_FLOOR - 1, True, 12.0):
        with pytest.raises(TemplateError, match="at least 5"):
            build_template(rows_with(12), min_hits=bad)
    assert build_template(rows_with(16), min_hits=16)["override"] is None  # raising it is no override


def test_hits_that_are_not_clean_are_not_counted():
    rows = rows_with(16)
    rows[3]["clean"], rows[9]["clean"] = False, None
    with pytest.raises(TemplateError, match="only 14 clean reference hits \\(of 16\\)"):
        build_template(rows)
    tpl = build_template(rows, min_hits=14)
    assert tpl["clean_hits"] == 14 and tpl["of_hits"] == 16
    for f in tpl["features"].values():
        assert rows[3]["hit_id"] not in f["hits"] and rows[9]["hit_id"] not in f["hits"]


def test_the_skeleton_features_are_the_swings_own(one_swing_template):
    tpl, swing, tc = one_swing_template
    own = skeleton_features(normalise(swing, t_contact_s=tc), {"hand_vs_front_foot_m": 0.27})
    for name in ("elbow_top_deg", "shoulder_turn_top_deg", "wrist_ext_at_contact_deg"):
        assert tpl["features"][name]["median"] == pytest.approx(own[name], abs=1e-6)
        assert tpl["features"][name]["n"] == 15
    # The made-up swing was built with the elbow at 95 degrees and the torso turned 70 at the top of its
    # backswing; proshape's top mark (the hand furthest from contact) lands a little after that.
    assert abs(tpl["features"]["elbow_top_deg"]["median"] - 95.0) < 5.0
    assert abs(tpl["features"]["shoulder_turn_top_deg"]["median"] - 70.0) < 3.0
    assert tpl["phases"]["contact"]["elbow_deg"]["median"] == pytest.approx(150.0, abs=1.0)
    assert tpl["skeleton"]["swings"] == 15 and tpl["left_out"] == {}


def test_the_band_spans_the_reference_hits():
    rows = rows_with(15)
    swings = {r["hit_id"]: synthetic_swing(t_contact_s=float(r["t_contact_s"]), elbow_deg=(120.0, 88.0 + i, 150.0, 120.0))
              for i, r in enumerate(rows)}
    f = build_template(rows, swings)["features"]["elbow_top_deg"]
    values = np.array(f["values"])
    assert f["median"] == pytest.approx(np.median(values))
    assert f["p10"] == pytest.approx(np.percentile(values, 10)) and f["p90"] == pytest.approx(np.percentile(values, 90))
    assert f["p90"] - f["p10"] > 8.0  # the elbow at the top runs over 14 degrees across these swings


def test_the_watch_roll_range_needs_the_watchs_own_samples():
    rows = rows_with(15)
    f = build_template(rows)["features"]["forearm_roll_range_150ms_deg"]
    assert f["n"] == 0 and not f["enough"] and "watch's own samples" in f["why"]
    ranges = {r["hit_id"]: 40.0 + i for i, r in enumerate(rows)}
    f = build_template(rows, roll_ranges=ranges)["features"]["forearm_roll_range_150ms_deg"]
    assert f["n"] == 15 and f["enough"] and f["median"] == pytest.approx(47.0)


def test_hits_without_a_skeleton_still_give_their_columns():
    rows = rows_with(15)
    swings = swings_for(rows[:10])
    swings[rows[9]["hit_id"]] = dict(swings[rows[9]["hit_id"]], frames=swings[rows[9]["hit_id"]]["frames"][:2])
    tpl = build_template(rows, swings)
    assert tpl["left_out"] == {"no skeleton": [r["hit_id"] for r in rows[10:]],
                               "skeleton would not normalise": [rows[9]["hit_id"]]}
    for name in SKELETON_FEATURES:
        f = tpl["features"][name]
        assert f["n"] == 9 and not f["enough"] and "9 of the clean reference hits" in f["why"]
    assert tpl["features"]["speed_launch_mps"]["n"] == 15
    assert tpl["skeleton"] is None and "only 9 clean reference hits have a skeleton" in tpl["why_no_skeleton"]
    with pytest.raises(TemplateError, match="only 9"):
        template_swing(tpl, synthetic_swing())


def test_the_reference_is_drawn_at_your_size_on_your_timing(one_swing_template):
    tpl, _, tc = one_swing_template
    big = synthetic_swing(t_contact_s=tc, size=1.15, backswing_s=0.55, forward_s=0.25)
    ref = template_swing(tpl, big, t_contact_s=tc)
    assert ref["metadata"]["label"] == "REFERENCE" and ref["metadata"]["data_label"] == "MEASURED"
    assert [f["t"] for f in ref["frames"]] == [f["t"] for f in big["frames"]]
    assert ref["contactFrame"] == big["contactFrame"]
    ratio = bone_lengths(normalise(ref, hand="R", t_contact_s=tc).P) / bone_lengths(normalise(big, t_contact_s=tc).P)
    assert np.allclose(ratio, 1.0, atol=1e-3)
    # The reference stands on your hips.
    P, Q = to_array(ref), to_array(big)
    assert np.allclose((P[:, L_HIP] + P[:, R_HIP]) / 2, (Q[:, L_HIP] + Q[:, R_HIP]) / 2, atol=1e-4)


def test_a_template_of_one_swing_drawn_beside_it_gives_it_back(one_swing_template):
    tpl, swing, tc = one_swing_template
    ref = template_swing(tpl, swing, t_contact_s=tc)
    norm = normalise(swing, t_contact_s=tc)
    lo, hi = template_span(tpl)
    inside = (norm.phase >= lo) & (norm.phase <= hi)
    err = np.linalg.norm(to_array(ref)[inside, :33] - to_array(swing)[inside, :33], axis=-1)
    assert np.median(err) < 0.001 and np.max(err) < 0.01  # metres; the template is sampled every 0.05 of phase


def test_frames_outside_the_templates_phase_span_hold_its_end_poses(one_swing_template):
    tpl, swing, tc = one_swing_template
    ref = template_swing(tpl, swing, t_contact_s=tc)
    held = ref["metadata"]["held_frames"]
    assert held["before"] > 0  # the made-up clip starts long before its backswing
    P = to_array(ref)[:, :33]
    assert np.isfinite(P).all()  # no frame is left without a reference
    rel = P - ((P[:, L_HIP] + P[:, R_HIP]) / 2)[:, None, :]
    first = held["before"]
    assert np.allclose(rel[:first], rel[first], atol=1e-4)  # one pose, carried along on your hips
    lo, hi = template_span(tpl)
    assert ref["metadata"]["phase_span"] == [lo, hi] and lo < 0 < 3 < hi


def test_a_left_hander_gets_a_left_handed_reference(one_swing_template):
    tpl, swing, tc = one_swing_template
    right = template_swing(tpl, swing, t_contact_s=tc)
    left = template_swing(tpl, synthetic_swing(hand="L", t_contact_s=tc), hand="L", t_contact_s=tc)
    assert left["metadata"]["hand"] == "L"
    assert np.allclose(to_array(left)[:, :33], to_array(mirror_swing(right, "R"))[:, :33], atol=1e-9)


def test_template_files_live_under_the_session(tmp_path):
    path = template_path("2026-12-05-data1", "ref1", tmp_path)
    assert path == tmp_path / "2026-12-05-data1" / "reference" / "template-ref1.json"
    assert load_template("2026-12-05-data1", "ref1", tmp_path) is None
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"kind": "reference template"}), encoding="utf-8")
    assert load_template("2026-12-05-data1", "ref1", tmp_path) == {"kind": "reference template"}


def test_the_command_builds_the_mock_template_and_refuses_too_few(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(rows_module, "PROCESSED_SESSIONS", tmp_path / "none")  # no session on file: MOCK
    monkeypatch.delenv("GHOST_SESSION", raising=False)
    out = tmp_path / "template.json"
    assert main(["--out", str(out)]) == 0
    tpl = json.loads(out.read_text(encoding="utf-8"))
    assert tpl["label"] == "MOCK" and tpl["clean_hits"] == 18 and tpl["of_hits"] == 20
    assert tpl["skeleton"] is not None and tpl["override"] is None
    assert "MOCK reference template for ref1" in capsys.readouterr().out
    assert main(["--out", str(out), "--min", "19"]) == 2
    assert "only 18 clean reference hits" in capsys.readouterr().err
    assert main(["--out", str(out), "--min", "10"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["override"]["min_hits"] == 10
