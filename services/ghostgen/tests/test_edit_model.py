"""The edit, the gate, the ghost file and the model's record. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ghostgen import MOCK, body, checks, edit
from ghostgen import features as ft
from ghostgen.model import GhostModel, ModelError, fit_model, rebuild


def _base_rig(gm, p):
    return ft.Rig(gm.basis, p.tau, gm.torso_m, gm.hand, gm.height_m, p.P, p.w)


def test_g4_edit_equals_the_closed_form_and_gauss_newton_agrees(gm, preps):
    model = gm.factor
    sigma = model.B @ model.B.T + np.diag(model.psi)
    for p, delta in ((preps[0], [0.02, -0.01, 0.03]), (preps[7], [-0.03, 0.02, 0.01])):
        rig = _base_rig(gm, p)
        P = rig.frames(p.w)
        ctx = ft.context(P, rig.tau, gm.hand, gm.height_m)
        a = ft.slopes(rig, P, ctx, ft.LINEAR_FEATURES)
        f0 = ft.quick(P, ctx, gm.hand, ft.LINEAR_FEATURES)
        dense = p.w + sigma @ a.T @ np.linalg.solve(a @ sigma @ a.T, np.array(delta))
        closed = edit.solve_linear(model, rig, ft.LINEAR_FEATURES, f0 + delta, p.w)
        newton = edit.solve(model, rig, ft.LINEAR_FEATURES, f0 + delta, p.w)
        assert np.max(np.abs(closed.w - dense)) <= 1e-8 and np.max(np.abs(newton.w - dense)) <= 1e-8
        assert np.allclose(closed.values, f0 + delta, atol=1e-10) and newton.converged


def test_closed_form_is_refused_for_angles(gm, preps):
    with pytest.raises(edit.EditError, match="closed form is only"):
        edit.solve_linear(gm.factor, _base_rig(gm, preps[0]), ("elbow_deg",), np.array([120.0]), preps[0].w)


def test_g5_ghost_keeps_bones_and_meets_targets_by_the_repos_ruler(gm, preps, swings):
    for i, change in enumerate(checks.CHANGES):
        gh = edit.make_ghost(gm, preps[i], swings[i], change)
        back = json.loads(json.dumps(gh.swing, allow_nan=False))
        from physics.skeleton import to_array

        P = body.hip_centred(to_array(back))
        tau = np.array([f["t"] for f in back["frames"]]) - back["metadata"]["t_hit_s"]
        assert body.bone_error_m(P, gm.bones) <= 1e-6
        nums = ft.repo_numbers(P, tau, gm.hand, gm.height_m)
        hand = ft.hand_at_contact(P, tau, gm.hand)
        for n in change:
            got = nums[n] if n in nums else hand[ft.AXIS[n]]
            tol = {"m": 0.005, "deg": 0.5, "m/s": 0.05}[ft.UNIT[n]]
            assert abs(got - (gh.base[n] + gh.allowed[n])) <= tol, (i, n)
        assert gh.converged and abs(gh.allowed[n]) <= abs(gh.asked[n]) + 1e-12


def test_ghost_with_no_room_is_the_base_on_the_players_bones(gm, preps, swings):
    gh = edit.make_ghost(gm, preps[0], swings[0], {"hand_vs_front_foot_m": 0.0})
    assert np.allclose(gh.w, preps[0].w)
    P = np.array([f["joints"] for f in gh.swing["frames"]])
    want = np.nan_to_num(body.project_bones(preps[0].P, gm.bones, "R")[:, :33])
    assert np.allclose(P, want, atol=1e-8)


def test_own_range_rule_cuts_a_change_and_says_so(gm, preps, swings):
    gh = edit.make_ghost(gm, preps[4], swings[4], {"hand_vs_front_foot_m": 0.40})
    lo, hi = gm.own_range["hand_vs_front_foot_m"]
    assert 0.0 <= gh.allowed["hand_vs_front_foot_m"] <= hi - lo + 1e-9 < 0.40
    assert gh.gate["cut"] and "own range" in gh.gate["notes"][0]
    assert edit.own_range_room(1.0, 0.5, (0.0, 1.2))[0] == pytest.approx(0.2)
    assert edit.own_range_room(1.5, 0.5, (0.0, 1.2))[0] == 0.0  # already past the top: no room
    assert edit.own_range_room(1.5, -0.4, (0.0, 1.2)) == (-0.4, None)  # moving back towards the range is allowed
    assert edit.own_range_room(1.0, 0.5, None) == (0.5, None)


def test_own_range_holds_by_measure_body_on_the_written_ghost_file(gm, preps, swings, tmp_path):
    """The own range is measured on the ruler the ghost is reported on: measure.body, run on the file as written,
    reads each changed feature inside the printed range, or no further out than the base swing."""
    from ghostgen import io
    from physics.skeleton import to_array

    pushes = ({"hand_vs_front_foot_m": 0.30}, {"elbow_deg": 30.0}, {"contact_height_m": -0.25},
              {"stance_deg": -30.0}, {"hand_speed_mps": 3.0}, {"hand_z_m": 0.25, "hand_y_m": 0.2})
    changes = pushes + checks.CHANGES
    tol = {"m": 0.005, "deg": 0.5, "m/s": 0.05}
    checked = cut = 0
    for i, change in enumerate(changes):
        gh = edit.make_ghost(gm, preps[i], swings[i], change)
        path = io.write_json(tmp_path / "s" / "swings" / f"{gh.swing['id']}.json", gh.swing)
        back = io.read_json(path)
        P = body.hip_centred(to_array(back))
        tau = np.array([f["t"] for f in back["frames"]]) - back["metadata"]["t_hit_s"]
        nums = ft.repo_numbers(P, tau, gm.hand, gm.height_m)
        hand = ft.hand_at_contact(P, tau, gm.hand)
        cut += int(gh.gate["cut"])
        for n in change:
            if gh.allowed[n] == 0.0:
                continue
            lo, hi = gm.own_range[n]
            got = float(nums[n] if n in nums else hand[ft.AXIS[n]])
            out_got = max(lo - got, got - hi, 0.0)
            out_base = max(lo - gh.base[n], gh.base[n] - hi, 0.0)
            assert out_got <= out_base + tol[ft.UNIT[n]], (i, n, got, (lo, hi), gh.base[n])
            checked += 1
    assert checked >= 8 and cut >= 3


def test_habit_gate_returns_a_point_inside_or_no_further_out_than_the_base(gm, preps, swings):
    tight = GhostModel.from_dict(gm.to_dict())
    tight.own_range = {}
    cut = 0
    for i in range(12):
        d0 = float(tight.factor.distance2(preps[i].w))
        tight.contour = max(d0 * 1.2, 0.3) if i % 3 else d0 * 0.8  # every third base starts outside
        gh = edit.make_ghost(tight, preps[i], swings[i], {"hand_vs_front_foot_m": 0.06, "contact_height_m": -0.05})
        d2 = gh.gate["habit_d2"]
        assert d2 <= tight.contour * (1 + 1e-6) or d2 <= d0 * (1 + 1e-6)
        if any("habit gate" in n for n in gh.gate["notes"]):
            cut += 1
            assert abs(gh.allowed["hand_vs_front_foot_m"]) < 0.06
    assert cut >= 3


def test_habit_step_stops_at_the_contour(gm, preps):
    m = gm.factor
    inside = m.mu.copy()
    far = m.mu + 6.0 * m.B[:, 0]
    step, was_inside = edit.habit_step(m, inside, far, gm.contour)
    assert was_inside and 0.0 < step < 1.0
    assert float(m.distance2(inside + step * (far - inside))) == pytest.approx(gm.contour, rel=1e-6)
    assert edit.habit_step(m, inside, inside + 1e-3 * m.B[:, 0], gm.contour) == (1.0, True)
    assert edit.habit_step(m, far, far + m.B[:, 0], gm.contour) == (0.0, False)  # outside and moving away
    assert 0.0 < edit.habit_share(m, 2.0) < edit.habit_share(m, 8.0) < 1.0


def test_ghost_file_is_labelled_and_report_only_and_never_measured(gm, preps, swings):
    gh = edit.make_ghost(gm, preps[5], swings[5], {"elbow_deg": 2.0})
    meta = gh.swing["metadata"]
    assert meta["label"] == MOCK and meta["report_only"] is True and meta["source"] == "ghostgen"
    assert meta["base_hit"] == swings[5]["id"] and gh.swing["id"].endswith("-ghostgen")
    assert "MEASURED" not in json.dumps(gh.swing)
    real = GhostModel.from_dict(dict(gm.to_dict(), mock=False))
    assert edit.make_ghost(real, preps[5], swings[5], {"elbow_deg": 2.0}).swing["metadata"]["label"] == "PREDICTED"
    assert len(gh.swing["frames"]) == len(preps[5].tau) and "px" not in gh.swing["frames"][0]


def test_g8_the_repos_readers_read_a_ghost(gm, preps, swings, tmp_path):
    from ghostgen import io

    gh = edit.make_ghost(gm, preps[6], swings[6], {"hand_vs_front_foot_m": 0.01})
    path = io.write_json(tmp_path / "sessions" / "mock" / "swings" / f"{gh.swing['id']}.json", gh.swing)
    got = checks._readers(path, io.read_json(path), tmp_path / "sessions", gm)
    assert len(got) == 8 and all(got.values()), got


def test_make_ghost_errors_say_what_to_do(gm, preps, swings):
    with pytest.raises(edit.EditError, match="no change was asked for"):
        edit.make_ghost(gm, preps[0], swings[0], {})
    with pytest.raises(ft.FeatureError, match="can't be changed here"):
        edit.make_ghost(gm, preps[0], swings[0], {"shoulder_turn_deg": 5.0})


def test_model_record_round_trips_and_carries_its_labels(gm, preps):
    d = gm.to_dict()
    assert d["label"] == MOCK and d["report_only"] is True and "MEASURED" not in json.dumps(d)
    back = GhostModel.from_dict(json.loads(json.dumps(d, allow_nan=False)))
    assert np.allclose(back.factor.B, gm.factor.B) and back.bones == gm.bones and back.own_range == gm.own_range
    assert back.contour == gm.contour and back.ids == gm.ids
    with pytest.raises(ModelError, match="not a ghostgen model file"):
        GhostModel.from_dict({"basis": {}})
    with pytest.raises(ModelError, match="12 or more are needed"):
        fit_model(preps[:5], gm.basis)


def test_rebuild_from_features_meets_them_and_beats_the_mean_swing(gm, planted, basis):
    from ghostgen import evaluate, synthetic
    from ghostgen.basis import grid
    from ghostgen.model import swing_features

    held, z = synthetic.mock_swings(planted, 25, seed=2000, prefix="held")
    rig = ft.canonical(basis, gm.torso_m, "R", planted.height_m)
    g = grid()
    model_err, mean_err = [], []
    for p, zz in zip(checks.prepare_all(held, basis), z):
        f = swing_features(basis, p.w, p.torso_m, "R", planted.height_m, ft.BODY_FEATURES)
        sol = rebuild(gm.factor, rig, f)
        assert sol.converged and sol.miss(ft.BODY_FEATURES) <= edit.ACCEPT  # within 0.5 mm, 0.05 deg, 0.02 m/s
        truth = evaluate.Item(p.id, p.w, g, body.rebuild(basis, planted.weights(zz), g), planted.torso_m, f)
        model_err.append(evaluate.error(body.rebuild(basis, sol.w, g), truth, 47.0)[0])
        mean_err.append(evaluate.error(body.rebuild(basis, gm.factor.mu, g), truth, 47.0)[0])
    assert np.mean(model_err) < 0.2 * np.mean(mean_err)
