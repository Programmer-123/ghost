"""Contact features: the solver's ruler against the repo's, and its slopes. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from ghostgen import features as ft
from measure.body import chain_length_m
from measure.hit_files import Y_UP

ROUND = {"elbow_deg": 0.0051, "stance_deg": 0.0051, "hand_vs_front_foot_m": 0.000051, "hand_speed_mps": 0.00051,
         "contact_height_m": 0.000051}


@pytest.mark.parametrize("height", [None, 1.78])
def test_quick_features_equal_measure_body_on_raw_frames_and_on_the_fitted_curve(preps, basis, height):
    for p in preps[:12]:
        for P, tau in ((p.P, p.tau), (ft.canonical(basis, p.torso_m, "R", height).frames(p.w), ft.canonical(
                basis, p.torso_m, "R", height).tau)):
            ctx = ft.context(P, tau, "R", height)
            quick = ft.quick(P, ctx, "R", ft.BODY_FEATURES)
            repo = ft.repo_numbers(P, tau, "R", height)
            assert repo["scale_source"] == ctx.source
            for name, v in zip(ft.BODY_FEATURES, quick):
                assert abs(v - repo[name]) <= ROUND[name], name


def test_scale_chain_is_the_repos(preps):
    W = preps[0].P * Y_UP
    assert ft._chain_m(W) == pytest.approx(chain_length_m(W), abs=1e-12)


def test_slopes_match_finite_differences(preps, basis, gm):
    rng = np.random.default_rng(0)
    for rig in (ft.canonical(basis, gm.torso_m, "R", gm.height_m),
                ft.Rig(basis, preps[3].tau, gm.torso_m, "R", gm.height_m, preps[3].P, preps[3].w)):
        w = preps[3].w
        P = rig.frames(w)
        ctx = ft.context(P, rig.tau, "R", gm.height_m)
        jac = ft.slopes(rig, P, ctx, ft.FEATURES)
        big = np.abs(jac).max(axis=1)
        for i in rng.choice(jac.shape[1], 80, replace=False):
            e = np.zeros(jac.shape[1])
            e[i] = 1e-6
            fd = (ft.quick(rig.frames(w + e), ctx, "R", ft.FEATURES) - ft.quick(rig.frames(w - e), ctx, "R",
                    ft.FEATURES)) / 2e-6
            assert np.all(np.abs(fd - jac[:, i]) <= 1e-5 * big + 1e-7)


def test_hand_position_is_linear_in_the_weights(preps, basis, gm):
    rig = ft.canonical(basis, gm.torso_m, "R", gm.height_m)
    a, b = preps[0].w, preps[1].w
    f = lambda w: ft.measure(rig, w, ft.LINEAR_FEATURES)  # noqa: E731
    assert np.allclose(f(0.3 * a + 0.7 * b), 0.3 * f(a) + 0.7 * f(b), atol=1e-12)
    assert np.allclose(f(a), ft.hand_at_contact(rig.frames(a), rig.tau, "R"))


def test_names_are_checked_with_a_reason():
    with pytest.raises(ft.FeatureError, match="top of the backswing"):
        ft.check_names(["shoulder_turn_deg"])
    with pytest.raises(ft.FeatureError, match="not a contact feature"):
        ft.check_names(["wrist_snap"])
    with pytest.raises(ft.FeatureError, match="once only"):
        ft.check_names(["elbow_deg", "elbow_deg"])


def test_a_skeleton_without_its_arm_at_contact_is_refused(preps):
    P = preps[0].P.copy()
    P[:, 16] = np.nan
    with pytest.raises(ft.FeatureError, match="not seen at contact"):
        ft.context(P, preps[0].tau, "R", None)
