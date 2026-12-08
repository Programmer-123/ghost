"""A small fast version of each simulation bar, scoring, the pro-data rule, and the package's fences. Owner: aryan."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from ghostgen import MOCK, body, checks, evaluate, prodata, synthetic
from ghostgen import factor as fa
from ghostgen import features as ft
from ghostgen.model import swing_features

PKG = Path(__file__).resolve().parents[1]
SERVICES = PKG.parent


def _by_id(rows):
    return {c.id: c for c in rows}


@pytest.fixture(scope="module")
def sim():
    return _by_id(checks.simulate(sets=2, held=25))


def test_g1_subspace_within_ten_degrees_at_sixty_swings(sim):
    assert max(sim["G1"].numbers["angles_deg"]) < 10.0 and sim["G1"].verdict == checks.PASS
    assert sim["G1r"].numbers["ranks"] == [3, 3]


@pytest.mark.xfail(strict=True, reason="G2 FAILS at 60 swings: the loadings are estimated freely from 60 noisy swings, "
                                       "which costs about half again of the oracle's error")
def test_g2_rebuild_error_within_1_3_of_the_oracle_at_sixty_swings(sim):
    assert sim["G2"].numbers["model_cm"] <= 1.3 * sim["G2"].numbers["oracle_cm"]


def test_g2_model_is_far_better_than_the_mean_swing_and_within_twice_the_oracle(sim):
    n = sim["G2"].numbers
    assert n["oracle_cm"] <= n["model_cm"] <= 2.0 * n["oracle_cm"] and n["model_cm"] < 0.2 * n["mean_swing_cm"]


def test_the_oracles_noise_term_matches_the_noise_the_fits_carry(sim):
    """G2's oracle is only a fair bar if its psi is the fitted weights' true noise: the ratio must sit near 1."""
    assert 0.8 <= sim["G2o"].numbers["ratio"] <= 1.25


def test_g3_gate_rate_on_held_out_swings(planted, preps):
    """The fast version works on weights: the planted model plus the noise a fit from a hit's frames carries.
    validate's G3 goes through the frames themselves. One training set alone strays widely, so eight are pooled."""
    orc = checks.oracle(planted, preps[0].tau)
    out = []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        def draw(n: int) -> np.ndarray:
            noise = rng.normal(size=(n, len(orc.psi))) * np.sqrt(orc.psi)  # noqa: B023
            return planted.weights(rng.normal(size=(n, 3))) + noise  # noqa: B023

        out += (fa.fit(draw(60), 3).distance2(draw(100)) > fa.contour(3, 60)).tolist()
    assert 0.05 <= np.mean(out) <= 0.15


def test_g7_uneven_frames_alone_barely_change_the_trajectory(planted):
    # true by construction: the MOCK curves lie inside the basis; curves the basis cannot draw are not tested
    worst, _, _ = checks._thinned_change(planted, 8, 0.0)
    assert max(worst) < 0.02


@pytest.mark.xfail(strict=True, reason="G7 FAILS read the strict way (5 mm pose noise, largest change anywhere, worst "
                                       "swing): a quarter of the frames carries twice the noise at the window's ends")
def test_g7_strict_reading_with_pose_noise(planted):
    assert max(checks._thinned_change(planted, 40, synthetic.NOISE_M)[0]) < 0.02


def test_check_rows_carry_labels_and_report_only(sim):
    for c in sim.values():
        d = c.to_dict()
        assert d["label"] == MOCK and d["report_only"] is True and c.verdict in (checks.PASS, checks.FAIL,
                checks.REPORT)
        assert c.id in c.line() and (c.bar == "none" or c.bar in c.line())


def test_mock_swings_are_seeded_thinned_like_a_real_hit_and_labelled(planted):
    a, za = synthetic.mock_swings(planted, 3, seed=5)
    b, zb = synthetic.mock_swings(planted, 3, seed=5)
    assert a == b and np.array_equal(za, zb) and a != synthetic.mock_swings(planted, 3, seed=6)[0]
    s = a[0]
    tau = np.array([f["t"] for f in s["frames"]]) - s["metadata"]["t_hit_s"]
    steps = np.round(np.diff(tau) * 240).astype(int)
    assert set(steps[(tau[:-1] >= -0.15) & (tau[1:] <= 0.10)]) == {1} and set(steps[tau[1:] < -0.16]) == {4}
    assert s["metadata"]["label"] == MOCK and s["metadata"]["synthetic"] is True
    from physics.skeleton import BONES

    P = synthetic.kinematic(np.linspace(-0.4, 0.25, 50), reach=1.0, height=-1.0, tempo=0.5)
    assert max(np.ptp(np.linalg.norm(P[:, i] - P[:, j], axis=1)) for i, j in BONES) < 1e-9
    assert planted.B.shape == (body.N_PTS * 3 * 16, 3)


def test_scoring_basics(preps, basis, planted, swings):
    assert evaluate.frame_weights(np.array([0.0, 0.1, 0.4])) == pytest.approx([0.125, 0.5, 0.375])
    feats = np.stack([swing_features(basis, p.w, p.torso_m, "R", planted.height_m) for p in preps[:18]])
    items = [evaluate.item(p, f, s) for p, f, s in zip(preps, feats, swings)]
    it = items[0]
    assert evaluate.error(it.points, it, 47.0) == (0.0, 0.0)
    shifted = it.points + np.array([0.0, 0.1, 0.0])
    assert evaluate.error(shifted, it, 100.0)[0] == pytest.approx(10.0)
    near = evaluate.nearest(feats[1:, :5], feats[0, :5], k=8)
    assert len(near) == 8 and len(set(near.tolist())) == 8
    r = evaluate.loo(items, basis, "R", planted.height_m, current=True, edits=True)
    assert np.nanmean(r["model"]) < np.nanmean(r["knn"]) < np.nanmean(r["mean"])
    assert np.nanmean(r["edit"]) < np.nanmean(r["base"]) and np.isfinite(r["current"]).all()
    # a solve that stops at a kink (the lowest foot point changes) misses by about a millimetre: 16 of 18 meet
    # the solver's 10-tolerance bar on this set, so the bound is 80%, which a broken solver would not reach
    assert r["converged"].mean() >= 0.8 and set(r["outside"]) <= {0.0, 1.0}
    p, n = evaluate.paired_less(r["model"], r["mean"])
    assert n == 18 and p < 0.001 and np.isnan(evaluate.paired_less(np.ones(3), np.ones(3))[0])


def test_pro_subset_rule_on_made_up_candidates():
    good = {"shot": "forehand", "p_forehand": 0.93, "marks": {"contact": 31}, "reasons": []}
    assert prodata.flag_rule(good) is None
    assert prodata.flag_rule(dict(good, reasons=["racket hand unclear (vote 0.52)"], ok=False)) is None
    assert prodata.flag_rule(dict(good, reasons=["shot played: boast"])) is None
    assert "not called a forehand" in prodata.flag_rule(dict(good, p_forehand=0.6))
    assert "not called a forehand" in prodata.flag_rule(dict(good, shot="backhand"))
    assert "not a real shot" in prodata.flag_rule(dict(good, real_shot=False))
    assert "no contact mark" in prodata.flag_rule(dict(good, marks={}))
    assert "left out by proshape" in prodata.flag_rule(dict(good, reasons=["repeat of x-s3 (replay)"]))
    assert "left out by proshape" in prodata.flag_rule(dict(good,
            quality={"reasons": ["racket arm tracked in 61% of frames"]}))
    assert prodata.spec_example_rule(dict(good, ok=True)) and not prodata.spec_example_rule(dict(good, ok=False))


def test_pro_swings_are_turned_to_face_plus_z_at_contact():
    world = np.zeros((3, 33, 3))
    world[:, 23], world[:, 24] = [0.1, 0.0, 0.1], [-0.1, 0.0, -0.1]  # the hip line, askew in the camera's axes
    world[:, 0] = [0.0, 0.6, 0.0]
    out = prodata._to_file_axes(world, np.array([0.0, 0.1, 0.2]), 0.15)
    assert np.allclose(out[1, 24] - out[1, 23], [-np.hypot(0.2, 0.2), 0.0, 0.0]) and np.allclose(out[:, 0, 1], 0.6)
    assert prodata._to_file_axes(world, np.array([0.0, 0.1, 0.2]), 0.5) is None


# feasible (frontier build P3, report only) checks the ghostgen v2 ghost on real sessions, as its spec asks; its own
# test keeps every other file from importing feasible. Nothing else may import ghostgen.
BUILT_ON_GHOSTGEN = {"feasible"}


def test_nothing_else_in_ghost_imports_this_package_and_the_text_rules_hold():
    for path in SERVICES.rglob("*.py"):
        if PKG in path.parents or ".venv" in path.parts or path.relative_to(SERVICES).parts[0] in BUILT_ON_GHOSTGEN:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"^\s*(from|import)\s+ghostgen\b", text, re.M), f"{path} imports ghostgen"
    for path in list(PKG.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert chr(0x2014) not in text and chr(0x2013) not in text, f"{path} has a long dash"
        assert max((len(line) for line in text.splitlines()), default=0) <= 120, f"{path} has a line over 120"
        if path.name != "__init__.py":
            assert text.startswith('"""') and text.splitlines()[0].rstrip('"').endswith("Owner: aryan."), path
