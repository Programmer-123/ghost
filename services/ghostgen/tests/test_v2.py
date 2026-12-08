"""Tests for ghostgen v2: the population prior, soft conditioning, the band and the v2 commands. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from ghostgen import checks2, condition, prereg, v2, v2synth, validate2
from ghostgen import features as ft
from ghostgen import prior as pr


SMALL = v2synth.Settings(players=16, swings=6)  # a small, fast version of VS4's MOCK players


@pytest.fixture(scope="module")
def identical(planted):
    return v2synth.players("identical", 5, planted, SMALL)


@pytest.fixture(scope="module")
def nothing(planted):
    return v2synth.players("nothing", 6, planted, SMALL)


def _xg(swings):
    return np.stack([s.item.w for s in swings]), np.array([s.unit for s in swings])


def test_marginal_likelihood_of_nu_tends_to_the_fixed_spread_one():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 4))
    W = a @ a.T + 4 * np.eye(4)
    x = rng.multivariate_normal(np.zeros(4), W, size=9)
    S = (x - x.mean(0)).T @ (x - x.mean(0))
    at_inf = pr.log_marginal_scatter(S, 8, W, float("inf"))
    assert abs(pr.log_marginal_scatter(S, 8, W, 1e8) - at_inf) < 1e-3
    # singular scatter (fewer swings than directions) is allowed
    assert np.isfinite(pr.log_marginal_scatter(S[:2, :2] * 0 + np.outer(x[0, :2], x[0, :2]), 1, W[:2, :2], 3.0))


def test_spike_is_zero_inside_the_noise_bulk_and_inverts_outside():
    gamma = 4.0
    assert pr.spike(np.array([1.0, (1 + np.sqrt(gamma)) ** 2 - 1e-6]), gamma).tolist() == [0.0, 0.0]
    ell = 10.0
    e = (1 + ell) * (1 + gamma / ell)
    assert pr.spike(np.array([e]), gamma)[0] == pytest.approx(ell, rel=1e-9)


def test_identical_players_pool_far_more_than_players_sharing_nothing(identical, nothing):
    # VS4 (validate2 --synthetic) holds the bar; at this small size the empirical Bayes estimate of the between-
    # player spread is noisy, so the test asks only for the order and a wide gap
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    pers = [pr.personal(pop, x[g == u], own=False, join=False) for u in dict.fromkeys(g.tolist())]
    assert np.mean([p.mean_pooled for p in pers]) > 0.6
    x, g = _xg(nothing)
    pop = pr.fit(x, g)
    pers = [pr.personal(pop, x[g == u], own=False, join=False) for u in dict.fromkeys(g.tolist())]
    assert np.mean([p.mean_pooled for p in pers]) < 0.05


def test_an_unusual_new_player_joins_the_between_player_fit_and_is_pooled_less(identical):
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    first = list(dict.fromkeys(g.tolist()))[0]
    gap = 6.0 * np.sqrt(float(np.max(np.diag(pop.W)))) * pop.U[:, 0]
    new = x[g == first] + gap  # a new player whose mean sits far out along the first direction
    alone = pr.personal(pop, new, own=False, heavy=False, join=False)
    joined = pr.personal(pop, new, own=False, heavy=False, join=True)
    err = lambda p: abs(float(p.mean[0] - pop.coords(new).mean(axis=0)[0]))  # noqa: E731
    assert err(joined) < err(alone)


def test_a_player_with_no_swings_gets_the_population_and_rank_zero_personal_is_possible(identical):
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    per = pr.personal(pop, np.zeros((0, x.shape[1])))
    assert np.allclose(per.mean, pop.b) and per.q == 0 and per.mean_pooled == 1.0
    pop.nu = float("inf")
    per = pr.personal(pop, x[g == g[0]], own=False)
    assert per.dir_pooled == 1.0 and np.allclose(per.W, pop.W)
    assert pop.pick.rank <= pop.pick.cap and pop.pick.cap <= prereg.PRIOR_RANK_CAP


def test_own_directions_find_nothing_in_matched_noise_and_find_a_planted_direction(identical):
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    rng = np.random.default_rng(3)
    sd = np.sqrt(pop.resid)
    noise = rng.normal(size=(30, len(sd))) * sd
    noise -= noise @ pop.U @ pop.U.T
    V, lam, _ = pr.own_directions(pop, noise - noise.mean(0))
    assert V.shape[1] == 0
    direction = sd * rng.normal(size=len(sd))
    direction -= pop.U @ (pop.U.T @ direction)
    planted = noise + np.outer(rng.normal(size=30) * 3.0, direction)
    V, lam, _ = pr.own_directions(pop, planted - planted.mean(0))
    assert V.shape[1] >= 1
    cos = abs(V[:, 0] @ direction) / (np.linalg.norm(V[:, 0]) * np.linalg.norm(direction))
    assert cos > 0.8


def test_linear_conditioning_is_the_closed_form_kalman_update(identical, basis):
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    per = pr.personal(pop, x[g == g[0]], own=False)
    origin, D, mu, C = per.frame(pop)
    rig = ft.canonical(basis, identical[0].item.torso_m)
    f_obs = identical[0].feats[len(v2.NAMES):] + np.array([0.02, -0.01, 0.03])
    R = np.full(3, 1e-4)
    post = condition.posterior(origin, D, mu, C, rig, v2.HAND, f_obs, R)
    P = rig.frames(origin + D @ mu)
    ctx = ft.context(P, rig.tau, rig.hand, rig.height_m)
    J = ft.slopes(rig, P, ctx, v2.HAND) @ D
    f0 = ft.quick(P, ctx, rig.hand, v2.HAND)
    gain = C @ J.T @ np.linalg.inv(J @ C @ J.T + np.diag(R))
    assert np.allclose(post.c, mu + gain @ (f_obs - f0), atol=1e-8)
    assert np.allclose(post.cov, C - gain @ J @ C, atol=1e-10)
    assert post.measured


def test_the_posterior_always_answers_even_when_features_cannot_be_measured(identical, basis):
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    per = pr.personal(pop, x[g == g[0]], own=False)
    origin, D, mu, C = per.frame(pop)
    rig = ft.Rig(basis, np.linspace(0.05, 0.2, 20), 0.47)  # contact is not inside these frames
    post = condition.posterior(origin, D, mu, C, rig, v2.NAMES, identical[0].feats[:5], np.ones(5))
    assert not post.measured and np.allclose(post.c, mu)


def test_band_covariance_is_symmetric_and_positive(identical, basis):
    x, g = _xg(identical)
    pop = pr.fit(x, g)
    per = pr.personal(pop, x[g == g[0]])
    _, D, _, C = per.frame(pop)
    phi = basis.phi(identical[0].item.tau)
    cov = condition.band_cov(D, C, phi, pop.resid, np.full((16, 3), 1e-4))
    assert cov.shape == (len(phi), 16, 3, 3)
    assert np.allclose(cov, np.swapaxes(cov, 2, 3))
    assert np.linalg.eigvalsh(cov).min() > 0


def test_band_scale_puts_the_level_inside():
    d2 = np.random.default_rng(0).chisquare(3, 5000) * 2.0
    s = v2.band_scale_of(d2, np.ones_like(d2))
    assert np.mean(d2 / s <= v2.CHI2_BAND) == pytest.approx(prereg.BAND_LEVEL, abs=0.01)
    assert s == pytest.approx(2.0, rel=0.08)


def test_a_turn_about_the_vertical_round_trips_and_points_the_hips(basis, identical):
    w = identical[0].item.w
    back = checks2.turn_weights(checks2.turn_weights(w, basis.k, 0.7), basis.k, -0.7)
    assert np.allclose(back, w)
    target = 0.3
    s = checks2.turned(basis, identical[0], target, "R", None)
    assert s is not None and checks2.heading(basis, s.item.w) == pytest.approx(target, abs=1e-9)


def test_real_with_no_pro_data_is_not_run_and_exits_3(tmp_path, capsys):
    code = validate2.main(["--real", "--pro-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 3 and "NOT RUN" in out and "V1" in out


def test_bars_are_the_pre_registered_ones():
    assert (prereg.P_BAR, prereg.V3_MEDIAN_MAX, prereg.V3_PLAYER_MAX) == (0.05, 1.00, 1.05)
    assert (prereg.V4_LO, prereg.V4_HI, prereg.VS2_MEDIAN_MAX) == (0.70, 0.90, 1.02)
    assert (prereg.VS3_LO, prereg.VS3_HI, prereg.VS4_NOTHING_MAX, prereg.VS4_IDENTICAL_MIN) == (0.75, 0.85, 0.10, 0.90)
    assert prereg.PRIOR_RANK_CAP >= 32


def test_nothing_outside_ghostgen_imports_v2():
    """An import of ghostgen anywhere outside the package fails this test. A plain mention (another frontier
    package's own isolation test lists the package names) does not."""
    import re
    from pathlib import Path

    imports = re.compile(r"^\s*(from\s+ghostgen\b|import\s+[^#\n]*\bghostgen\b)|import_module\(\s*['\"]ghostgen",
                         re.MULTILINE)
    services = Path(__file__).resolve().parents[2]
    for path in services.rglob("*.py"):
        # feasible (report only) checks the v2 ghost on real sessions by design; its own test keeps others out
        if "ghostgen" in path.parts or path.relative_to(services).parts[0] == "feasible":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert not imports.search(text), path
    assert imports.search("from ghostgen import v2") and imports.search("import numpy, ghostgen")
    assert not imports.search('FRONTIER = ("fusion", "ghostgen")')


def test_court_runs_end_to_end_on_mock_sessions_and_says_mock(tmp_path, planted):
    from ghostgen import io, synthetic

    io.write_mock_session(tmp_path, "mock-a", synthetic.mock_swings(planted, 13, 7)[0], synthetic.HEIGHT_M)
    io.write_mock_session(tmp_path, "mock-b", synthetic.mock_swings(planted, 10, 8)[0], synthetic.HEIGHT_M)
    population = v2synth.players("structured", 9, planted, v2synth.Settings(players=4, swings=8))
    rows = checks2.court("mock-a", "mock-b", tmp_path, population=population)
    assert len(rows) == 1 and rows[0].id == "C2" and rows[0].label == "MOCK"
    assert rows[0].verdict in ("PASS", "FAIL") and "10 of 10 mock-b drives" in rows[0].what


def test_court_with_too_few_swings_is_not_run_and_exits_3(tmp_path, capsys, planted):
    from ghostgen import io, synthetic

    io.write_mock_session(tmp_path, "mock-a", synthetic.mock_swings(planted, 13, 7)[0], synthetic.HEIGHT_M)
    io.write_mock_session(tmp_path, "mock-b", synthetic.mock_swings(planted, 4, 8)[0], synthetic.HEIGHT_M)
    code = validate2.main(["--court", "--train", "mock-a", "--test", "mock-b", "--sessions-dir", str(tmp_path),
                           "--pro-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 3 and "NOT RUN" in out and "4 of 4 mock-b drives" in out
    code = validate2.main(["--court", "--train", "no-such-session", "--test", "mock-b", "--sessions-dir",
                           str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 3 and "NOT RUN" in out and "scored 0 of 0 drives" in " ".join(out.split())


def test_one_half_end_to_end_on_a_small_mock_population(planted):
    from ghostgen import evaluate

    sw = v2synth.players("structured", 21, planted, v2synth.Settings(players=3, swings=8))
    res = v2.run_half(sw, planted.basis, seed=0, v1=False, min_unit=8)
    assert len(res["v2"]) == 24 and np.isfinite(res["blend"]).all() and np.isfinite(res["edit"]).all()
    first = res["unit"] == res["unit"][0]  # v1's own leave-one-out on one player: the baselines are v1's
    r1 = evaluate.loo([s.item for s in sw if s.unit == res["unit"][0]], planted.basis, seed=0, edits=True)
    assert np.allclose(res["knn"][first], r1["knn"]) and np.allclose(res["mean"][first], r1["mean"])
    assert np.allclose(res["base"][first], r1["base"])
    res.update({"v1": res["knn"], "v1_at": res["knn_at"], "v1_edit": res["base"], "v1_knn": res["knn"],
                "v1_mean": res["mean"], "v1_base": res["base"]})  # stand-ins: only the rows' assembly is tested
    assert np.isfinite(res["bone_blend"]).all() and set(res["clip"].tolist()) == set(s.clip for s in sw)
    assert np.all(res["stalled"] <= res["converged"])
    rows = checks2.half_rows("V", res, "MOCK", True, "scored 24")
    assert [r.id for r in rows] == ["V1", "V2", "V3", "V4", "V1x", "V2x", "V3x", "V4x", "Vb", "Vbx", "Vd", "Vs",
                                    "Vc"]
    assert np.isfinite(res["bone_knn"]).all() and np.isfinite(res["bone_mean"]).all()
    assert all(r.verdict in ("PASS", "FAIL") for r in rows[:4]) and all(r.verdict == "REPORT" for r in rows[4:])
    assert all(r.to_dict()["report_only"] for r in rows)
    assert np.nanmax(res["bone_err_m"]) < 1e-6


def test_perturbing_a_held_out_swing_cannot_move_its_own_prediction(planted):
    import dataclasses

    sw = v2synth.players("structured", 23, planted, v2synth.Settings(players=3, swings=8))
    level = v2.fit_level([s for s in sw if s.unit != sw[0].unit], planted.basis, blend=False)
    level.alpha = 0.5
    mine = [s for s in sw if s.unit == sw[0].unit]
    items, feats = [s.item for s in mine], np.stack([s.feats for s in mine])
    rng = np.random.default_rng(4)

    def shaken(k):  # swing k's weights and frames moved, its contact features kept
        it = items[k]
        new = dataclasses.replace(it, w=it.w + 0.05 * rng.normal(size=it.w.shape),
                                  points=it.points + 0.05 * rng.normal(size=it.points.shape))
        return [new if j == k else items[j] for j in range(len(items))]

    keys = ("v2", "blend", "knn", "mean", "prior", "hand", "edit")
    for i in (0, 3):
        a = v2.predict(level, items, feats, i, planted.basis)
        b = v2.predict(level, shaken(i), feats, i, planted.basis)
        assert all(np.array_equal(a[k], b[k]) for k in keys)
        assert np.array_equal(a["post"].c, b["post"].c) and np.array_equal(a["post"].cov, b["post"].cov)
        c = v2.predict(level, shaken((i + 1) % len(items)), feats, i, planted.basis)  # control: another swing
        assert not np.array_equal(a["v2"], c["v2"])


def test_a_v2_ghost_is_written_on_the_players_own_bones(planted):
    from ghostgen import body

    sw = v2synth.players("structured", 22, planted, v2synth.Settings(players=1, swings=6))
    own = [s.item for s in sw[1:]]
    w = np.mean([it.w for it in own], axis=0) + 0.05 * np.random.default_rng(3).normal(size=own[0].w.shape)
    P, err = v2.ghost_frames(planted.basis, w, own)
    bones = body.player_bones([body.to_joints(it.points, it.torso_m) for it in own], "R")
    raw = v2.rig_for(planted.basis, own).raw(w)
    assert P.shape == raw.shape and np.isfinite(P[:, list(body.MODEL_JOINTS)]).all()
    assert err < 1e-6 and body.bone_error_m(raw, bones) > 1e-3


def test_the_averaged_ghost_and_mean_swing_are_put_on_bones_by_the_same_function_as_the_blend(planted, monkeypatch):
    from ghostgen import evaluate

    sw = v2synth.players("structured", 24, planted, v2synth.Settings(players=3, swings=6))
    level = v2.fit_level([s for s in sw if s.unit != sw[0].unit], planted.basis, blend=False)
    level.alpha = 0.5
    mine = [s for s in sw if s.unit == sw[0].unit]
    items, feats = [s.item for s in mine], np.stack([s.feats for s in mine])
    seen = []
    real = v2.bone_fixed_points

    def spy(basis, w, own, tau, hand="R", height_m=None):
        seen.append(np.array(w))
        return real(basis, w, own, tau, hand, height_m)

    monkeypatch.setattr(v2, "bone_fixed_points", spy)
    out = v2.score_unit(level, items, feats, planted.basis)
    assert len(seen) == 3 * len(items)  # blend, averaged ghost and mean swing, for every swing
    scale_cm = 100.0 * float(np.median([it.torso_m for it in items]))
    for i, it in enumerate(items):
        p = v2.predict(level, items, feats, i, planted.basis)
        assert [np.array_equal(a, b) for a, b in zip(seen[3 * i: 3 * i + 3], (p["blend"], p["knn"], p["mean"]))] == \
            [True, True, True]
        for key in ("blend", "knn", "mean"):
            want = evaluate.error(real(planted.basis, p[key], p["own"], it.tau), it, scale_cm)[0]
            assert out["bone_" + key][i] == want
