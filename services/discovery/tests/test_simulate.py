"""The made-up two-day study and the scripted proposers: built as claimed, read back exactly. All MOCK. Owner: aryan."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from coach.rules_fix import fly_to_front_wall
from discovery import proposers, simulate, study
from discovery.tests.conftest import Setup, run_in_process
from model import synthetic
from model.data import FEATURES


def test_the_features_and_the_ball_are_model_synthetic_draw_for_draw() -> None:
    seed = simulate.base_seed(5, 1)
    table = simulate.base_table(seed)
    rows = synthetic.session(seed=seed, unclean=0).rows
    for k, name in enumerate(FEATURES):
        assert np.allclose(table[name], [r[name] for r in rows]), name
    assert np.allclose(table["speed"], [r["speed_launch_mps"] for r in rows])
    assert np.allclose(table["contact_x_m"], [r["contact_x_m"] for r in rows])


def test_the_many_ball_flight_matches_the_coach_flight() -> None:
    p0 = np.array([[1.2, 0.6, 5.0], [2.0, 0.9, 6.5], [4.0, 0.4, 4.0]])
    speed, elev, az = np.array([20.0, 25.0, 30.0]), np.array([8.0, 5.0, 12.0]), np.array([1.0, -3.0, 2.0])
    got = simulate.fly_many(p0, speed, elev, az)
    for i in range(3):
        assert np.allclose(got[i], fly_to_front_wall(p0[i], speed[i], elev[i], az[i]), atol=1e-6)


def test_the_planted_effect_has_about_the_partial_r2_it_was_given() -> None:
    """Partial R2 of each hidden variable given the nine features, on 4000 made-up hits. Bound: 0.02 either way."""
    cfg = simulate.SimConfig(per_block=400)
    day, outcomes = simulate.simulate_day(1, 1, cfg)
    y = outcomes.column(simulate.OUTCOME)
    block = day.latent["block"]
    dummies = (block[:, None] == np.arange(10)[None, :]).astype(float)
    X = np.column_stack([day.features, dummies])
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    for key in ("h_lag", "h_sweet"):
        h = day.latent[key]
        hr = h - X @ np.linalg.lstsq(X, h, rcond=None)[0]
        r = float(hr @ resid / np.sqrt((hr @ hr) * (resid @ resid)))
        other = day.latent["h_sweet" if key == "h_lag" else "h_lag"]
        # each variable's own share once the other is also known: what effect_r2 is defined as
        Xo = np.column_stack([X, other])
        ro = y - Xo @ np.linalg.lstsq(Xo, y, rcond=None)[0]
        ho = h - Xo @ np.linalg.lstsq(Xo, h, rcond=None)[0]
        partial = float((ho @ ro) ** 2 / ((ho @ ho) * (ro @ ro)))
        assert r > 0 and abs(partial - cfg.effect_r2) < 0.02, (key, partial)


def test_a_null_day_moves_the_balls_to_other_swings() -> None:
    _, plain = simulate.simulate_day(3, 1)
    _, null = simulate.simulate_day(3, 1, simulate.SimConfig(null=True))
    assert sorted(plain.values[:, 0]) == pytest.approx(sorted(null.values[:, 0]))
    assert not np.allclose(plain.values[:, 0], null.values[:, 0])


def test_days_are_labelled_mock_and_the_two_days_differ() -> None:
    d1, o1 = simulate.simulate_day(3, 1)
    d2, o2 = simulate.simulate_day(3, 2)
    assert d1.label == d2.label == "MOCK" and d1.session != d2.session
    assert not np.allclose(d1.features, d2.features)


def test_every_scripted_code_reads_back_its_formula(tmp_path: Path) -> None:
    """The fast array formulas the simulations use equal the scripted code run on the arrays (trusted code, run
    in this process; test_sandbox checks one in the real child and validate's E1 a whole study)."""
    s = Setup(tmp_path, per_block=4)
    roles = list(dict.fromkeys(proposers.MIX)) + ["drift_proxy", "near_copy"]
    for role in roles:
        made = s.scripted(role)
        s.bench.book[len(s.bench.book) + 1] = made
        want = proposers.spec_values(made.spec, s.day)
        got = run_in_process(made.instrument.code, s.day)
        assert np.array_equal(np.isnan(got), np.isnan(want)), role
        ok = np.isfinite(want)
        assert np.allclose(got[ok], want[ok], rtol=1e-6, atol=1e-6), role
    for _ in range(3):        # the adversary's fresh worthless instruments and interactions
        made = proposers._fresh_null(s.bench)
        got, want = run_in_process(made.instrument.code, s.day), proposers.spec_values(made.spec, s.day)
        ok = np.isfinite(want)
        assert np.allclose(got[ok], want[ok], rtol=1e-6, atol=1e-6)


def test_the_truth_labels_of_the_scripted_mix(tmp_path: Path) -> None:
    result = study.run_study(10, tmp_path)
    truth = {r["role"]: r["truth"] for r in result.rows if r["role"] != "adversary"}
    assert truth["true_swing"] == truth["true_sound"] == "true"
    assert all(truth[r] == "null" for r in ("noise_skeleton", "noise_watch", "noise_sound", "near_feature",
                                             "near_watch", "block_proxy_noisy", "block_proxy_constant"))
    assert len(result.rows) == len(proposers.MIX) == 20
