"""Exact derivatives, their check, units, ranking, the delta method and the mirror. Owner: aryan."""

from __future__ import annotations

import numpy as np

from gradphys import chain, sens, sim, validate


def test_complex_step_matches_central_differences_on_a_few_swings():
    world, x0 = sim.main_world()
    for x in sim.population(world, x0, 3, seed=13):
        _, J = sens.jacobian(world, x)
        Jf, info = sens.jacobian_fd(world, x)
        assert not info["straddled"]
        assert sens.relative_error(J, Jf, sim.assumed_sd(world, x)).max() <= 1e-6


def test_relative_error_can_fail():
    J = np.ones((3, 4))
    bad = J.copy()
    bad[0, 2] *= 1.01
    assert sens.relative_error(bad, J, np.ones(4))[0] > 1e-3


def test_central_differences_shrink_their_step_to_stay_on_one_flight_step():
    world, x = sim.main_world()
    J, info = sens.jacobian_fd(world, x, rel=3e-2)  # a step large enough to cross flight steps
    assert info["shrunk"] > 0
    assert np.all(np.isfinite(J[:, [i for i in range(world.n_inputs) if i not in info["straddled"]]]))


def test_units_and_ranking():
    world, x = sim.main_world()
    _, J = sens.jacobian(world, x)
    U = sens.in_units(J)
    assert np.allclose(U[:2], 100 * J[:2]) and np.allclose(U[2], J[2])
    top = sens.ranked(world, J, 0)
    assert all(abs(top[i][1]) >= abs(top[i + 1][1]) for i in range(len(top) - 1))
    assert {n for n, _ in top} == {n for n in world.names() if n.startswith(("angle.", "face."))}


def test_worked_example_round_trips_and_matches_the_doc():
    w = validate.worked_example()
    assert abs(w["round_trip"] - w["cm_per_deg"]) <= 1e-9 * abs(w["cm_per_deg"])
    assert abs(w["cm_per_deg"] - validate.WORKED["cm_per_deg"]) <= 1e-9 * abs(w["cm_per_deg"])
    assert abs(w["m_per_rad"] - validate.WORKED["m_per_rad"]) <= 1e-9 * abs(w["m_per_rad"])


def test_mirror_gives_the_same_sensitivities_with_side_flipped():
    world, x0 = sim.main_world()
    left = chain.mirrored(world)
    for x in sim.population(world, x0, 3, seed=17):
        _, Jr = sens.jacobian(world, x)
        _, Jl = sens.jacobian(left, x)
        assert sens.mirror_difference(Jr, Jl, sim.assumed_sd(world, x)) <= 1e-9
        assert np.abs(Jr[1]).max() > 0.01  # the side row is not trivially zero


def test_delta_method_matches_monte_carlo_on_a_small_noise():
    world, x0 = sim.main_world()
    x = sim.population(world, x0, 1, seed=19)[0]
    cov = np.diag((0.3 * sim.assumed_sd(world, x)) ** 2)  # small noise: the map is near linear over it
    _, J = sens.jacobian(world, x)
    mc, missed = sens.monte_carlo_sd(world, x, cov, 800, seed=23)
    d = sens.delta_sd(J, cov)
    assert missed == 0
    assert np.max(np.abs(d[:2] / mc[:2] - 1.0)) < 0.10


def test_the_flag_fires_when_the_noise_is_far_too_wide():
    world, x0 = sim.main_world()
    X = sim.population(world, x0, 3, seed=29)
    rows = validate.g2_rows(world, X, 400, 31, scale=4.0)
    assert any(r["flag"] for r in rows)
    assert all(r["flag"] == (r["err"] > sens.DISAGREE) for r in rows)


def test_planted_worlds_rank_their_hinge_first():
    fw, fx = sim.face_world()
    share, _ = validate.first_share(fw, sim.population(fw, fx, 8, seed=37), "face.open")
    assert share == 1.0
    ew, ex = sim.elbow_world()
    share, _ = validate.first_share(ew, sim.population(ew, ex, 8, seed=41, frozen=("pelvis", "trunk",
                                                                                    "shoulder_swing")), "angle.elbow")
    assert share == 1.0


def test_in_the_main_world_more_than_one_input_matters():
    world, x0 = sim.main_world()
    _, J = sens.jacobian(world, x0)
    top = sens.ranked(world, J, 0)
    assert abs(top[1][1]) > 0.5 * abs(top[0][1])  # no single hinge dominates: G3's worlds are planted on purpose


def test_monte_carlo_accepts_an_input_with_zero_sd():
    world, x = sim.main_world()
    sd = sim.assumed_sd(world, x)
    sd[world.J] = 0.0  # the pelvis's rate held fixed
    mc, missed = sens.monte_carlo_sd(world, x, np.diag(sd ** 2), 200, seed=47)
    assert np.all(np.isfinite(mc)) and missed == 0


def test_rank_spread_counts_every_redraw_once():
    world, x = sim.main_world()
    r = sens.rank_spread(world, x, np.diag(sim.assumed_sd(world, x) ** 2), 20, seed=53)
    assert r["used"] == 20 and abs(sum(r["first_share"].values()) - 1.0) < 1e-12
    _, J = sens.jacobian_many(world, x[None])
    _, J1 = sens.jacobian(world, x)
    assert np.array_equal(J[0], J1)
