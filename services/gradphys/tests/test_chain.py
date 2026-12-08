"""Forward kinematics, the racket's velocity, aiming and the mirror. Owner: aryan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from gradphys import chain, cx, sens, sim
from gradphys.errors import SwingStateError


def test_rotation_is_a_rotation():
    R = chain.rotation(np.array([0.3, -0.5, 0.8]), np.array([0.2, 1.4, -2.0]))
    for M in R:
        assert np.allclose(M @ M.T, np.eye(3), atol=1e-14) and abs(np.linalg.det(M) - 1.0) < 1e-14


def test_racket_velocity_is_the_time_derivative_of_the_racket_position():
    world, x0 = sim.main_world()
    for x in sim.population(world, x0, 3, seed=7):
        J = world.J

        def head_at(t_ms: float) -> np.ndarray:
            xt = x.copy()
            xt[:J] = chain.angle_at(x, J, np.array([t_ms]))[0]
            return chain.racket(world, xt[None]).head[0]

        dt = 1e-4  # ms
        fd = (head_at(dt) - head_at(-dt)) / (2 * dt * 1e-3)
        v = chain.racket(world, x[None]).v_head[0]
        assert np.max(np.abs(fd - v)) <= 1e-5 * np.linalg.norm(v)


def test_the_profile_holds_the_angle_at_contact_and_peaks_where_it_says():
    world, x = sim.main_world()
    J = world.J
    t = np.linspace(-300, 50, 35001)
    th = chain.angle_at(x, J, t)
    assert np.allclose(chain.angle_at(x, J, np.array([0.0]))[0], x[:J], atol=1e-12)
    rate = np.gradient(th, t, axis=0)
    for j in range(J):
        assert abs(t[np.argmax(np.abs(rate[:, j]))] - x[2 * J + j]) <= 0.02


def test_calibrate_aims_the_nominal_swing():
    world, x = sim.main_world()
    p0, v = chain.launch(world, x[None])
    assert np.allclose(p0[0], (5.4, 0.6, 7.0), atol=1e-12)
    speed, el, az = cx.launch_of(v)[0]
    assert abs(el - 8.0) < 1e-9 and abs(az) < 1e-9 and 15 < speed < 45


def test_mirrored_world_mirrors_the_wall_point():
    world, x0 = sim.main_world()
    left = chain.mirrored(world)
    X = sim.population(world, x0, 4, seed=11)
    a, b = chain.outputs(world, X), chain.outputs(left, X)
    assert np.allclose(a[:, 0], b[:, 0], atol=1e-12) and np.allclose(a[:, 2], b[:, 2], atol=1e-12)
    assert np.allclose(a[:, 1], 6.40 - b[:, 1], atol=1e-12)


def test_face_side_turns_the_ball_towards_the_forehand_wall_in_both_worlds():
    world, x = sim.main_world()
    xs = x.copy()
    xs[-1] += 2.0
    right = chain.outputs(world, np.vstack([x, xs]))
    left_world = chain.mirrored(world)
    left = chain.outputs(left_world, np.vstack([x, xs]))
    assert right[1, 1] > right[0, 1] and left[1, 1] < left[0, 1]


def test_wrong_input_length_is_refused():
    world, x = sim.main_world()
    with pytest.raises(SwingStateError):
        chain.racket(world, x[None, :-1])
    with pytest.raises(SwingStateError):
        world.index("angle.knee")


def test_a_gimbal_face_ignores_the_arm():
    fw, x = sim.face_world()
    y = x.copy()
    y[fw.index("angle.elbow")] += 10.0
    assert np.allclose(chain.racket(fw, x[None]).normal, chain.racket(fw, y[None]).normal, atol=1e-14)
    hand = replace(fw, face="hand")
    assert not np.allclose(chain.racket(hand, x[None]).normal, chain.racket(hand, y[None]).normal, atol=1e-6)


def test_a_peak_too_far_from_contact_is_refused_not_nan():
    world, x = sim.main_world()
    far = x.copy()
    far[2 * world.J] = 400.0 * far[3 * world.J]  # the pelvis peak 400 widths away: cosh would overflow
    with pytest.raises(SwingStateError):
        sens.jacobian(world, far)  # a derivative there is refused, never NaN
    chain.reach_reset()
    assert np.all(np.isfinite(chain.outputs(world, far[None])))  # a real flight is as before, and counted
    assert chain.REACH["past_peak_limit"] == 1
    assert np.all(np.isfinite(sens.jacobian(world, x)[1]))


def test_a_face_normal_pointing_away_from_the_wall_is_refused():
    world, x = sim.face_world()
    back = replace(world, gimbal_normal=(0.0, 0.1, 0.995))
    with pytest.raises(SwingStateError):
        sens.jacobian(back, x)
