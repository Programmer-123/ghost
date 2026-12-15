"""The labelled solver against closed forms: a parabola, terminal speed, a circle under lift alone, energy loss
at a bounce, a plane rebound; and coefficients from the ported packs, each shown with its label. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from strike.kernel.flight import Ball, Plane, ball_from_pack, bounce, cor_from_rebound, fly, plane_from_pack
from strike.kernel.labels import MOCK, PREDICTED
from strike.kernel.pack_v2 import Coefficient, PackError
from strike.packs_v2 import load

G = 9.81
FLOOR = Plane("floor", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), cor=1.0)


def ball(cd: float = 0.0, cl: float = 0.0, g: float = G, diameter: float = 0.04) -> Ball:
    return Ball(mass=0.024, diameter=diameter, drag_cd=cd, lift_cl=cl, air_density=1.2, gravity=g)


def test_no_drag_is_a_parabola() -> None:
    b = ball()
    v0 = np.array([12.0, 0.0, 9.0])
    f = fly(b, (0, 0, 1.0), v0, dt=1e-2, t_max=1.5)
    assert f.label == PREDICTED
    expect_x = v0[0] * f.t
    expect_z = 1.0 + v0[2] * f.t - 0.5 * G * f.t ** 2
    assert np.allclose(f.pos[:, 0], expect_x, atol=1e-9) and np.allclose(f.pos[:, 2], expect_z, atol=1e-9)
    assert np.allclose(f.vel[:, 2], v0[2] - G * f.t, atol=1e-9)


def test_no_drag_range_on_flat_ground() -> None:
    b = ball(diameter=1e-9)  # a point: the contact is at the centre
    speed, angle = 15.0, math.radians(35)
    f = fly(b, (0, 0, b.radius), (speed * math.cos(angle), 0, speed * math.sin(angle)), planes=[FLOOR],
            stop_at={"floor": 1}, dt=1e-3)
    c = f.contacts[0]
    assert c.t == pytest.approx(2 * speed * math.sin(angle) / G, abs=1e-9)
    assert c.position[0] == pytest.approx(speed ** 2 * math.sin(2 * angle) / G, abs=1e-8)
    assert f.stopped_by == "contact 1 with floor"


def test_drop_with_drag_reaches_terminal_speed() -> None:
    b = ball(cd=0.5)
    vt = b.terminal_speed()
    assert vt == pytest.approx(math.sqrt(2 * 0.024 * G / (1.2 * 0.5 * math.pi * 0.02 ** 2)))
    f = fly(b, (0, 0, 1000.0), (0, 0, 0), dt=1e-3, t_max=20.0)
    exact = -vt * np.tanh(G * f.t / vt)  # v(t) for a drop from rest with quadratic drag
    assert np.allclose(f.vel[:, 2], exact, atol=1e-7)
    assert abs(f.vel[-1, 2]) == pytest.approx(vt, rel=1e-4)


def test_lift_alone_bends_the_path_into_a_circle() -> None:
    b = ball(cl=0.2, g=0.0)
    speed = 20.0
    f = fly(b, (0, 0, 0), (speed, 0, 0), spin=(0, 0, 300.0), dt=1e-4, t_max=0.5)
    radius = 2 * b.mass / (b.air_density * b.lift_cl * b.area)  # m v^2 / F with F = rho Cl A v^2 / 2
    centre = np.array([0.0, radius, 0.0])  # spin +z crossed with +x velocity pushes toward +y
    dist = np.linalg.norm(f.pos - centre, axis=1)
    assert np.allclose(dist, radius, rtol=1e-6)
    assert np.allclose(np.linalg.norm(f.vel, axis=1), speed, rtol=1e-9)  # lift does no work


def test_no_spin_means_no_lift() -> None:
    a = fly(ball(cl=0.3), (0, 0, 1), (10, 0, 5), dt=1e-2, t_max=1.0)
    b = fly(ball(cl=0.0), (0, 0, 1), (10, 0, 5), dt=1e-2, t_max=1.0)
    assert np.array_equal(a.pos, b.pos)


@pytest.mark.parametrize("cor", [0.35, 0.5, 0.9])
def test_a_bounce_keeps_cor_squared_of_the_energy(cor: float) -> None:
    b = ball()
    h = 2.54
    floor = Plane("floor", (0, 0, 0), (0, 0, 1), cor=cor)
    f = fly(b, (0, 0, h + b.radius), (0, 0, 0), planes=[floor], stop_at={"floor": 2}, dt=1e-4)
    c = f.contacts[0]
    assert np.linalg.norm(c.v_in) == pytest.approx(math.sqrt(2 * G * h), rel=1e-9)
    assert np.dot(c.v_out, c.v_out) / np.dot(c.v_in, c.v_in) == pytest.approx(cor ** 2, rel=1e-12)
    between = (f.t > c.t) & (f.t < f.contacts[1].t)
    apex = f.pos[between, 2].max() - b.radius
    assert apex == pytest.approx(cor ** 2 * h, abs=1e-6)  # rebound height = cor^2 times the drop


def test_a_vertical_plane_returns_the_normal_speed_times_cor_and_keeps_the_rest() -> None:
    front = Plane("front", (5.0, 0, 0), (-1.0, 0, 0), cor=0.5, keep_tangent=0.8)
    out = bounce(front, np.array([10.0, 2.0, 1.0]))
    assert np.allclose(out, [-5.0, 1.6, 0.8])
    f = fly(ball(g=0.0), (0, 0, 1), (10, 0, 0), planes=[front], stop_at={"front": 1})
    assert f.contacts[0].t == pytest.approx((5.0 - 0.02) / 10.0, abs=1e-12)
    assert np.allclose(f.contacts[0].v_out, [-5.0, 0, 0])


def test_rebound_spec_gives_the_derived_cor_in_the_squash_pack() -> None:
    p = load("squash_forehand_drive")
    hot, warm = p.coefficient("rebound_fraction_45c").range, p.coefficient("cor_floor_warm").range
    assert hot is not None and warm is not None and hot[0] is not None and hot[1] is not None
    assert (round(cor_from_rebound(hot[0]), 2), round(cor_from_rebound(hot[1]), 2)) == warm
    cool = p.coefficient("rebound_fraction_23c").range
    assert cool is not None and cool[0] is not None and cool[1] is None  # "at least 0.12"
    assert round(cor_from_rebound(cool[0]), 2) == p.coefficient("cor_floor_cold").value
    assert 5 * math.tan(math.radians(2)) == pytest.approx(0.17, abs=0.005)  # the pack's face_to_direction note


def test_pack_coefficients_drive_the_solver_and_show_their_labels() -> None:
    p = load("tennis_serve")
    b, record = ball_from_pack(p)
    assert b.mass == pytest.approx((0.056 + 0.0594) / 2) and b.drag_cd == 0.507 and b.lift_cl == pytest.approx(0.2)
    for name, rec in record.items():
        assert rec["label"] == "ASSUMED" and rec["basis"] and rec["source"], name
    f = fly(b, (0, 0, 2.8), (50, 0, -2), spin=(0, 300, 0), t_max=0.6, coefficients=record)
    js = f.to_json()
    assert js["label"] == PREDICTED and set(js["coefficients"]) == set(record)
    assert record["lift_cl"]["picked"].startswith("mid of range")
    topspin = f.pos[-1, 2]
    flat = fly(b, (0, 0, 2.8), (50, 0, -2), t_max=0.6).pos[-1, 2]
    assert topspin < flat  # spin about +y on a ball going +x pushes it down


def test_an_empty_coefficient_is_refused_never_guessed() -> None:
    squash, tennis = load("squash_forehand_drive"), load("tennis_serve")
    with pytest.raises(PackError, match="never guessed"):
        plane_from_pack(squash, "front", (9.75, 0, 0), (-1, 0, 0), "cor_front_plane")
    with pytest.raises(PackError, match="never guessed"):
        plane_from_pack(tennis, "court", (0, 0, 0), (0, 0, 1), "cor_court")
    mock = Coefficient("cor_front_plane", "", MOCK, "NONE", "a test value", value=0.4)
    plane, rec = plane_from_pack(squash, "front", (9.75, 0, 0), (-1, 0, 0), "cor_front_plane",
                                 overrides={"cor_front_plane": mock})
    assert plane.cor == 0.4 and rec["cor_front_plane"]["label"] == MOCK
    floor, rec = plane_from_pack(squash, "floor", (0, 0, 0), (0, 0, 1), "cor_floor_warm")
    assert floor.cor == pytest.approx(0.525) and rec["cor_floor_warm"]["basis"] == "DERIVED"


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(PackError):
        Plane("x", (0, 0, 0), (0, 0, 0), cor=0.5)
    with pytest.raises(PackError):
        Plane("x", (0, 0, 0), (0, 0, 1), cor=1.5)
    with pytest.raises(PackError, match="wrong side"):
        fly(ball(), (0, 0, -1), (0, 0, 0), planes=[FLOOR])
    with pytest.raises(PackError, match="unique"):
        fly(ball(), (0, 0, 1), (0, 0, 0), planes=[FLOOR, FLOOR])
