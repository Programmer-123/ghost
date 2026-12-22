"""The shuttle model on the strike solver: its terminal speed and steep fall against closed forms and the spec,
the drag derived from the aerodynamic length, the flip's phases, and every flight PREDICTED with labelled
coefficients. Every launch here is MOCK. Owner: aryan."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from strike.kernel.flight import fly
from strike.kernel.labels import ASSUMED, DERIVED, PREDICTED
from strike.kernel.pack_v2 import PackError

from packdemo import packs, shuttle

BAD = packs.pack(packs.BADMINTON)
G = 9.81


@pytest.mark.parametrize("kind,L", [("feather", 6.5), ("plastic", 7.0)])
@pytest.mark.parametrize("choose", ["low", "mid", "high"])
def test_the_derived_drag_gives_the_aerodynamic_length_and_terminal_speed(kind: str, L: float, choose: str) -> None:
    ball, rec = shuttle.shuttle_ball(BAD, kind, choose)
    assert shuttle.aero_length(ball) == pytest.approx(L, rel=1e-12)
    assert ball.terminal_speed() == pytest.approx(math.sqrt(G * L), rel=1e-12)
    assert rec["drag_cd"]["label"] == ASSUMED and rec["drag_cd"]["basis"] == DERIVED
    assert rec[f"aero_length_{kind}"]["source"].startswith("Cohen")


def test_the_terminal_speed_matches_the_spec_value() -> None:
    ball, _ = shuttle.shuttle_ball(BAD, "feather")
    spec = BAD.coefficient("terminal_speed").pick()
    assert spec == 8 and abs(ball.terminal_speed() - spec) < 0.05  # sqrt(9.81 x 6.5) = 7.99 m/s


def test_a_drop_from_rest_follows_tanh_and_reaches_terminal_speed() -> None:
    ball, _ = shuttle.shuttle_ball(BAD, "feather")
    f = fly(ball, (0, 0, 100.0), (0, 0, 0), dt=1e-3, t_max=4.0)
    vt = ball.terminal_speed()
    for i in range(0, len(f.t), 250):
        assert -f.vel[i, 2] == pytest.approx(shuttle.drop_speed(f.t[i], vt, G), rel=1e-7, abs=1e-9)
    assert -f.vel[-1, 2] == pytest.approx(vt, rel=1e-3)  # within 0.1% after 4 s


def test_level_flight_with_no_gravity_follows_the_log_law() -> None:
    ball, _ = shuttle.shuttle_ball(BAD, "feather")
    flat = dataclasses.replace(ball, gravity=0.0)
    u0, L = 60.0, shuttle.aero_length(ball)
    f = fly(flat, (0, 0, 1.0), (u0, 0, 0), dt=1e-4, t_max=0.5)
    for i in range(0, len(f.t), 500):
        x = shuttle.level_distance(f.t[i], u0, L)
        assert f.pos[i, 0] == pytest.approx(x, rel=1e-8)
        assert f.vel[i, 0] == pytest.approx(u0 * math.exp(-x / L), rel=1e-8)  # speed falls by e every L


def test_a_clear_falls_steeply_near_terminal_speed() -> None:
    c = shuttle.clear(BAD, 40.0, 48.0, 2.7)
    vt = math.sqrt(G * 6.5)
    assert c.label == PREDICTED and c.flight.label == PREDICTED
    assert c.descent_deg > 80 and c.descent_deg > 48 + 30  # a parabola would fall at about the launch angle
    assert c.landing_speed == pytest.approx(vt, rel=0.05)
    assert c.range_m < 0.1 * shuttle.no_drag_range(40.0, 48.0, 2.7, G)
    # asymmetric: past the apex it covers little more than half the way it took to climb (a parabola: more)
    assert c.range_m - c.apex_x_m < 0.6 * c.apex_x_m
    vx_end = c.flight.contacts[0].v_in[0]
    assert vx_end < 1.5  # almost no speed along the floor is left


def test_with_no_drag_the_solver_gives_the_closed_form_range() -> None:
    ball, _ = shuttle.shuttle_ball(BAD, "feather")
    from strike.kernel.flight import Plane
    nod = dataclasses.replace(ball, drag_cd=0.0)
    floor = Plane("floor", (0, 0, 0), (0, 0, 1), 0.0, 0.0)
    f = fly(nod, (0, 0, 2.7), shuttle.launch_velocity(20.0, 40.0), planes=[floor], dt=1e-3, stop_at={"floor": 1})
    # the solver stops with the centre one radius above the floor
    want = shuttle.no_drag_range(20.0, 40.0, 2.7 - ball.radius, G)
    assert f.contacts[0].position[0] == pytest.approx(want, rel=1e-6)


def test_every_coefficient_is_recorded_with_its_label() -> None:
    c = shuttle.clear(BAD, 40.0, 48.0, 2.7, kind="plastic")
    for name in ("aero_length_plastic", "shuttle_mass", "shuttle_diameter", "air_density", "gravity", "lift_cl",
                 "drag_cd"):
        rec = c.flight.coefficients[name]
        assert rec["label"] == ASSUMED and rec["basis"] and rec["source"]


def test_the_flip_phases_and_the_fit_window() -> None:
    assert shuttle.phases(BAD, [0.0, 0.019, 0.02, 0.1, 0.199, 0.2, 1.0]) == [
        shuttle.SKIRT_FIRST, shuttle.SKIRT_FIRST, shuttle.SETTLING, shuttle.SETTLING, shuttle.SETTLING,
        shuttle.CORK_FIRST, shuttle.CORK_FIRST]
    assert shuttle.fit_from(BAD) == 0.2
    assert BAD.coefficient("flip_period").pick() == 0.08
    with pytest.raises(PackError):
        shuttle.phase(BAD, -0.1)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(PackError):
        shuttle.shuttle_ball(BAD, "nylon")
    with pytest.raises(PackError):
        shuttle.clear(BAD, 0.0, 45.0, 2.7)
    assert np.isfinite(shuttle.clear(BAD, 30.0, 60.0, 2.5).range_m)
