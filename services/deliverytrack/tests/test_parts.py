"""The parts on their own: the pitch, the camera from clicks, the flight, the solve's step, the error bars, the
coarse sound offset and the label rule. Owner: aryan."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from deliverytrack import camera as cm
from deliverytrack import core
from deliverytrack import events as evm
from deliverytrack import fit as ft
from deliverytrack import flight as fl
from deliverytrack import pitch as pt
from deliverytrack import table as tb
from deliverytrack import uncert as uc
from deliverytrack.sport import CRICKET


def test_the_pitch_words():
    assert pt.band(1.0) == "yorker" and pt.band(4.0) == "full" and pt.band(7.0) == "good" and pt.band(9.0) == "short"
    assert pt.off_m(0.3, "right") == -pt.off_m(0.3, "left")
    assert pt.x_from_off(pt.off_m(0.42, "left"), "left") == pytest.approx(0.42)
    assert pt.on_pitch(1.5, 0.0) and not pt.on_pitch(1.6, 5.0) and not pt.on_pitch(0.0, -0.1)
    assert pt.length_margin(7.0) == pytest.approx(1.0) and pt.length_margin(5.9) == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="bowler_arm must be right or left"):
        pt.check("middle", pt.ARMS, "bowler_arm")


@pytest.mark.parametrize("marks", [True, False])
def test_the_camera_comes_back_from_exact_clicks(marks):
    cam = cm.mock_camera()
    clicks = cm.exact_clicks(cam, marks=marks)
    assert clicks.n_points >= cm.MIN_POINTS and (any(n.startswith("mark_") for n in clicks.points) == marks)
    pm = cm.solve(clicks, hfov_deg=cm.HFOV_DEG)
    assert pm.rms_px < 1e-3 and np.allclose(pm.cam.C, cam.C, atol=1e-3)
    for xy in ([0.0, 6.0], [0.5, 8.0], [-0.8, 3.0]):
        X = np.array([[xy[0], xy[1], cm.BALL_R_M]])
        assert np.allclose(pm.cam.project(X), cam.project(X), atol=1e-3)
        C = cm.map_cov_at(pm, np.array([xy]))[0]
        assert C.shape == (2, 2) and np.all(np.linalg.eigvalsh(C) > 0)
    assert np.linalg.det(cam.R) == pytest.approx(-1.0)  # the pitch frame is left-handed (x right from the bowler)


def test_the_camera_refuses_bad_clicks():
    cam = cm.mock_camera()
    good = cm.exact_clicks(cam)
    with pytest.raises(core.DeliveryError, match="not a named point"):
        cm.check_clicks(cm.Clicks(points={**good.points, "third_slip": np.array([1.0, 2.0])}))
    three = dict(list(good.points.items())[:3])
    with pytest.raises(core.DeliveryError, match="at least 4"):
        cm.check_clicks(cm.Clicks(points=three))
    names = ("bat_crease_left", "bat_middle_stump", "bat_crease_right", "bowl_middle_stump")  # 3 on one line
    with pytest.raises(core.DeliveryError, match="no 3 in a line"):
        cm.check_clicks(cm.Clicks(points={n: np.zeros(2) for n in names}))
    cm.check_clicks(cm.Clicks(points={n: np.zeros(2) for n in names[:2] + ("bowl_crease_left", "bat_pop_right")}))


def test_the_solve_s_step_is_fine_enough_for_a_cricket_ball():
    p0 = np.array([[0.4, 18.9, 2.2], [-0.9, 18.9, 2.0]])
    v0 = np.array([[0.2, -39.0, -1.5], [0.5, -23.0, 1.2]])
    c = np.array([[0.02, 0.15], [-0.05, 0.08]])
    span = np.array([-0.9, -1.0]) * -1.0
    a = fl.integrate(p0, v0, c, np.zeros(2), span, CRICKET.k_drag, CRICKET.k_lift, ft.H_SOLVE)
    b = fl.integrate(p0, v0, c, np.zeros(2), span, CRICKET.k_drag, CRICKET.k_lift, 1.0 / 240.0)
    for t in (0.3, 0.6, 0.85):
        tt = np.full(2, t)
        assert np.max(np.abs(a.pos(np.arange(2), tt) - b.pos(np.arange(2), tt))) < 1e-5
        assert np.max(np.abs(a.vel(np.arange(2), tt) - b.vel(np.arange(2), tt))) < 1e-3
    # with no drag and no lift the ball falls as it should
    z = fl.integrate(p0[:1], v0[:1], np.zeros((1, 2)), np.zeros(1), np.array([0.5]), 0.0, 0.0, ft.H_SOLVE)
    want = p0[0] + v0[0] * 0.5 + 0.5 * np.array([0.0, 0.0, -9.81]) * 0.25
    assert np.allclose(z.pos(np.zeros(1, int), np.array([0.5]))[0], want, atol=1e-9)


def test_the_error_bars_and_the_zone_call():
    C = np.diag([0.01, 0.04])
    assert np.allclose(uc.inflate(C, "cusp"), C * uc.COVER_K ** 2)
    assert np.allclose(uc.inflate(C, "one_side"), C * (uc.COVER_K * uc.EXTRAP_K) ** 2)
    assert uc.inside_ellipse(np.array([0.0, 0.39]), C) and not uc.inside_ellipse(np.array([0.0, 0.41]), C)
    assert uc.zone_call(7.0, 0.1) == "in" and uc.zone_call(5.0, 0.1) == "out" and uc.zone_call(6.05, 0.1) == "unsure"
    assert uc.zone_call(8.3, 0.1) == "out" and uc.zone_call(7.95, 0.02) == "in"


def test_the_coarse_offset_needs_two_events_one_a_pitch():
    arrivals = np.array([10.0, 10.4, 20.0])
    sds = np.array([0.002, 0.008, 0.002])
    d = 0.0123
    onsets = np.array([10.0 + d, 10.4 + d + 0.003, 20.0 + d, 15.0, 3.0])
    d0, n = evm.vote_offset(onsets, arrivals, sds, ["pitch", "bat", "pitch"])
    assert n == 3 and d0 == pytest.approx(d, abs=evm.VOTE_STEP_S)
    d0, n = evm.vote_offset(onsets, arrivals, sds, ["bat", "bat", "bat"])
    assert d0 is None  # no pitch among the events in support
    d0, n = evm.vote_offset(np.array([10.0 + d]), arrivals[:1], sds[:1], ["pitch"])
    assert d0 is None and n == 1  # one event alone never sets the clock
    assert evm.vote_offset(np.zeros(0), arrivals, sds, ["pitch"] * 3) == (None, 0)


def _inputs(label: str, n_points: int, source: str = "hand", by: str = "Aryan") -> SimpleNamespace:
    pts = {n: np.zeros(2) for n in pt.POINT_ORDER[:n_points]}
    return SimpleNamespace(label=label, clicks=cm.Clicks(points=pts, source=source, clicked_by=by))


def test_the_label_rule():
    assert tb.label_for(_inputs(core.MOCK, 10), "cusp", False) == (core.MOCK, "")
    assert tb.label_for(_inputs("REAL", 10), "cusp", False) == (core.MEASURED, "")
    lab, why = tb.label_for(_inputs("REAL", 5), "cusp", False)
    assert lab == core.PREDICTED and "fewer than 6" in why
    lab, why = tb.label_for(_inputs("REAL", 10, by="Claude"), "cusp", False)
    assert lab == core.PREDICTED and "machine" in why
    lab, why = tb.label_for(_inputs("REAL", 10), "one_side", False)
    assert lab == core.PREDICTED and "not seen on both sides" in why
    assert set(tb.COLUMNS) >= {"delivery_id", "t_s", "pitch_x_m", "pitch_y_m", "length_m", "off_m", "sd_x_m",
                               "sd_y_m", "batter", "pace_kph", "pitch_cov", "t_release_s", "t_release_sd_s",
                               "pace_sd_kph", "t_pitch_sd_s", "speed_at_pitch_kph", "contact", "pitch_method",
                               "zone_call", "label", "why_predicted", "flags"}
    assert math.isclose(evm.WHIP_OFFSET_S, 0.012) and math.isclose(evm.PITCH_DELAY_S, 0.001)
