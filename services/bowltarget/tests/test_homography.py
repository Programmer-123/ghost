"""The pitch homography: serve's, copied with credit (never imported), recovers the MOCK camera. Owner: aryan."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from bowltarget import camera as cm
from bowltarget import deliveries as dv
from bowltarget import homography as hg
from bowltarget import pitch as pt

SERVICES = Path(__file__).resolve().parents[2]


def _defs(path: Path) -> dict[str, ast.AST]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def _body(node: ast.AST) -> str:
    """The code without its docstring, court read as pitch."""
    node = ast.parse(ast.unparse(node)).body[0]
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
        node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(node).replace("court", "pitch")


def test_the_maths_is_still_serves():
    """Copied, never imported: serve/homography.py's own text must still hold the same maths."""
    serve, mine = _defs(SERVICES / "serve" / "homography.py"), _defs(SERVICES / "bowltarget" / "homography.py")
    for name in ("_normaliser", "dlt", "apply", "refine", "jacobian"):
        assert _body(serve[name]) == _body(mine[name]), name
    s_cal = {n.name: n for n in serve["Calibration"].body if isinstance(n, ast.FunctionDef)}
    m_cal = {n.name: n for n in mine["Calibration"].body if isinstance(n, ast.FunctionDef)}
    for name in ("to_court", "to_pixels", "h_cov", "point_cov"):
        assert _body(s_cal[name]) == _body(m_cal[name.replace("court", "pitch")]), name


def _clicks(cam: cm.Camera, sd: float, seed: int = 0, names=None) -> dict[str, list[float] | None]:
    rng = np.random.default_rng(seed)
    out = {}
    for n in names or pt.POINT_ORDER:
        x, y = pt.POINTS[n]
        uv = cam.project(np.array([[x, y, 0.0]]))[0]
        out[n] = (uv + rng.normal(0, sd, 2)).tolist() if np.isfinite(uv).all() else None
    return out


def test_it_recovers_the_mock_camera():
    cam = cm.mock_camera()
    names = [n for n in pt.POINT_ORDER if not n.startswith("mark_")] + ["mark_8m_left", "mark_8m_right"]
    cal = hg.calibrate(_clicks(cam, 1.0, names=names), (cam.width, cam.height))
    assert cal.click_sd_basis.startswith("MEASURED") and 0.5 < cal.click_sd_px < 2.0
    for xy in ([0.0, 7.0], [-0.3, 2.0], [0.2, 10.0]):
        uv = cam.project(np.array([[xy[0], xy[1], 0.0]]))[0]
        got = cal.to_pitch(np.array([uv]))[0]
        sd = np.sqrt(np.diag(cal.point_cov(uv, 1.0)))
        assert np.all(np.abs(got - xy) < 4 * sd + 1e-3), (xy, got, sd)


def test_length_is_coarse_and_line_is_fine_from_behind_the_bowler():
    """The camera looks along the pitch, so a click's error is mostly in length, and more so near the batter."""
    cam = cm.mock_camera()
    cal = hg.calibrate(_clicks(cam, 0.0), (cam.width, cam.height))
    sd = {}
    for y in (1.0, 7.0):
        uv = cam.project(np.array([[0.0, y, 0.0]]))[0]
        sd[y] = np.sqrt(np.diag(cal.point_cov(uv, 1.5)))
    assert sd[1.0][1] > 3 * sd[1.0][0] and sd[7.0][1] > 3 * sd[7.0][0]
    assert sd[1.0][1] > sd[7.0][1]


def test_a_ball_clicked_in_the_air_maps_too_full():
    """The ground mapping puts a ball above the pitch further from the camera: nearer the batter, so too full."""
    cam = cm.mock_camera()
    cal = hg.calibrate(_clicks(cam, 0.0), (cam.width, cam.height))
    for y in (2.0, 6.0, 9.0):
        ground = cal.to_pitch(cam.project(np.array([[0.0, y, 0.0]])))[0]
        air = cal.to_pitch(cam.project(np.array([[0.0, y, pt.BALL_RADIUS_M * 4]])))[0]
        assert air[1] < ground[1] - 0.05


def test_too_few_or_badly_spread_corners_are_refused():
    cam = cm.mock_camera()
    clicks = _clicks(cam, 0.5)
    with pytest.raises(hg.CalibrationError, match="at least 4"):
        hg.calibrate({k: clicks[k] for k in ("bat_crease_left", "bat_crease_right", "bat_pop_left")},
                     (cam.width, cam.height))
    line = {k: clicks[k] for k in ("bat_crease_left", "bat_middle_stump", "bat_crease_right", "bat_pop_left")}
    with pytest.raises(hg.CalibrationError, match="too few lines"):
        hg.calibrate(line, (cam.width, cam.height))
    with pytest.raises(hg.CalibrationError, match="unknown pitch point"):
        hg.calibrate(dict(clicks, tee=[1.0, 2.0]), (cam.width, cam.height))
    assert not pt.spread_ok(["bat_crease_left", "bat_middle_stump", "bat_crease_right", "bowl_pop_left"])
    assert pt.spread_ok(["bat_crease_left", "bat_crease_right", "bowl_pop_left", "bowl_pop_right"])


def test_too_few_corners_for_a_measured_click_error_use_the_assumed_one():
    cam = cm.mock_camera()
    names = ["bat_crease_left", "bat_crease_right", "bowl_pop_left", "bowl_pop_right", "bat_pop_left"]
    cal = hg.calibrate(_clicks(cam, 1.0, names=names), (cam.width, cam.height))
    assert cal.click_sd_basis.startswith("ASSUMED") and cal.click_sd_px == hg.ASSUMED_CLICK_SD_PX


def test_the_frame_timing_term_lies_along_the_path():
    cam = cm.mock_camera()
    cal = hg.calibrate(_clicks(cam, 0.0), (cam.width, cam.height))
    uv = cam.project(np.array([[-0.2, 6.0, 0.0]]))[0].tolist()
    rel = pt.release_xy("right", "over")
    _, slow = dv.pitching_point(cal, uv, 240.0, rel, 0.0)
    _, fast = dv.pitching_point(cal, uv, 240.0, rel, 30.0)
    extra = fast - slow
    d = np.array([-0.2, 6.0]) - np.array(rel)
    d /= np.linalg.norm(d)
    assert extra @ d @ d == pytest.approx((30.0 / (240.0 * np.sqrt(12.0))) ** 2, rel=1e-6)
