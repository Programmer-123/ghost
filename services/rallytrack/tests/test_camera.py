"""The camera and the click solve (SPEC 4.1, section 2's table). Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from rallytrack import camera as cm
from rallytrack import court as ct
from rallytrack.core import RallyError

# SPEC 2's table: place, depth (m), ball (px), 1 px along (cm), 1 px across (cm), 1 cm of height (cm), map SD along
TABLE = [(7.8, 11.8, 1.6, 0.6, 2.7, 1.2), (11.3, 8.2, 3.3, 0.8, 4.0, 1.7), (14.8, 6.3, 5.7, 1.1, 5.2, 2.3),
         (19.7, 4.7, 10.1, 1.4, 7.1, 3.5), (24.0, 3.9, 15.0, 1.7, 8.6, 5.2), (26.6, 3.5, 18.5, 1.9, 9.6, 6.6),
         (29.4, 3.2, 22.5, 2.1, 10.6, 8.4)]


def test_project_and_ray_agree_and_the_pixel_convention():
    cam = cm.design_camera()
    X = np.array([[0.0, 10.0, 0.0], [3.0, 20.0, 1.0]])
    uv = cam.project(X)
    d = cam.ray(uv)
    w = (X - cam.C) / np.linalg.norm(X - cam.C, axis=1)[:, None]
    assert np.allclose(d, w, atol=1e-9)
    # the principal point is the frame centre with pixel centres at integers: (W - 1) / 2
    assert cam.cx == pytest.approx((cam.width - 1) / 2.0) and cam.cy == pytest.approx((cam.height - 1) / 2.0)
    on = cam.on_plane(uv[:1], 0.0)[0]
    assert np.allclose(on, X[0], atol=1e-6)


def test_exact_clicks_give_the_camera_back():
    cam = cm.design_camera()
    got = cm.solve(cm.exact_clicks(cam), 69.4, click_sd_px=1.5).cam
    P = np.array([[x, y, 0.0] for x, y in ct.POINTS.values()])
    assert np.max(np.abs(got.project(P) - cam.project(P))) < 1e-3
    assert np.allclose(got.C, cam.C, atol=1e-4)


def test_the_covariance_matches_200_jittered_solves():
    cam = cm.design_camera()
    clicks = cm.exact_clicks(cam)
    mp = cm.solve(clicks, 69.4, click_sd_px=1.5)
    rng = np.random.default_rng(4242)
    X = np.array([[0.0, ct.LENGTH_M, 0.0335]])
    ys = []
    for _ in range(200):
        jit = cm.Clicks(points={k: v + rng.normal(0, 1.5, 2) for k, v in clicks.points.items()},
                        lines={k: [q + rng.normal(0, 1.5, 2) for q in v] for k, v in clicks.lines.items()},
                        size=clicks.size)
        c2 = cm.solve(jit, 69.4, click_sd_px=1.5).cam
        ys.append(c2.on_plane(cam.project(X), 0.0335)[0, 1])
    sd_mc = float(np.std(ys))
    sd_cov = float(np.sqrt(cm.map_cov_at(mp, X[:, :2])[0][1, 1]))
    assert abs(sd_cov / sd_mc - 1.0) < 0.2


def test_line_clicks_shrink_the_far_end_sd():
    with_lines = cm.design_map(line_clicks=True)
    without = cm.design_map(line_clicks=False)
    xy = np.array([[0.0, ct.LENGTH_M]])
    assert cm.map_cov_at(with_lines, xy)[0][1, 1] < 0.8 * cm.map_cov_at(without, xy)[0][1, 1]


def test_too_few_points_or_three_in_a_line_raise_in_plain_words():
    cam = cm.design_camera()
    clicks = cm.exact_clicks(cam, line_clicks=False)
    three = cm.Clicks(points={k: clicks.points[k] for k in list(clicks.points)[:3]}, size=clicks.size)
    with pytest.raises(RallyError, match="at least 4"):
        cm.solve(three)
    line = {k: clicks.points[k] for k in ("far_base_dbl_L", "far_base_sgl_L", "far_base_centre", "far_base_sgl_R",
                                          "far_base_dbl_R")}
    with pytest.raises(RallyError, match="no 3 of them in a line|in a line"):
        cm.solve(cm.Clicks(points=line, size=clicks.size))


def test_section_2_s_table_to_its_rounding():
    rows = cm.map_table(cm.design_map())
    for row, want in zip(rows, TABLE):
        got = (row["depth_m"], row["ball_px"], row["along_cm_per_px"], row["across_cm_per_px"],
               row["cm_height_reads_cm"], row["map_sd_along_cm"])
        for g, w in zip(got, want):
            assert abs(g - w) <= 0.051 + 0.01 * w, (row["place"], got, want)
