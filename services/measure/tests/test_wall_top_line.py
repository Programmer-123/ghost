"""The front wall mapped from the service line and out line when the tin is out of shot (5 Dec 2026 pilot). MOCK."""

from __future__ import annotations

import numpy as np
import pytest

from measure.fixes import wall_map
from measure.pilot import KNOWN_WALL_POINTS, PilotError, apply_h, wall_homography

# A made-up camera: metres on the wall -> pixels, through a tilted, rolled view.
TRUE_H = np.array([[180.0, 25.0, 140.0], [12.0, -150.0, 900.0], [0.004, 0.03, 1.0]])


def _px(name: str) -> list[float]:
    x, y = KNOWN_WALL_POINTS[name]
    p = TRUE_H @ np.array([x, y, 1.0])
    return [float(p[0] / p[2]), float(p[1] / p[2])]


@pytest.mark.parametrize("names", [
    ("tin_left", "tin_right", "service_left", "service_right"),
    ("service_left", "service_right", "out_left", "out_right"),
    ("tin_left", "service_left", "service_right", "out_left", "out_right"),
])
def test_any_two_points_per_side_map_the_wall(names):
    h, used = wall_homography({n: _px(n) for n in names})
    assert sorted(used) == sorted(names)
    ball_m = (2.3, 1.1)
    p = TRUE_H @ np.array([*ball_m, 1.0])
    assert np.allclose(apply_h(h, [p[0] / p[2], p[1] / p[2]])[0], ball_m, atol=1e-6)


def test_one_side_short_is_refused():
    with pytest.raises(PilotError, match="two of tin, service and out on each side"):
        wall_homography({n: _px(n) for n in ("tin_left", "service_left", "out_left", "service_right")})


def test_wall_map_says_which_points_it_used():
    eye = {"wall_px": {"A": {n: _px(n) for n in ("service_left", "service_right", "out_left", "out_right")}}}
    wm, why = wall_map(eye, "A")
    assert wm is not None and why == ""
    assert "service_left, service_right, out_left, out_right" in wm.basis
    usual = {"wall_px": {"A": {n: _px(n) for n in ("tin_left", "tin_right", "service_left", "service_right")}}}
    assert "four hand-clicked wall points" in wall_map(usual, "A")[0].basis
