"""measure.timing: the moment a sound was made, from when the phone heard it."""

from __future__ import annotations

import numpy as np
import pytest

from acoustic.geometry import ASSUMED
from measure import fixes
from measure.timing import moment_of_contact, row_wall_point, travel_s
from sync.run import sound_delay


def test_the_racket_travel_is_the_delay_the_watch_clock_is_fitted_with():
    geo = ASSUMED  # the plan's worked example: phone at the back wall, centre
    t2, t3 = travel_s(geo)
    d = geo.distances()
    assert t2 == pytest.approx(d["d2_m"] / geo.c) and t3 == pytest.approx(d["d3_m"] / geo.c)
    assert t2 == pytest.approx(sound_delay(geo, None)[0])  # sync.run takes this off every heard knock
    assert 0.010 < t2 < t3 < 0.035  # from the back of the court: a racket 4-5 m away, the front wall ~10 m
    assert fixes.travel_s is travel_s  # the fix page opens on the same moments


def test_the_wall_point_comes_from_the_row_when_it_has_one():
    geo = ASSUMED  # the plan's worked example: phone at the back wall, centre
    assert row_wall_point(geo, {"wall_x_m": None, "wall_y_m": 1.2}) is None
    assert row_wall_point(geo, {"wall_x_m": float("nan"), "wall_y_m": 1.2}) is None
    point = row_wall_point(geo, {"wall_x_m": 1.5, "wall_y_m": 2.0})
    assert np.allclose(point, [geo.x_from_forehand(1.5), 2.0, 0.0])
    _, t3_target = travel_s(geo)
    _, t3_point = travel_s(geo, point)
    # Never further from the target's travel than the distance between the two points, at the speed of sound.
    assert abs(t3_point - t3_target) <= np.linalg.norm(point - geo.target) / geo.c + 1e-12


def test_the_moment_of_contact_takes_off_the_travel_the_skeleton_file_records():
    swing = {"metadata": {"sound_travel_s": 0.0146}}
    assert moment_of_contact(12.5, swing) == pytest.approx(12.4854)
    assert moment_of_contact(np.float32(12.5), swing) == pytest.approx(12.4854, abs=1e-6)  # numpy numbers too
    assert moment_of_contact(12.5, {}) == 12.5  # a file from before 3 Dec 2026: taken as it is
    assert moment_of_contact(12.5, {"metadata": {"sound_travel_s": None}}) == 12.5
    for bad in (None, float("nan"), True, "late"):
        assert moment_of_contact(bad, swing) is None
