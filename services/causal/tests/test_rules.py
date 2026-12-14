"""Tests for causal.rules: RULES' predicted wall shifts from each hit's own launch. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from coach.rules_fix import contact_point, fly_to_front_wall

from causal import io as cio
from causal import rules


def test_rule_columns_are_the_three_assumed_slopes(synthetic_table):
    hits, _ = cio.from_table(synthetic_table)
    cols = rules.rule_columns(hits.features)
    assert set(cols) == {"forearm_roll_deg", "shoulder_turn_deg", "hand_vs_front_foot_m"}


def test_rules_shifts_follow_the_feature_shifts(synthetic_table):
    hits, rows = cio.from_table(synthetic_table)
    shift = np.zeros((hits.n_blocks, len(hits.features)))
    j = hits.features.index("forearm_roll_deg")
    b_open, b_closed = hits.names.index("open"), hits.names.index("closed")
    shift[b_open, j], shift[b_closed, j] = -15.0, +15.0
    rs = rules.rules_shifts(synthetic_table, rows, hits, shift)
    assert rs.available and rs.hits_flown > 0
    i_open, i_closed = rs.blocks.index(b_open), rs.blocks.index(b_closed)
    y = rs.predicted["wall_y_m"]
    assert np.sign(y[i_open]) == -np.sign(y[i_closed]) != 0
    assert rs.low["wall_y_m"][i_open] <= y[i_open] <= rs.high["wall_y_m"][i_open]
    others = [i for i, b in enumerate(rs.blocks) if b not in (b_open, b_closed)]
    assert np.allclose(y[others], 0.0) and np.allclose(rs.predicted["wall_x_m"][others], 0.0)


def test_two_ms_step_moves_the_wall_point_under_a_millimetre(synthetic_table):
    row = next(r for r in synthetic_table.rows if r.get("speed_launch_mps"))
    p0 = contact_point(synthetic_table, row)
    for elev, az in ((5.0, 0.0), (12.0, -4.0), (2.0, 3.0)):
        a = fly_to_front_wall(p0, 40.0, elev, az, rules.STEP_S)
        b = fly_to_front_wall(p0, 40.0, elev, az, 0.0005)
        assert np.max(np.abs(a - b)) < 1e-3


def test_no_launch_means_not_available(synthetic_table):
    hits, rows = cio.from_table(synthetic_table)
    bare = [{k: v for k, v in r.items() if k != "speed_launch_mps"} for r in rows]
    rs = rules.rules_shifts(synthetic_table, bare, hits, np.zeros((hits.n_blocks, len(hits.features))))
    assert not rs.available and "launch" in rs.why
    assert rs.hits_flown == 0 == pytest.approx(0)
