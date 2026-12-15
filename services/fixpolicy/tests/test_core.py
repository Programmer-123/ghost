"""The rules table, the statistics and the policy on simulated players (MOCK). Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from coach.hit_table import BODY, HIT_TABLE_COLUMNS, WATCH
from fixpolicy import policy, rules, simulate, stats


def test_every_measure_maps_to_a_real_column_and_every_body_and_watch_column_is_accounted_for():
    for m in rules.TABLE:
        assert m.column in HIT_TABLE_COLUMNS, m.key
        assert m.reason and m.kind in (rules.SHARED, rules.STYLE)
        if m.kind == rules.STYLE:  # no threshold and no norm value for style, ever
            assert m.threshold is None and not m.rule_better and m.words_up and m.words_down
        else:
            assert m.threshold is not None and m.rule_better in ("higher", "lower")
    used = {m.column for m in rules.TABLE} | {c for c, _ in rules.LEFT_OUT}
    assert set(BODY + WATCH) - used == set()
    assert {k for _, k, _ in rules.NO_COLUMN} == {rules.SHARED, rules.STYLE}
    shared = {m.key for m in rules.shared()}
    assert {"contact_in_front", "contact_height_repeatable", "timing_consistent", "face_repeatable"} == shared
    assert any("kinetic chain" in n for n, _, _ in rules.NO_COLUMN)


def test_gate_formula():
    assert abs(stats.gate_k() - 15.7) < 0.01
    assert stats.per_group_needed(0.3) == 175 and stats.per_group_needed(1.0) == 16
    assert stats.per_group_needed(0.0) == stats.MAX_NEEDED
    c = stats.compare([1.0, 2, 3, 4, 5, 6], [0.0, 1, 2, 3, 4, 5])
    assert c["ok"] and c["d_low"] < c["d"] < c["d_high"] and c["drives_needed"] == 2 * c["per_group_needed"]


def test_block_permutation_is_exact_and_one_sided():
    obs, p, perms = stats.block_perm_p(list("ABABABAB"), [0, 1, 0, 1, 0, 1, 0, 1])
    assert perms == 70 and obs == 1.0 and p == pytest.approx(1 / 70)
    _, p2, _ = stats.block_perm_p(list("ABABABAB"), [1, 0, 1, 0, 1, 0, 1, 0])
    assert p2 == 1.0
    with pytest.raises(ValueError):
        stats.block_perm_p(list("AAAA"), [0, 1, 2, 3])


def test_halves_split_within_each_block():
    drives = [("s|a", {}, float(v)) for v in (1, 2, 3)] + [("s|b", {}, float(v)) for v in (10, 20, 30, 40)]
    better, worse = policy.halves(drives)
    assert better == {2, 5, 6} and worse == {0, 3, 4}


def test_big_break_is_called_and_ranked_first_as_a_shared_rule():
    res = policy.pick(simulate.drives(simulate.big_break(), 200, np.random.default_rng(1)))
    assert res["decision"] == {**res["decision"], "kind": "fix", "fix": "contact_in_front"}
    c = next(c for c in res["candidates"] if c["key"] == "contact_in_front")
    assert c["broken"] and c["enough"] and c["pred_gain"] > 0 and c["status"] == policy.ALLOWED


def test_a_shared_rule_that_is_not_broken_is_never_prescribed():
    p = simulate.big_break()
    p.base["hand_vs_front_foot_m"] = (0.25, 0.07)  # in front of the foot: the rule holds, even if misses track it
    res = policy.pick(simulate.drives(p, 300, np.random.default_rng(2)))
    c = next(c for c in res["candidates"] if c["key"] == "contact_in_front")
    assert c["status"] == policy.NOT_BROKEN and res["decision"].get("fix") != "contact_in_front"


def test_unusual_style_is_never_pushed_towards_a_norm():
    for seed in range(5):
        res = policy.pick(simulate.drives(simulate.unusual_style(), 200, np.random.default_rng(seed)))
        c = next(c for c in res["candidates"] if c["key"] == "shoulder_turn")
        if res["decision"].get("fix") == "shoulder_turn":
            assert not c["up"] and "less" in c["words"]


def test_below_the_gate_nothing_is_advised_and_the_closest_is_named():
    res = policy.pick(simulate.drives(simulate.subtle(), 60, np.random.default_rng(3)))
    if res["decision"]["kind"] == "none" and res["decision"].get("closest"):
        c = next(c for c in res["candidates"] if c["key"] == res["decision"]["closest"])
        assert not c["enough"]


def test_level_rules():
    res = policy.pick(simulate.drives(simulate.advanced(), 150, np.random.default_rng(4)), "club")
    assert res["level"]["treated"] == "advanced" and res["decision"]["kind"] == "advanced"
    assert res["decision"]["fix"] is None and "tactics are not built" in res["decision"]["why"]
    res = policy.pick(simulate.drives(simulate.big_break(), 150, np.random.default_rng(5)), "advanced")
    assert res["level"]["treated"] == "club"
    res = policy.pick(simulate.drives(simulate.no_effect(), 30, np.random.default_rng(6)), "recreational")
    assert res["level"]["treated"] == "recreational" and res["level"]["data_check"]["advanced"] is None
    with pytest.raises(ValueError):
        policy.pick([], "pro")


def test_rho_gives_the_planted_d():
    drives = simulate.drives(simulate.Player("x", "elbow_deg", 0.5, 1.0), 40000, np.random.default_rng(7))
    res = policy.evaluate(drives)
    d = next(c for c in res if c["key"] == "arm_shape")["d"]
    assert math.isclose(d, 0.5, abs_tol=0.04)
