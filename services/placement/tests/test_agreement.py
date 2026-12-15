"""placement's court and rules agree with bounce, mapclick and measure (run in a child process). Owner: aryan.

Nothing here imports bounce, mapclick or measure: agreement.run_probe runs them in a separate Python process.
"""

from __future__ import annotations

from placement import agreement
from placement.evaluate import Placement, evaluate
from placement.search import placement_of, run, small_grid, top

FOUR = Placement("1x", 69.0, 1.0, 8.0, 1.0, 20.0, -8.0)  # exactly 4 floor points and a wall map
THREE = Placement("1x", 69.0, 1.0, 7.0, 1.0, 20.0, -8.0)  # 3 floor points, 4 wall marks: 14 constraints
ELEVEN = Placement("1x", 69.0, 5.64, 7.51, 1.40, -2.0, 0.4)  # about the 11 Dec fit


def test_minimum_rules_constants_and_projection_agree_with_the_real_code():
    g = small_grid(lenses=("1x",), xs=(5.2,), heights=(2.1,), behind_m=(4.0,), on_court_z=())
    best = top(run(g), 1)
    assert best, "the small grid has a passing 1x spot"
    tops = [placement_of(best[0], g)]
    assert evaluate(FOUR)["floor"]["n_in_frame"] == 4 and evaluate(FOUR)["wall"]["solvable"]
    assert evaluate(THREE)["floor"]["n_in_frame"] == 3 and evaluate(THREE)["wall"]["solvable"]
    res = agreement.compare(seed=1, n_random=120, extra=tops + [FOUR, THREE, ELEVEN])
    assert res["constants_equal"] and res["measure_wall_points_equal"]
    assert res["rule_disagreements"] == [] and res["n_subsets"] >= 190
    assert res["projection_max_error"] < 1e-9
    top_fit, four, three, eleven = res["fits"]
    for fit in (top_fit, four):  # placement says both maps solve: bounce's own fit and measure's wall map agree
        assert fit["placement_says"] == {"wall": True, "floor": True}
        assert fit["bounce_label"] == "clicked floor map" and fit["measure_wall_ok"]
        assert fit["bounce_lens_error_m"] < 0.01 and fit["bounce_f_rel_error"] < 0.01
        assert fit["measure_wall_err_m"] < 1e-6
    assert three["placement_says"] == {"wall": True, "floor": False}
    assert three["bounce_label"] == "PREDICTED" and three["measure_wall_ok"]  # bounce: 3 floor points is no map
    assert eleven["placement_says"] == {"wall": False, "floor": False}
    assert eleven["bounce_label"] is None and "constraints" in eleven["bounce_error"]
    assert not eleven["measure_wall_ok"]
