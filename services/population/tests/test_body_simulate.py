"""Body metrics from swing files and session.yaml, and the made-up players they are tested on (MOCK)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from population import body
from population import simulate as sim

PACKAGE = Path(__file__).resolve().parents[1]


def test_lengths_are_recovered_from_mock_swings():
    swings = [sim.mock_swing(size=1.1, seed=i, noise_m=0.003) for i in range(8)]
    bm = body.body_metrics("p", swings, {"hand": "right", "player_height_m": 1.9})
    ref = sim.REF_BONES
    assert bm.value["arm_m"] == pytest.approx(1.1 * (ref["upper_arm"] + ref["forearm"]), abs=0.01)
    assert bm.value["forearm_share"] == pytest.approx(ref["forearm"] / (ref["upper_arm"] + ref["forearm"]), abs=0.01)
    assert bm.value["shoulder_width_m"] == pytest.approx(1.1 * ref["shoulder_width"], abs=0.01)
    assert bm.value["torso_m"] == pytest.approx(1.1 * ref["torso"], abs=0.01)
    assert bm.value["height_m"] == 1.9 and bm.value["hand"] == 1.0
    assert all(bm.label[m] == "MOCK" for m in body.METRICS)  # simulated files give MOCK metrics
    assert 0 < bm.sd["arm_m"] < 0.01 and bm.hits == 8


def test_left_hander_reads_the_left_arm_and_height_comes_from_the_chain():
    swings = [sim.mock_swing(size=1.0, hand="L", seed=i, noise_m=0.0) for i in range(4)]
    bm = body.body_metrics("q", swings, None)
    assert bm.value["hand"] == -1.0
    chain = sum(sim.REF_BONES[k] for k in ("thigh", "shin", "torso", "neck_head"))
    assert bm.value["height_m"] == pytest.approx(chain / body.CHAIN_PER_HEIGHT, rel=0.03)
    assert any("height from the skeleton" in n for n in bm.notes)


def test_an_assumed_scale_is_labelled_and_widens_the_uncertainty():
    swings = []
    for i in range(5):
        s = sim.mock_swing(seed=i)
        s["metadata"].update(scale_source="assumed", mock=False)
        swings.append(s)
    bm = body.body_metrics("r", swings, {"hand": "right"})
    assert bm.label["arm_m"] == "ASSUMED" and bm.label["forearm_share"] == "MEASURED"
    assert bm.sd["arm_m"] >= body.ASSUMED_SCALE_SD * bm.value["arm_m"] * 0.99


def test_too_few_files_and_missing_joints_give_nan_not_a_guess():
    bm = body.body_metrics("s", [sim.mock_swing(seed=0)], {"hand": "right"})
    assert math.isnan(bm.value["arm_m"]) and bm.hits == 1
    s = sim.mock_swing(seed=1)
    for f in s["frames"]:
        f["joints"][14] = [0.0, 0.0, 0.0]  # the right elbow never seen
    assert math.isnan(body.swing_lengths(s, "R")["arm_m"])
    with pytest.raises(body.BodyError):
        body.body_metrics("t", [sim.mock_swing(seed=2, hand="R"), sim.mock_swing(seed=3, hand="L")], None)


def test_zscaler_drops_metrics_that_do_not_vary_or_are_missing():
    M = np.array([[1.8, 0.6, 1.0, np.nan], [1.7, 0.5, 1.0, 0.3], [1.9, 0.7, 1.0, 0.4]])
    zs = body.ZScaler.fit(M)
    assert zs.keep == (0, 1)
    z = zs.z(M)
    assert z.shape == (3, 3) and np.allclose(z[:, 0], 1.0) and np.allclose(z[:, 1:].mean(0), 0.0)


def test_mock_table_plants_other_rules_and_is_labelled_mock():
    a = sim.mock_table(1, "pa", per_block=6)
    b = sim.mock_table(1, "pb", per_block=6, roll=2.0)
    assert a.mock and "MOCK" in a.source and a.player == "pa"
    assert all(r["player_id"] == "pb" for r in b.rows)
    ya, yb = np.array([r["launch_elev_deg"] for r in a.rows]), np.array([r["launch_elev_deg"] for r in b.rows])
    roll = np.array([r["forearm_roll_deg"] for r in a.rows])
    slope_a, slope_b = np.polyfit(roll, ya, 1)[0], np.polyfit(roll, yb, 1)[0]
    assert slope_b == pytest.approx(2.0 * slope_a, rel=0.25)


def test_population_draw_shapes_and_seed():
    w = sim.body_world(0.5, metrics=3, seed=0)
    p1 = sim.draw(w, 5, 7, np.random.default_rng(3))
    p2 = sim.draw(w, 5, 7, np.random.default_rng(3))
    assert p1.X.shape == (5, 7, 10) and p1.Z.shape == (5, 4) and np.array_equal(p1.y, p2.y)
    st = sim.stats_of(p1)
    assert st.players == 5 and st.d == 10
    with pytest.raises(sim.SimulateError):
        sim.body_world(1.5)


def test_the_package_never_imports_the_reference_package():
    import re
    pattern = re.compile(r"^[ \t]*(from|import)[ \t]+(reference\b|coach\.reference_tools|coach\.watch_both)", re.M)
    for p in PACKAGE.rglob("*.py"):
        assert not pattern.search(p.read_text(encoding="utf-8")), p
