"""Tests for causal.analysis: the six parts on MOCK sessions, and fast versions of bars C1 and C4. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from causal import analysis as an
from causal import io as cio
from causal import sim


def test_gate():
    assert an.gate(1.0, 0.1, 1.0) == (True, "")
    ok, why = an.gate(0.2, 0.01, 1.0)
    assert not ok and an.NOT_MOVED in why and "0.20" in why
    ok, why = an.gate(0.5, 0.2, 1.0)
    assert not ok and "F 6.2" in why


def test_first_stage_names_target_and_spill_over(default_hits):
    hits, _ = default_hits
    stage = an.first_stage(hits)
    assert len(stage) == 8 and all(r["compound"] for r in stage)
    assert all(r["strong"] and r["as_meant"] for r in stage)
    arm = next(r for r in stage if r["instruction"] == "arm-only")
    assert "elbow_deg" in arm["also_moved"]


def test_c1_fast_instrument_close_to_causal_within_doubled():
    """A small version of bar C1: 12 runs instead of 200."""
    w = sim.world()
    b = sim.truth(w).slopes["wall_y_m"]["forearm_roll_deg"]
    liml, within = [], []
    for seed in range(12):
        hits, _ = sim.simulate(w, seed)
        ins = an.instruments(hits, "wall_y_m")
        liml.append(ins["features"]["forearm_roll_deg"]["liml"]["estimate"])
        within.append(an.slopes(hits, "wall_y_m", draws=20)["features"]["forearm_roll_deg"]["within"])
    assert abs(np.median(liml) / b - 1.0) <= 0.25
    assert np.median(within) / b - 1.0 == pytest.approx(w.planted_bias, abs=0.25)


def test_c4_fast_weak_instruction_gets_no_estimate():
    """A small version of bar C4: a weak instruction is named and given no estimate, in every run."""
    for seed in range(6):
        hits, _ = sim.simulate(sim.world(weak={"open": 0.1, "closed": 0.2}), seed)
        stage = an.first_stage(hits)
        ins = an.instruments(hits, "wall_y_m", stage)
        for name in ("open", "closed"):
            row = next(r for r in stage if r["block"] == name)
            assert not row["strong"] and an.NOT_MOVED in row["verdict"]
            assert name in ins["no_estimate"] and name not in ins["instrument_blocks"]
        assert ins["features"]["forearm_roll_deg"]["estimate"] is None


def test_slopes_report_both_and_the_noise_fix(default_hits):
    hits, _ = default_hits
    s = an.slopes(hits, "wall_y_m", draws=50)
    row = s["features"]["forearm_roll_deg"]
    for key in ("within", "within_low", "within_high", "between", "between_low", "between_high", "difference",
                "p_equal", "within_noise_corrected", "reliability"):
        assert row[key] is not None, key
    assert row["within_low"] <= row["within"] <= row["within_high"]
    assert set(s["noise_known_for"]) == set(hits.features)


def test_drift_table_states_its_limit(default_hits):
    hits, _ = default_hits
    d = an.drift_table(hits)
    assert d["available"] and d["normal_blocks"] == 2 and "cannot" not in d["limit"] or "nothing" in d["limit"]
    assert set(d["columns"]) == set(hits.features + hits.outcomes)


def test_analyse_and_pool_on_the_synthetic_table(synthetic_table):
    hits, rows = cio.from_table(synthetic_table)
    r = an.analyse(hits, synthetic_table, rows, deals=19, draws=100)
    assert r["report_only"] is True and r["label"] == "MOCK" and r["labels"]["predicted"] == "MOCK"
    assert r["calibration"]["rules"]["available"]
    row = r["calibration"]["model"]["wall_y_m"]["blocks"][0]
    assert 0.0 <= row["observed_p_block_noise_reading"] <= 1.0 and 0.0 <= row["observed_p_drift_reading"] <= 1.0
    fixes = {f["fix"]: f for f in r["fixes"]}
    assert set(fixes) == set(an.fix_changes())
    for f in fixes.values():
        for v in f["verdicts"].values():
            assert v.startswith(("supported", "contradicted", "not testable"))
    pooled = an.pool([r])
    pre = pooled["pre_registered"]
    assert pooled["report_only"] is True and not pre["counts_as_the_registered_test"]
    assert pre["planned_instances"] == 16


def test_effect_p():
    assert an.effect_p(0.0, 1.0) == pytest.approx(1.0)
    assert an.effect_p(1.96, 1.0) == pytest.approx(0.05, abs=1e-3)
    assert np.isnan(an.effect_p(1.0, 0.0))
