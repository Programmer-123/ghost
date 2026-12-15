"""courtunit radar: pairing, units, misaligned ids, the wrong column and the verdict's edges (MOCK). Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from courtunit import io, radar
from courtunit.__main__ import main
from courtunit.errors import InputError

MPH = 0.44704


def _hits(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    v = rng.uniform(15.0, 35.0, n)
    return pd.DataFrame({"hit_id": [f"2027-01-15-court-{i:03d}" for i in range(1, n + 1)],
                         "hit_no": np.arange(1, n + 1), "speed_launch_mps": v, "speed_wall_mps": 0.8 * v})


def _radar(hits: pd.DataFrame, factor=1.0, unit="mph", ids=None) -> pd.DataFrame:
    to = radar.TO_MPS[unit]
    f = np.broadcast_to(np.asarray(factor, float), (len(hits),))
    return pd.DataFrame({"shot_id": hits["hit_no"] if ids is None else ids,
                         f"radar_{unit}": hits["speed_launch_mps"].to_numpy() * f / to})


def test_perfect_readings_in_mph_pass():
    h = _hits()
    res = radar.pair(h, _radar(h))
    assert res.verdict == radar.PASS and res.n_pairs == 60 and res.n_within == 60
    assert res.median_ratio == pytest.approx(1.0) and res.units == "mph"
    assert res.labels["measured_mps"].startswith("MEASURED")


def test_kmh_and_mps_convert():
    h = _hits()
    for u in ("kmh", "mps"):
        res = radar.pair(h, _radar(h, unit=u))
        assert res.verdict == radar.PASS and res.median_ratio == pytest.approx(1.0)
    one = radar.pair(h, _radar(h, unit="kmh"))
    assert one.pairs[0]["radar_mps"] == pytest.approx(h["speed_launch_mps"][0], rel=1e-3)


def test_hit_ids_also_match():
    h = _hits()
    res = radar.pair(h, _radar(h, ids=h["hit_id"]))
    assert res.n_pairs == 60


def test_not_enough_shots_under_50():
    h = _hits(49)
    assert radar.pair(h, _radar(h)).verdict == radar.NOT_ENOUGH


@pytest.mark.parametrize("n_off,verdict", [(5, radar.PASS), (6, radar.FAIL)])
def test_nine_in_ten_edge_at_50_shots(n_off, verdict):
    h = _hits(50)
    f = np.ones(50)
    f[:n_off] = 1.25  # radar reads 25% high on these: measured / radar = 0.8, outside 10%
    res = radar.pair(h, _radar(h, factor=f))
    assert res.n_pairs == 50 and res.n_within == 50 - n_off and res.verdict == verdict


def test_exactly_ten_percent_counts_as_within():
    h = _hits(50)
    res = radar.pair(h, _radar(h, factor=1.0 / 1.10))  # measured / radar = 1.10 exactly
    assert res.n_within == 50


def test_wall_speed_column_is_not_valid_and_warned_loudly():
    h = _hits()
    res = radar.pair(h, _radar(h), column="speed_wall_mps")
    assert res.verdict == radar.NOT_VALID
    assert any("AT THE FRONT WALL" in w for w in res.warnings)
    assert "!!! WARNING: speed_wall_mps" in radar.report_text(res)


def test_misaligned_ids_are_warned_not_shifted():
    h = _hits(60, seed=3)
    r = _radar(h)
    r["shot_id"] = r["shot_id"] + 1  # every reading typed one shot late
    res = radar.pair(h, r)
    assert any("moved 1 shot(s) earlier" in w for w in res.warnings)
    assert res.verdict == radar.FAIL  # nothing was shifted
    assert "61" in res.unmatched_radar_ids


def test_unmatched_and_duplicate_ids_are_left_out():
    h = _hits(55)
    r = _radar(h)
    r = pd.concat([r, pd.DataFrame({"shot_id": [99, 3], "radar_mph": [50.0, 50.0]})], ignore_index=True)
    res = radar.pair(h, r)
    assert res.unmatched_radar_ids == ["99"] and res.n_pairs == 54
    assert any("more than once" in w and "3" in w for w in res.warnings)


def test_off_axis_gun_reports_the_cosine_angle():
    h = _hits()
    res = radar.pair(h, _radar(h, factor=np.cos(np.radians(25.0))))
    assert res.implied_angle_deg == pytest.approx(25.0, abs=0.5)
    assert any("cos(theta)" in n for n in res.notes)
    assert res.verdict == radar.FAIL  # cos 25 = 0.906: 10.4% off, and the bar is not corrected


def test_reading_high_is_flagged():
    h = _hits()
    res = radar.pair(h, _radar(h, factor=1.08))
    assert res.implied_angle_deg is None and any("HIGH" in n for n in res.notes)


def test_units_must_be_known():
    h = _hits()
    r = pd.DataFrame({"shot_id": h["hit_no"], "radar": h["speed_launch_mps"]})
    with pytest.raises(InputError, match="units"):
        radar.pair(h, r)
    assert radar.pair(h, r, units="mps").verdict == radar.PASS
    with pytest.raises(InputError, match="disagrees"):
        radar.pair(h, _radar(h), units="kmh")


def test_missing_measured_speed_is_left_out():
    h = _hits(52)
    h.loc[0, "speed_launch_mps"] = np.nan
    res = radar.pair(h, _radar(h.fillna(20.0)))
    assert res.n_pairs == 51 and any("no measured" in n for n in res.notes)


def test_template_round_trip_and_cli(tmp_path, capsys):
    h = _hits(60)
    hp = tmp_path / "hits.csv"
    h.to_csv(hp, index=False)
    tp = tmp_path / "radar.csv"
    assert main(["radar-template", "--out", str(tp), "--hits", str(hp)]) == 0
    sheet = io.read_radar(tp)
    assert list(sheet.columns)[:2] == ["shot_id", "radar_mph"] and len(sheet) == 60
    sheet["radar_mph"] = h["speed_launch_mps"] / MPH
    filled = tmp_path / "filled.csv"
    sheet.to_csv(filled, index=False)
    out = tmp_path / "r.json"
    assert main(["radar", "--hits", str(hp), "--radar", str(filled), "--json", str(out)]) == 0
    d = json.loads(out.read_text())
    assert d["verdict"] == "PASS" and d["report_only"] is True and d["schema"] == "courtunit-radar-v1"
    assert main(["radar", "--hits", str(hp), "--radar", str(filled), "--column", "speed_wall_mps"]) == 4
    assert main(["radar-template", "--out", str(tp)]) == 1  # never overwrites
    assert "VERDICT" in capsys.readouterr().out
