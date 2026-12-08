"""The power table (its path of worlds, its seed) and the package's file reading and writing."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from coach.hits import REPO_ROOT
from population import io as pio
from population import power
from population import simulate as sim


@pytest.fixture(scope="module")
def a() -> sim.Anchor:
    return sim.anchor()


def test_world_path_and_interpolation(a):
    assert power.world_at(0.3, a).flip == 0.3 and power.world_at(0.3, a).extra == 0.0
    assert power.world_at(1.25, a).flip == 0.5 and power.world_at(1.25, a).extra == pytest.approx(0.75)
    cal = [power.TrueR(0.0, 0, 0, 0.1, 1, 10, 0.99), power.TrueR(1.0, 0.5, 0.5, 0.5, 5, 10, 0.95),
           power.TrueR(2.0, 0.5, 1.5, math.nan, math.inf, math.inf, 0.6)]
    assert power.h_for(0.3, cal) == pytest.approx(0.5)
    assert power.h_for(1.0, cal) is None  # unreachable: its rows become the exchangeable null
    with pytest.raises(power.PowerError):
        power.world_at(-0.1, a)


def test_u6_small_power_table_is_reproduced_exactly_from_its_seed(a):
    kw = dict(reps=3, players=(6,), hits=(60,), targets=(0.5, 1.0), path=(0.5, 1.0, 1.25), cal_players=40)
    t1, t2 = power.to_json(power.build(a, seed=5, **kw)), power.to_json(power.build(a, seed=5, **kw))
    assert t1 == t2
    assert t1["label"] == "MOCK" and t1["report_only"] is True and t1["between_player_spread"] == "ASSUMED"
    for c in t1["cells"]:
        assert sum(c["p"].values()) == pytest.approx(1.0)
        assert all(0.0 <= v <= 0.5 for v in c["mc_se"].values())
    kinds = {c["target_r"]: c["kind"] for c in t1["cells"]}
    if kinds[1.0] == "null":
        assert [c["true_r"] for c in t1["cells"] if c["target_r"] == 1.0] == [1.0]
    t3 = power.to_json(power.build(a, seed=6, **kw))
    assert t3["calibration"] != t1["calibration"]


def test_parse_players_and_session_names():
    assert pio.parse_players(["p1:S1,S2", "p2:S3"]) == {"p1": ["S1", "S2"], "p2": ["S3"]}
    for bad in (["p1"], ["p1:"], ["p1:S1", "p1:S2"], ["p1:../x"], ["p1:trials"]):
        with pytest.raises(pio.PopulationIOError):
            pio.parse_players(bad)


def test_reports_go_only_where_allowed(tmp_path):
    path = pio.write_report({"label": "MOCK", "x": np.float64(0.5), "y": [math.nan, np.int64(3)]},
                            tmp_path / "out" / "r.json")
    data = json.loads(path.read_text())
    assert data == {"report_only": True, "label": "MOCK", "x": 0.5, "y": [None, 3]}
    for bad in (REPO_ROOT / "data" / "raw" / "x.json", REPO_ROOT / "data" / "processed" / "trials" / "x.json",
                REPO_ROOT / "data" / "processed" / "sessions" / "x.json"):
        with pytest.raises(pio.PopulationIOError):
            pio.write_report({}, bad)


def test_sessions_lists_hit_tables_and_skips_the_trials_folder(tmp_path):
    for name in ("2026-12-05-a", "trials", "empty"):
        (tmp_path / name).mkdir()
    (tmp_path / "2026-12-05-a" / "hits.parquet").write_bytes(b"")
    (tmp_path / "trials" / "hits.parquet").write_bytes(b"")
    assert pio.sessions(tmp_path) == ["2026-12-05-a"]
    assert pio.sessions(tmp_path / "missing") == []
    assert pio.session_yaml("2026-12-05-a", raw_dir=tmp_path) is None


def test_session_yaml_and_swing_files_are_read(tmp_path):
    (tmp_path / "s1").mkdir()
    (tmp_path / "s1" / "session.yaml").write_text("hand: left\nplayer_height_m: 1.81\n", encoding="utf-8")
    assert pio.session_yaml("s1", raw_dir=tmp_path) == {"hand": "left", "player_height_m": 1.81}
    (tmp_path / "s1" / "swings").mkdir()
    (tmp_path / "s1" / "swings" / "h1.json").write_text(json.dumps(sim.mock_swing(seed=1)), encoding="utf-8")
    (tmp_path / "s1" / "swings" / "h2.json").write_text("{", encoding="utf-8")
    got = pio.swing_files("s1", ["h1", "h2", "h3"], sessions_dir=tmp_path)
    assert len(got) == 1 and got[0]["metadata"]["mock"] is True
