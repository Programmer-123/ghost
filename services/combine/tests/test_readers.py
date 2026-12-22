"""The readers: a squash hit table and a tennis serve table become runs that keep what the table says. Owner: aryan."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from combine import board as bd
from combine import readers as rd

FIXTURE = Path(__file__).resolve().parents[2] / "coach" / "tests" / "fixtures" / "mock_hits.json"


def _row(i: int, x: float | None = 0.75, y: float | None = 2.0, **kw) -> dict:
    r = {"hit_id": f"h{i}", "block": "normal", "clean": True, "t_contact_s": float(i), "fps_real": 240.0,
         "wall_x_m": x, "wall_y_m": y, "speed_launch_mps": 40.0 + i}
    r.update(kw)
    return r


def _hits(tmp_path: Path, rows: list[dict], label: str | None = "MEASURED") -> Path:
    p = tmp_path / "hits.json"
    p.write_text(json.dumps({"rows": rows, **({"label": label} if label else {})}), encoding="utf-8")
    return p


def test_the_box_is_cut_at_the_tin_and_the_out_line():
    assert rd.Box(y_m=0.6, half_height_m=0.5).bottom_m == pytest.approx(0.63)
    assert rd.Box(y_m=4.4, half_height_m=0.5).top_m == pytest.approx(4.57)
    b = rd.Box()
    assert b.inside(0.75, 2.0) and b.inside(1.15, 2.5) and not b.inside(1.16, 2.0) and not b.inside(0.75, 1.49)


def test_the_coach_mock_fixture_becomes_a_mock_run_that_counts(drills):
    run = rd.from_hits(FIXTURE, "P00", 1, "2026-12-20", "aryan")
    assert run["label"] == "MOCK" and run["drill"] == "squash.drive_box" and run["capture"]["fps"] == 240.0
    c = bd.checked([run], drills)[0]
    assert c.ok, c.problems
    assert len(c.counted) == drills["squash.drive_box"].reps
    with pytest.raises(rd.ReaderError, match="can't relabel"):
        rd.from_hits(FIXTURE, "P00", 1, "2026-12-20", "aryan", label="MEASURED")


def test_clean_rows_only_no_reference_blocks_in_contact_order_and_missing_stays_missing(tmp_path):
    rows = [_row(3), _row(1, x=None), _row(2, clean=False), _row(4, block="REF-L1"), _row(0, x=2.0, y=3.0),
            _row(5, clean="true", fps_real=120.0)]
    run = rd.from_hits(_hits(tmp_path, rows), "P00", 1, "2026-12-20", "aryan")
    assert [r["t_s"] for r in run["reps"]] == [0.0, 1.0, 3.0, 5.0]
    v = [r["values"] for r in run["reps"]]
    assert [x["in_box"] for x in v] == [0, None, 1, 1]
    assert v[1]["dist_to_target_m"] is None and v[1]["height_spread_m"] == 2.0
    assert v[0]["dist_to_target_m"] == pytest.approx(((2.0 - 0.75) ** 2 + 1.0) ** 0.5, abs=1e-4)
    assert run["capture"]["fps"] == 120.0  # the lowest frame rate of the rows used
    blocked = rd.from_hits(_hits(tmp_path, rows + [_row(9, block="B2")]), "P00", 1, "2026-12-20", "aryan", block="B2")
    assert [r["t_s"] for r in blocked["reps"]] == [9.0]
    with pytest.raises(rd.ReaderError, match="no clean hits to use in block B9"):
        rd.from_hits(_hits(tmp_path, rows), "P00", 1, "2026-12-20", "aryan", block="B9")


def test_a_custom_box_and_the_label_rules(tmp_path):
    rows = [_row(1, x=2.5, y=3.0), _row(2)]
    p = _hits(tmp_path, rows, label=None)
    with pytest.raises(rd.ReaderError, match="carries no label"):
        rd.from_hits(p, "P00", 1, "2026-12-20", "aryan")
    run = rd.from_hits(p, "P00", 1, "2026-12-20", "aryan", label="MEASURED", box=rd.Box(2.5, 3.0, 0.3, 0.3))
    assert [r["values"]["in_box"] for r in run["reps"]] == [1, 0]
    assert "box 2.5 m" in run["capture"]["source"]
    with pytest.raises(rd.ReaderError, match="label must be one of"):
        rd.from_hits(p, "P00", 1, "2026-12-20", "aryan", label="PREDICTED")


def test_csv_and_parquet_hit_tables(tmp_path):
    rows = [_row(i, x=0.75 + 0.1 * i) for i in range(4)]
    c = tmp_path / "hits.csv"
    with c.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from_csv = rd.from_hits(c, "P00", 1, "2026-12-20", "aryan", label="MEASURED")
    assert [r["values"]["in_box"] for r in from_csv["reps"]] == [1, 1, 1, 1]
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    q = tmp_path / "hits.parquet"
    pq.write_table(pa.Table.from_pylist(rows), q)
    from_pq = rd.from_hits(q, "P00", 1, "2026-12-20", "aryan", label="MEASURED")
    assert [r["values"] for r in from_pq["reps"]] == [r["values"] for r in from_csv["reps"]]
    with pytest.raises(rd.ReaderError, match="no such hit table"):
        rd.read_hits(tmp_path / "missing.parquet")
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(rd.ReaderError, match="holds rows"):
        rd.read_hits(bad)


def _serves(tmp_path: Path, rows: list[dict], label: str = "MEASURED") -> Path:
    p = tmp_path / "serve_table.json"
    p.write_text(json.dumps({"kind": "serve_table", "label": label, "fps": 240, "rows": rows}), encoding="utf-8")
    return p


def test_serve_table_damp_balls_never_count_and_in_out_net(tmp_path, drills):
    rows = [{"serve_id": "s2", "t_s": 2.0, "in_out": "out", "landing_x_m": 1.0, "dist_to_target_m": 1.5,
             "ball_speed_proxy_mps": 40.0},
            {"serve_id": "s1", "t_s": 1.0, "in_out": "in", "landing_x_m": 0.5, "dist_to_target_m": 0.4,
             "ball_speed_proxy_mps": 42.0},
            {"serve_id": "s3", "t_s": 3.0, "in_out": "net", "landing_x_m": None, "dist_to_target_m": 9.0},
            {"serve_id": "s4", "t_s": 4.0, "in_out": "let"},
            {"serve_id": "s5", "t_s": 0.5, "in_out": "in", "damp": True}]
    radar = tmp_path / "radar.csv"
    radar.write_text("serve_id,mps\ns1,44.5\ns2,\n", encoding="utf-8")
    run = rd.from_serves(_serves(tmp_path, rows), "P00", 1, "2026-12-20", "aryan", rd.read_radar(radar))
    v = [r["values"] for r in run["reps"]]
    assert [r["t_s"] for r in run["reps"]] == [1.0, 2.0, 3.0, 4.0]
    assert [x["in_rate"] for x in v] == [1, 0, 0, None]
    assert v[2]["dist_to_target_m"] is None  # no landing point, no distance
    assert [x["radar_top3_mps"] for x in v] == [44.5, None, None, None]
    assert run["capture"]["kit"] == ["phone", "radar"] and run["label"] == "MEASURED"
    plain = rd.from_serves(_serves(tmp_path, rows, "MOCK"), "P00", 1, "2026-12-20", "aryan")
    assert "radar_top3_mps" not in plain["reps"][0]["values"] and plain["capture"]["kit"] == ["phone"]
    with pytest.raises(rd.ReaderError, match="no serves to use"):
        rd.from_serves(_serves(tmp_path, [rows[-1]]), "P00", 1, "2026-12-20", "aryan")
    with pytest.raises(rd.ReaderError, match="label must be one of"):
        rd.from_serves(_serves(tmp_path, rows, "PREDICTED"), "P00", 1, "2026-12-20", "aryan")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"kind": "hits", "rows": []}), encoding="utf-8")
    with pytest.raises(rd.ReaderError, match="not a serve table"):
        rd.from_serves(other, "P00", 1, "2026-12-20", "aryan")


SERVICES = Path(__file__).resolve().parents[2]


def _ast_dict(path: Path, name: str):
    import ast
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name) and target.id == name:
                return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not in {path}")


def test_the_readers_still_match_the_tables_they_read():
    """The combine reads these files without importing their packages, so their text is checked instead."""
    t = _ast_dict(SERVICES / "bowltarget" / "targets.py", "LENGTHS")["good"]
    line = _ast_dict(SERVICES / "bowltarget" / "targets.py", "LINES")["off"]
    z = rd.BOWL_ZONE
    assert (z["length_from_m"], z["length_to_m"]) == t and (z["line_from_m"], z["line_to_m"]) == line
    assert '"kind": "bowl_deliveries"' in (SERVICES / "bowltarget" / "deliveries.py").read_text()
    assert '"kind": "bowl_target_practice"' in (SERVICES / "bowltarget" / "report.py").read_text()
    assert '"full_toss"' in (SERVICES / "bowltarget" / "labels.py").read_text()
    assert 'IN, MISS, UNSURE, NO_PITCH = "in", "miss", "unsure", "no_pitch"' in (
        SERVICES / "bowltarget" / "zone.py").read_text()
    assert '"kind": "serve_table"' in (SERVICES / "serve" / "table.py").read_text()


def _bowling(tmp_path: Path, judged: list[tuple[str, str]], rows: list[dict], target: dict | None = None,
             label: str = "MOCK", session: str = "s1"):
    tp = {"kind": "bowl_target_practice", "session": session, "label": label, "blocks": [
        {"block": "spell", "target": target or {**rd.BOWL_ZONE, "batter": "right"},
         "judged": [{"delivery_id": d, "zone": z} for d, z in judged]},
        {"block": "yorkers", "target": {"length_from_m": 0.4, "length_to_m": 2.0, "line_from_m": 0.1,
                                        "line_to_m": 0.4}, "judged": []}]}
    dt = {"kind": "bowl_deliveries", "session": "s1", "label": "MOCK", "fps": 120.0, "rows": rows}
    a, b = tmp_path / "target_practice.json", tmp_path / "deliveries.json"
    a.write_text(json.dumps(tp), encoding="utf-8")
    b.write_text(json.dumps(dt), encoding="utf-8")
    return a, b


def test_bowling_in_miss_full_toss_unsure_and_not_seen(tmp_path, drills):
    judged = [("d1", "in"), ("d2", "miss"), ("d3", "no_pitch"), ("d4", "unsure"), ("d5", "no_pitch")]
    rows = [{"delivery_id": "d1", "t_s": 5.0, "result": "pitched", "pace_kph": 126.0},
            {"delivery_id": "d2", "t_s": 1.0, "result": "pitched", "pace_kph": None},
            {"delivery_id": "d3", "t_s": 2.0, "result": "full_toss"},
            {"delivery_id": "d4", "t_s": 3.0, "result": "pitched"},
            {"delivery_id": "d5", "t_s": 4.0, "result": "not_seen"}]
    a, b = _bowling(tmp_path, judged, rows)
    run = rd.from_bowling(a, b, "spell", "P00", 1, "2026-12-20", "aryan", " Hard ")
    assert [r["t_s"] for r in run["reps"]] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert [r["values"]["on_target_rate"] for r in run["reps"]] == [0, 0, None, None, 1]
    assert [r["values"]["radar_top3_mps"] for r in run["reps"]] == [None, None, None, None, 35.0]
    assert run["capture"]["conditions"] == {"ball": "hard"} and run["capture"]["fps"] == 120.0
    assert run["capture"]["kit"] == ["phone", "radar"] and run["label"] == "MOCK"
    c = bd.checked([run], drills)[0]
    assert not c.ok and any("needs 24 reps" in p for p in c.problems)  # five balls is not a spell


def test_bowling_refuses_another_zone_another_session_and_no_ball(tmp_path):
    rows = [{"delivery_id": "d1", "t_s": 1.0, "result": "pitched"}]
    a, b = _bowling(tmp_path, [("d1", "in")], rows)
    with pytest.raises(rd.ReaderError, match="not the combine's zone"):
        rd.from_bowling(a, b, "yorkers", "P00", 1, "2026-12-20", "aryan", "hard")
    with pytest.raises(rd.ReaderError, match="no block 'nets'"):
        rd.from_bowling(a, b, "nets", "P00", 1, "2026-12-20", "aryan", "hard")
    with pytest.raises(rd.ReaderError, match="say which ball"):
        rd.from_bowling(a, b, "spell", "P00", 1, "2026-12-20", "aryan", " ")
    a2, b2 = _bowling(tmp_path, [("d1", "in")], rows, session="s2")
    with pytest.raises(rd.ReaderError, match="different sessions"):
        rd.from_bowling(a2, b2, "spell", "P00", 1, "2026-12-20", "aryan", "hard")
    a3, b3 = _bowling(tmp_path, [("d1", "in")], rows, label="MEASURED")
    with pytest.raises(rd.ReaderError, match="different labels"):
        rd.from_bowling(a3, b3, "spell", "P00", 1, "2026-12-20", "aryan", "hard")
    with pytest.raises(rd.ReaderError, match="not a bowl_deliveries file"):
        rd.from_bowling(a, a, "spell", "P00", 1, "2026-12-20", "aryan", "hard")
    no_radar = rd.from_bowling(*_bowling(tmp_path, [("d1", "in")], rows), "spell", "P00", 1, "2026-12-20",
                               "aryan", "hard")
    assert "radar_top3_mps" not in no_radar["reps"][0]["values"] and no_radar["capture"]["kit"] == ["phone"]
