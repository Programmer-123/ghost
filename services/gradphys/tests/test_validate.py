"""The validate command: exit codes, labels, NOT RUN rows and the JSON. Owner: aryan."""

from __future__ import annotations

import json

from gradphys import validate
from gradphys.validate import FAIL, NOT_RUN, PASS, REPORT, Check


def test_g4_and_g5_pass_on_small_runs():
    assert validate.check_g4(False)[0].status == PASS
    assert validate.check_g5(5, 2, False)[0].status == PASS


def test_smoke_rows_never_say_pass_or_fail():
    rows = validate.check_g4(True) + validate.check_g3(3, 4, True)
    assert {r.status for r in rows} == {validate.SMOKE}


def test_exit_codes():
    ok = Check("G1", "w", "v", "b", PASS)
    bad = Check("G2", "w", "v", "b", FAIL)
    none = Check("R4", "w", "0 of 0 swings compared", "", NOT_RUN, label="")
    assert validate.exit_code([ok], "synthetic") == 0
    assert validate.exit_code([ok, bad], "synthetic") == 1
    assert validate.exit_code([ok, none], "real") == 3
    assert validate.exit_code([bad, none], "real") == 1
    assert validate.exit_code([ok, Check("R4", "w", "3 of 3", "", REPORT)], "real") == 0


def test_a_not_run_row_keeps_its_numbers_out_of_the_result():
    d = Check("R4", "w", "0 of 0 swings compared", "", NOT_RUN, numbers={"compared": 0}).as_json()
    assert "value" not in d and d["not_a_result"]["compared"] == 0


def test_real_without_a_session_exits_3_and_writes_json(tmp_path, capsys):
    out = tmp_path / "r.json"
    one = "data/samples/swing_sample.json"
    code = validate.main(["--real", "--swing", one, "--session", "--no-fusion", "--json", str(out)])
    text = " ".join(capsys.readouterr().out.split())
    assert code == 3
    assert "R4 NOT RUN" in text and "0 of 0 swings compared" in text
    payload = json.loads(out.read_text())
    assert payload["report_only"] is True and payload["exit"] == 3
    assert validate.main(["--real", "--swing", one, "--session", "--no-fusion", "--json", str(out)]) == 2  # no replace


def test_real_input_errors_exit_2(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2")
    assert validate.main(["--real", "--swing", str(bad), "--session"]) == 2
    assert validate.main(["--real", "--swing", str(tmp_path / "none.json"), "--session"]) == 2
    assert validate.main(["--real", "--session", "2026-12-09-trial1"]) == 2


def test_the_registered_court_reading():
    def res(agree, of):
        return {"forearm_roll_deg": {"wall_y_m": {"sign_agree": agree, "of": of}}}

    assert "NOT RUN" in validate.court_reading({"s": res(10, 12)})
    assert ": AGREE" in validate.court_reading({"a": res(20, 25), "b": res(9, 15)})
    assert "DISAGREE" in validate.court_reading({"a": res(20, 40)})


def _built_session(tmp_path):
    """A fake built data session under tmp_path: the repo's MOCK hit table doubled to 46 rows (so a GP can be
    fitted), written as hits.parquet, with swing files for three hits and one hit's launch missing."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from coach.hits import load_mock
    from measure.hit_files import swing_path

    name = "2026-12-05-data"
    sessions = tmp_path / "sessions"
    (sessions / name).mkdir(parents=True)
    base = load_mock().rows
    rows = []
    for copy in range(2):
        for i, r in enumerate(base):
            r = dict(r, session=name, hit_id=f"{name}-{copy}{i:03d}", hit_no=100 * copy + i)
            for c in ("elbow_deg", "forearm_roll_deg", "wall_y_m"):
                if isinstance(r.get(c), float):
                    r[c] = r[c] + 0.01 * copy * (i % 5)
            rows.append(r)
    rows[1]["launch_elev_deg"] = float("nan")
    pq.write_table(pa.Table.from_pylist(rows), sessions / name / "hits.parquet")
    sample = (validate.io.REPO / "data" / "samples" / "swing_sample.json").read_text()
    for r in rows[:3]:
        p = swing_path(name, r["hit_id"], sessions)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(sample)
    return sessions, name


def test_the_agreement_path_runs_on_a_built_session(tmp_path, monkeypatch):
    sessions, name = _built_session(tmp_path)
    monkeypatch.setattr(validate.io, "SESSIONS", sessions)
    monkeypatch.setattr(validate.io, "stored_model", lambda player, models_dir=None: None)
    row = validate.agreement_check([name])
    text = " ".join(" ".join(row.line()).split())
    assert row.status == REPORT and row.numbers["compared"] == 3
    assert row.value.startswith("3 of ") and "dropped" in row.value
    assert row.numbers["assumed_launch"] == 1  # the NaN launch fell back to the ASSUMED drive, not dropped
    assert row.numbers["dropped"]["no usable swing file"] == row.numbers["of"] - 3
    assert "shoulder_turn_deg +5: NOT COMPARED" in text
    assert set(next(iter(row.numbers["result"].values()))) == {"elbow_deg", "forearm_roll_deg"}
    assert "registered reading NOT RUN" in text  # 3 swings, fewer than the 30 it needs


def test_a_damaged_swing_file_exits_2(tmp_path):
    swing = json.loads((validate.io.REPO / "data" / "samples" / "swing_sample.json").read_text())
    swing["frames"][5]["joints"][13] = None
    bad = tmp_path / "null_joint.json"
    bad.write_text(json.dumps(swing))
    assert validate.main(["--real", "--swing", str(bad), "--session", "--no-fusion"]) == 2


def test_an_existing_json_path_exits_2_before_the_run(tmp_path, capsys):
    out = tmp_path / "taken.json"
    out.write_text("keep")
    assert validate.main(["--synthetic", "--smoke", "--json", str(out)]) == 2
    assert "summary" not in capsys.readouterr().out  # refused before any check ran
    assert out.read_text() == "keep"


def test_the_json_label_is_mock_for_synthetic(tmp_path):
    out = tmp_path / "s.json"
    assert validate.main(["--synthetic", "--smoke", "--json", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["label"] == "MOCK" and payload["exit"] == 0
    assert {c["id"] for c in payload["checks"]} >= {"G1s", "A3"}
