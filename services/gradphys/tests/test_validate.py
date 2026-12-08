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
