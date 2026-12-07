"""The validate command's statuses, exit codes, seed sets and NOT RUN rows, plus the pro-data loader. Owner: aryan."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from ghostgen import ASSUMED, MOCK, PREDICTED, REFERENCE, checks, io, prodata, synthetic, validate

P_VALUE = re.compile(r"p(\(|\s*=)")


def _row(cid: str, verdict: str) -> checks.Check:
    return checks.Check(cid, "a check", "1.0", "at most 2", verdict, MOCK)


def test_exit_codes_never_say_zero_after_comparing_nothing():
    pass_, fail, rep, nr = (_row("A", checks.PASS), _row("B", checks.FAIL), _row("C", checks.REPORT),
                            _row("D", checks.NOT_RUN))
    assert validate.exit_code([pass_, rep], synthetic=True) == 0
    assert validate.exit_code([pass_, fail, nr], synthetic=False) == 1
    assert validate.exit_code([pass_, nr], synthetic=False) == 3
    assert validate.exit_code([rep], synthetic=False) == 3  # only REPORT lines: nothing was decided
    assert validate.exit_code([pass_, rep], synthetic=False) == 0
    assert "1 FAIL (B)" in validate.summary([pass_, fail]) and "1 NOT RUN (D)" in validate.summary([nr])


def test_marginal_marks_a_pass_within_ten_percent_of_its_bar():
    assert checks.near_max(9.5, 10.0) and not checks.near_max(8.0, 10.0) and not checks.near_max(10.5, 10.0)
    assert checks.near_range(0.052, 0.05, 0.15) and checks.near_range(0.14, 0.05, 0.15)
    assert not checks.near_range(0.10, 0.05, 0.15) and not checks.near_range(0.04, 0.05, 0.15)
    row = checks.Check("G9", "x", "9.5", "under 10", checks.PASS, MOCK, marginal=True)
    assert "MARGINAL" in row.line() and row.to_dict()["marginal"] is True
    assert "MARGINAL" not in checks.Check("G9", "x", "11", "under 10", checks.FAIL, MOCK, marginal=True).line()


def test_seed_sets_are_fresh_and_set_zero_is_the_first_runs():
    a, b = checks.seed_set(0), checks.seed_set(1)
    assert (a.train, a.held, a.edit_train, a.thin) == (1000, 2000, 11, 21)
    seeds = [v for k, v in vars(a).items() if k != "set"]
    assert not set(seeds) & {v for k, v in vars(b).items() if k != "set"}
    with pytest.raises(ValueError, match="0 or more"):
        checks.seed_set(-1)
    with pytest.raises(SystemExit):
        validate.main(["--synthetic", "--seed-set", "-1"])


def test_settings_and_planted_rows_are_labelled_assumed():
    for row in (checks.settings_row(), checks.planted_row()):
        assert row.label == ASSUMED and row.verdict == checks.REPORT
    assert "768 weights a swing" in checks.settings_row().value and "pose noise 5 mm" in checks.planted_row().value


def test_lines_wrap_at_120_and_json_is_plain():
    row = checks.Check("P1", "w " * 100, "v " * 60, "bar", checks.PASS, PREDICTED, {"p": float("nan"), "n": 3})
    assert all(len(t) <= 120 for t in row.lines()) and len(row.lines()) > 2
    d = row.to_dict()
    assert d["numbers"] == {"p": None, "n": 3} and d["report_only"] is True
    json.dumps(d, allow_nan=False)


def _block(out: str, cid: str) -> str:
    """One row as printed, its wrapped follow-on lines joined back on."""
    lines = out.splitlines()
    i = next(k for k, t in enumerate(lines) if t.startswith(cid + " "))
    j = i + 1
    while j < len(lines) and lines[j].startswith(" " * 13):
        j += 1
    return " ".join(t.strip() for t in lines[i:j])


def _assert_not_run(out: str, ids: tuple[str, ...]) -> None:
    for cid in ids:
        line = _block(out, cid)
        assert "NOT RUN" in line and "usable swings" in line and not P_VALUE.search(line) and " cm" not in line


def test_real_with_no_pro_data_is_not_run_and_exits_3(tmp_path, capsys):
    table = tmp_path / "real.json"
    assert validate.main(["--real", "--pro-dir", str(tmp_path / "none"), "--json", str(table)]) == 3
    out = capsys.readouterr().out
    _assert_not_run(out, ("P1", "P2", "P3"))
    assert "0 of 0 usable" in out and "exit 3" in out and REFERENCE in out
    rows = json.loads(table.read_text())
    assert rows["exit_code"] == 3 and rows["report_only"] is True
    assert all(c["numbers"].get("not_a_result") for c in rows["checks"] if c["verdict"] == checks.NOT_RUN)


def test_real_with_candidates_but_no_usable_swing_is_not_run(tmp_path, capsys):
    good = {"id": "c-s1", "shot": "forehand", "p_forehand": 0.95, "marks": {"contact": 3}, "reasons": [], "ok": True}
    (tmp_path / "swings.json").write_text(json.dumps([{"clip": "c", "swings": [good, dict(good, id="c-s2",
                                                                                          shot="backhand")]}]))
    assert validate.main(["--real", "--pro-dir", str(tmp_path)]) == 3
    out = capsys.readouterr().out
    _assert_not_run(out, ("P1", "P2", "P3"))
    assert "0 usable of 2 candidates" in " ".join(out.split()) and "no pose file" in json.dumps(
        next(c for c in checks.real(tmp_path) if c.id == "R0").numbers["left_out_why"])


def test_court_with_too_few_swings_is_not_run(tmp_path, capsys):
    pl = synthetic.planted()
    io.write_mock_session(tmp_path, "mock-a", synthetic.mock_swings(pl, 13, 7)[0], synthetic.HEIGHT_M)
    io.write_mock_session(tmp_path, "mock-b", synthetic.mock_swings(pl, 4, 8)[0], synthetic.HEIGHT_M)
    code = validate.main(["--court", "--train", "mock-a", "--test", "mock-b", "--sessions-dir", str(tmp_path)])
    out = capsys.readouterr().out
    line = _block(out, "C1")
    assert code == 3 and "NOT RUN" in line and "4 of 4 mock-b drives" in line and not P_VALUE.search(line)


PRO = io.PRO_DIR


@pytest.mark.skipif(not (PRO / "swings.json").is_file(), reason="the pro swings are not in this checkout")
def test_pro_loader_on_one_clip_follows_the_written_rule():
    data = prodata.load(PRO, clips=["fh-drive-slowmo-b"])
    c = data.counts["fh-drive-slowmo-b"]
    assert c["usable"] == len(data.swings) <= c["flags"] <= c["candidates"]
    assert c["spec_example"] == 0 < c["usable"]  # the spec's example rule would leave none of this clip
    for s in data.swings:
        assert s.clip == s.unit == "fh-drive-slowmo-b" and s.swing["metadata"]["report_only"] is True
        assert s.prep.w.shape == (16 * 3 * 16,)
    assert prodata.REAL_LABEL == PREDICTED and checks.REAL_LABEL.startswith(PREDICTED)
    assert Path(io.PRO_DIR).name == "pro_shape"
