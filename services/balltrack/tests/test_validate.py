"""validate.py: the table, its exit codes, the court test's paths and the JSON report. Owner: aryan."""

from __future__ import annotations

import json
import math
import os

import pytest

from balltrack import io, validate
from balltrack.core import Sizes
from balltrack.tests import fake

SMALL = Sizes(train=5, calibrate=3, test=0, mismatch=0)


def test_the_synthetic_rows_carry_their_labels_and_bars(trained):
    checks = validate.synthetic_checks(trained.model, trained.scored) + validate.wall_point_checks(trained.scored)
    by = {c.id: c for c in checks}
    assert [i for i in ("B1", "B2", "B3", "B3a", "B4", "D1", "R1", "W1", "W2") if i in by] == list(by)
    assert all(c.label == "MOCK" for c in checks)
    assert all(c.status in ("PASS", "FAIL") for i, c in by.items() if i in ("B1", "B2", "B3", "B4"))
    assert all(c.status == "REPORT" and not c.bar for i, c in by.items() if i not in ("B1", "B2", "B3", "B4"))
    assert "ASSUMED" in by["B3"].value and "cm per px" in by["B3"].value
    assert "not a verdict on wall_point.py" in by["W1"].value
    assert len(by["R1"].lines) == len(validate.BINS) - 1
    for c in checks:
        assert all(len(ln) <= validate.WIDTH for ln in c.text())
        assert chr(0x2014) not in c.value


def test_a_failed_bar_fails_the_run_and_marginal_is_marked(trained):
    s = validate.Scored(**{**trained.scored.__dict__})
    s.b2_false, s.absent = 5, 100  # 5% false finds: above the 2% bar
    checks = validate.synthetic_checks(trained.model, s)
    b2 = next(c for c in checks if c.id == "B2")
    assert b2.status == "FAIL" and validate.exit_code(checks, real=False) == 1
    s.b2_false = 19
    s.absent = 1000  # 1.9%: passes, within 10% of the bar
    b2 = next(c for c in validate.synthetic_checks(trained.model, s) if c.id == "B2")
    assert b2.status == "PASS" and b2.marginal
    assert "B2" in validate.summary(checks).split("FAILED: ")[1]


def test_mismatch_rows_are_reports(mismatch_clips, trained):
    rows = validate.mismatch_checks(validate.score(trained.model, mismatch_clips, with_wall_point=False))
    assert [c.status for c in rows] == ["REPORT"] * 4 and all("registered" in c.what for c in rows)


def test_no_model_file_sits_in_the_package():
    assert validate.package_model_files() == []


def test_real_with_no_session_is_not_run_and_exits_3(monkeypatch, capsys):
    monkeypatch.setattr(validate, "data_sessions", lambda: [])
    assert validate.main(["--real"]) == 3
    out = capsys.readouterr().out
    assert "NOT RUN" in out and "0 of 0 clicked frames compared" in out


def test_real_on_too_few_clicks_is_not_run_shows_n_of_m_and_prints_no_effect(tmp_path, monkeypatch):
    raw, proc, n = fake.make_session(tmp_path, monkeypatch)
    check, extra = validate.real_check([fake.NAME], raw, proc, fake.media, sizes=SMALL)
    assert check.status == "NOT RUN" and f"0 of {n} clicked frames compared" in check.value
    assert "%" not in check.value and validate.exit_code([check], real=True) == 3


def test_real_compares_held_out_clips_and_counts_what_entered(tmp_path, monkeypatch):
    raw, proc, n = fake.make_session(tmp_path, monkeypatch)
    check, extra = validate.real_check([fake.NAME], raw, proc, fake.media, sizes=SMALL, min_frames=4)
    assert check.status in ("PASS", "FAIL") and check.label == "PREDICTED"
    assert f"{n} of {n} clicked frames compared" in check.value and "hand clicks are labels" in check.value
    folds = {r["fold"] for r in check.numbers["per_frame"]}
    assert folds == {0, 1}
    clips_by_fold = {}
    for r in check.numbers["per_frame"]:
        clips_by_fold.setdefault(r["clip"], set()).add(r["fold"])
    assert all(len(f) == 1 for f in clips_by_fold.values())  # a clip is never on both sides


def test_real_input_errors_exit_2(tmp_path, monkeypatch, capsys):
    raw, proc, _ = fake.make_session(tmp_path, monkeypatch)
    monkeypatch.setattr(io, "RAW_SESSIONS", raw)
    monkeypatch.setattr(io, "PROCESSED_SESSIONS", proc)
    monkeypatch.setattr(io, "_default_media", fake.media)
    path = proc / fake.NAME / "fixes.jsonl"
    path.write_text(path.read_text() + "{not json\n")
    assert validate.main(["--real", "--session", fake.NAME]) == 2
    assert validate.main(["--real", "--session", "2026-12-09-trial"]) == 2
    assert validate.main(["--real", "--session", "../2026-12-05-data1"]) == 2
    assert validate.main(["--real", "--session", "2026-12-06-data2"]) == 2  # no such folder
    trials = tmp_path / "data" / "processed" / "trials"
    trials.mkdir()
    (trials / "order.jsonl").write_text("secret\n")
    path.unlink()
    os.symlink(trials / "order.jsonl", path)
    assert validate.main(["--real", "--session", fake.NAME]) == 2
    (raw / fake.NAME / "session.yaml").write_text("hand: [unclosed\n")
    path.unlink()
    fake_lines = '{"v":1}\n'
    path.write_text(fake_lines)
    assert validate.main(["--real", "--session", fake.NAME]) == 2
    err = capsys.readouterr().err
    assert "Traceback" not in err


def test_bad_arguments_exit_2(capsys):
    with pytest.raises(SystemExit) as e:
        validate.main([])
    assert e.value.code == 2
    assert validate.main(["--real", "--seed-set", "1"]) == 2
    assert validate.main(["--synthetic", "--seed-set", "-1"]) == 2
    assert validate.main(["--synthetic", "--session", "2026-12-05-data1"]) == 2


def test_the_json_report_is_written_once_with_its_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(validate, "data_sessions", lambda: [])
    out = tmp_path / "r.json"
    assert validate.main(["--real", "--json", str(out)]) == 3
    rep = json.loads(out.read_text())
    assert rep["report_only"] is True and rep["exit_code"] == 3 and rep["label"] is None
    assert rep["checks"][0]["status"] == "NOT RUN"
    assert validate.main(["--real", "--json", str(out)]) == 2  # never overwritten


def test_seed_sets_differ_and_are_refused_below_zero():
    a, b = validate.seed_set(0), validate.seed_set(1)
    assert a.model != b.model and a.base == b.base
    with pytest.raises(ValueError):
        validate.seed_set(-1)
    assert math.isnan(validate.share(0, 0))
