"""validate.py: the table, its exit codes, the court test's paths and the JSON report. Owner: aryan."""

from __future__ import annotations

import json
import math
import os

import pytest

from balltrack import core, detector, io, validate
from balltrack.core import MARGIN_MAX_TEXT, MARGIN_MIN_TEXT, Sizes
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
    assert "not like for like" in by["W1"].value and "row W2" in by["W1"].value and "+-4" in by["W1"].value
    assert "calibrated and tested in the same MOCK world" in by["B4"].value
    for i in ("B1", "B2", "B3", "B4"):
        assert f"row M{i[1]} (REPORT)" in by[i].value  # no mismatch scores given: the row points to M1 to M4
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
    assert MARGIN_MAX_TEXT in " ".join(" ".join(b2.text()).split())
    s.b1_ok, s.visible = 94, 100  # 94%: passes; the smaller of 10% of 90% and half of the 10% left is 5 points
    b1 = next(c for c in validate.synthetic_checks(trained.model, s) if c.id == "B1")
    assert b1.status == "PASS" and b1.marginal and MARGIN_MIN_TEXT in " ".join(" ".join(b1.text()).split())
    s.b1_ok = 95  # 95%: no longer MARGINAL under the coded rule, though within 10% of the bar
    b1 = next(c for c in validate.synthetic_checks(trained.model, s) if c.id == "B1")
    assert b1.status == "PASS" and not b1.marginal


def test_the_bars_and_the_court_test_s_registered_values_are_pinned():
    assert (core.B1_PX, core.B1_SHARE, core.B2_SHARE, core.B3_CM, core.B4_CONF, core.B4_SHARE,
            core.B5_SECONDS) == (3, 0.90, 0.02, 5, 0.90, 0.85, 25)
    assert (core.FIND_MIN, core.RIGHT_PX, core.MARGIN) == (0.5, 3, 0.10)
    assert (validate.REAL_MIN_FRAMES, validate.REAL_SHARE, validate.REAL_FOLDS) == (20, 0.80, 2)
    assert (core.DEV_BASE, core.TEST_BASE, core.VALIDATE_BASE) == (777, 4242, 20261208)
    assert core.VALIDATE_SIZES == Sizes(96, 32, 60, 40)


def test_each_b_row_quotes_the_mismatch_world_s_same_reading(trained, mismatch_scored):
    mm = mismatch_scored
    by = {c.id: c for c in validate.synthetic_checks(trained.model, trained.scored, mm=mm)}
    assert f"row M1: {mm.b1_ok} of {mm.visible}" in by["B1"].value
    assert f"row M2: {mm.b2_false} of {mm.absent}" in by["B2"].value
    assert "row M3: " in by["B3"].value and f"of {mm.in_view} clips" in by["B3"].value
    assert f"row M4: {mm.hi_right} of {mm.hi}" in by["B4"].value


def test_mismatch_rows_are_reports(mismatch_scored):
    rows = validate.mismatch_checks(mismatch_scored)
    assert [c.status for c in rows] == ["REPORT"] * 4
    assert all("fixed in code before any validate-seed result; also scored on development seeds" in c.what
               for c in rows)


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


@pytest.fixture(scope="module")
def court(tmp_path_factory, trained):
    """One court test on the clean fake session (run once for the tests below), with click_rows watched."""
    built = []
    own = detector.click_rows

    def spy(sp, k, click):
        built.append(tuple(round(float(v), 1) for v in click))
        return own(sp, k, click)

    with pytest.MonkeyPatch.context() as mp:
        raw, proc, n = fake.make_session(tmp_path_factory.mktemp("court"), mp)
        mp.setattr(detector, "click_rows", spy)
        check, _ = validate.real_check([fake.NAME], raw, proc, fake.media, min_frames=4, base=trained.base(5, 3))
    return check, n, built


def test_real_compares_held_out_clips_and_counts_what_entered(court):
    check, n, built = court
    # the clean fake: a dark ball on a plain wall, so both finders are right on every clicked frame
    assert check.status == "PASS" and check.label == "PREDICTED"
    assert f"{n} of {n} clicked frames compared" in check.value and "hand clicks are labels" in check.value
    assert check.numbers["learned_share"] == 1.0 and check.numbers["wall_point_share"] == 1.0
    assert "95% intervals (Wilson" in check.value
    lo, hi = check.numbers["learned_interval_95"]
    assert 0.0 < lo < 1.0 and hi == 1.0
    folds = {r["fold"] for r in check.numbers["per_frame"]}
    assert folds == {0, 1}
    clips_by_fold = {}
    for r in check.numbers["per_frame"]:
        clips_by_fold.setdefault(r["clip"], set()).add(r["fold"])
    assert all(len(f) == 1 for f in clips_by_fold.values())  # a clip is never on both sides
    assert len(built) == n  # with 2 folds, each clicked frame's rows are built once, for the other fold only
    assert len(check.lines) == 2 and all("rows" in ln and "from the hand clicks of 1 other clips" in ln
                                         for ln in check.lines)


def test_no_held_out_clip_s_clicks_are_in_its_own_fold_s_training(court):
    check, n, built = court
    for fi in check.numbers["folds"]:
        tested = {r["hit_id"] for r in check.numbers["per_frame"] if r["fold"] == fi["fold"]}
        assert tested and not tested & set(fi["trained_on_hit_ids"])
        assert not set(fi["held_out_clips"]) & set(fi["trained_on_clips"])
        assert fi["real_rows"] > 0 and fi["real_ball_rows"] >= 1
    assert sum(len(fi["trained_on_hit_ids"]) for fi in check.numbers["folds"]) == n


def test_a_fold_that_trains_on_zero_clicks_says_so(tmp_path, monkeypatch, trained):
    raw, proc, _ = fake.make_session(tmp_path, monkeypatch, clicks_per_clip=1)
    path = proc / fake.NAME / "fixes.jsonl"
    keep = [ln for ln in path.read_text().splitlines() if "101500_A1" in ln]  # one clip's clicks only
    path.write_text("\n".join(keep) + "\n")
    check, _ = validate.real_check([fake.NAME], raw, proc, fake.media, min_frames=1, base=trained.base(5, 3))
    assert check.status in ("PASS", "FAIL")
    text = " ".join(check.lines)
    assert "zero hand-click rows" in text and "MOCK-trained finder only" in text
    assert "holds no clip with hand clicks" in text


def test_real_input_errors_exit_2(tmp_path, monkeypatch, capsys):
    raw, proc, _ = fake.make_session(tmp_path, monkeypatch)
    monkeypatch.setattr(io, "RAW_SESSIONS", raw)
    monkeypatch.setattr(io, "PROCESSED_SESSIONS", proc)
    monkeypatch.setattr(io, "_default_media", fake.media)
    path = proc / fake.NAME / "fixes.jsonl"
    good = path.read_text()
    (raw / fake.NAME / "session.yaml").write_text("hand: [unclosed\n")  # valid fixes, broken YAML
    assert validate.main(["--real", "--session", fake.NAME]) == 2
    assert "YAML" in capsys.readouterr().err
    (raw / fake.NAME / "session.yaml").write_text(fake.YAML)
    lines = [json.loads(ln) for ln in good.splitlines()]
    for bad in ([None, 240], [320.5, 240], [True, 240], "320x240", [320]):
        lines[0]["wall"]["frame_size"] = bad
        path.write_text("".join(json.dumps(r) + "\n" for r in lines))
        assert validate.main(["--real", "--session", fake.NAME]) == 2, bad
        assert "frame_size" in capsys.readouterr().err
    path.write_text(good + "{not json\n")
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
    path.unlink()
    path.write_text('{"v":1}\n')  # a JSON line that is not a fix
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


def test_the_json_path_is_checked_before_the_run(tmp_path, monkeypatch):
    def never(*a, **k):
        raise AssertionError("the run started before the --json path was checked")

    monkeypatch.setattr(validate, "real_check", never)
    monkeypatch.setattr(validate, "run_synthetic", never)
    taken = tmp_path / "taken.json"
    taken.write_text("{}")
    assert validate.main(["--real", "--json", str(taken)]) == 2
    assert validate.main(["--synthetic", "--json", str(taken)]) == 2
    assert validate.main(["--real", "--json", str(io.REPO_ROOT / "data" / "Raw" / "x.json")]) == 2
    assert taken.read_text() == "{}"


def test_seed_sets_differ_and_are_refused_below_zero():
    a, b = validate.seed_set(0), validate.seed_set(1)
    assert a.model != b.model and a.base == b.base
    with pytest.raises(ValueError):
        validate.seed_set(-1)
    assert math.isnan(validate.share(0, 0))
