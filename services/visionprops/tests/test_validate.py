"""The validate command: exit codes, NOT RUN with "N of M swings rendered", SMOKE never judges. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from physics.tests.swing_factory import make_swing
from visionprops import client, stub, validate, world


def _flat(text: str) -> str:
    """The output with wrapped lines joined again."""
    return text.replace("\n" + " " * 13, " ")


def _session(tmp_path, n=2, bad=False):
    swings = tmp_path / "sessions" / "2026-12-05-data1" / "swings"
    swings.mkdir(parents=True)
    for k in range(n):
        (swings / f"h{k:03d}.json").write_text(json.dumps(make_swing(y_up=True)))
    if bad:
        (swings / "h999.json").write_text("{broken")
    return tmp_path / "sessions"


def test_real_with_no_session_is_not_run_and_exits_3(tmp_path, capsys):
    out = tmp_path / "real.json"
    code = validate.main(["--real", "--sessions-dir", str(tmp_path), "--json", str(out)])
    text = _flat(capsys.readouterr().out)
    assert code == 3
    rows = [line for line in text.splitlines() if line[:2] in ("R1", "R2", "R3")]
    assert len(rows) == 3 and all("NOT RUN" in r for r in rows)
    assert text.count("0 of 0 swings rendered") >= 3
    saved = json.loads(out.read_text())
    assert saved["report_only"] is True and saved["exit_code"] == 3
    assert all(c["not_a_result"] and c["value"] is None for c in saved["checks"])


def test_real_draws_the_swings_but_proposes_nothing_without_live(tmp_path, capsys):
    sessions = _session(tmp_path)
    assert validate.main(["--real", "--sessions-dir", str(sessions)]) == 3
    text = _flat(capsys.readouterr().out)
    assert "R1   REPORT" in text and text.count("2 of 2 swings rendered") >= 3
    assert "R2   NOT RUN" in text and "R3   NOT RUN" in text


def test_a_malformed_swing_file_exits_2_and_says_how_far_it_got(tmp_path, capsys):
    sessions = _session(tmp_path, n=2, bad=True)
    assert validate.main(["--real", "--sessions-dir", str(sessions)]) == 2
    text = _flat(capsys.readouterr().out)
    assert "input error" in text and "2 of 3 swings rendered" in text


@pytest.mark.parametrize("args", [["--sessions-dir", "/nonexistent/folder/x"], ["--session", "2026-12-09-trial"],
                                  ["--session", "../x"]])
def test_input_errors_exit_2(tmp_path, args, capsys):
    full = ["--real"] + args + ([] if "--sessions-dir" in args else ["--sessions-dir", str(tmp_path)])
    assert validate.main(full) == 2
    assert "swings rendered" in capsys.readouterr().out


def test_a_json_path_that_exists_is_never_overwritten(tmp_path, capsys):
    out = tmp_path / "taken.json"
    out.write_text("keep")
    assert validate.main(["--real", "--sessions-dir", str(tmp_path), "--json", str(out)]) == 2
    assert out.read_text() == "keep"


def test_exit_codes_and_the_smoke_summary():
    row = validate.Check("V9", "x", "y", "z", validate.PASS)
    assert validate.exit_code([row], real=False) == 0
    assert validate.exit_code([validate.Check("V9", "x", "y", "z", validate.FAIL)], real=False) == 1
    not_run = validate.Check("R1", "x", "y", "", validate.NOT_RUN)
    assert validate.exit_code([not_run], real=True) == 3 and validate.exit_code([], real=True) == 3
    smoke = validate.Check("V9", "x", "y", "z", validate.SMOKE)
    text = validate.summary([smoke, validate.Check("G1", "x", "y", "", validate.REPORT)])
    assert "PASS" not in text and "FAIL" not in text and "SMOKE" in text


def test_a_marginal_pass_says_so():
    row = validate.Check("V2", "x", "85%", "at least 80%", validate.PASS, marginal=True)
    assert "MARGINAL" in " ".join(row.lines())
    assert all(len(line) <= validate.WIDTH for line in row.lines())


def test_the_smoke_sizes_are_development_seeds_only():
    assert validate.SMOKE_SIZES.seed_base + 50_000 < validate.SEED_BASE
    assert validate.FULL.studies == 300 and validate.FULL.seed_base == validate.SEED_BASE


@pytest.mark.parametrize("extra", [["--real"], ["--real", "--session", "2026-12-06-data2"], ["--synthetic"]])
def test_live_is_refused_with_exit_2_and_opens_nothing(tmp_path, monkeypatch, capsys, extra):
    import discovery.io as dio

    def never(*a, **k):
        raise AssertionError("--live opened something or built a client")

    sessions = _session(tmp_path)
    for target, name in ((dio, "load_session"), (client, "make_live_client"), (validate.vio, "list_swings"),
                         (validate.vio, "check_session_tree"), (validate.pipeline, "run_study")):
        monkeypatch.setattr(target, name, never)
    code = validate.main(extra + ["--live", "--sessions-dir", str(sessions), "--out", str(tmp_path / "live"),
                                  "--json", str(tmp_path / "out.json")])
    text = _flat(capsys.readouterr().out)
    assert code == 2 and "REFUSED, on hold" in text and "operating-system boundary" in text
    assert "0 of 0 swings rendered" in text
    assert not (tmp_path / "live").exists() and not (tmp_path / "out.json").exists()


def test_the_live_rows_behind_the_hold_with_the_stub(tmp_path, monkeypatch):
    """real_checks' live branch with the hold taken off for this test only, the stub in place of Claude and a
    made-up day in place of the hit table (MOCK): the gate gets the strips' sessions folder; the rows say how many
    strips were answered and carry the day's label."""
    import functools

    import discovery.io as dio

    sessions = _session(tmp_path)
    day, outcomes = world.vis_day(17, 1, world.WorldConfig(per_block=4))
    seen = []

    def load(session, role, sessions_dir=None, **k):
        seen.append((session, role, sessions_dir))
        return day, outcomes

    monkeypatch.setattr(dio, "load_session", load)
    monkeypatch.setattr(client, "make_live_client", lambda: stub.StubClient(tmp_path / "canary.txt"))
    monkeypatch.setattr(validate.pipeline, "run_live", functools.partial(validate.pipeline.run_live, _hold_off=True))
    checks = validate.real_checks("2026-12-05-data1", sessions, True, tmp_path / "live")
    assert seen == [("2026-12-05-data1", "discovery", sessions)]
    by = {c.id: c for c in checks}
    assert by["R2"].result == validate.REPORT and "3 of 3 strips answered" in by["R2"].measured
    assert by["R3"].result == validate.REPORT and by["R3"].label == "MOCK" and validate.exit_code(checks, True) == 0
    assert all("2 of 2 swings rendered" in c.measured for c in checks) and not (tmp_path / "canary.txt").exists()


def test_a_swings_entry_that_is_a_file_exits_2(tmp_path, capsys):
    folder = tmp_path / "sessions" / "2026-12-05-data1"
    folder.mkdir(parents=True)
    (folder / "swings").write_text("a file, not a folder")
    assert validate.main(["--real", "--sessions-dir", str(tmp_path / "sessions")]) == 2
    assert "input error" in capsys.readouterr().out


@pytest.mark.parametrize("body", [{"frames": [1, 2, 3]}, {"frames": []}])
def test_a_swing_file_discovery_cannot_read_exits_2_with_the_reason(tmp_path, capsys, body):
    sessions = _session(tmp_path, n=1)
    (sessions / "2026-12-05-data1" / "swings" / "h500.json").write_text(json.dumps(body))
    assert validate.main(["--real", "--sessions-dir", str(sessions)]) == 2
    text = _flat(capsys.readouterr().out)
    assert "not a usable swing file" in text and "swings rendered" in text
