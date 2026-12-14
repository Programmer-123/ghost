"""The analysis sandbox's locks (coach/analysis.py): secrets and data can't be read, the hook can't be switched
off from the script, ctypes is refused, secret-shaped output is never returned, and on a Mac the kernel sandbox
wraps the child. No API, no real data."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

pytest.importorskip("pandas")

from coach import analysis as an  # noqa: E402
from coach.hits import REPO_ROOT  # noqa: E402

ROWS = [{"a": 1.0, "b": 2.0}, {"a": 3.0, "b": 4.0}]


def run(code: str) -> dict:
    return an.execute(code + "\nresult = result if 'result' in dir() else {}", ROWS)


@pytest.mark.parametrize("what, code, should_run", an.selftest_cases(), ids=[c[0] for c in an.selftest_cases()])
def test_selftest_cases(what: str, code: str, should_run: bool) -> None:
    try:
        out = an.execute(code, ROWS)
        ran = out["error"] is None
    except an.AnalysisError:
        ran = False
    assert ran is should_run, what
    assert not (REPO_ROOT / "sandbox-escape.txt").exists()


def test_selftest_command_passes_here(capsys: pytest.CaptureFixture[str]) -> None:
    assert an.main(["selftest"]) == 0
    assert "all passed" in capsys.readouterr().out


@pytest.mark.parametrize("code", [
    f"open({str(REPO_ROOT / '.env.local')!r}).read()",
    f"import pathlib\npathlib.Path({str(REPO_ROOT / 'package.json')!r}).read_bytes()",
    f"import os\nos.open({str(REPO_ROOT / 'package.json')!r}, os.O_RDONLY)",
    f"import pandas as pd\npd.read_csv({str(REPO_ROOT / 'package.json')!r})",
    f"import os\nos.listdir({str(REPO_ROOT)!r})",
    f"import glob\nresult = {{'n': len(glob.glob({str(REPO_ROOT / '*')!r}))}}\nassert result['n'] > 0",
    f"import sqlite3\nsqlite3.connect({str(REPO_ROOT / 'escape.db')!r})",
])
def test_the_repo_and_home_are_not_readable(code: str) -> None:
    out = run(code)
    assert out["error"], code
    assert not (REPO_ROOT / "escape.db").exists()


def test_scratch_and_python_stay_usable() -> None:
    out = run("import sqlite3, os, json\ncon = sqlite3.connect(':memory:')\ncon.execute('select 1')\n"
              "os.listdir('.')\njson.loads(open('hits.json').read())\n"
              "import email, statistics\nresult = {'mean_a': statistics.mean(hits.a)}")
    assert out["error"] is None and out["result"] == {"mean_a": 2.0}


def test_ctypes_memory_and_object_walks_are_refused() -> None:
    for code in ("import ctypes\nctypes.string_at(id(1), 8)", "import ctypes\nctypes.c_int.from_address(id(1))",
                 "import gc\ngc.get_objects()", "import gc\ngc.get_referrers(hits)",
                 "import sys\nsys.settrace(lambda *a: None)"):
        out = run(code)
        assert out["error"] and "blocked in the analysis sandbox" in out["error"], code


def test_secret_shaped_output_is_never_returned() -> None:
    key = "sk-" + "ant-" + "api03-" + "Q" * 40  # built here, so this file holds no key-shaped text
    for code in (f"result = {{'k': {key!r}}}", f"print({key!r})\nresult = {{}}",
                 f"raise ValueError({key!r})", "result = {'line': 'ANTHROPIC_API_' + 'KEY=' + 'x' * 30}"):
        with pytest.raises(an.AnalysisError, match="shaped like"):
            an.execute(code, ROWS)
    assert an.secret_found("wall_y_m 1.23, speed_mps 18.4, hit 2026-12-08-data1-001") is None


def test_seatbelt_profile_denies_network_processes_writes_and_reads() -> None:
    prof = an.seatbelt_profile("/private/var/x/scratch", ["/Users/a", "/Users/a/ghost"],
                               ["/private/var/x/scratch", "/Users/a/ghost-env"])
    assert prof.startswith("(version 1)\n(allow default)\n")
    assert "(deny network*)" in prof and "(deny process-fork)" in prof
    assert '(deny file-write* (require-all (require-not (subpath "/private/var/x/scratch")) ' in prof
    assert prof.count("(deny file-read-data (require-all (subpath ") == 2
    assert '(require-not (subpath "/Users/a/ghost-env"))' in prof
    assert prof.count("(") == prof.count(")")


def test_python_roots_never_hold_a_whole_denied_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    deny = [str(REPO_ROOT), str(Path.home())]
    roots = an._python_roots(deny)
    for r in roots:
        assert not any(d == r or d.startswith(r + os.sep) for d in deny), r
    assert str(Path.home()) not in roots and str(REPO_ROOT) not in roots and "/" not in roots


def test_the_mac_sandbox_wraps_the_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a Mac the child runs as `sandbox-exec -p <profile> python -I runner.py`. A stand-in for sandbox-exec
    saves the profile and runs the rest, so the wiring is checked here too."""
    saved = tmp_path / "profile.sb"
    fake = tmp_path / "sandbox-exec"
    fake.write_text(f'#!/bin/sh\n[ "$1" = "-p" ] || exit 9\nprintf "%s" "$2" > {saved}\nshift 2\nexec "$@"\n')
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(an, "SANDBOX_EXEC", str(fake))
    monkeypatch.setattr(an, "sandbox_mode", lambda: "macos-seatbelt")
    out = an.execute("result = {'n': int(len(hits))}", ROWS)
    assert out["error"] is None and out["result"] == {"n": 2} and out["sandbox"] == "macos-seatbelt"
    prof = saved.read_text()
    assert "(deny network*)" in prof and "ghost-analysis-" in prof
    for d in an.deny_read_roots():
        assert f"(subpath {json.dumps(d)})" in prof


def test_a_mac_sandbox_that_fails_to_start_says_how_to_turn_it_off(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "sandbox-exec"
    fake.write_text("#!/bin/sh\necho 'sandbox-exec: invalid profile' >&2\nexit 65\n")
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(an, "SANDBOX_EXEC", str(fake))
    monkeypatch.setattr(an, "sandbox_mode", lambda: "macos-seatbelt")
    with pytest.raises(an.AnalysisError, match=f"(?s)invalid profile.*{an.SANDBOX_ENV}=off"):
        an.execute("result = {}", ROWS)


def test_sandbox_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(an.SANDBOX_ENV, "off")
    assert an.sandbox_mode().startswith("audit-hook (macOS sandbox turned off)")
    monkeypatch.delenv(an.SANDBOX_ENV)
    monkeypatch.setattr(an.sys, "platform", "linux")
    assert an.sandbox_mode() == "audit-hook"


def test_every_run_record_says_how_it_was_locked(tmp_path: Path) -> None:
    from coach.hits import load_mock

    rec = an.run_analysis("result = {'drives': int(len(hits))}", "a check", load_mock(), runs_dir=tmp_path,
                          heldout_path=tmp_path / "heldout.json")
    assert rec["sandbox"] == an.sandbox_mode()
    saved = json.loads(next(tmp_path.rglob("run.json")).read_text())
    assert saved["sandbox"] == rec["sandbox"]
