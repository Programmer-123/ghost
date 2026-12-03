"""The session name rule (measure/session_name.py) and the steps that check it. Owner: aryan.

Every folder here is a temp folder with made-up files: no real session, clip or label. The capture route's
own checks are in pipeline/tests/test_capture_route.py.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from measure import session_name as sn
from measure.build import main as build_main
from measure.pilot import PilotError, ask, ask_one
from measure.session import load_session
from measure.tests.test_build import _session, _write_wav

ROOT = Path(__file__).resolve().parents[3]

GOOD = {
    "2026-12-03-pilot": ("pilot", ""),
    "2026-12-05-data1": ("data", "1"),
    "2026-12-06-data2": ("data", "2"),
    "2026-12-09-trial": ("trial", ""),
    "2026-12-05-data": ("data", ""),
    "2026-12-05-data12": ("data", "12"),
    "2026-12-03-pilot-home": ("pilot", "-home"),
    "2026-12-05-data1-am": ("data", "1-am"),
    "2026-12-08-trial-rehearsal1": ("trial", "-rehearsal1"),
    "2024-02-29-data1": ("data", "1"),  # a leap day
}

BAD = {
    "2026-12-05-sat": "straight after the date",  # an old name: no role
    "2026-12-05-synth": "straight after the date",
    "2026-12-05-Data1": "in small letters",
    "2026-12-05-DATA1": "in small letters",
    "2026-12-09-dryrun-trial": "straight after the date",  # a dry run's name is not a session name
    "2026-12-05": "straight after the date",
    "2026-12-05-": "straight after the date",
    "2026-12-05-trials": "more than the role allows",
    "2026-12-05-database": "more than the role allows",
    "2026-12-05-data123": "more than the role allows",
    "2026-12-05-data1-": "more than the role allows",
    "2026-12-05-data-x-y": "more than the role allows",  # one suffix only
    "2026-12-05-data-Am": "more than the role allows",
    "2026-12-05-data-thisistoolong": "more than the role allows",
    "2026-12-03-pilot-001": "more than the role allows",  # a hit id is never a session name
    "2026-12-05-data1\n": "more than the role allows",
    "2026-12-05-data_1": "more than the role allows",
    "2026-12-05data1": "doesn't start with the date",
    "26-12-05-data1": "doesn't start with the date",
    "mock-synthetic-2026-12-05": "doesn't start with the date",
    "data1": "doesn't start with the date",
    "../2026-12-05-data1": "doesn't start with the date",
    "2026-12-05-data1/..": "more than the role allows",
    "": "is empty",
}

BAD_DATES = ["2026-13-05-data1", "2026-02-30-pilot", "2026-12-32-trial", "2026-00-10-data1", "2025-02-29-data1",
             "0000-01-01-pilot"]


@pytest.mark.parametrize("name", sorted(GOOD))
def test_good_names_give_their_date_role_and_rest(name):
    got = sn.parse(name)
    assert (got.role, got.rest) == GOOD[name] and got.name == name
    assert got.date == date.fromisoformat(name[:10])
    assert sn.role_of(name) == got.role and sn.warning(name) is None


@pytest.mark.parametrize("name", sorted(BAD))
def test_bad_names_are_refused_with_what_is_wrong_and_the_fix(name):
    with pytest.raises(sn.SessionNameError) as caught:
        sn.parse(name)
    err = caught.value
    assert BAD[name] in str(err) and f"the session name {name!r}" in str(err)
    assert err.fix.startswith("name it ") and err.fix.endswith(": the date, then pilot, data or trial")
    assert sn.parse(err.example).name == err.example  # the fix is itself a good name
    assert sn.role_of(name) is None
    assert sn.warning(name).startswith(f"the session name {name!r}") and err.example in sn.warning(name)


@pytest.mark.parametrize("name", BAD_DATES)
def test_the_date_must_be_a_real_calendar_date(name):
    with pytest.raises(sn.SessionNameError, match="which is not a real date"):
        sn.parse(name)
    assert sn.role_of(name) is None


def test_the_fix_keeps_the_names_date_and_the_role_it_seems_to_mean():
    def fix(name: str) -> str:
        with pytest.raises(sn.SessionNameError) as caught:
            sn.parse(name)
        return caught.value.fix

    assert fix("2026-12-05-sat") == "name it 2026-12-05-data1: the date, then pilot, data or trial"
    assert fix("2026-12-03-Pilot") == "name it 2026-12-03-pilot: the date, then pilot, data or trial"
    assert fix("2026-12-09-dryrun-trial") == "name it 2026-12-09-trial: the date, then pilot, data or trial"
    assert fix("2026-12-04-home") == "name it 2026-12-04-data1: the date, then pilot, data or trial"
    assert fix("2026-13-05-data1") == "name it 2026-12-05-data1: the date, then pilot, data or trial"  # no 13th month
    assert fix("saturday") == "name it 2026-12-05-data1: the date, then pilot, data or trial"
    assert str(sn.SessionNameError("x", "is odd", "2026-12-05-data1")) == (
        "the session name 'x' is odd. Name it 2026-12-05-data1: the date, then pilot, data or trial")


def test_a_role_can_be_required():
    assert sn.ROLES == ("pilot", "data", "trial")
    assert sn.parse("2026-12-09-trial", role="trial").role == "trial"
    with pytest.raises(sn.SessionNameError) as caught:
        sn.parse("2026-12-05-data1", role="trial")
    assert str(caught.value) == ("the session name '2026-12-05-data1' is a data session, and this needs a trial "
                                 "session. Name it 2026-12-05-trial: the date, then trial")
    with pytest.raises(sn.SessionNameError, match="Name it 2026-12-09-trial: the date, then trial"):
        sn.parse("2026-12-09-dryrun-trial", role="trial")
    with pytest.raises(ValueError, match="role must be one of"):
        sn.parse("2026-12-09-trial", role="rehearsal")


def test_the_pattern_in_the_docstring_is_the_one_used():
    lines = [ln.strip() for ln in (sn.__doc__ or "").splitlines()]
    assert next(ln for ln in lines if ln.startswith("(?P<date>")) == sn.NAME_RE.pattern


# ---- measure.session and measure.build: an old name is measured, with a warning -----------------------

def _quiet_session(tmp_path: Path, name: str) -> Path:
    folder = _session(tmp_path, name=name)
    rng = np.random.default_rng(0)
    _write_wav(folder / "phone" / "quiet.wav", 0.001 * rng.standard_normal(48000), 48000)
    return folder


def test_measure_build_still_measures_an_old_name_and_warns(tmp_path, capsys):
    folder = _quiet_session(tmp_path, "2026-12-02-home")
    assert load_session(folder).name_warning == sn.warning("2026-12-02-home")
    out = tmp_path / "out"
    assert build_main([str(folder), "--out", str(out), "--no-pose"]) == 1  # measured: no hits in a quiet clip
    summary = json.loads((out / "summary.json").read_text())
    assert summary["warnings"] == [sn.warning("2026-12-02-home")]
    assert "2026-12-02-data1" in summary["warnings"][0] and "still measured" in summary["warnings"][0]
    printed = capsys.readouterr().out
    assert f"WARNING: {summary['warnings'][0]}" in printed.splitlines()[1]


def test_measure_build_has_no_warning_for_a_good_name(tmp_path, capsys):
    folder = _quiet_session(tmp_path, "2026-12-03-pilot")
    assert load_session(folder).name_warning is None
    out = tmp_path / "out"
    assert build_main([str(folder), "--out", str(out), "--no-pose"]) == 1
    assert json.loads((out / "summary.json").read_text())["warnings"] == []
    assert "WARNING" not in capsys.readouterr().out


# ---- measure.pilot ask: a new session.yaml only in a well-named folder ----------------------------------

def _pilot_folder(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / "raw" / name
    (folder / "phone").mkdir(parents=True)
    (folder / "phone" / "IMG_0101.MOV").write_bytes(b"")
    return folder


def test_pilot_ask_refuses_to_start_a_session_yaml_in_a_badly_named_folder(tmp_path):
    folder = _pilot_folder(tmp_path, "2026-12-03-court")
    asked = []
    with pytest.raises(PilotError, match="Name it 2026-12-03-data1: the date, then pilot, data or trial"):
        ask(folder, input_fn=lambda prompt: asked.append(prompt) or "right", print_fn=lambda s: None)
    assert asked == []  # refused before the first question
    with pytest.raises(PilotError, match="rename the folder, then ask again"):
        ask_one(folder, "right")
    with pytest.raises(PilotError, match="straight after the date"):
        ask_one(folder)
    assert not (folder / "session.yaml").exists()


def test_pilot_ask_keeps_working_in_a_good_folder_and_on_an_old_session_yaml(tmp_path):
    good = _pilot_folder(tmp_path, "2026-12-03-pilot")
    text, code = ask_one(good, "right")
    assert code == 0 and text.startswith("Saved hand: right") and (good / "session.yaml").is_file()
    old = _pilot_folder(tmp_path, "2026-12-02-home")
    (old / "session.yaml").write_text("hand: right\n")  # made before the rule: measure.build warns, ask carries on
    text, code = ask_one(old)
    assert code == 0 and "Question 2" in text


def test_the_pilot_main_prints_the_fix(tmp_path, capsys):
    from measure.pilot import main as pilot_main

    folder = _pilot_folder(tmp_path, "2026-12-03-Pilot")
    assert pilot_main(["ask", str(folder), "--next"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("measure.pilot: the session name '2026-12-03-Pilot' needs pilot, data or trial")
    assert "Name it 2026-12-03-pilot" in err


# ---- scripts/rehearsal_report.py --init: the same for a home rehearsal ----------------------------------

def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_for_names", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rehearsal_init_refuses_a_badly_named_folder(tmp_path, capsys):
    rr = _script("rehearsal_report")
    folder = _pilot_folder(tmp_path, "2026-12-07-home")
    with pytest.raises(ValueError, match="Name it 2026-12-07-data1: the date, then pilot, data or trial"):
        rr.init_session(folder)
    assert rr.main([str(folder), "--init"]) == 1
    assert "rename the folder, then run --init again" in capsys.readouterr().out
    assert not (folder / "session.yaml").exists()
    good = _pilot_folder(tmp_path, "2026-12-07-pilot-home")
    assert rr.init_session(good).is_file()


# ---- scripts/blind_trial.py: a real run needs role trial, a dry run keeps its own name -----------------

def test_a_real_blind_trial_run_needs_a_trial_session():
    bt = _script("blind_trial")

    def paths(dry_run: bool, session: str | None):
        return bt.make_paths(argparse.Namespace(dry_run=dry_run, session=session))

    real, session = paths(False, "2026-12-09-trial")
    assert session == "2026-12-09-trial" and not real.dry_run
    for bad, fix in (("2026-12-05-data1", "Name it 2026-12-05-trial: the date, then trial"),
                     ("2026-12-09-Trial", "Name it 2026-12-09-trial"),
                     ("2026-12-09-dryrun-trial", "Name it 2026-12-09-trial")):
        with pytest.raises(SystemExit) as caught:
            paths(False, bad)
        assert str(caught.value).startswith(f"blind_trial.py: the session name {bad!r}") and fix in str(caught.value)
    dry, session = paths(True, None)  # dry runs keep their own names and folders
    assert dry.dry_run and session.endswith("-dryrun-trial") and "trials-dryrun" in str(dry.trials_dir)
    dry, session = paths(True, "2026-12-09-dryrun-trial")
    assert dry.dry_run and session == "2026-12-09-dryrun-trial"
