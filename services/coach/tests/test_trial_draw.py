"""scripts/blind_trial.py draw: the secret order made ahead of the trial day, without starting a trial, and its
commitment printed and written for git (docs/showcase/TRIAL_RULES.md). Every path points into pytest's temporary
folders, so no test touches the real trial log, order or docs/showcase."""

from __future__ import annotations

import importlib.util
import random
import re
from pathlib import Path

import pytest

from coach import trial_log
from coach import trial_run as tr
from coach.hits import REPO_ROOT
from coach.tools import CONDITION_WORDS

SCRIPT = REPO_ROOT / "scripts" / "blind_trial.py"
SESSION = "2026-12-09-trial"
# A trial id (T01 to T20) on its own. The draw time is printed too, and between 01:00 and 01:59 UTC it reads
# "2026-12-08T01:20:49": that "T01" follows a digit, so it is a clock, not a trial.
TRIAL_ID = re.compile(r"(?<![0-9])T[0-9]{2}(?![0-9])")


@pytest.fixture(scope="module")
def bt():
    spec = importlib.util.spec_from_file_location("blind_trial_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def real(bt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The real (not dry-run) paths, moved into a temporary folder."""
    paths = tr.TrialPaths(trials_dir=tmp_path / "trials", sessions_dir=tmp_path / "sessions",
                          baselines_dir=tmp_path / "baselines", players_dir=tmp_path / "players",
                          runs_dir=tmp_path / "runs", raw_sessions_dir=tmp_path / "raw")
    commit = tmp_path / "docs" / "trial-commitment.txt"
    monkeypatch.setattr(bt, "make_paths", lambda args: (paths, args.session))
    monkeypatch.setattr(bt, "COMMITMENT_FILE", commit)
    return {"paths": paths, "commit": commit}


def field(text: str, name: str) -> str:
    return next(line.split(": ", 1)[1] for line in text.splitlines() if line.startswith(f"{name}: "))


def test_draw_makes_the_order_ahead_of_the_day_and_prints_its_commitment(bt, real, capsys) -> None:
    paths, commit = real["paths"], real["commit"]
    assert bt.main(["draw", "--session", SESSION]) == 0
    out = capsys.readouterr().out
    log = trial_log.read_log(paths.log)
    assert [e["kind"] for e in log] == [tr.ORDER_KIND]  # the commitment and nothing else: no trial started
    line = log[0]
    assert line["session"] == SESSION and line["dry_run"] is False and line["trials"] == 20
    assert paths.order.stat().st_mode & 0o777 == 0o600 and paths.salt.stat().st_mode & 0o777 == 0o600
    assert tr.check_commitment(paths.log, paths.order, session=SESSION)["verified"] is True
    text = commit.read_text(encoding="utf-8")
    assert text in out
    assert field(text, "sha256") == line["sha256"] and field(text, "session") == SESSION
    assert line["id"] in text and line["hash"] in text
    salt = paths.salt.read_text(encoding="utf-8").strip()
    assert salt not in out  # the hash only: never the order or its salt
    assert TRIAL_ID.search('{"T01": "late"}') and not TRIAL_ID.search("2026-12-08T01:20:49+00:00")
    assert not TRIAL_ID.search(out), TRIAL_ID.search(out)
    assert not CONDITION_WORDS.search(text)  # the file for git names no condition at all


def test_draw_refuses_when_an_order_exists(bt, real, capsys) -> None:
    paths, commit = real["paths"], real["commit"]
    assert bt.main(["draw", "--session", SESSION]) == 0
    order, log, text = paths.order.read_text(), paths.log.read_text(), commit.read_text()
    capsys.readouterr()
    assert bt.main(["draw", "--session", SESSION]) == 1
    assert "already a secret order" in capsys.readouterr().err
    assert (paths.order.read_text(), paths.log.read_text(), commit.read_text()) == (order, log, text)


def test_draw_refuses_when_a_commitment_was_written_but_the_order_is_gone(bt, real, capsys) -> None:
    paths, commit = real["paths"], real["commit"]
    assert bt.main(["draw", "--session", SESSION]) == 0
    paths.order.unlink()
    paths.salt.unlink()
    log = paths.log.read_text()
    capsys.readouterr()
    assert bt.main(["draw", "--session", SESSION]) == 1
    assert "never draw a new one" in capsys.readouterr().err
    assert not paths.order.exists() and paths.log.read_text() == log


def test_draw_refuses_a_new_order_for_trials_already_logged(bt, real, capsys) -> None:
    paths = real["paths"]
    trial_log.append(paths.log, {"kind": tr.STEP_KIND, "session": SESSION, "trial": "T01", "step": "baseline"})
    assert bt.main(["draw", "--session", SESSION]) == 1
    assert "never make a new one" in capsys.readouterr().err
    assert not paths.order.exists() and not real["commit"].exists()


def test_run_still_makes_the_order_when_there_is_none(bt, real, capsys) -> None:
    paths = real["paths"]
    # --offline, so the run never loads .env.local; with no frozen baseline it stops at the preflight
    assert bt.main(["run", "--session", SESSION, "--offline", "--screen", "none"]) == 1
    assert "Made the secret order" in capsys.readouterr().out
    assert tr.check_commitment(paths.log, paths.order, session=SESSION)["verified"] is True
    assert not real["commit"].exists()  # only draw writes the file for git


def test_the_trials_refuse_a_session_the_order_was_not_drawn_for(tmp_path: Path) -> None:
    paths = tr.TrialPaths.dry(SESSION, root=tmp_path)
    tr.create_order(paths, SESSION, rng=random.Random(2))
    problems = tr.preflight(paths, "2026-12-10-trial", offline=True)
    assert any(f"drawn for {SESSION}, not 2026-12-10-trial" in p for p in problems)
    assert not any("drawn for" in p for p in tr.preflight(paths, SESSION, offline=True))


def test_a_dry_run_draw_stays_in_its_own_folder(bt, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    dry = tr.TrialPaths.dry.__func__
    monkeypatch.setattr(tr.TrialPaths, "dry", classmethod(lambda cls, session, root=tmp_path: dry(cls, session, root)))
    commit = tmp_path / "docs" / "trial-commitment.txt"
    monkeypatch.setattr(bt, "COMMITMENT_FILE", commit)
    assert bt.main(["draw", "--dry-run", "--session", "2026-12-04-dryrun-trial"]) == 0
    paths = tr.TrialPaths.dry("2026-12-04-dryrun-trial")
    assert paths.trials_dir.is_relative_to(tmp_path) and paths.order.exists()
    assert trial_log.read_log(paths.log)[0]["dry_run"] is True
    assert (paths.trials_dir / bt.DRY_COMMITMENT).is_file() and not commit.exists()
    assert "commit that file" not in capsys.readouterr().out


def test_draw_takes_no_trial(bt, real) -> None:
    with pytest.raises(SystemExit):
        bt.main(["draw", "--session", SESSION, "--trial", "T01"])
    assert not real["paths"].order.exists()


def test_the_commitment_text_names_the_session_the_hash_and_the_rules(bt) -> None:
    line = {"sha256": "a" * 64, "time": "2026-12-04T09:00:00+00:00", "id": "order-0123456789", "hash": "b" * 64}
    text = bt.commitment_text(line, SESSION)
    assert text.splitlines()[1:4] == [f"session: {SESSION}", f"sha256: {'a' * 64}",
                                      "drawn at: 2026-12-04T09:00:00+00:00 (UTC, by the drawing computer's clock)"]
    assert "order-0123456789" in text and "b" * 64 in text and "TRIAL_RULES.md" in text
