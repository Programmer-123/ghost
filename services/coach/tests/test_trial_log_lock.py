"""Two writers at once never break the trial log's chain, and only one trial runner goes on a log at a time."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from coach import trial_log
from coach import trial_run as tr
from coach.hits import REPO_ROOT

SERVICES = Path(__file__).resolve().parents[2]
needs_fcntl = pytest.mark.skipif(trial_log.fcntl is None, reason="the operating-system lock needs fcntl")

WRITER = """
import sys
from pathlib import Path
from coach import trial_log
path, who, n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
for i in range(n):
    trial_log.append(path, {"kind": "trial_step", "id": f"{who}-{i}", "who": who})
"""


def test_two_processes_appending_at_once_keep_the_chain(tmp_path):
    log = tmp_path / "trials" / "predictions.jsonl"
    n = 120
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, str(log), who, str(n)], cwd=SERVICES)
             for who in ("a", "b")]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    assert trial_log.verify_chain(log) == 2 * n
    ids = [e["id"] for e in trial_log.read_log(log)]
    assert len(set(ids)) == 2 * n


def test_threads_appending_at_once_keep_the_chain(tmp_path):
    log = tmp_path / "predictions.jsonl"
    errors: list[BaseException] = []

    def write(who: str) -> None:
        try:
            for i in range(40):
                trial_log.append(log, {"kind": "trial_step", "id": f"{who}-{i}"})
        except BaseException as exc:  # noqa: BLE001 - the test reports any failure below
            errors.append(exc)

    threads = [threading.Thread(target=write, args=(w,)) for w in "abcd"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert errors == []
    assert trial_log.verify_chain(log) == 160


@needs_fcntl
def test_a_writer_that_holds_the_lock_too_long_stops_the_append_and_writes_nothing(tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    trial_log.append(log, {"kind": "trial_step", "id": "first"})
    monkeypatch.setattr(trial_log, "LOCK_WAIT_S", 0.2)
    with open(log.with_name(log.name + trial_log.LOCK_SUFFIX), "a+b") as other:  # another program's hold
        assert trial_log.flock(other, 0.0)
        with pytest.raises(trial_log.TrialLogError, match="stayed locked"):
            trial_log.append(log, {"kind": "trial_step", "id": "second"})
    assert [e["id"] for e in trial_log.read_log(log)] == ["first"]
    trial_log.append(log, {"kind": "trial_step", "id": "second"})  # the lock is free again
    assert trial_log.verify_chain(log) == 2


def test_the_log_still_refuses_a_broken_chain_under_the_lock(tmp_path):
    log = tmp_path / "predictions.jsonl"
    trial_log.append(log, {"kind": "trial_step", "id": "first"})
    log.write_text(log.read_text().replace('"first"', '"edited"'))
    with pytest.raises(trial_log.TrialLogError, match="changed after it was written"):
        trial_log.append(log, {"kind": "trial_step", "id": "second"})


@needs_fcntl
def test_only_one_trial_runner_at_a_time(tmp_path):
    paths = tr.TrialPaths(trials_dir=tmp_path / "trials")
    with tr.one_runner(paths):
        with pytest.raises(tr.RunnerBusy, match="another blind_trial.py run"):
            with tr.one_runner(paths):  # its own open of the lock file, as a second runner's would be
                pass
    with tr.one_runner(paths):  # let go when the first runner stopped
        pass


@needs_fcntl
def test_one_runner_refuses_while_another_process_holds_it(tmp_path):
    paths = tr.TrialPaths(trials_dir=tmp_path / "trials")
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys, time\nfrom pathlib import Path\nfrom coach import trial_run as tr\n"
         "with tr.one_runner(tr.TrialPaths(trials_dir=Path(sys.argv[1]))):\n"
         "    print('held', flush=True)\n    time.sleep(30)\n", str(paths.trials_dir)],
        cwd=SERVICES, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        with pytest.raises(tr.RunnerBusy):
            with tr.one_runner(paths):
                pass
    finally:
        holder.kill()
        holder.wait(timeout=10)
    with tr.one_runner(paths):  # the holder ended without letting go itself: the system let go for it
        pass


@needs_fcntl
def test_blind_trial_run_is_not_started_while_another_runner_holds_the_log(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("blind_trial_lock_test", REPO_ROOT / "scripts" / "blind_trial.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    paths = tr.TrialPaths(trials_dir=tmp_path / "trials", sessions_dir=tmp_path / "sessions",
                          baselines_dir=tmp_path / "baselines", players_dir=tmp_path / "players")
    monkeypatch.setattr(bt, "make_paths", lambda args: (paths, "2026-12-09-trial"))
    called: list[str] = []
    monkeypatch.setattr(bt, "run_trials", lambda *a, **k: called.append("ran") or 0)
    args = argparse.Namespace(dry_run=False, session="2026-12-09-trial", offline=True)
    with open(paths.trials_dir.mkdir(parents=True) or paths.trials_dir / tr.RUNNER_LOCK, "a+b") as other:
        assert trial_log.flock(other, 0.0)
        assert bt.cmd_run(args) == 1
    assert called == [] and "Not started: another blind_trial.py run" in capsys.readouterr().err
    assert not paths.order.exists() and not paths.log.exists()  # it touched nothing
    assert bt.cmd_run(args) == 0 and called == ["ran"]
