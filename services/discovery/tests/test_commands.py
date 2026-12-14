"""run and confirm from the command line on a made-up study: the order of events is the point. All MOCK.

Owner: aryan.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from discovery import confirm, run, simulate
from discovery.errors import DiscoveryError
from discovery.registry import verify_file


def test_run_then_confirm_freezes_and_prints_the_hash_before_day_two_is_read(tmp_path: Path, monkeypatch,
                                                                              capsys) -> None:
    out = tmp_path / "study"
    assert run.main(["--mock", "--budget", "3", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "report only" in printed and "MOCK" in printed and "screen, not a discovery" in printed
    events: list[str] = []
    real_day = simulate.simulate_day

    def watched(*args, **kwargs):
        events.append("day two read")
        return real_day(*args, **kwargs)

    monkeypatch.setattr(simulate, "simulate_day", watched)
    payload = confirm.run_confirm(out, None, True, None, False, say=lambda text: events.append(text))
    hash_line = next(i for i, e in enumerate(events) if e.startswith("last hash: "))
    assert "day two read" in events and hash_line < events.index("day two read")
    assert payload["admitted"] and payload["label"] == "MOCK"     # the wrist-lag instrument survives both days
    frozen = events[hash_line].split(": ")[1]
    records = verify_file(out / "registry.jsonl")
    assert [r for r in records if r["kind"] == "freeze"][0]["hash"] == frozen
    assert records[-1]["kind"] == "confirmation" and payload["report_only"] is True
    again = confirm.run_confirm(out, None, True, None, False, say=lambda text: events.append(text))
    assert again == records[-1] and len(verify_file(out / "registry.jsonl")) == len(records)


def test_confirm_refuses_a_hash_that_was_not_written_down(tmp_path: Path) -> None:
    out = tmp_path / "study"
    assert run.main(["--mock", "--budget", "2", "--out", str(out)]) == 0
    with pytest.raises(DiscoveryError):
        confirm.run_confirm(out, None, True, "0" * 64, False, say=lambda text: None)
    assert confirm.main(["--mock", "--out", str(out), "--expect", "0" * 64]) == 1


def test_the_commands_refuse_what_they_cannot_do(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run.main(["--budget", "3"])                           # neither a session nor --mock
    with pytest.raises(SystemExit):
        run.main(["--mock", "--budget", "0"])
    assert confirm.main(["--mock", "--out", str(tmp_path / "nothing")]) == 1


def test_confirm_prints_a_verdict_only_above_the_minimum_of_hits(tmp_path: Path, capsys) -> None:
    from discovery import study

    out = tmp_path / "study"
    assert run.main(["--mock", "--budget", "2", "--out", str(out)]) == 0
    assert confirm.main(["--mock", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "admitted:" in text and "report only" in text and "NOT RUN" not in text
    study.run_study(41, tmp_path / "small", config=simulate.SimConfig(per_block=6))
    records = verify_file(tmp_path / "small" / "study-41.jsonl")
    short = confirm.too_few_hits(tmp_path / "small" / "study-41.jsonl", records[-1])
    assert "discovery day 60 of 60 usable hits" in short


def test_confirm_cannot_pass_when_no_survivor_was_compared_on_day_two(tmp_path: Path) -> None:
    from discovery import study

    study.run_study(42, tmp_path)
    conf = verify_file(tmp_path / "study-42.jsonl")[-1]
    assert conf["kind"] == "confirmation" and conf["results"]
    failed = {**conf, "results": [{k: v for k, v in r.items() if k != "n_rows"} for r in conf["results"]]}
    short = confirm.too_few_hits(tmp_path / "study-42.jsonl", failed)
    assert f"confirmation day 0 of {conf['n_hits']} usable hits" in short


def test_the_live_run_is_on_hold_and_opens_nothing(tmp_path: Path, monkeypatch, capsys) -> None:
    """8 Dec 2026 review: an instrument could read files outside the Python installation, so Claude-written code
    must not run on a real day until the sandbox has an operating-system boundary. --mock still runs."""
    from discovery import io as dio

    def opened(*args, **kwargs):
        raise AssertionError("the live run read a session while on hold")

    monkeypatch.setattr(dio, "load_session", opened)
    out = tmp_path / "live"
    assert run.main(["--session", "2026-12-05-data1", "--budget", "3", "--out", str(out)]) == 2
    assert "on hold" in capsys.readouterr().err
    assert not out.exists()
    with pytest.raises(DiscoveryError, match="on hold"):
        run.run_real("2026-12-05-data1", out, 3, with_sound=False, client=object())
    assert not out.exists()
