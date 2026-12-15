"""Tests for the teach-episode-v1 record: a good log passes, every kind of bad line is refused. Owner: aryan."""

from __future__ import annotations

import json

import pytest

from teachloop import io
from teachloop.__main__ import main
from teachloop.episode import (GENESIS, EpisodeError, Forecast, Instruction, Log, Measured, chain, check, episodes,
                               result_entry, seal_entry, unlabelled, validate)

T0, T1, T2 = "2027-03-01T09:00:00+00:00", "2027-03-01T09:01:00+00:00", "2027-03-01T09:30:00+00:00"


def good_log() -> Log:
    log = Log()
    fc = Forecast(value=12.0, unit="points", interval=(2.0, 22.0), label="PREDICTED", sealed_at=T0)
    s = log.add(seal_entry("p1-b2", "p1", "planar-push-v1", 2, T1, Instruction("stops_short", "Keep pushing."), fc))
    log.add(result_entry("p1-b2", s["hash"], Measured(value=15.0, unit="points", label="MOCK", measured_at=T2),
                         {"demos": "sim://p1/block2"}))
    s2 = log.add(seal_entry("shot-7", "aryan", "squash-drive", 7, T1))  # an athlete's shot with no cue or forecast
    log.add(result_entry("shot-7", s2["hash"], Measured(value=31.5, unit="m/s", label="MEASURED", measured_at=T2)))
    return log


def rechain(lines: list[dict]) -> list[dict]:
    out, prev = [], GENESIS
    for e in lines:
        out.append(chain(e, prev))
        prev = out[-1]["hash"]
    return out


def test_a_good_log_is_valid_and_merges_into_episodes():
    log = good_log()
    assert check(log.lines) == 4
    eps = episodes(log.lines)
    assert [e["episode_id"] for e in eps] == ["p1-b2", "shot-7"]
    assert eps[0]["measured"]["value"] == 15.0 and eps[0]["instruction"]["id"] == "stops_short"
    assert eps[1]["forecast"] is None


def test_a_forecast_written_after_its_result_is_rejected():
    lines = [dict(e) for e in good_log().lines]
    lines[0]["forecast"] = {**lines[0]["forecast"], "sealed_at": "2027-03-01T10:00:00+00:00"}
    problems = validate(rechain(lines))
    assert any("sealed at or after" in p for p in problems)


def test_a_seal_dated_after_the_result_is_rejected_too():
    lines = [dict(e) for e in good_log().lines]
    lines[2]["sealed_at"] = T2
    assert any("sealed at or after" in p for p in validate(rechain(lines)))


def test_an_edited_line_breaks_the_chain():
    lines = [dict(e) for e in good_log().lines]
    lines[1] = {**lines[1], "measured": {**lines[1]["measured"], "value": 99.0}}
    problems = validate(lines)
    assert any("changed after it was written" in p for p in problems)


def test_a_removed_or_reordered_line_breaks_the_chain():
    lines = good_log().lines
    assert any("broken hash chain" in p for p in validate([lines[0], lines[2], lines[3]]))
    assert any("broken hash chain" in p for p in validate([lines[1], lines[0], lines[2], lines[3]]))


def test_numbers_without_labels_are_rejected():
    lines = [dict(e) for e in good_log().lines]
    m = dict(lines[1]["measured"])
    del m["label"]
    lines[1]["measured"] = m
    problems = validate(rechain(lines))
    assert any("no label" in p for p in problems)
    assert unlabelled({"a": {"x": 1.0}}) == ["$.a.x"]
    assert unlabelled({"a": {"x": [1, 2], "label": "MOCK"}, "attempt": 3}) == []
    assert unlabelled({"a": {"x": 1.0, "label": "GUESS"}}) == ["$.a.x"]


def test_a_result_needs_its_own_seal_before_it():
    lines = good_log().lines
    assert any("no seal line" in p for p in validate(rechain([lines[1]])))
    bad = [dict(e) for e in lines]
    bad[1]["seal_hash"] = "f" * 64
    assert any("seal_hash does not match" in p for p in validate(rechain(bad)))


def test_bad_times_and_missing_fields_are_rejected():
    lines = [dict(e) for e in good_log().lines]
    lines[2]["sealed_at"] = "2027-03-01 09:01"  # no time zone
    assert any("ISO 8601" in p for p in validate(rechain(lines)))
    lines = [dict(e) for e in good_log().lines]
    del lines[2]["task"]
    assert any("missing task" in p for p in validate(rechain(lines)))


def test_the_log_refuses_a_bad_line():
    log = good_log()
    with pytest.raises(EpisodeError):
        log.add(result_entry("nope", "0" * 64, Measured(1.0, "points", "MOCK", T2)))
    assert len(log.lines) == 4


def test_files_round_trip_and_the_check_command(tmp_path, capsys):
    path = tmp_path / "ep.jsonl"
    for e in good_log().lines:
        io.append_episode(path, {k: v for k, v in e.items() if k not in ("hash", "prev_hash")})
    assert io.read_episodes(path) == good_log().lines
    assert main(["check", str(path)]) == 0
    text = path.read_text().splitlines()
    first = json.loads(text[0])
    first["who"] = "someone-else"
    path.write_text("\n".join([json.dumps(first)] + text[1:]) + "\n")
    assert main(["check", str(path)]) == 1
    assert "INVALID" in capsys.readouterr().out
