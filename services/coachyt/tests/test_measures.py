"""Faults said in measurements: the question leaks nothing, the signs point the right way. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from coachyt import ask, files, fixture, measures, pack, run, vocab
from coachyt.__main__ import main

AT, ST = {c: i for i, c in enumerate(measures.COLUMNS)}, {s: i for i, s in enumerate(measures.STATS)}


def _table(change=None, frames: int = 90) -> np.ndarray:
    w = np.zeros((frames, 33, 3))
    for i, q in fixture._BASE.items():
        w[:, i] = q
    if change:
        change(w)
    x, m = pack.pack_clip({"t": np.arange(frames) / 15.0, "world": w})
    return measures.clip_table(x, m)


def test_the_question_never_says_what_the_clip_shows(mock_root):
    rows = files.load_rows(mock_root)
    text = measures.question(rows[:20])
    assert "frames_show" not in text and "on_screen" not in text and "mock0" not in text
    turned = [r | {"frames_show": {"fault": "fix", "fix": "fault"}.get(r["frames_show"])} for r in rows[:20]]
    assert measures.question(turned) == text
    assert "Fault: not doing what the coach asks." in measures.question([rows[0] | {"fault": None}])


def test_answers_that_make_no_sense_are_dropped():
    rows = [{"key": "a"}, {"key": "b"}]
    line = {"measure": "elbow", "side": "hitting", "moment": "contact", "with_fault": "lower"}
    got = measures.read_answer({"items": [
        {"item": 0, "measurements": [line, line, line | {"measure": "lean_side", "with_fault": "higher"}]},
        {"item": 0, "measurements": []}, {"item": 7, "measurements": [line]},
        {"item": 1, "measurements": [line | {"side": "none"}]}]}, rows)
    assert got == {"a": [["elbow:hitting", "contact", -1], ["lean_side", "contact", 1]], "b": []}


def test_every_measurement_moves_the_way_its_description_says():
    usual, p50 = _table(), ST["p50"]

    def grow(name, change):
        return _table(change)[AT[name], p50] - usual[AT[name], p50]

    def lift(joints, dx=0.0, dy=0.0, dz=0.0):  # camera frame: y points down, z away from the camera
        return lambda w: w.__setitem__((slice(None), list(joints)), w[:, list(joints)] + (dx, dy, dz))

    assert usual.shape == (len(measures.COLUMNS), len(measures.STATS))
    assert np.isfinite(usual[:, ST["contact"]:ST["spoken"]]).all()
    assert grow("lean_side", lift(range(23), dx=0.2)) > 0.2 and grow("lean_side", lift(range(23), dx=-0.2)) > 0.2
    assert grow("lean_forward", lift(range(23), dz=-0.2)) > 0.2
    assert grow("head_height", lift(range(11), dy=0.1)) < -0.1
    assert grow("stance_width", lift((27, 29, 31), dx=0.3)) > 0.3
    for side, (elbow, hand, sign) in {"hitting": ((12, 14), (16, 18, 20, 22), -1),
                                      "other": ((11, 13), (15, 17, 19, 21), 1)}.items():
        assert grow(f"hand_out:{side}", lift(hand, dx=0.2 * sign)) > 0.2, side  # away from the body on its own side
        assert grow(f"hand_height:{side}", lift(hand, dy=-0.2)) > 0.2, side
        assert grow(f"elbow_gap:{side}", lift(elbow[1:], dx=0.2 * sign)) > 0.1, side


def test_the_moment_the_coach_speaks_is_read_by_itself():
    w = np.zeros((120, 33, 3))
    for i, q in fixture._BASE.items():
        w[:, i] = q
    ramp = np.clip((np.arange(120) - 60) / 15, 0, 1)[:, None]
    w[:, :23, 0] += 0.3 * ramp  # upright for four seconds, then leaning sideways
    x, m = pack.pack_clip({"t": np.arange(120) / 15.0, "world": w})
    row, col = AT["lean_side"], ST["spoken"]
    early, late = (measures.clip_table(x, m, a)[row, col] for a in ((0.5, 2.0), (6.0, 7.5)))
    assert early < 0.05 and late > 0.4 and np.isnan(measures.clip_table(x, m)[row, col])
    assert np.isnan(measures.clip_table(x, m, (30.0, 31.0))[row, col])


def test_a_clip_that_sits_in_the_faults_direction_scores_above_one_that_does_not():
    rng = np.random.default_rng(0)
    t = np.stack([_table() + rng.normal(0, 0.1, (len(measures.COLUMNS), len(measures.STATS))) for _ in range(60)])
    t[0, AT["knee:other"]] += 5.0
    t[1, AT["knee:other"]] -= 5.0
    z = measures.usual(t, [np.zeros(60, int)], np.arange(60) > 1)
    lines = [[["knee:other", "contact", 1]], [["knee:other", "contact", 1]], [["knee:other", "whole", -1]], []]
    d = measures.directed(z[[0, 1, 1, 0]], lines)
    a = measures.average(d)
    assert a[0] > 3 and a[1] < -3 and a[2] > 3 and np.isnan(a[3]) and d[:, -1].tolist() == [1, 1, 1, 0]
    said = measures.asked(lines)
    assert said[0, AT["knee:other"]] == 1 and said[2, AT["knee:other"]] == -1 and not said[3, :-2].any()
    assert said[:, -2].tolist() == [1, 1, 1, 0] and said[:, -1].tolist() == [0, 0, 0, 1]


def test_a_rare_stroke_is_compared_with_the_whole_sport_and_nothing_is_learned_from_the_test_side():
    t = np.zeros((100, 2, 6)) + np.arange(100)[:, None, None]
    stroke, sport = np.r_[np.zeros(95, int), np.ones(5, int)], np.zeros(100, int)
    z = measures.usual(t, [stroke, sport], np.arange(100) < 90)
    assert z[:, 0, 0] == pytest.approx(np.clip((np.arange(100) - 44.5) / (44.5 / 1.35), -4, 4), abs=1e-3)


def test_asking_resumes_and_stops_at_the_plans_limit(mock_root, tmp_path):
    n = len(measures.wanted(mock_root, tmp_path / "measured.jsonl"))
    calls = []

    def one(rows, model, effort):
        calls.append(len(rows))
        if len(calls) == 3:
            raise ask.Stop("weekly limit reached")
        return {r["key"]: [["lean_side", "whole", 1]] for r in rows}

    out = ask.run(mock_root, tmp_path, "m", "low", batch=10, log=str, one=one)
    assert out["asked"] == 20 and out["left"] == n - 20 and out["stopped"]
    out = ask.run(mock_root, tmp_path, "m", "low", batch=50, log=str, one=lambda r, m, e: one(r, m, e))
    assert out["asked"] == n and out["left"] == 0 and not out["stopped"] and "mock0" not in json.dumps(out)
    # the made-up fault is a sideways lean, so the untrained number alone must find it, for the right measurement only
    run.pack_all(mock_root, tmp_path, log=str)
    good = run.test(mock_root, tmp_path, None, k=2, rounds=20, times=30, log=str, use_words=False, use_measures=True)
    assert good["measures_used"] and good["scores"]["fault"]["models"]["measured"]["auc"] > 0.9
    assert good["scores"]["fault_measured"]["rows"] <= good["scores"]["fault"]["rows"]
    assert good["scores"]["fault_measured_same_video"]["models"]["measured"]["right"] > 0.9
    assert good["scores"]["fault_same_video"]["models"]["measured"]["right"] > 0.9


def test_the_answer_reader_tells_a_limit_from_a_bad_answer():
    ok = {"type": "result", "is_error": False, "structured_output": {"items": []}}
    assert ask.answer_of(json.dumps(ok), "") == {"items": []}
    assert ask.answer_of(json.dumps([{"type": "system"}, ok]), "") == {"items": []}
    with pytest.raises(ask.Stop):
        ask.answer_of(json.dumps({"type": "result", "is_error": True, "result": "You hit your weekly limit"}), "")
    with pytest.raises(RuntimeError, match="form"):
        ask.answer_of(json.dumps({"type": "result", "is_error": False, "result": "hello"}), "")
    with pytest.raises(RuntimeError, match="no answer"):
        ask.answer_of("", "boom")


def test_api_keys_never_reach_the_child_and_the_texts_are_all_it_gets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "x")
    assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"} & set(ask.child_env())
    assert "--tools" in ask.command("m", "low") and set(vocab.PART_JOINTS) == set(vocab.BODY_GROUPS)


def test_the_measures_command_refuses_to_write_into_the_dataset(mock_root):
    assert main(["measures", "--data", str(mock_root), "--work", str(mock_root / "w")]) == 2
