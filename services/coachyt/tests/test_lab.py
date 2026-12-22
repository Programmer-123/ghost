"""The bench: locked channels stay away, answers stay hidden, a real signal is found and a missing one is not. All
clips here are MOCK. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from coachyt import files, fixture, lab, run

LEAN = [["lean_side", "whole", 0.35, 0.05, 3]]


def _work(t, signal: float, seed: int = 3):
    """A MOCK dataset whose fault is leaning sideways, with the stills answered and the fault's two numbers known."""
    root = fixture.build(t / "mock", channels=28, videos=2, clips=4, signal=signal, seed=seed)
    work = t / "work"
    run.pack_all(root, work, log=lambda *_: None)
    many, rows = [], files.load_rows(root)
    for i, r in enumerate(rows):
        say = r["frames_show"] if r["frames_show"] in lab.CLEAR else "cant_tell"
        base = {"key": r["key"], "t": list(lab.STILLS), "sure": "high", "marked": False}
        many.append(base | {"asked": r["key"], "own": True, "say": [say, "cant_tell", say, say],
                            "body_part": r["body_part"], "phase": r["phase"]})
        q = rows[i % 3]  # three questions that go round, so that the same one is asked about many clips
        many.append(base | {"asked": q["key"], "own": False, "say": [say, say, "cant_tell", say],
                            "body_part": q["body_part"], "phase": q["phase"]})
    for name, out in (("many", many), ("lines3", [{"key": r["key"], "lines": LEAN} for r in rows]),
                      ("lines2", [{"key": r["key"], "lines": [["lean_side", "whole", 1]]} for r in rows])):
        (work / f"{name}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in out), encoding="utf-8")
    return root, work


@pytest.fixture(scope="module")
def mock(tmp_path_factory):
    lab.load_methods()
    return _work(tmp_path_factory.mktemp("lab"), 1.0)


@pytest.fixture
def spy(monkeypatch):
    seen = []

    def f(train, test, spare, seed):
        seen.append((train, test, spare))
        return {"fault": np.full((len(test), 2), 0.5)}
    monkeypatch.setitem(lab.METHODS, "spy", (f, ("place", "part")))
    return seen


def test_a_try_never_meets_a_locked_channel_or_an_answer(mock, spy):
    side, spare, shut = lab.load(*mock)
    away = set(side.group[shut])
    assert away and set(side.group[~shut]) and not away & set(side.group[~shut])
    lab.attempt(*mock, "spy", times=20, log=lambda *_: None, data=(side, spare, shut))
    assert len(spy) == 5
    for train, test, extra in spy:
        mine = set(test.group)
        assert not away & (set(train.group) | mine | set(extra.group) | set(extra.asked.group))
        assert not mine & (set(train.group) | set(extra.group) | set(extra.asked.group))
        assert test.fault is None and test.clear is None and not test.marked.any() and np.isnan(test.stills).all()
        assert (train.clear >= 0).any() and (extra.asked.say >= 0).any()
    assert sorted(g for _, t, _ in spy for g in set(t.group)) == sorted(set(side.group[~shut]))


def test_the_final_test_runs_once_on_the_locked_channels_only(mock, spy):
    side, _, shut = lab.load(*mock)
    out = lab.final(*mock, "spy", times=20, log=lambda *_: None)
    (train, test, extra), away = spy[0], set(side.group[shut])
    assert set(test.group) == away and not away & (set(train.group) | set(extra.group) | set(extra.asked.group))
    assert test.fault is None and out["rows"] == int(shut.sum()) and out["report_only"] is True
    with pytest.raises(ValueError, match="already used"):
        lab.final(*mock, "spy", times=20, log=lambda *_: None)
    assert len(spy) == 1


def test_a_channel_is_locked_by_its_code_alone_or_when_it_is_new():
    rows = [{"group": f"g{i}", "fresh": False} for i in range(400)]
    share = np.mean([lab.locked(r) for r in rows])
    assert 0.18 < share < 0.32 and [lab.locked(r) for r in rows] == [lab.locked(dict(r)) for r in rows]
    assert all(lab.locked(r | {"fresh": True}) for r in rows)


def test_a_fault_that_shows_is_found_and_one_that_does_not_is_not(mock, tmp_path):
    good = lab.attempt(*mock, "aim", times=200, log=lambda *_: None)["scores"]
    assert good["fault_clear_all"]["auc"] > 0.8 and good["fault_clear_all"]["gain_range"][0] > 0.05
    assert good["fault_same_question"]["right"] is None  # three questions are too few to say anything
    none = lab.attempt(*_work(tmp_path, 0.0), "aim", times=200, log=lambda *_: None)["scores"]
    assert abs(none["fault_clear_all"]["auc"] - 0.5) < 0.15 and none["fault_clear_all"]["gain_range"][0] < 0


def test_knowing_the_question_is_worth_nothing_in_the_same_question_score():
    ask = np.repeat([f"q{i}" for i in range(12)], 4)
    y = np.tile([1, 1, 0, 0], 12)
    question = np.repeat(np.arange(12) / 12, 4)
    body = np.where(y == 1, 0.6, 0.4) + np.tile([0, 0.3, 0, 0], 12)
    p = {k: np.c_[1 - v, v] for k, v in {"pick": body, "blind": question}.items()}
    got = lab._same_question(p, y, np.ones(48, bool), ask, 100)
    assert got["questions"] == 12 and got["right"] == 1.0 and got["ref"] == 0.5
    body[2::4] = 0.8  # in each question one of the two fixes now sits between the two faults
    p["pick"] = np.c_[1 - body, body]
    assert lab._same_question(p, y, np.ones(48, bool), ask, 100)["right"] == 0.75


def test_two_clear_looks_that_disagree_count_as_not_clear():
    assert lab.whole(["fault", "cant_tell", "fault", "cant_tell"]) == 1 and lab.whole(["fix"] * 4) == 0
    assert lab.whole(["fault", "fix"]) == -1 and lab.whole(["cant_tell"] * 4) == -1


def test_the_body_at_a_still_is_the_body_at_that_second():
    time = np.repeat(np.arange(150, dtype=np.float16)[None, :, None], 2, 2)
    time[0, 50:62, 1] = np.nan
    near = lab.near_stills(time)
    assert near.shape == (1, 4, 2) and near[0, :, 0].tolist() == [18, 56, 93, 131] and np.isnan(near[0, 1, 1])
