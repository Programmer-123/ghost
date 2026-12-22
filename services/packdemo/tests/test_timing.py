"""Watch-first timing: the watch sets the contact time, sound and video confirm within one watch sample, and a
strike falls back to sound then video only when the watch has none. Every time here is MOCK. Owner: aryan."""

from __future__ import annotations

import pytest

from packdemo import timing


def test_the_watch_sets_the_time_and_the_others_confirm() -> None:
    t = timing.watch_first({"video": 1.004, "sound": 1.002, "watch": 1.0}, "MOCK")
    assert t.by == "watch" and not t.fallback and t.event is not None
    assert t.event.time_s == 1.0 and t.event.kind == "impact" and t.event.label == "MOCK"
    assert set(t.event.agreed) == {"watch", "sound", "video"}


def test_a_late_video_does_not_agree_and_does_not_move_the_time() -> None:
    t = timing.watch_first({"watch": 1.0, "sound": 1.001, "video": 1.021}, "MOCK")
    assert t.event is not None and t.event.time_s == 1.0 and "video" not in t.event.agreed


def test_with_no_watch_it_falls_back_to_sound_then_video() -> None:
    s = timing.watch_first({"sound": 2.0, "video": 2.003}, "MOCK")
    assert s.by == "sound" and s.fallback and s.event is not None and s.event.time_s == 2.0
    v = timing.watch_first({"video": 3.0}, "MOCK")
    assert v.by == "video" and v.event is not None and v.event.agreed == ()
    none = timing.watch_first({}, "MOCK")
    assert none.event is None and none.by is None


def test_unknown_sources_are_refused_and_the_tolerance_is_one_sample() -> None:
    with pytest.raises(ValueError):
        timing.watch_first({"radar": 1.0}, "MOCK")
    assert timing.TOL_S == pytest.approx(0.01) and timing.ORDER[0] == "watch"


def test_the_summary_counts() -> None:
    ts = [timing.watch_first(x, "MOCK") for x in ({"watch": 1, "sound": 1.001}, {"sound": 2, "video": 2.0},
                                                  {"watch": 3, "video": 3.05}, {})]
    s = timing.summary(ts)
    assert s["by"] == {"watch": 2, "sound": 1, "video": 0} and s["untimed"] == 1 and s["fallback"] == 1
    assert s["checked"] == 3 and s["all_agree"] == 2 and s["disagree"]["video"] == 1


def test_the_badminton_mock_is_watch_first() -> None:
    from packdemo import analysis, cli, mock, packs, session
    p = packs.pack(packs.BADMINTON)
    rep = analysis.analyse(session.check(mock.badminton(cli.DEFAULT_SEED), p), p)
    tm = rep["timing"]
    assert tm["by"]["watch"] == 45 and tm["by"]["sound"] == 3 and tm["disagree"]["video"] == 4
    assert tm["roll_rate_peak_time"]["n"] == 45  # only watch-timed strikes count
