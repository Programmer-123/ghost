"""Continuous drives heard from behind: the front wall is louder than the racket (5 Dec 2026 pilot). MOCK onsets."""

from __future__ import annotations

from acoustic.events import hits_from_events, label_events
from acoustic.onsets import Onset


def _o(t: float, score: float, level: float) -> Onset:
    return Onset(t=t, unc_s=0.0001, score_db=score, level_db=level, rise_ms=0.5)


# A rally like B03 from 18 s: a quiet racket sound, then the louder front wall 0.24 to 0.27 s later.
RALLY = [_o(18.083, 11.0, 10.6), _o(18.321, 19.5, 24.0), _o(20.430, 10.5, 12.5), _o(20.678, 19.1, 23.9),
         _o(21.659, 12.5, 13.0), _o(21.918, 19.6, 22.0)]


def test_continuous_drives_take_the_quiet_sound_as_the_racket():
    events = label_events(RALLY, feed="none", flight_window_s=(0.07, 0.34))
    hits = hits_from_events(events)
    assert [round(h.racket.t, 3) for h in hits] == [18.083, 20.430, 21.659]
    assert [round(h.wall.t, 3) for h in hits] == [18.321, 20.678, 21.918]
    assert all("the louder one is the wall" in h.racket.basis for h in hits)


def test_tap_and_drop_sessions_are_left_alone():
    # There, the quiet sound before an unpaired drive is usually its feed's bounce.
    for feed in ("tap", "drop", None):
        events = label_events(RALLY, feed=feed, flight_window_s=(0.07, 0.34))
        assert not any(e.label == "racket" and e.t in (18.083, 20.430, 21.659) for e in events), feed


def test_a_racket_with_its_own_wall_sound_is_left_alone():
    onsets = [_o(5.00, 10.0, 10.0), _o(5.20, 20.0, 22.0), _o(5.45, 18.0, 20.0)]
    hits = hits_from_events(label_events(onsets, feed="none", flight_window_s=(0.07, 0.30)))
    assert [round(h.racket.t, 2) for h in hits] == [5.20]
    assert round(hits[0].wall.t, 2) == 5.45


def test_too_quiet_or_too_early_is_not_a_racket():
    too_quiet = [_o(5.00, 9.0, -1.0), _o(5.25, 20.0, 24.0)]  # 25 dB quieter: noise, not the racket
    too_early = [_o(5.00, 10.0, 12.0), _o(5.50, 20.0, 24.0)]  # outside the flight window
    for onsets in (too_quiet, too_early):
        hits = hits_from_events(label_events(onsets, feed="none", flight_window_s=(0.07, 0.34)))
        assert [round(h.racket.t, 2) for h in hits] == [round(onsets[1].t, 2)]
        assert hits[0].wall is None


def test_the_watch_decides_when_there_is_one():
    events = label_events(RALLY, watch_impacts=[18.321, 20.678, 21.918], feed="none", flight_window_s=(0.07, 0.34))
    assert [round(e.t, 3) for e in events if e.label == "racket"] == [18.321, 20.678, 21.918]
