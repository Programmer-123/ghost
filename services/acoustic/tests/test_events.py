"""Labelling racket, wall and clap sounds on synthetic sessions (MOCK data)."""

from __future__ import annotations

import numpy as np

from acoustic.events import hits_from_events, label_events
from acoustic.onsets import onsets
from acoustic.synth import drive_session


def test_gap_pattern_finds_rackets_walls_and_claps():
    audio, truth = drive_session(n_hits=10, rate=48000, seed=4)
    events = label_events(onsets(audio), audio=audio)
    hits = hits_from_events(events)
    assert len(hits) == 10
    for h, tr, tw in zip(hits, truth["racket"], truth["wall"]):
        assert abs(h.racket.t - tr) < 0.0005
        assert h.wall is not None and abs(h.wall.t - tw) < 0.0005
    claps = [e.t for e in events if e.label == "clap"]
    assert len(claps) == 6
    assert np.allclose(claps, truth["clap"], atol=0.0005)


def test_watch_impacts_mark_the_racket_hits():
    audio, truth = drive_session(n_hits=6, rate=48000, seed=5, claps=0)
    watch = np.array(truth["racket"]) + 0.004  # watch times already on the phone clock
    events = label_events(onsets(audio), watch_impacts=watch)
    rackets = [e for e in events if e.label == "racket"]
    assert len(rackets) == 6
    assert all(e.basis.startswith("watch impact") for e in rackets)
    assert sum(e.label == "wall" for e in events) == 6


def test_racket_without_wall_is_kept_and_flagged():
    from acoustic.synth import court_audio

    audio = court_audio([1.0, 3.5], rate=48000, seed=2)
    hits = hits_from_events(label_events(onsets(audio), audio=audio))
    assert len(hits) == 2
    assert all(h.wall is None and "no wall sound found" in h.notes for h in hits)
