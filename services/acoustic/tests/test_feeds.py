"""Feeds: the sounds before a drive are never hits. The tap that feeds the ball is labelled "feed", and the fed ball's
front wall and floor sounds "wall" and "floor". MOCK audio only."""

from __future__ import annotations

import numpy as np
import pytest

from acoustic.events import FEED_MAX_TURN_DPS, feed_log, hits_from_events, label_events
from acoustic.onsets import onsets
from acoustic.run import analyse
from acoustic.synth import court_audio
from acoustic.tests.test_run import _write_wav

DRIVES = [3.0, 7.5, 12.0, 16.4, 21.0, 25.6, 30.1, 34.8]
FED = {0, 1, 3, 4, 6}  # drives 3, 6 and 8 have no feed: a feed is never assumed
RUN_UP = [(-1.90, 0.04), (-1.40, 0.08), (-0.55, 0.16)]  # (s before the drive, level): the tap, the fed ball's wall, its bounce


def session(extra: list[tuple[float, float]] = ()) -> tuple[object, list[float]]:
    times, levels, run_up = [], [], []
    for i, d in enumerate(DRIVES):
        if i in FED:
            for dt, lv in RUN_UP:
                times.append(d + dt)
                levels.append(lv)
                run_up.append(d + dt)
        times += [d, d + 0.12]
        levels += [0.4, 0.3]
    for t, lv in extra:
        times.append(t)
        levels.append(lv)
    order = np.argsort(times)
    return court_audio(list(np.array(times)[order]), list(np.array(levels)[order]), duration_s=37.0, seed=3), run_up


def near(events, t, tol=0.01):
    return min(events, key=lambda e: abs(e.t - t)) if events else None


def test_run_up_sounds_are_feeds_and_every_drive_stays_a_hit() -> None:
    audio, run_up = session()
    events = label_events(onsets(audio), audio=audio)
    hits = hits_from_events(events)
    assert [round(h.racket.t, 1) for h in hits] == [round(d, 1) for d in DRIVES]
    assert all(h.wall is not None for h in hits)
    for t, label in zip(run_up, ["feed", "wall", "floor"] * len(FED)):
        e = near(events, t)
        assert abs(e.t - t) < 0.01 and e.label == label and e.info["rule"] == "feed sequence", (t, e.label, e.basis)
    feeds = [r for r in feed_log(events) if r["label"] == "feed"]
    assert len(feeds) == len(FED)  # one tap per fed drive
    for r in feeds:
        assert r["part"] == "tap" and r["quieter_by_db"] >= 6.0 and 1.5 <= r["lead_s"] <= 2.5
        assert any(abs(r["drive_s"] - d) < 0.01 for d in DRIVES)


def test_a_feed_without_all_three_sounds_is_still_a_feed() -> None:
    """Two sounds before each drive (a toss and a bounce): no tapped feed to find, so both are feeds by their loudness."""
    times, levels = [], []
    for d in (3.0, 9.0):
        times += [d - 1.40, d - 0.55, d, d + 0.12]
        levels += [0.08, 0.16, 0.4, 0.3]
    audio = court_audio(times, levels, duration_s=11.0, seed=8)
    events = label_events(onsets(audio), audio=audio)
    assert [round(h.racket.t, 1) for h in hits_from_events(events)] == [3.0, 9.0]
    for t in (1.6, 2.45, 7.6, 8.45):
        e = near(events, t)
        assert e.label == "feed" and e.info["rule"] == "sound" and e.info["quieter_by_db"] >= 6.0, (t, e.label, e.basis)


def test_a_drive_with_a_louder_sound_after_it_is_kept_and_flagged() -> None:
    """A drive's own bounce or back-wall crash can be louder than the drive: flag, never drop."""
    audio = court_audio([5.0, 5.45], [0.3, 0.45], duration_s=7.0, seed=5)  # no wall sound, louder crash 0.45 s later
    events = label_events(onsets(audio), audio=audio)
    drive = near(events, 5.0)
    assert drive.label == "racket" and drive.info["possible_feed"] and drive.info["quieter_by_db"] < 6.0
    assert "possible feed" in drive.basis


def test_with_the_watch_the_arm_decides() -> None:
    audio, run_up = session(extra=[(DRIVES[2] - 0.5, 0.33)])  # a bounce nearly as loud as the drive
    def turn(t: float) -> float:  # the forearm swings only at the drives
        return 950.0 if min(abs(t - d) for d in DRIVES) < 0.05 else 60.0

    sound_only = label_events(onsets(audio), audio=audio)
    loud_bounce = near(sound_only, DRIVES[2] - 0.5)
    assert loud_bounce.label == "racket" and loud_bounce.info.get("possible_feed")
    with_watch = label_events(onsets(audio), audio=audio, watch_turn_dps=turn)
    loud_bounce = near(with_watch, DRIVES[2] - 0.5)
    assert loud_bounce.label == "feed" and loud_bounce.info["rule"] == "watch"
    assert loud_bounce.info["turn_dps"] < FEED_MAX_TURN_DPS
    assert len(hits_from_events(with_watch)) == len(DRIVES)
    # A quiet sound with the arm swinging is not a feed, whatever its level says.
    swinging = label_events(onsets(audio), audio=audio, watch_turn_dps=lambda t: 950.0)
    assert not any(e.label == "feed" for e in swinging)


def test_nothing_is_a_feed_without_a_drive_after_it() -> None:
    """A tap that was caught, or a session with no feeds at all: nothing is relabelled."""
    lone = court_audio([4.0], [0.05], duration_s=6.0, seed=6)
    assert not any(e.label == "feed" for e in label_events(onsets(lone), audio=lone, watch_turn_dps=lambda t: 50.0))
    plain = court_audio([d for d in DRIVES for d in (d, d + 0.12)], [0.4, 0.3] * len(DRIVES), duration_s=37.0, seed=7)
    events = label_events(onsets(plain), audio=plain)
    assert not any(e.label == "feed" for e in events) and len(hits_from_events(events)) == len(DRIVES)


def test_the_acoustic_report_lists_the_feeds(tmp_path) -> None:
    audio, _ = session()
    path = tmp_path / "fed.wav"
    _write_wav(path, audio.samples / np.abs(audio.samples).max() * 0.9, audio.rate)
    result = analyse(path)
    assert result["counts"]["feed"] == len(FED) and len(result["hits"]) == len(DRIVES)
    assert all(r["label"] == "feed" or r.get("possible_feed") or r.get("rule") == "feed sequence" for r in result["feeds"])
    assert sum(r.get("part") in ("wall", "floor") for r in result["feeds"]) == 2 * len(FED)


def test_with_the_watch_a_feed_needs_a_swing_after_it() -> None:
    """Taps followed only by more taps (the ball was caught): no feed, and no hit either, since the arm never swung."""
    audio = court_audio([3.0, 3.6], [0.08, 0.2], duration_s=6.0, seed=12)
    sound_only = [e for e in label_events(onsets(audio), audio=audio) if e.label in ("racket", "feed")]
    events = label_events(onsets(audio), audio=audio, watch_turn_dps=lambda t: 40.0)
    assert not any(e.label == "feed" for e in events)
    assert sound_only and not hits_from_events(events)  # racket-like sounds, but not drives
    flagged = [r for r in feed_log(events) if r.get("not_swinging")]
    assert len(flagged) == len(sound_only) == 2 and all(r["label"] == "unknown" for r in flagged)
    assert all(r["turn_dps"] == 40.0 for r in flagged)
