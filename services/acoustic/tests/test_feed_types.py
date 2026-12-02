"""The feed type from session.yaml (tap, drop or none) and what it changes (audit C1). MOCK audio only."""

from __future__ import annotations

import json

import numpy as np
import pytest

from acoustic.events import FEED_TYPES, feed_log, hits_from_events, label_events
from acoustic.geometry import feed_type, geometry_from_dict
from acoustic.onsets import onsets
from acoustic.run import analyse, format_table, main
from acoustic.synth import court_audio
from acoustic.tests.test_run import _write_wav

SESSION = {
    "session": "2026-12-03-pilot",
    "phone": {"from_front_wall_m": 9.5, "from_forehand_wall_m": 3.2, "height_m": 1.3},
    "hitting_spot": {"from_front_wall_m": 5.0, "from_forehand_wall_m": 1.0},
}


def audio_of(sounds: list[tuple[float, float]], duration_s: float, seed: int):
    sounds = sorted(sounds)
    return court_audio([t for t, _ in sounds], [lv for _, lv in sounds], duration_s=duration_s, seed=seed)


def near(events, t):
    return min(events, key=lambda e: abs(e.t - t))


def labelled(audio, **kw):
    return label_events(onsets(audio), audio=audio, **kw)


# --- session.yaml ---------------------------------------------------------------------------


def test_the_feed_type_comes_from_session_yaml():
    assert FEED_TYPES == ("tap", "drop", "none")
    assert feed_type(None) is None and feed_type(SESSION) is None  # nobody said: never assumed
    geo = geometry_from_dict(SESSION | {"feed": "Tap", "feeds": {"B03": "none", "IMG_7001.MOV": "drop"}})
    assert feed_type(geo) == "tap"
    assert feed_type(geo, "data/raw/IMG_9999.mov") == "tap"
    assert feed_type(geo, "data/raw/img_7001.mov") == "drop"  # the clip's own name, any case
    assert feed_type(geo, "IMG_7001") == "drop"
    assert feed_type(geo, "GC_20261203T101500Z_B03.mov") == "none"  # GhostCapture names clips GC_<time>_<block>
    assert feed_type(geo, "GC_20261203T101500Z_B13.mov") == "tap"


@pytest.mark.parametrize("bad", [{"feed": "taps"}, {"feed": "tap", "feeds": {"B02": "dropped"}}, {"feeds": ["tap"]}])
def test_a_bad_feed_fails_when_session_yaml_is_read(bad):
    with pytest.raises(ValueError, match="session.yaml: feed"):
        geometry_from_dict(SESSION | bad)


def test_label_events_refuses_an_unknown_feed():
    audio = audio_of([(1.0, 0.4)], 2.0, seed=1)
    with pytest.raises(ValueError, match="feed must be one of tap, drop, none"):
        labelled(audio, feed="serve")


# --- no feed: continuous drives and shadow swings ------------------------------------------------


def rally():
    """Drives every 2 s off the wall, no feeds. The third is soft and its wall sound too faint to find."""
    drives = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    sounds = []
    for i, d in enumerate(drives):
        sounds += [(d, 0.08)] if i == 2 else [(d, 0.4), (d + 0.12, 0.3)]
    return audio_of(sounds, 14.0, seed=31), drives


def test_with_no_feed_no_drive_is_lost():
    audio, drives = rally()
    events = labelled(audio, feed="none")
    assert not any(e.label == "feed" for e in events)
    assert [round(h.racket.t, 1) for h in hits_from_events(events)] == drives
    # Without the setting, the soft drive 2 s before a louder one looks like a feed. That is why it is written down.
    assert near(labelled(audio), 6.0).label == "feed"


def test_a_shadow_session_gives_no_feeds():
    """No ball: claps to sync, then footsteps and scuffs. The swings themselves come from the watch."""
    claps = [1.0 + 0.5 * i for i in range(5)] + [40.0 + 0.5 * i for i in range(5)]
    swings = [6.0 + 3.0 * i for i in range(10)]
    scuffs = [s + 0.3 for s in swings]  # the front foot lands just after each swing
    audio = audio_of([(t, 0.5) for t in claps] + [(t, 0.04) for t in scuffs], 44.0, seed=35)

    def turn(t: float) -> float:
        return 900.0 if min(abs(t - s) for s in swings) < 0.05 else 40.0

    for feed in ("none", None, "tap"):
        events = labelled(audio, feed=feed)
        assert not any(e.label == "feed" for e in events)
        assert sum(e.label == "clap" for e in events) == len(claps)
        with_watch = labelled(audio, feed=feed, watch_turn_dps=turn)
        assert not any(e.label == "feed" for e in with_watch)
        assert not hits_from_events(with_watch)  # a scuff with the arm still is not a drive, even with feed none
        assert sum(bool(r.get("not_swinging")) for r in feed_log(with_watch)) == len(scuffs)


# --- the bounce just before contact ----------------------------------------------------------------


def test_the_bounce_before_contact_is_never_the_racket_sound():
    """Bounce 0.15 s before the drive: left alone, the bounce takes the drive as its wall sound."""
    sounds = [(2.85, 0.06), (3.0, 0.4), (3.12, 0.3), (8.0, 0.4), (8.12, 0.3)]
    audio = audio_of(sounds, 10.0, seed=32)
    for feed, label in (("tap", "feed"), ("drop", "feed"), (None, "floor"), ("none", "floor")):
        events = labelled(audio, feed=feed)
        hits = hits_from_events(events)
        assert [round(h.racket.t, 2) for h in hits] == [3.0, 8.0], feed
        assert all(h.wall is not None and abs(h.gap_s - 0.12) < 0.002 for h in hits), feed
        b = near(events, 2.85)
        assert b.label == label and b.info["rule"] == "bounce before contact", feed
        assert any(r["t_s"] == round(b.t, 5) for r in feed_log(events))  # logged with its numbers


LEADS = [0.12, 0.20, 0.35, 0.60]


def drop_session(bounce_levels: list[float], seed: int = 21):
    """One drive every 6 s, its dropped ball bouncing 0.12 to 0.6 s before contact."""
    drives = [3.0 + 6.0 * i for i in range(len(LEADS))]
    sounds = []
    for d, lead, lv in zip(drives, LEADS, bounce_levels):
        sounds += [(d - lead, lv), (d, 0.4), (d + 0.12, 0.3)]
    return audio_of(sounds, 6.0 * len(LEADS) + 1.0, seed=seed), drives


def check_drops(events, drives, rule=None):
    hits = hits_from_events(events)
    assert [round(h.racket.t, 2) for h in hits] == drives
    assert all(h.wall is not None and abs(h.gap_s - 0.12) < 0.002 for h in hits)
    for d, lead in zip(drives, LEADS):
        b = near(events, d - lead)
        assert b.label not in ("racket", "wall"), (lead, b.label, b.basis)
        if rule is not None:
            assert b.label == "feed" and b.info["rule"] in rule, (lead, b.label, b.basis)


def test_a_drop_bounce_is_never_a_racket_or_wall_sound():
    audio, drives = drop_session([0.10] * 4)  # 12 dB quieter than the drive
    check_drops(labelled(audio, feed="drop"), drives, rule=("bounce before contact", "sound"))


def test_a_loud_drop_bounce_well_before_contact_is_a_feed():
    """Within 3 dB of the drive, 0.35 and 0.6 s before it: the drop's bounce, in a drop session only."""
    audio, drives = drop_session([0.10, 0.10, 0.38, 0.38])
    events = labelled(audio, feed="drop")
    check_drops(events, drives, rule=("bounce before contact", "sound", "drop bounce"))
    assert near(events, drives[3] - 0.60).info["rule"] == "drop bounce"
    unsaid = near(labelled(audio), drives[3] - 0.60)  # with no feed given it stays a hit, flagged for a person or the watch
    assert unsaid.label == "racket" and unsaid.info["possible_feed"] and unsaid.info["bounce"]
    loud = near(labelled(audio, feed="tap"), drives[3] - 0.60)  # in a tap session nothing fed it, so it is not a hit
    assert loud.label == "unknown" and loud.info["not_fed"] and loud.info["bounce"]


def test_with_the_watch_a_drop_bounce_is_never_a_hit():
    """A bounce as loud as the drive and under 0.25 s before it pairs like a racket and wall sound.
    The sound can't tell them apart; the watch can: only a sound at a watch impact is a racket hit."""
    audio, drives = drop_session([0.38] * 4)
    sound_only = labelled(audio, feed="drop")
    assert near(sound_only, drives[0] - 0.12).label == "racket"  # the limit of sound alone
    check_drops(labelled(audio, feed="drop", watch_impacts=drives), drives)


def fed_pair_session():
    """A toss and a tap 150 ms apart, 1.2 s before each drive: they pair like a racket and its wall sound."""
    drives = [3.0, 9.0, 15.0]
    sounds = []
    for d in drives:
        sounds += [(d - 1.35, 0.08), (d - 1.20, 0.10), (d, 0.4), (d + 0.12, 0.3)]
    return audio_of(sounds, 17.0, seed=41), drives


def test_two_feed_sounds_that_pair_like_a_hit_are_feeds():
    audio, drives = fed_pair_session()
    for feed in ("tap", "drop"):
        events = labelled(audio, feed=feed)
        assert [round(h.racket.t, 2) for h in hits_from_events(events)] == drives, feed
        for d in drives:
            for t in (d - 1.35, d - 1.20):
                e = near(events, t)
                assert e.label == "feed" and e.info["pair"] and e.info["rule"] == "sound", (feed, t, e.basis)
    # Only a fed session reads a pair this way: with feed none, or not given, they stay a hit with its wall.
    for feed in ("none", None):
        hits = hits_from_events(labelled(audio, feed=feed))
        assert len(hits) == 2 * len(drives), feed


def test_with_the_watch_the_arm_splits_a_feed_pair():
    """The drive after the pair is only 4 dB louder, too little for the sound; the arm swings only at the drive."""
    sounds = [(1.65, 0.34), (1.80, 0.36), (3.0, 0.4), (3.12, 0.3), (8.0, 0.4), (8.12, 0.3)]
    audio = audio_of(sounds, 10.0, seed=42)

    def turn(t: float) -> float:
        return 900.0 if min(abs(t - d) for d in (3.0, 8.0)) < 0.05 else 80.0

    assert len(hits_from_events(labelled(audio, feed="tap"))) == 3  # sound alone keeps the pair as a hit
    events = labelled(audio, feed="tap", watch_turn_dps=turn)
    assert [round(h.racket.t, 1) for h in hits_from_events(events)] == [3.0, 8.0]
    assert all(near(events, t).label == "feed" and near(events, t).info["rule"] == "watch" for t in (1.65, 1.80))
    # A real drive and its wall sound with the arm swinging are never split, whatever follows.
    swinging = labelled(audio, feed="tap", watch_turn_dps=lambda t: 900.0)
    assert not any(e.label == "feed" for e in swinging)


# --- soft drives -------------------------------------------------------------------------------------

RUN_UP = [(-1.90, 0.04), (-1.40, 0.08), (-0.55, 0.16)]  # a tapped feed: the tap, the fed ball on the front wall, its bounce


def fed_drives(drives: list[float], seed: int, extra: list[tuple[float, float]] = ()):
    sounds = [s for d in drives for s in [(d + dt, lv) for dt, lv in RUN_UP] + [(d, 0.4), (d + 0.12, 0.3)]]
    return audio_of(sounds + list(extra), drives[-1] + 2.0, seed=seed)


def test_a_tapped_feed_is_the_tap_a_wall_sound_and_a_bounce():
    """aryan's marks on IMG_5341: before each drive, the tap that feeds the ball, the ball on the front wall, its bounce."""
    drives = [3.0, 9.0, 15.0]
    audio = fed_drives(drives, seed=43)
    for feed in ("tap", None):
        events = labelled(audio, feed=feed)
        assert [round(h.racket.t, 2) for h in hits_from_events(events)] == drives, feed
        for d in drives:
            parts = [near(events, d + dt) for dt, _ in RUN_UP]
            assert [(e.label, e.info.get("part")) for e in parts] == [("feed", "tap"), ("wall", "wall"), ("floor", "floor")]
            assert all(e.info["drive_s"] == pytest.approx(d, abs=0.001) and e.partner is None for e in parts)
        assert sum(r.get("rule") == "feed sequence" for r in feed_log(events)) == 3 * len(drives)  # logged, with numbers
    for feed in ("drop", "none"):  # no taps in these sessions: nothing is read as a tapped feed
        assert not any(e.info.get("rule") == "feed sequence" for e in labelled(audio, feed=feed)), feed


def test_soft_drives_in_a_tap_session_are_never_feeds():
    """The feed sounds the same before a soft drive as before a hard one: only the drive and its wall sound are quieter."""
    drives = [3.0, 10.0, 17.0, 24.0]
    soft = {1: (0.12, 0.05), 2: (0.10, None)}  # (drive level, wall level): faint wall, and no wall at all
    sounds = []
    for i, d in enumerate(drives):
        level, wall = soft.get(i, (0.4, 0.3))
        sounds += [(d + dt, lv) for dt, lv in RUN_UP] + [(d, level)]
        sounds += [] if wall is None else [(d + 0.12, wall)]
    audio = audio_of(sounds, 27.0, seed=33)
    for feed in ("tap", None):
        events = labelled(audio, feed=feed)
        for d in drives:
            e = near(events, d)
            assert e.label == "racket" and not e.info.get("possible_feed"), (feed, d, e.basis)
        assert not any(e.label == "feed" and min(abs(e.t - d) for d in drives) < 0.03 for e in events)
    tapped = labelled(audio, feed="tap")
    assert [round(h.racket.t, 2) for h in hits_from_events(tapped)] == drives
    for d in (drives[0], drives[2], drives[3]):  # before the soft drive at 10 s the bounce is louder than the drive
        assert [near(tapped, d + dt).label for dt, _ in RUN_UP] == ["feed", "wall", "floor"], d


def test_a_soft_drive_whose_feed_is_too_faint_to_hear_needs_the_watch():
    """The limit of the sound alone: no tap heard, a bounce too faint to count and no wall sound after the drive.
    In a tap session that reads as a sound nothing fed, so it is not a hit; the watch (the arm swings) keeps it."""
    sounds = [(3.0 + dt, lv) for dt, lv in RUN_UP] + [(3.0, 0.4), (3.12, 0.3)]
    sounds += [(10.0 + dt, 0.25 * lv) for dt, lv in RUN_UP] + [(10.0, 0.10)]
    audio = audio_of(sounds, 12.0, seed=45)
    e = near(labelled(audio, feed="tap"), 10.0)
    assert e.label == "unknown" and e.info["not_fed"] and e.info["missing"] == "bounce"

    def turn(t: float) -> float:
        return 900.0 if min(abs(t - d) for d in (3.0, 10.0)) < 0.05 else 40.0

    events = labelled(audio, feed="tap", watch_turn_dps=turn)
    assert [round(h.racket.t, 2) for h in hits_from_events(events)] == [3.0, 10.0]


def test_with_the_watch_a_soft_drive_is_never_a_feed():
    """A soft drive 1.5 s before a hard one. The arm swings through both (500 deg/s, over the 360 line)."""
    audio = audio_of([(4.0, 0.10), (5.5, 0.4), (5.62, 0.3)], 8.0, seed=34)

    def turn(t: float) -> float:
        return 500.0 if min(abs(t - d) for d in (4.0, 5.5)) < 0.05 else 60.0

    assert near(labelled(audio, feed="tap"), 4.0).label == "feed"  # the sound alone can't tell
    for feed in ("tap", None, "drop"):
        events = labelled(audio, feed=feed, watch_turn_dps=turn)
        assert near(events, 4.0).label == "racket" and len(hits_from_events(events)) == 2, feed


# --- sounds nothing fed -----------------------------------------------------------------------------


def test_only_a_fed_session_rejects_a_sound_nothing_fed():
    audio = audio_of([(4.0, 0.3)], 6.0, seed=36)  # a racket-like sound, no wall sound, nothing before it
    for feed, rejected in (("tap", True), ("drop", True), (None, False), ("none", False)):
        e = near(labelled(audio, feed=feed), 4.0)
        assert (e.label, bool(e.info.get("not_fed"))) == (("unknown", True) if rejected else ("racket", False)), feed
    # The watch decides instead: the arm swung, so it is a hit.
    e = near(labelled(audio, feed="tap", watch_turn_dps=lambda t: 900.0), 4.0)
    assert e.label == "racket" and not e.info.get("not_fed")


def test_a_pickup_and_a_clap_are_not_hits():
    """aryan's marks on IMG_5341: between drives the ball is flicked off a wall to pick it up, as sharp as a drive but
    with no wall sound after it and no feed before it. The ball dropped 1.5 s before the clap that starts the clip
    reads as a feed, but no bounce came between them: the clap is not a hit, and the dropped ball is not a feed."""
    drives = [3.0, 12.0]
    audio = fed_drives(drives, seed=44, extra=[(5.5, 0.3), (7.0, 0.04), (8.5, 0.35)])
    events = labelled(audio, feed="tap")
    assert [round(h.racket.t, 2) for h in hits_from_events(events)] == drives
    pickup, dropped, clap = (near(events, t) for t in (5.5, 7.0, 8.5))
    assert pickup.label == "unknown" and pickup.info["not_fed"] and pickup.info["missing"] == "feed"
    assert clap.label == "unknown" and clap.info["not_fed"] and clap.info["missing"] == "bounce"
    assert dropped.label == "unknown" and dropped.info["orphan"]
    logged = {r["t_s"] for r in feed_log(events)}
    assert all(round(e.t, 5) in logged for e in (pickup, dropped, clap))  # listed, with the numbers behind them
    assert [near(labelled(audio), t).label for t in (5.5, 8.5)] == ["racket", "racket"]  # feed not given: kept


def test_a_drive_with_its_wall_sound_needs_no_feed():
    """Driving the ball back off the front wall again and again: only the first drive of a run was fed."""
    audio, drives = rally()
    hits = [round(h.racket.t, 1) for h in hits_from_events(labelled(audio, feed="tap"))]
    assert hits == [d for i, d in enumerate(drives) if i != 2]  # the soft one, no wall sound, reads as a feed


# --- acoustic.run -----------------------------------------------------------------------------------


def test_run_takes_the_feed_from_the_option_or_session_yaml(tmp_path):
    audio, drives = rally()
    wav = tmp_path / "rally.wav"
    _write_wav(wav, audio.samples / np.abs(audio.samples).max() * 0.9, audio.rate)
    plain = analyse(wav)
    assert plain["feed_type"] is None and plain["counts"]["feed"] == 1
    none = analyse(wav, feed="none")
    assert none["feed_type"] == "none" and none["counts"]["feed"] == 0
    assert [h["t_racket_s"] for h in none["hits"]] == pytest.approx(drives, abs=0.01)
    assert all(h["clean"] and h["flags"] == [] for h in none["hits"])
    assert none["counts"]["clean_hits"] == len(drives)
    from_yaml = analyse(wav, geometry=geometry_from_dict(SESSION | {"feed": "tap", "feeds": {"rally": "none"}}))
    assert from_yaml["feed_type"] == "none"
    out = tmp_path / "out.json"
    assert main([str(wav), "--feed", "none", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["feed_type"] == "none"


def test_the_run_lists_a_sound_nothing_fed(tmp_path):
    drives = [2.0, 5.0, 8.0]  # with their wall sounds: confirmed
    audio = audio_of([(d, 0.4) for d in drives] + [(d + 0.12, 0.3) for d in drives] + [(11.0, 0.3)], 13.0, seed=37)
    wav = tmp_path / "lone.wav"
    _write_wav(wav, audio.samples / np.abs(audio.samples).max() * 0.9, audio.rate)
    unsaid = analyse(wav)  # feed not given: nothing is rejected
    assert [h["clean"] for h in unsaid["hits"]] == [True] * 4 and unsaid["counts"]["not_fed"] == 0
    result = analyse(wav, feed="tap")
    assert [h["t_racket_s"] for h in result["hits"]] == pytest.approx(drives, abs=0.01)
    assert result["counts"]["clean_hits"] == 3 and result["counts"]["not_fed"] == 1
    (row,) = [r for r in result["feeds"] if r.get("not_fed")]
    assert row["t_s"] == pytest.approx(11.0, abs=0.01) and row["label"] == "unknown" and row["missing"] == "feed"
    assert "left out as not fed (no wall sound, no feed or bounce before it): 1" in format_table(result)


def test_a_flagged_hit_says_why(tmp_path):
    audio, drives = drop_session([0.10, 0.10, 0.38, 0.38])  # two loud bounces: with no feed given, flagged hits
    wav = tmp_path / "drops.wav"
    _write_wav(wav, audio.samples / np.abs(audio.samples).max() * 0.9, audio.rate)
    result = analyse(wav)
    flagged = [h for h in result["hits"] if not h["clean"]]
    assert [h["t_racket_s"] for h in flagged] == pytest.approx([drives[2] - 0.35, drives[3] - 0.60], abs=0.01)
    assert all(h["flags"] == ["possible feed"] for h in flagged)
    assert result["counts"]["clean_hits"] == len(drives) and result["counts"]["possible_feeds"] == 2
