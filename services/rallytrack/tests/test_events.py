"""Sound, the clock and who hit (SPEC 4.4). Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from rallytrack import events as evm


def _clock(d_clip: float = 0.0, c: float = 343.0) -> evm.Clock:
    return evm.Clock(d_clip, 0.003, 1.0 / c, np.diag([0.001 ** 2, 0.001 ** 2, (0.015 / c) ** 2]), 0, "test")


def test_an_event_34_3_m_away_is_heard_100_ms_later_at_343_m_per_s():
    assert evm.speed_of_sound(20.0) == pytest.approx(343.2, abs=0.1)
    pic = [{"t_vid": 1.0, "row": 0.0, "dist": 34.3, "pic_sd": 0.001}]
    clock = _clock(c=343.0)
    got = evm.match_onsets(np.array([1.0 + 0.100, 1.050]), np.array([0.0005, 0.0005]), pic, clock)
    assert got == {0: 0}


def test_the_histogram_finds_a_planted_offset():
    rng = np.random.default_rng(8)
    arrivals = np.sort(rng.uniform(0, 30, 25))
    onsets = np.r_[arrivals + 0.021 + rng.normal(0, 0.0007, 25), rng.uniform(0, 30, 15)]
    d = evm.coarse_offset(np.sort(onsets), arrivals)
    assert d == pytest.approx(0.021, abs=0.002)


def test_a_false_onset_is_rejected_and_an_unneeded_one_matches_nothing():
    pic = [{"t_vid": 2.0, "row": 0.5, "dist": 10.0, "pic_sd": 0.0012},
           {"t_vid": 5.0, "row": 0.5, "dist": 10.0, "pic_sd": 0.0012}]
    clock = _clock()
    arr = [p["t_vid"] + clock.t_ro * p["row"] + p["dist"] * clock.invc for p in pic]
    onsets = np.array([arr[0] + 0.0004, arr[1] + 0.040, 8.0])  # event 1's onset is 40 ms off; 8.0 is a clap
    got = evm.match_onsets(onsets, np.full(3, 0.0005), pic, clock)
    assert got == {0: 0}


def test_an_onset_the_chain_does_not_need_makes_no_bounce(analysed):
    rows = {name: [(r["rally_id"], r["shot_in_rally"], r["bounce_method"] is not None)
                   for r in s["rows"]] for name, s in analysed["settings"].items()}
    assert rows["all on"] == rows["both off"]


def _hits(ts, ends, rally=0):
    return [{"t": t, "t_sd": 0.004, "end": e, "rally": rally} for t, e in zip(ts, ends)]


def test_wearer_other_unknown_and_a_clash_of_ends():
    w = evm.WatchInfo(np.array([1.000, 3.045, 9.010]), np.full(3, 0.002), 0.001, (0.5, 10.0))
    hs = _hits([1.005, 2.0, 3.0, 12.0], ["near", "far", "near", "far"])
    evm.who_hit(hs, w, True)
    assert [h["hitter"] for h in hs] == ["wearer", "other", "unknown", "unknown"]
    assert "30 to 60 ms" in hs[2]["hitter_why"] and "window" in hs[3]["hitter_why"]
    clash = _hits([1.0, 3.0, 5.0], ["near", "far", "near"], rally=1)
    w2 = evm.WatchInfo(np.array([1.0, 3.0, 5.0]), np.full(3, 0.002), 0.001, (0.5, 10.0))
    evm.who_hit(clash, w2, True)
    assert [h["hitter"] for h in clash] == ["wearer", "unknown", "wearer"]
    assert "hitter_clash" in clash[1]["flags"]
    off = _hits([1.0], ["near"])
    evm.who_hit(off, w, False)
    assert off[0]["hitter"] == "unknown" and off[0]["hitter_why"] == "watch switched off"


def test_the_clock_fit_gives_back_planted_numbers_from_12_dual_events():
    rng = np.random.default_rng(12)
    d_clip, t_ro, invc = 0.0315, 0.0029, 1.0 / 340.0
    prior = evm.clock_prior(1.0 / 240.0, 20.0)
    duals = []
    for _ in range(12):
        t, row, dist = rng.uniform(0, 30), rng.uniform(0.1, 0.9), rng.uniform(2, 28)
        duals.append({"obs": t + d_clip + t_ro * row + dist * invc + rng.normal(0, 0.0002), "t_vid": t, "row": row,
                      "dist": dist, "sd": 0.0002})
    c = evm.fit_clock(prior, duals)
    assert c.fitted == "all three" and c.n_dual == 12
    assert c.d_clip == pytest.approx(d_clip, abs=0.0005)
    assert c.t_ro == pytest.approx(t_ro, abs=0.0005)
    assert c.invc == pytest.approx(invc, rel=0.03)


def test_switches_off_read_nothing(analysed):
    off = analysed["settings"]["both off"]
    assert off["diag"]["n_dual"] == 0 and off["diag"]["d_coarse"] is None
    assert off["diag"]["watch_reason"] == "watch switched off"
    for r in off["rows"]:
        assert not r["sound_used"] and not r["watch_used"]
        assert r["hitter"] == "unknown"
    assert off["clock"]["d_clip"] == 0.0
    on = analysed["settings"]["all on"]
    assert on["diag"]["n_dual"] > 0
