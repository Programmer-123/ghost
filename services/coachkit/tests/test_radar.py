"""The ball's echo, its flight, the simulated samples and the speed reader. Owner: aryan."""

from __future__ import annotations

import math

import numpy as np
import pytest

from coachkit import core, mie, parts, scene, speed, visible

TENNIS, GOLF = parts.BALLS["tennis"], parts.BALLS["golf"]


def _shot(place, rcs=-31.0, world=scene.VERDICT, radar=parts.OPS243A, stand=parts.TENNIS_STAND, ball=TENNIS, **kw):
    s = scene.shoot(radar, stand, ball, world, core.rng_for("test", *place), rcs, **kw)
    return s, speed.read(s.iq, radar, ball, stand, reach_m=world.net_m)


def test_a_metal_like_ball_returns_its_own_shadow_when_it_is_big():
    """A strongly reflecting sphere many wavelengths across returns nearly pi r squared (the textbook limit)."""
    got = mie.rcs([0.05], [complex(1.0, -1e3)], 24.161e9) / (math.pi * 0.05 ** 2)
    assert 0.85 < got < 1.0  # a skin that is not quite perfect keeps a few per cent


def test_a_tiny_ball_follows_rayleigh():
    """Far below a wavelength the echo grows with the sixth power of the size."""
    a, b = (mie.rcs([r], [complex(3.0, 0.0)], 1e9) for r in (0.002, 0.004))
    assert b / a == pytest.approx(64.0, rel=0.02)
    k = 2 * math.pi * 1e9 / core.C0
    assert a == pytest.approx(4 * math.pi * k ** 4 * 0.002 ** 6 * (2.0 / 5.0) ** 2, rel=0.02)


def test_a_layer_of_the_same_stuff_changes_nothing():
    eps = complex(2.4, -0.05)
    assert mie.rcs([0.03, 0.033], [eps, eps], 24.161e9) == pytest.approx(mie.rcs([0.033], [eps], 24.161e9), rel=1e-6)


def test_a_tennis_ball_is_much_dimmer_than_a_golf_ball_at_24_ghz_and_less_so_at_10():
    t, g = mie.spread("tennis", 24.161e9)[1], mie.spread("golf", 24.161e9)[1]
    assert -40.0 < t < -30.0 and g - t > 8.0
    assert mie.spread("tennis", 10.587e9)[1] - t > 8.0


def test_the_uk_band():
    assert parts.uk_ok(24.161e9) and parts.uk_ok(10.587e9)
    assert not parts.uk_ok(24.125e9) and not parts.uk_ok(10.525e9)


def test_the_two_claims_for_one_board_differ_by_what_the_doc_says():
    assert parts.LINK_CAR - parts.LINK_PERSON == pytest.approx(14.0, abs=0.3)
    text = visible.text()
    assert "PREDICTED" in text and "MEASURED" not in text


def test_reads_a_clear_tennis_ball_to_three_percent():
    good = 0
    for i in range(12):
        s, r = _shot((1, i))
        good += r.speed is not None and abs(r.speed / s.speed - 1) <= 0.03
    assert good >= 11


def test_a_ball_going_away_slows_and_the_reader_gives_the_speed_at_the_strings():
    s, r = _shot((2, 0), speed=33.0)
    assert r.speed is not None and abs(r.speed / 33.0 - 1) < 0.03
    assert r.raw_peak is not None
    assert r.sd is not None and 0.0 < r.sd < 0.02 * 33.0 + 0.2


@pytest.mark.parametrize("i", range(6))
def test_a_practice_swing_is_never_given_a_speed(i):
    _, r = _shot((3, i), hit=False)
    assert r.speed is None and r.why


def test_an_empty_court_and_a_dead_radar_give_no_speed():
    rng = core.rng_for("test", 4)
    noise = np.round(1.5 * (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)))
    r = speed.read(noise, parts.OPS243A, TENNIS, parts.TENNIS_STAND)
    assert r.speed is None and r.why
    with pytest.raises(core.KitError, match="empty"):  # a fault to put right, not a missed ball
        speed.read(np.zeros(4096, complex), parts.OPS243A, TENNIS, parts.TENNIS_STAND)


def test_a_ball_coming_at_the_radar_is_not_a_hit():
    s, r = _shot((5, 0))
    back = speed.read(np.conj(s.iq), parts.OPS243A, TENNIS, parts.TENNIS_STAND)
    assert r.speed is not None
    assert back.speed is None or abs(back.speed / s.speed - 1) > 0.03


def test_too_dim_a_ball_is_a_no_read_not_a_wrong_read():
    wrong = 0
    for i in range(10):
        s, r = _shot((6, i), rcs=-43.0)
        wrong += r.speed is not None and abs(r.speed / s.speed - 1) > 0.03
    assert wrong == 0


def test_golf_into_a_net():
    good = 0
    for i in range(8):
        s, r = _shot((7, i), rcs=-23.3, world=scene.GOLFBAY, radar=parts.OPS243A_GOLF, stand=parts.GOLF_STAND,
                     ball=GOLF)
        good += r.speed is not None and abs(r.speed / s.speed - 1) <= 0.03
    assert good >= 7


def test_the_seed_families_never_meet():
    got = {f: core.rng_for(f, 1, 2).integers(0, 2 ** 62) for f in ("dev", "test", "validate")}
    assert len(set(got.values())) == 3
    with pytest.raises(core.KitError):
        core.rng_for("real", 1)
