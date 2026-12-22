"""The draw is what plan.py promises, and the watcher follows its own table. No real data here."""

from collections import Counter

import numpy as np

from buzz import sim, watcher
from buzz.plan import ARMS, COUNTS, EARLY, GROUP, MAX_DELAY_MS, SplitMix64, draws


def test_splitmix_gives_the_published_numbers():
    rng = SplitMix64(1234567)  # the reference values quoted with Vigna's splitmix64.c
    assert [rng.next() for _ in range(3)] == [6457827717110365317, 3203168211198807973, 9817491932198370423]


def test_every_ten_swings_hold_four_early_four_silent_two_late():
    d = draws(2026, 400)
    for g in range(40):
        ten = [x for x in d if x.group == g]
        assert Counter(x.arm for x in ten) == dict(zip(ARMS, COUNTS)) and len(ten) == GROUP
    assert draws(2026, 57) == d[:57] and draws(2027, 57) != d[:57]
    delays = [x.delay_ms for x in d]
    assert min(delays) >= 0 and max(delays) <= MAX_DELAY_MS and 130 < np.mean(delays) < 170
    first = Counter(draws(s, 1)[0].arm for s in range(2000))  # no place in the ten favours an arm
    assert abs(first[EARLY] / 2000 - 0.4) < 0.04


def _stream(contacts, still_hand=False):
    t = np.arange(int((contacts[-1] + 3) * 100)) / 100.0
    s = np.array([sim._wrist(min((ti - c for c in contacts), key=abs), 1.0) for ti in t])
    return t, s


def test_it_learns_from_eight_hits_then_sees_each_swing_once_and_in_order():
    contacts = [3.0 + 4.0 * k for k in range(12)]
    events, pose = watcher.run(*_stream(contacts))
    kinds = [e.kind for e in events]
    assert kinds[:9] == [watcher.LEARN_HIT] * 8 + [watcher.LEARNED]
    assert kinds[9:] == [watcher.READY, watcher.SWING, watcher.CONTACT] * 4
    assert np.linalg.norm(np.array(pose) - sim.POSE) < 0.05
    for c, (r, s, k) in zip(contacts[8:], zip(*[iter(events[9:])] * 3)):
        assert abs(k.t - c) < 0.02 and 0.6 < c - r.t < 1.1 and 0.1 < c - s.t < 0.25


def test_a_racket_held_back_without_a_hit_closes_as_no_contact():
    t = np.arange(800) / 100.0
    s = np.where((t > 1)[:, None], sim.POSE, sim.OTHER)
    events, _ = watcher.run(t, s, pose=tuple(sim.POSE))
    assert [e.kind for e in events] == [watcher.READY, watcher.NO_CONTACT]  # and no second ready while it stays back


def test_a_player_who_never_repeats_a_position_is_never_buzzed():
    rng = np.random.default_rng(0)
    contacts = [3.0 + 4.0 * k for k in range(14)]
    t, s = _stream(contacts)
    for c in contacts:  # a different wrist before every hit
        v = rng.standard_normal(3)
        s[(t > c - 1.2) & (t < c - 0.38)] = v / np.linalg.norm(v)
    events, pose = watcher.run(t, s)
    assert pose is None and {e.kind for e in events} == {watcher.LEARN_HIT}
