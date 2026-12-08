"""MOCK streams: seeded, the planted movements are there, SOFT differs only in its knocks. Owner: aryan."""

from __future__ import annotations

from collections import Counter

import numpy as np

from wristlive import worlds
from wristlive.tests.helpers import SMALL, small_stream


def test_same_seed_same_stream_and_counts_per_kind():
    a, b = worlds.simulate_stream(4105, SMALL), small_stream(4105)
    assert np.array_equal(a.acc_g, b.acc_g) and np.array_equal(a.gyro, b.gyro)
    assert Counter(e.kind for e in a.events) == {"hit": 40, "practice": 4, "walk": 4, "pickup": 4}
    assert Counter(e.block for e in a.hits) == {blk: 4 for blk in SMALL.blocks}
    assert not np.array_equal(a.acc_g, worlds.simulate_stream(4106, SMALL).acc_g)


def test_soft_world_changes_only_the_knocks():
    main, soft = small_stream(4100), small_stream(4100, soft=True)
    assert np.array_equal(main.gyro, soft.gyro)
    differ = np.flatnonzero(np.abs(main.acc_g - soft.acc_g).max(axis=1) > 1e-9)
    near = np.zeros(main.t.size, dtype=bool)
    for e in main.hits:
        near |= (main.t >= e.t_s - 0.02) & (main.t <= e.t_s + 1.0)
    assert differ.size > 0 and near[differ].all()
    assert all(2.5 <= e.truth["knock_g"] <= 5.0 for e in soft.hits)
    assert all(6.0 <= e.truth["knock_g"] <= 10.0 for e in main.hits)


def test_windows_are_wristnets_own_cut_and_targets_line_up():
    s = small_stream(4100)
    w = s.window(s.hits[0], s.hits[0].t_s)
    assert w.data.shape == (6, 71) and w.usable and w.label == "MOCK"
    y = worlds.planted_wall(s, 0.25, np.random.default_rng(0))
    assert y.shape == (40,) and np.isfinite(y).all()


def test_fingerprint_of_a_small_stream_pins_what_is_borrowed_from_wristnet():
    """Added after the review: worlds.py calls wristnet's private swing functions and reads its knock, so a change
    there would move every MOCK number silently. This hash (values rounded to 1e-6, so the last bit of a platform's
    maths library does not matter) was taken on 5dee452's streams; the knock read from wristnet gives the same."""
    import hashlib

    import wristnet.simulate as wsim

    assert (worlds.MAIN.knock_g, worlds.MAIN.knock_rise_s, worlds.MAIN.knock_decay_s) == \
        (wsim.NORMAL.knock_g, wsim.NORMAL.knock_rise_s, wsim.NORMAL.knock_decay_s) == ((6.0, 10.0), 0.015, 0.015)
    s = worlds.simulate_stream(4100, SMALL)
    h = hashlib.sha256()
    for a in (s.t, s.gyro, s.acc_g):
        h.update((np.round(np.asarray(a, float), 6) + 0.0).astype("<f8").tobytes())
    h.update(repr([(e.kind, round(e.t_s, 6)) for e in s.events]).encode())
    assert h.hexdigest() == "ec6a656a4beec996c1287f4401cc67ee9eff50129d66723714779cbd98395a50"
