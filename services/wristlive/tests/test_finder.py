"""The contact finder: per-sample equals batch, it finds MOCK hits and refuses the rest. Owner: aryan."""

from __future__ import annotations

import numpy as np

from wristlive import finder as fd
from wristlive import plan
from wristlive.tests.helpers import small_stream


def _fire_times(s, fires):
    return np.array([np.interp(f.contact_ms / 10.0, np.arange(s.t.size), s.t) for f in fires])


def test_per_sample_finder_equals_the_batch_finder():
    s = small_stream(4102)
    n = 4000  # the first 40 s: a few hits and non-hits
    batch = fd.find(s.gyro[:n], s.acc_g[:n])
    live = fd.Streaming()
    streamed = [f for f in (live.push(s.gyro[i], s.acc_g[i]) for i in range(n)) if f is not None]
    assert batch and [(f.j, f.shift_ms) for f in streamed] == [(f.j, f.shift_ms) for f in batch]


def test_finds_mock_hits_within_10_ms_and_refuses_planted_non_hits_l2_small():
    s = small_stream(4103)
    fires = fd.find(s.gyro, s.acc_g)
    m = fd.match(_fire_times(s, fires), np.array([e.t_s for e in s.hits]))
    within = np.mean(np.abs(m.errors_ms()) <= plan.L2_WITHIN_MS) * len(m.found) / len(s.hits)
    assert within >= plan.L2_SHARE
    assert len(m.spare) == 0 and len(s.non_hits) == 12


def test_soft_knocks_are_harder_than_the_planted_ones():
    def share(stream):
        fires = fd.find(stream.gyro, stream.acc_g)
        m = fd.match(_fire_times(stream, fires), np.array([e.t_s for e in stream.hits]))
        return np.sum(np.abs(m.errors_ms()) <= 10.0) / len(stream.hits)
    assert share(small_stream(4103, soft=True)) < share(small_stream(4103))


def test_a_swing_with_no_knock_never_fires_and_one_with_a_knock_fires_once():
    s = small_stream(4104)
    for e in s.events:
        if e.kind not in ("hit", "practice"):
            continue
        lo, hi = np.searchsorted(s.t, [e.t_s - 3.0, e.t_s + 3.0])
        fires = fd.find(s.gyro[lo:hi], s.acc_g[lo:hi])
        assert len(fires) == (1 if e.kind == "hit" else 0), e.kind


def test_timing_fit_recovers_a_clean_knock_and_agrees_with_least_squares():
    Q = fd.basis()
    tt = (np.arange(13) - 6) / 100.0
    from sync.synth import knock
    for shift in (-23, -7, 0, 4, 15):
        y = np.column_stack([0.3 + 2 * tt, 1.0 - 5 * tt ** 2, 0.1 * tt]) + \
            np.outer(knock(tt, shift / 1000.0, 0.015, 0.015), [3.0, -4.0, 2.0])
        res = fd.residuals(y, Q)
        assert fd.SHIFTS_MS[int(np.argmin(res))] == shift
        A = np.column_stack([np.ones(13), tt, tt ** 2, knock(tt, (shift - 9) / 1000.0, 0.015, 0.015)])
        r64 = ((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2).sum()
        assert np.isclose(res[fd.SHIFTS_MS.index(shift - 9)], r64, rtol=1e-3, atol=1e-5)


def test_match_pairs_in_order_within_the_tolerance():
    m = fd.match(np.array([1.003, 2.5, 5.0]), np.array([1.0, 2.0, 5.02]), tolerance_ms=100.0)
    assert [h for h, _ in m.found] == [0, 2] and m.missed == [1] and m.spare == [1]
    assert np.allclose(m.errors_ms(), [3.0, -20.0])


def test_devseeds_command_scores_the_development_seeds(capsys):
    """Added after the review: the command that re-runs the finder's scoring on the development seeds."""
    from wristlive import devseeds, plan

    assert devseeds.main(["--first", "1"]) == 0
    out = capsys.readouterr().out
    assert f"seeds {plan.DEV_SEEDS[0]}-{plan.DEV_SEEDS[0]} (1)" in out and "MOCK" in out and "exit 0" in out
    assert out.count("found ") == 2
