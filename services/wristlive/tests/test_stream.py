"""The float32 streaming predictor: wristnet's batch (L1), plain loops, the buffer, the budget. Owner: aryan."""

from __future__ import annotations

import json

import numpy as np
import pytest

from wristlive import golden, modelfile, plan, stream
from wristlive.tests.helpers import doc, small_model, held_out_windows


def test_float32_matches_wristnets_float64_batch_l1_small():
    model, text = small_model()
    m32 = modelfile.load(json.loads(text))
    X = held_out_windows()
    p64 = model.predict(X)
    p32 = stream.predict(m32, X.astype(np.float32)).astype(float)
    rel = np.abs(p32 - p64) / np.abs(p64)
    assert np.median(rel) <= plan.L1_MEDIAN_REL and rel.max() <= plan.L1_MAX_REL


def test_plain_loops_give_the_same_bits():
    d = doc()
    m32 = modelfile.load(d)
    X = held_out_windows()[:2].astype(np.float32)
    cnt = stream.counts(m32, X)
    pred = stream.predict_from_counts(m32, cnt)
    for i in range(2):
        c, p = golden.plain_predict(d, X[i])
        assert c == cnt[i].tolist()
        assert np.float32(p).view(np.uint32) == pred[i].view(np.uint32)


def test_ring_buffer_keeps_the_last_samples_in_order():
    buf = stream.RingBuffer(80)
    data = np.arange(200 * 6, dtype=float).reshape(200, 6)
    for row in data:
        buf.push(row)
    assert np.array_equal(buf.rows(150, 50), data[150:].astype(np.float32))
    with pytest.raises(stream.StreamError, match="not all in the buffer"):
        buf.rows(100, 20)  # gone
    with pytest.raises(stream.StreamError, match="not all in the buffer"):
        buf.rows(190, 20)  # not arrived
    with pytest.raises(stream.StreamError):
        stream.RingBuffer(50)


def test_window_interpolates_in_float32_and_checks_its_fraction():
    rows = np.random.default_rng(0).normal(size=(72, 6)).astype(np.float32)
    assert np.array_equal(stream.window(rows, 0.0), rows[:-1].T)
    f = np.float32(0.3)
    expect = (rows[:-1] + f * (rows[1:] - rows[:-1])).T
    assert np.array_equal(stream.window(rows, f), expect)
    with pytest.raises(stream.StreamError):
        stream.window(rows, 1.0)
    with pytest.raises(stream.StreamError):
        stream.window(rows[:-1], 0.5)


def test_budget_of_the_full_size_model_fits_the_assumed_series4_budget_l4():
    d = doc(10_000)
    m32 = modelfile.load(d)
    b = stream.budget(m32)
    F, P = 9996, len(d["pairs"])
    assert m32.n_features == F
    assert b.conv_macs == P * 9 * 71 and b.ridge_macs == F
    assert b.channel_adds == 71 * sum(len(p["channels"]) for p in d["pairs"])
    assert b.comparisons == sum(stream.lengths(m32))
    assert b.weight_bytes >= 16 * F
    assert b.weight_bytes + 12_720 <= plan.BUDGET_WEIGHT_BYTES and b.macs <= plan.BUDGET_MACS


def test_live_loop_sample_by_sample_equals_the_batch_path():
    from wristlive import finder
    from wristlive.tests.helpers import small_stream

    m32 = modelfile.load(doc())
    s = small_stream(4102)
    n = 3000
    live = stream.Live(m32)
    got = [x for i in range(n) for x in live.push(s.gyro[i], s.acc_g[i])]
    rows = np.hstack([s.gyro[:n], s.acc_g[:n]]).astype(np.float32)
    fires = [f for f in finder.find(s.gyro[:n], s.acc_g[:n]) if f.index + 22 <= n]
    want = [stream.predict(m32, stream.window(rows[f.index - 50:f.index + 22], f.fraction)[None])[0] for f in fires]
    assert fires and [f.contact_ms for f, _ in got] == [f.contact_ms for f in fires]
    assert np.array_equal(np.array([p for _, p in got]).view(np.uint32), np.array(want).view(np.uint32))
    assert live.dropped == []


def test_live_loop_refuses_a_window_across_a_time_stamp_gap_and_drops_one_that_left_the_buffer():
    """Added after the review: the gap rule (stream.Live) and the dropped path."""
    from wristlive import finder
    from wristlive.tests.helpers import small_stream

    m32 = modelfile.load(doc())
    s = small_stream(4102)
    n = 3000
    fires = [f for f in finder.find(s.gyro[:n], s.acc_g[:n]) if f.index + 22 <= n]
    target = fires[1]
    gap_at = target.index - 30  # inside the window (index - 50 .. index + 21), well before the finder's own look
    t = np.arange(n) * 0.01
    t[gap_at:] += 0.05  # five samples' worth of time missing before sample gap_at
    live = stream.Live(m32)
    got = [x for i in range(n) for x in live.push(s.gyro[i], s.acc_g[i], t_s=float(t[i]))]
    assert [f.contact_ms for f in live.refused] == [target.contact_ms]
    assert [f.contact_ms for f, _ in got] == [f.contact_ms for f in fires if f is not target]
    even = stream.Live(m32)
    got_even = [x for i in range(n) for x in even.push(s.gyro[i], s.acc_g[i], t_s=i * 0.01 + 1e-4 * (i % 3))]
    assert even.refused == [] and len(got_even) == len(fires)  # jitter under GAP_S is taken as even spacing
    old = finder.Fire(j=fires[0].j, shift_ms=fires[0].shift_ms, contact_ms=fires[0].contact_ms,
                      sharp2=fires[0].sharp2, turn2=fires[0].turn2)
    even.pending.append(old)  # a contact decided after its window left the buffer goes to dropped, never predicted
    assert even.push(s.gyro[n], s.acc_g[n]) == [] and even.dropped == [old]
