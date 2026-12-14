"""The heads learn what the features hold, and refuse features from another encoder. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from synthview.encoder import FeatureSet, fake_real_encode, make_meta, standin_encode
from synthview.heads import HEADS, ContactHead, HeadError, WristHead


def _planted(seed: int, grid=(6, 8), c=5, n=20):
    """Features where the contact frame lights channel 0 everywhere and the wrist's cell lights channel 1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.3, size=(n, grid[0], grid[1], c)).astype(np.float32)
    contact = int(rng.integers(5, 15))
    X[contact, :, :, 0] += 3.0
    gy, gx = int(rng.integers(1, grid[0] - 1)), int(rng.integers(1, grid[1] - 1))
    X[contact, gy, gx, 1] += 4.0
    W, H = 160, 120
    point = np.array([(gx + 0.5) * W / grid[1], (gy + 0.5) * H / grid[0]])
    meta = make_meta("planted", "0", "MOCK", list(range(n)), grid, c, (W, H))
    return FeatureSet(X.reshape(n, -1).astype(np.float16), meta), contact, point


def test_heads_find_a_planted_signal():
    data = [_planted(s) for s in range(40)]
    fit, test = data[:30], data[30:]
    t1 = ContactHead(HEADS).fit([d[0] for d in fit], [d[1] for d in fit])
    assert all(t1.predict(d[0]) == d[1] for d in test)
    t2 = WristHead(HEADS).fit([d[0] for d in fit], [d[1] for d in fit], [d[2] for d in fit])
    err = [np.linalg.norm(t2.predict(d[0], d[1]) - d[2]) for d in test]
    assert np.median(err) < 10.0  # inside the 20 px cell


def test_heads_learn_nothing_from_noise():
    rng = np.random.default_rng(3)
    data = []
    for s in range(30):
        fs, contact, point = _planted(s)
        noise = rng.normal(size=fs.features.shape).astype(np.float16)
        data.append((FeatureSet(noise, fs.meta), contact, point))
    t1 = ContactHead(HEADS).fit([d[0] for d in data[:20]], [d[1] for d in data[:20]])
    hits = sum(t1.predict(d[0]) == d[1] for d in data[20:])
    assert hits <= 4  # chance is about 1 in 20 per clip


def test_heads_run_on_real_renders_and_refuse_another_encoder(small_clips):
    sets = [standin_encode(c.frames) for c in small_clips]
    fakes = [fake_real_encode(c.frames) for c in small_clips]
    contacts = [c.truth.contact_frame for c in small_clips]
    pts = [c.truth.wrist2d for c in small_clips]
    t1 = ContactHead(HEADS).fit(sets[:8], contacts[:8])
    assert 0 <= t1.predict(sets[9]) < 16
    t2 = WristHead(HEADS).fit(fakes[:8], contacts[:8], pts[:8])
    assert t2.predict(fakes[9], contacts[9]).shape == (2,)
    with pytest.raises(HeadError):
        t2.predict(sets[9], contacts[9])
    with pytest.raises(HeadError):
        t1.predict(fakes[9])
    with pytest.raises(HeadError):
        ContactHead(HEADS).fit(sets[:3], contacts[:3])
