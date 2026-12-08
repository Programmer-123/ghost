"""The int8 report variant (quant.py), against independent float64 sums. Added after the review. Owner: aryan."""

from __future__ import annotations

import numpy as np

from wristlive import modelfile, quant, stream
from wristlive.tests.helpers import doc, held_out_windows, small_model


def test_int8_folds_the_scaling_and_stays_within_its_rounding_of_the_float64_model():
    d = doc()
    m32 = modelfile.load(d)
    q = quant.quantise(m32, d)
    assert q.q.dtype == np.int8 and int(np.abs(q.q.astype(int)).max()) == 127
    model, _ = small_model()
    X = held_out_windows()
    counts = stream.counts(m32, X.astype(np.float32))
    ppv = counts / stream.lengths(m32)
    w, scale, mean = (np.asarray(d[k], float) for k in ("weights", "scale", "mean"))
    v = w / scale
    c = float(d["intercept"]) - float(mean @ v)
    folded = c + ppv @ v  # the folded model in float64, summed independently of quant.py
    assert np.allclose(folded, model.predict(X), atol=1e-3)  # folding changes nothing but rounding
    got = quant.predict(q, counts).astype(float)
    bound = 0.5 * float(q.step) * ppv.sum(axis=1) + 1e-4  # each weight is at most half a step off
    assert np.all(np.abs(got - folded) <= bound)
    assert q.folded_float32_bytes() - q.weight_bytes() == 3 * q.q.size - 4
