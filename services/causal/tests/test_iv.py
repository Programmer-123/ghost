"""Tests for causal.iv: 2SLS, LIML and JIVE against a confounded least squares, with known answers. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from causal import iv
from causal.core import CausalError


def _confounded(n_blocks=8, each=60, seed=0, strength=1.0):
    """Block indicators move x; a hidden u moves x and y together; the causal slope is 0.5."""
    rng = np.random.default_rng(seed)
    block = np.repeat(np.arange(n_blocks), each)
    shift = strength * np.linspace(-2, 2, n_blocks)
    u = rng.normal(size=block.size)
    x = shift[block] + u + 0.5 * rng.normal(size=block.size)
    y = 0.5 * x + 1.0 * u + 0.3 * rng.normal(size=block.size)
    Z = np.column_stack([(block == b).astype(float) for b in range(1, n_blocks)])
    return y, x, Z


def test_instruments_remove_the_confounding():
    y, x, Z = _confounded()
    p = iv.parts(y, x, Z)
    ols = iv.k_class(p, 0.0).coef[0]
    assert ols > 0.7  # least squares is pulled up by the hidden u
    for fit in (iv.two_sls(p), iv.liml(p), iv.jive(p)):
        assert fit.coef[0] == pytest.approx(0.5, abs=0.06), fit.name
        assert fit.se[0] > 0
    fs = iv.first_stage(p)
    assert fs["F"][0] > 50 and fs["cragg_donald"] == pytest.approx(fs["F"][0])
    s = iv.sargan(p, iv.two_sls(p).coef)
    assert s["dof"] == 6 and 0.0 <= s["p"] <= 1.0


def test_liml_equals_2sls_when_exactly_identified():
    y, x, Z = _confounded(n_blocks=2)
    p = iv.parts(y, x, Z)
    assert iv.liml_k(p) == pytest.approx(1.0, abs=1e-8)
    assert iv.liml(p).coef[0] == pytest.approx(iv.two_sls(p).coef[0], rel=1e-6)
    assert np.isnan(iv.sargan(p, iv.two_sls(p).coef)["p"])


def test_noise_instruments_have_a_small_first_stage():
    rng = np.random.default_rng(5)
    y, x, _ = _confounded()
    Z = rng.normal(size=(len(y), 7))
    fs = iv.first_stage(iv.parts(y, x, Z))
    assert fs["F"][0] < 5.0


def test_refusals():
    y, x, Z = _confounded()
    with pytest.raises(CausalError):
        iv.parts(y, np.column_stack([x, x ** 2]), Z[:, :1])  # one instrument, two slopes
    single = np.zeros((len(y), 1))
    single[0] = 1.0
    with pytest.raises(CausalError, match="JIVE"):
        iv.jive(iv.parts(y, x, single))
