"""The local quadratic fit: exact on quadratics at uneven times, linear, and honest about its limits. Owner: aryan."""

from __future__ import annotations

import numpy as np
import pytest

from mechanics.localfit import DEFAULT_HALF_WINDOW_S, MIN_POINTS, LocalFitError, local_fit


def uneven_times(seed: int = 0, n: int = 90) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.uniform(0.0, 1.0, n))


def test_exact_on_a_quadratic_at_uneven_times():
    t = uneven_times()
    x = 2.0 + 3.0 * t - 5.0 * t ** 2
    fit = local_fit(t, np.array([0.2, 0.5, 0.8]), 0.06)
    assert np.allclose(fit.value(x), 2.0 + 3.0 * fit.at - 5.0 * fit.at ** 2, atol=1e-12)
    assert np.allclose(fit.rate(x), 3.0 - 10.0 * fit.at, atol=1e-10)


def test_it_is_one_linear_operator():
    t = uneven_times(1)
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(2, len(t), 4, 3))
    fit = local_fit(t, np.linspace(0.1, 0.9, 7), 0.05)
    assert np.allclose(fit.rate(a + b), fit.rate(a) + fit.rate(b), atol=1e-9)
    assert np.allclose(fit.value(2.5 * a), 2.5 * fit.value(a), atol=1e-12)
    assert np.allclose(fit.S.sum(axis=1), 1.0, atol=1e-12)  # a constant stays itself
    assert np.allclose(fit.D.sum(axis=1), 0.0, atol=1e-8)  # and has no rate


def test_the_frame_axis_can_sit_anywhere():
    t = uneven_times(3, 40)
    x = np.random.default_rng(4).normal(size=(5, len(t), 6, 3))
    fit = local_fit(t, np.array([0.3, 0.6]), 0.1)
    out = fit.rate(x, axis=1)
    assert out.shape == (5, 2, 6, 3)
    assert np.allclose(out[2, :, 1, 0], fit.rate(x[2, :, 1, 0]))


def test_window_widens_where_frames_are_sparse():
    dense = np.arange(-0.150, 0.1001, 1 / 240)
    sparse = np.arange(-0.600, -0.151, 4 / 240)
    t = np.concatenate([sparse, dense])
    fit = local_fit(t, np.array([-0.400, 0.0]), DEFAULT_HALF_WINDOW_S)
    assert fit.half_window_s[1] == pytest.approx(DEFAULT_HALF_WINDOW_S)
    assert fit.half_window_s[0] > DEFAULT_HALF_WINDOW_S
    assert (fit.points >= MIN_POINTS).all()


def test_smooths_noise_less_with_a_narrow_window():
    t = np.arange(0, 1, 1 / 240)
    wide, narrow = local_fit(t, 0.5, 0.06), local_fit(t, 0.5, 0.018)
    assert (wide.D ** 2).sum() < (narrow.D ** 2).sum()  # the rate's noise grows as the window shrinks


@pytest.mark.parametrize("t, at, words", [
    (np.array([0.0, 0.1]), 0.05, "at least 3 frames"),
    (np.array([0.0, 0.2, 0.1, 0.3]), 0.1, "increasing"),
    (np.array([0.0, 0.1, 0.2, 0.3]), 0.5, "outside the frames"),
])
def test_bad_input_is_refused_in_plain_words(t, at, words):
    with pytest.raises(LocalFitError, match=words):
        local_fit(t, at)


def test_a_series_of_the_wrong_length_is_refused():
    fit = local_fit(np.arange(10) / 100, 0.05, 0.03)
    with pytest.raises(LocalFitError, match="10 frames"):
        fit.value(np.zeros(9))
