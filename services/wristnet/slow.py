"""A slow, plain-loop MiniRocket written straight from the definition, to check the fast one (bar W5). Owner: aryan.

Nothing here is vectorised or clever. Each output is a loop over channels and taps with zeros outside the window,
each quantile sorts a list, and each feature counts with a loop. The random draws (each pair's channels and the
training window that gives its biases) are taken from a fitted fast transform, so the two can be compared number
for number. Use small inputs: one window at the full 9,996 features takes about half a second.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

Window = Sequence[Sequence[float]]  # (channels, samples)


def slow_kernels() -> list[list[float]]:
    """The 84 kernels in order: weight 2 at three of the nine positions, -1 at the other six."""
    return [[2.0 if j in three else -1.0 for j in range(9)] for three in combinations(range(9), 3)]


def slow_dilations(input_length: int, num_features: int = 10_000,
                   max_dilations_per_kernel: int = 32) -> tuple[list[int], list[int]]:
    """Dilations floor(2^e) for evenly spaced exponents e from 0 to log2((L - 1) / 8), and features per dilation."""
    per_kernel = num_features // 84
    how_many = min(per_kernel, max_dilations_per_kernel)
    top = math.log2((input_length - 1) / 8)
    step = top / (how_many - 1) if how_many > 1 else 0.0
    exponents = [i * step for i in range(how_many)]
    if how_many > 1:
        exponents[-1] = top  # the last exponent is the top exactly, as numpy's linspace makes it
    values = [int(2.0 ** e + 1e-9) for e in exponents]  # floor, without round-off dropping a whole number
    dilations = sorted(set(values))
    share = per_kernel / how_many
    per_dilation = [int(values.count(d) * share) for d in dilations]
    i = 0
    while sum(per_dilation) < per_kernel:
        per_dilation[i] += 1
        i = (i + 1) % len(per_dilation)
    return dilations, per_dilation


def slow_levels(n: int) -> list[float]:
    """The quantile levels: the fractional part of k times the golden ratio, k = 1..n."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    return [(k * phi) % 1.0 for k in range(1, n + 1)]


def slow_output(window: Window, kernel: Sequence[float], dilation: int, channels: Sequence[int]) -> list[float]:
    """The full output: at each sample t, the sum over channels and taps j of w_j x(t + (j - 4) d), zero outside."""
    length = len(window[0])
    out = []
    for t in range(length):
        total = 0.0
        for c in channels:
            for j in range(9):
                s = t + (j - 4) * dilation
                if 0 <= s < length:
                    total += kernel[j] * window[c][s]
        out.append(total)
    return out


def slow_quantile(values: Sequence[float], level: float) -> float:
    """The textbook linear quantile: sort, find position (n - 1) q, interpolate between its neighbours."""
    v = sorted(values)
    h = (len(v) - 1) * level
    lo = math.floor(h)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (h - lo) * (v[hi] - v[lo])


def slow_biases(X: Sequence[Window], dilations: Sequence[int], per_dilation: Sequence[int],
                channel_sets: Sequence[Sequence[int]], bias_windows: Sequence[int]) -> list[float]:
    """Each pair's biases: quantiles of its bias window's full output at that pair's levels."""
    kernels = slow_kernels()
    levels = slow_levels(84 * sum(per_dilation))
    biases: list[float] = []
    pair = 0
    for di, d in enumerate(dilations):
        for k in range(84):
            out = slow_output(X[int(bias_windows[pair])], kernels[k], int(d), [int(c) for c in channel_sets[pair]])
            for _ in range(per_dilation[di]):
                biases.append(slow_quantile(out, levels[len(biases)]))
            pair += 1
    return biases


def slow_transform(X: Sequence[Window], dilations: Sequence[int], per_dilation: Sequence[int],
                   channel_sets: Sequence[Sequence[int]], biases: Sequence[float]) -> list[list[float]]:
    """Each window's features: the share of a pair's outputs strictly above each of its biases."""
    kernels = slow_kernels()
    rows = []
    for window in X:
        features: list[float] = []
        pair = 0
        for di, d in enumerate(dilations):
            for k in range(84):
                out = slow_output(window, kernels[k], int(d), [int(c) for c in channel_sets[pair]])
                padded = ((di % 2) + k) % 2 == 0
                if not padded:  # only the outputs whose nine taps all fall inside the window
                    out = out[4 * int(d):len(out) - 4 * int(d)]
                for _ in range(per_dilation[di]):
                    bias = biases[len(features)]
                    above = 0
                    for value in out:
                        if value > bias:
                            above += 1
                    features.append(above / len(out))
                pair += 1
        rows.append(features)
    return rows


__all__ = ["slow_biases", "slow_dilations", "slow_kernels", "slow_levels", "slow_output", "slow_quantile",
           "slow_transform"]
