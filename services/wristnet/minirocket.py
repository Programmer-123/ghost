"""MiniRocket (Dempster, Schmidt and Webb, 2021) in numpy: fixed kernels, quantile biases, PPV pooling. Owner: aryan.

    fit(X, seed=0)             the transform's parameters from training windows X (windows, channels, samples)
    transform(X, model)        the features: one row of 9,996 numbers between 0 and 1 per window
    Prepared(X, seed=0)        every window's convolution outputs, worked out once for many folds:
                               prepared.fit(train) and prepared.features(model) give exactly what fit and transform
                               give, because nothing in the outputs depends on which windows train

The definition, step by step (docs/frontier/WRISTNET.md says the same in plain words):

1. Kernels. 84 kernels of length 9. Each has three weights of 2 and six of -1, one kernel for every choice of the
   three positions (itertools.combinations order), so every kernel sums to 0.
2. Dilations. The unique values of floor(2^e) for 32 exponents e evenly spaced from 0 to log2((L - 1) / 8), so a
   kernel's span 8 d + 1 never exceeds the window length L. Each kernel gets 9,996 / 84 = 119 features, shared
   over the dilations in proportion to how often each value came up, the remainder one at a time from the first.
3. Channels (the authors' multivariate version). Each kernel and dilation pair uses a random set of channels: how
   many is floor(2^u), u uniform on [0, log2(min(C, 9) + 1)); which ones, drawn without replacement. The pair's
   output is the sum over its channels of the kernel's convolution with each channel.
4. Convolution. The output at sample t is the sum over taps j = 0..8 of w_j x(t + (j - 4) d), zero outside.
5. Biases. For each pair, one training window chosen at random; its biases are quantiles of that window's full
   zero-padded output at the levels frac(k phi), phi = (1 + sqrt 5) / 2, k = 1, 2, 3, ... in feature order. A
   quantile interpolates linearly between order statistics (numpy's default rule).
6. Padding. A pair whose dilation index plus kernel index is even uses the whole zero-padded output; the other
   pairs use only the samples where all nine taps fall inside the window.
7. Pooling. Each feature is the proportion of the pair's outputs that are strictly greater than its bias (PPV).

Where this differs from the authors' code, on purpose: float64 instead of float32; numpy's seeded Generator
instead of the legacy global random state; channels drawn as the first few of a random permutation (the same
distribution as choosing without replacement). wristnet/slow.py writes the same definition out slowly (bar W5).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

KERNEL_LENGTH = 9
N_KERNELS = 84
KERNEL_INDICES = np.array(list(itertools.combinations(range(KERNEL_LENGTH), 3)), dtype=np.int64)  # (84, 3)
KERNEL_WEIGHTS = np.full((N_KERNELS, KERNEL_LENGTH), -1.0)
KERNEL_WEIGHTS[np.arange(N_KERNELS)[:, None], KERNEL_INDICES] = 2.0
NUM_FEATURES = 10_000  # the authors' default; rounded down to a multiple of 84, so 9,996 features
MAX_DILATIONS_PER_KERNEL = 32
MAX_CHANNELS = 9  # a pair never sums more than this many channels (the authors' limit)
GOLDEN = (1.0 + math.sqrt(5.0)) / 2.0
_TAP_WEIGHTS = tuple(KERNEL_WEIGHTS[:, j, None, None].copy() for j in range(KERNEL_LENGTH))  # (84, 1, 1) each
DILATION_NUDGE = 1e-9  # see fit_dilations
SORTED_MIN_BIASES = 16  # count by sorting when a row has at least this many biases ...
SORTED_MAX_WINDOWS = 128  # ... and there are at most this many windows; otherwise compare directly
DIRECT_LIMIT = 4_000_000  # compare outputs with biases directly while a chunk needs no more comparisons than this


class MiniRocketError(ValueError):
    """Windows or settings the transform can't use."""


def check_windows(X: np.ndarray, channels: int | None = None, length: int | None = None) -> np.ndarray:
    """X as a float64 array (windows, channels, samples), or a MiniRocketError that says what is wrong."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise MiniRocketError(f"windows must be a 3-D array (windows, channels, samples), not shape {X.shape}")
    n, c, L = X.shape
    if n < 1 or c < 1:
        raise MiniRocketError(f"no windows or no channels (shape {X.shape})")
    if L < KERNEL_LENGTH:
        raise MiniRocketError(f"a window needs at least {KERNEL_LENGTH} samples, not {L}")
    if channels is not None and c != channels:
        raise MiniRocketError(f"the transform was fitted on {channels} channels, these windows have {c}")
    if length is not None and L != length:
        raise MiniRocketError(f"the transform was fitted on windows of {length} samples, these have {L}")
    if not np.isfinite(X).all():
        raise MiniRocketError("a window holds NaN or infinity: cut it again or leave it out (Window.usable)")
    return X


def fit_dilations(input_length: int, num_features: int = NUM_FEATURES,
                  max_dilations_per_kernel: int = MAX_DILATIONS_PER_KERNEL) -> tuple[np.ndarray, np.ndarray]:
    """(dilations, features per kernel at each dilation), as the authors' _fit_dilations works them out."""
    if input_length < KERNEL_LENGTH:
        raise MiniRocketError(f"a window needs at least {KERNEL_LENGTH} samples, not {input_length}")
    per_kernel = num_features // N_KERNELS
    if per_kernel < 1:
        raise MiniRocketError(f"num_features must be at least {N_KERNELS} (one per kernel), not {num_features}")
    true_max = min(per_kernel, max_dilations_per_kernel)
    multiplier = per_kernel / true_max
    max_exponent = math.log2((input_length - 1) / (KERNEL_LENGTH - 1))
    exponents = np.linspace(0.0, max_exponent, true_max)
    # floor(2^e), but 2^log2(m) can come out a hair under the whole number m, and numpy's power then floors it to
    # m - 1 on some machines; the small nudge keeps the top dilation at (L - 1) / 8 whenever that is whole
    dilations, counts = np.unique(np.floor(np.power(2.0, exponents) + DILATION_NUDGE).astype(np.int64),
                                  return_counts=True)
    per_dilation = (counts * multiplier).astype(np.int64)
    remainder = per_kernel - int(per_dilation.sum())
    i = 0
    while remainder > 0:
        per_dilation[i] += 1
        remainder -= 1
        i = (i + 1) % len(per_dilation)
    return dilations, per_dilation


def quantile_levels(n: int) -> np.ndarray:
    """The bias levels frac(k phi) for k = 1..n, a low-discrepancy sequence in (0, 1)."""
    return (np.arange(1, n + 1, dtype=float) * GOLDEN) % 1.0


def uses_padding(dilation_index: int, kernel_index: int | np.ndarray) -> np.ndarray | bool:
    """True where a pair pools over the whole zero-padded output, False where only over the fully inside part."""
    return (dilation_index + np.asarray(kernel_index)) % 2 == 0


@dataclass(frozen=True)
class Skeleton:
    """Everything about the transform that doesn't depend on the training windows."""

    input_length: int
    n_channels: int
    dilations: np.ndarray  # (D,)
    features_per_dilation: np.ndarray  # (D,) features per kernel at each dilation
    channel_sets: tuple[np.ndarray, ...]  # one sorted channel array per pair, dilation-major then kernel order
    levels: np.ndarray  # (F,) bias quantile levels in feature order
    members: np.ndarray  # (pairs, channels) 1.0 where a pair uses a channel, else 0.0 (channel_sets as a table)

    @property
    def n_pairs(self) -> int:
        return N_KERNELS * len(self.dilations)

    @property
    def n_features(self) -> int:
        return N_KERNELS * int(self.features_per_dilation.sum())

    def offset(self, dilation_index: int) -> int:
        """Index of the first feature of this dilation."""
        return N_KERNELS * int(self.features_per_dilation[:dilation_index].sum())

    def sets_at(self, dilation_index: int) -> tuple[np.ndarray, ...]:
        return self.channel_sets[dilation_index * N_KERNELS:(dilation_index + 1) * N_KERNELS]

    def members_at(self, dilation_index: int) -> np.ndarray:
        """(84, channels) 1.0 where a kernel at this dilation uses a channel, else 0.0."""
        return self.members[dilation_index * N_KERNELS:(dilation_index + 1) * N_KERNELS]

    def levels_at(self, dilation_index: int) -> np.ndarray:
        """(84, features per kernel) levels of this dilation's features."""
        nf = int(self.features_per_dilation[dilation_index])
        start = self.offset(dilation_index)
        return self.levels[start:start + N_KERNELS * nf].reshape(N_KERNELS, nf)


def make_skeleton(input_length: int, n_channels: int, num_features: int, max_dilations_per_kernel: int,
                  rng: np.random.Generator) -> Skeleton:
    """The dilations, the feature counts, the levels and each pair's channels (the only draws before the biases)."""
    dilations, per_dilation = fit_dilations(input_length, num_features, max_dilations_per_kernel)
    n_pairs = N_KERNELS * len(dilations)
    top = math.log2(min(n_channels, MAX_CHANNELS) + 1)
    how_many = np.floor(2.0 ** rng.uniform(0.0, top, size=n_pairs)).astype(np.int64)
    how_many = np.clip(how_many, 1, min(n_channels, MAX_CHANNELS))  # 2^u < min(C, 9) + 1, so this never bites
    order = np.argsort(rng.random((n_pairs, n_channels)), axis=1)  # a random permutation of the channels per pair
    sets = tuple(np.sort(order[i, :how_many[i]]) for i in range(n_pairs))
    levels = quantile_levels(N_KERNELS * int(per_dilation.sum()))
    return Skeleton(input_length=input_length, n_channels=n_channels, dilations=dilations,
                    features_per_dilation=per_dilation, channel_sets=sets, levels=levels,
                    members=channel_members(sets, n_channels))


@dataclass(frozen=True)
class MiniRocket:
    """A fitted transform: the skeleton plus one bias per feature."""

    skeleton: Skeleton
    biases: np.ndarray  # (F,)
    bias_windows: np.ndarray  # (pairs,) which training window (index into the training set) gave each pair's biases
    seed: int

    @property
    def n_features(self) -> int:
        return self.skeleton.n_features

    def biases_at(self, dilation_index: int) -> np.ndarray:
        nf = int(self.skeleton.features_per_dilation[dilation_index])
        start = self.skeleton.offset(dilation_index)
        return self.biases[start:start + N_KERNELS * nf].reshape(N_KERNELS, nf)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return transform(X, self)


def channel_members(channel_sets: Sequence[np.ndarray], n_channels: int) -> np.ndarray:
    """(84, channels) 1.0 where each of the 84 pairs uses a channel, else 0.0."""
    member = np.zeros((len(channel_sets), n_channels))
    for k, chans in enumerate(channel_sets):
        member[k, chans] = 1.0
    return member


def pair_outputs(X: np.ndarray, dilation: int, members: np.ndarray) -> np.ndarray:
    """(84, windows, L): each kernel's full zero-padded output at one dilation, over that pair's channels.

    Convolution is linear, so a pair's channels are summed first (multiplying by 1 or 0 and adding, in channel
    order) and convolved once, adding the nine weighted taps in order. Every output comes from the same sequence of
    operations whatever else is in X, so a window's outputs are the same numbers however the windows are batched:
    fit, transform and Prepared rely on that.
    """
    n, c, L = X.shape
    pad = 4 * dilation
    Y = np.zeros((N_KERNELS, n, L + 2 * pad))
    inner = Y[:, :, pad:pad + L]
    tmp = np.empty((N_KERNELS, n, L))
    for ch in range(c):
        np.multiply(members[:, ch, None, None], X[None, :, ch, :], out=tmp)
        inner += tmp
    C = np.multiply(_TAP_WEIGHTS[0], Y[:, :, 0:L])
    for j in range(1, KERNEL_LENGTH):
        np.multiply(_TAP_WEIGHTS[j], Y[:, :, j * dilation:j * dilation + L], out=tmp)
        C += tmp
    return C


def linear_quantiles(sorted_rows: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """(rows, k) quantiles of each sorted row (rows, L) at its own levels (rows, k): linear between order statistics."""
    L = sorted_rows.shape[1]
    h = (L - 1) * levels
    lo = np.clip(np.floor(h).astype(np.int64), 0, L - 2)
    frac = h - lo
    a = np.take_along_axis(sorted_rows, lo, axis=1)
    b = np.take_along_axis(sorted_rows, lo + 1, axis=1)
    return a + frac * (b - a)


def count_direct(C: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """(K, windows, k) counts of outputs C (K, windows, Lv) strictly greater than each row's biases (K, k)."""
    K, n, Lv = C.shape
    nf = biases.shape[1]
    out = np.empty((K, n, nf), dtype=np.int64)
    step = max(1, DIRECT_LIMIT // max(1, K * nf * Lv))
    for a in range(0, n, step):
        out[:, a:a + step] = (C[:, a:a + step, None, :] > biases[:, None, :, None]).sum(axis=3)
    return out


def count_sorted(C: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """The same counts as count_direct, by sorting each row once and binary-searching its biases.

    Each row's values become complex keys (row number + i value), which numpy orders by row and then by value, so
    one searchsorted serves every row exactly: no arithmetic touches the values.
    """
    K, n, Lv = C.shape
    nf = biases.shape[1]
    S = np.sort(C, axis=2).reshape(K * n, Lv)
    rows = np.arange(K * n)
    keys = (rows[:, None] + 1j * S).ravel()
    queries = rows[:, None] + 1j * np.repeat(biases, n, axis=0)
    at_or_below = np.searchsorted(keys, queries.ravel(), side="right").reshape(K * n, nf) - rows[:, None] * Lv
    return (Lv - at_or_below).reshape(K, n, nf)


def count_above(C: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """Counts of outputs strictly above each bias, by whichever of the two exact methods is quicker here."""
    if biases.shape[1] >= SORTED_MIN_BIASES and C.shape[1] <= SORTED_MAX_WINDOWS:
        return count_sorted(C, biases)
    return count_direct(C, biases)


@dataclass
class Pool:
    """One kernel group's outputs over every window, sorted once, for counting against any biases."""

    values: np.ndarray  # (K, windows x Lv) each row's outputs from every window, ascending
    windows: np.ndarray  # (K, windows x Lv) which window each value came from
    n_windows: int
    length: int  # Lv, the outputs per window that the pair pools over

    @classmethod
    def build(cls, C: np.ndarray) -> "Pool":
        K, n, Lv = C.shape
        flat = C.reshape(K, n * Lv)
        order = np.argsort(flat, axis=1, kind="stable")
        return cls(values=np.take_along_axis(flat, order, axis=1), windows=order // Lv, n_windows=n, length=Lv)

    def count(self, biases: np.ndarray) -> np.ndarray:
        """(K, windows, k) counts of each window's outputs strictly greater than each bias (K, k)."""
        K, nf = biases.shape
        n, N = self.n_windows, self.values.shape[1]
        out = np.empty((K, n, nf), dtype=np.int64)
        labels_of = np.arange(nf + 1)
        for k in range(K):
            order = np.argsort(biases[k], kind="stable")
            ends = np.searchsorted(self.values[k], biases[k][order], side="right")  # values <= each sorted bias
            labels = np.repeat(labels_of, np.diff(np.concatenate(([0], ends, [N]))))  # how many biases lie below
            hist = np.bincount(self.windows[k] * (nf + 1) + labels, minlength=n * (nf + 1)).reshape(n, nf + 1)
            out[k][:, order] = np.cumsum(hist[:, :0:-1], axis=1)[:, ::-1]  # above bias r: labels r + 1 and up
        return out


def _ppv_at(C: np.ndarray, biases: np.ndarray, dilation_index: int, dilation: int,
            pools: tuple[Pool, Pool] | None = None) -> np.ndarray:
    """(windows, 84 x k) PPV features of one dilation from its outputs C (84, windows, L) or its sorted pools."""
    padded = uses_padding(dilation_index, np.arange(N_KERNELS))
    pad = 4 * dilation
    if pools is None:
        n, L = C.shape[1], C.shape[2]
        groups = (C[padded], C[~padded][:, :, pad:L - pad])
        counts = [count_above(g, biases[m]) for g, m in zip(groups, (padded, ~padded))]
        lengths = (L, L - 2 * pad)
    else:
        n = pools[0].n_windows
        counts = [pools[0].count(biases[padded]), pools[1].count(biases[~padded])]
        lengths = (pools[0].length, pools[1].length)
    ppv = np.empty((N_KERNELS, n, biases.shape[1]))
    ppv[padded] = counts[0] / lengths[0]
    ppv[~padded] = counts[1] / lengths[1]
    return ppv.transpose(1, 0, 2).reshape(n, -1)


def _biases_from_sorted(rows: np.ndarray, skeleton: Skeleton, dilation_index: int) -> np.ndarray:
    """(84 x k,) one dilation's biases from each kernel's sorted bias-window output rows (84, L)."""
    return linear_quantiles(rows, skeleton.levels_at(dilation_index)).ravel()


def fit(X: np.ndarray, num_features: int = NUM_FEATURES, max_dilations_per_kernel: int = MAX_DILATIONS_PER_KERNEL,
        seed: int = 0) -> MiniRocket:
    """Fit the transform on training windows X (windows, channels, samples): the channels and the biases."""
    X = check_windows(X)
    n, c, L = X.shape
    rng = np.random.default_rng(seed)
    skel = make_skeleton(L, c, num_features, max_dilations_per_kernel, rng)
    bias_windows = rng.integers(0, n, size=skel.n_pairs)
    biases = np.empty(skel.n_features)
    for di, d in enumerate(skel.dilations):
        chosen = bias_windows[di * N_KERNELS:(di + 1) * N_KERNELS]
        C = pair_outputs(X[chosen], int(d), skel.members_at(di))  # (84 kernels, 84 chosen windows, L)
        rows = np.sort(C[np.arange(N_KERNELS), np.arange(N_KERNELS)], axis=1)  # kernel k on its own window
        start = skel.offset(di)
        biases[start:start + rows.shape[0] * int(skel.features_per_dilation[di])] = \
            _biases_from_sorted(rows, skel, di)
    return MiniRocket(skeleton=skel, biases=biases, bias_windows=bias_windows, seed=seed)


def transform(X: np.ndarray, model: MiniRocket) -> np.ndarray:
    """(windows, features) PPV features of windows X with a fitted transform."""
    skel = model.skeleton
    X = check_windows(X, channels=skel.n_channels, length=skel.input_length)
    out = np.empty((X.shape[0], skel.n_features))
    for di, d in enumerate(skel.dilations):
        C = pair_outputs(X, int(d), skel.members_at(di))
        start = skel.offset(di)
        out[:, start:start + N_KERNELS * int(skel.features_per_dilation[di])] = \
            _ppv_at(C, model.biases_at(di), di, int(d))
    return out


class Prepared:
    """Every window's convolution outputs at every pair, worked out once, for fitting and counting in many folds.

    The outputs depend on the windows, the seed and the window shape only (the channels are drawn before any
    training window is looked at), so they are the same in every fold. A fold's fit reads its biases from its own
    training windows' rows; prepared.features then counts every window against those biases. Both equal fit() on
    X[train] and transform() exactly (a test checks it), so nothing about the held-out windows enters the fit.
    """

    def __init__(self, X: np.ndarray, num_features: int = NUM_FEATURES,
                 max_dilations_per_kernel: int = MAX_DILATIONS_PER_KERNEL, seed: int = 0) -> None:
        X = check_windows(X)
        self.n, c, L = X.shape
        self.num_features, self.max_dilations, self.seed = num_features, max_dilations_per_kernel, seed
        self.skeleton = make_skeleton(L, c, num_features, max_dilations_per_kernel, np.random.default_rng(seed))
        self._sorted_rows: list[np.ndarray] = []  # per dilation (84, windows, L): each window's full output, sorted
        self._pools: list[tuple[Pool, Pool]] = []
        for di, d in enumerate(self.skeleton.dilations):
            C = pair_outputs(X, int(d), self.skeleton.members_at(di))
            self._sorted_rows.append(np.sort(C, axis=2))
            padded = uses_padding(di, np.arange(N_KERNELS))
            pad = 4 * int(d)
            self._pools.append((Pool.build(C[padded]), Pool.build(C[~padded][:, :, pad:L - pad])))

    def fit(self, train: np.ndarray) -> MiniRocket:
        """The transform fit() would give on X[train]: the same draws, biases from those windows' rows only."""
        train = np.asarray(train, dtype=np.int64)
        if train.size == 0:
            raise MiniRocketError("a fold needs at least one training window")
        rng = np.random.default_rng(self.seed)
        skel = make_skeleton(self.skeleton.input_length, self.skeleton.n_channels, self.num_features,
                             self.max_dilations, rng)  # the same draws as self.skeleton, so rng is where fit's is
        bias_windows = rng.integers(0, train.size, size=skel.n_pairs)
        biases = np.empty(skel.n_features)
        for di in range(len(skel.dilations)):
            chosen = train[bias_windows[di * N_KERNELS:(di + 1) * N_KERNELS]]
            rows = self._sorted_rows[di][np.arange(N_KERNELS), chosen]
            start = skel.offset(di)
            biases[start:start + N_KERNELS * int(skel.features_per_dilation[di])] = \
                _biases_from_sorted(rows, skel, di)
        return MiniRocket(skeleton=self.skeleton, biases=biases, bias_windows=bias_windows, seed=self.seed)

    def features(self, model: MiniRocket) -> np.ndarray:
        """(windows, features) every prepared window's PPV features under a transform fitted on some of them."""
        skel = self.skeleton
        out = np.empty((self.n, skel.n_features))
        for di, d in enumerate(skel.dilations):
            start = skel.offset(di)
            out[:, start:start + N_KERNELS * int(skel.features_per_dilation[di])] = \
                _ppv_at(np.empty((0, 0, 0)), model.biases_at(di), di, int(d), self._pools[di])
        return out


__all__ = ["KERNEL_INDICES", "KERNEL_WEIGHTS", "MiniRocket", "MiniRocketError", "NUM_FEATURES", "Pool", "Prepared",
           "Skeleton", "channel_members", "check_windows", "count_above", "count_direct", "count_sorted", "fit",
           "fit_dilations", "linear_quantiles", "make_skeleton", "pair_outputs", "quantile_levels", "transform",
           "uses_padding"]
