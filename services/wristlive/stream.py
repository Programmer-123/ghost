"""The float32 streaming predictor: a ring buffer at the watch's rate and wristnet's model, step by step. Owner: aryan.

This is the reference a later Swift port must equal. Every step is float32, in the order written below, with no
fused multiply-add and no reordering of sums. The numpy code works on many windows at once, but each output comes
from exactly the operations listed, in this order, so it equals a plain loop (tests check it against one).

    RingBuffer(capacity)       the last `capacity` samples: rotation rate x, y, z (rad/s) and user acceleration
                               x, y, z (g), each rounded to float32 as it arrives, on the watch's even sample grid
    window(buffer_rows, f)     the 71-sample window: contact lies a fraction f past the buffer row CONTACT_INDEX
    predict(model, windows)    float32 predictions, and features(model, windows) the PPV counts behind them
    budget(model)              multiply-adds, comparisons and bytes for one prediction
    Live(model)                the whole loop, sample by sample: buffer, finder, and a prediction per contact

The order of operations for one window x (6 channels by 71 samples), model in feature order:

 W. Window: x[c][k] = a + f * (b - a), with a = row k of the buffer slice, b = row k + 1, f = Float(fraction).
 1. For each dilation index di (d = dilations[di]) and each kernel k = 0..83 (pair p = 84 di + k):
    s[t] = 0; then for each channel c in the pair's channel list, ascending: s[t] = s[t] + x[c][t].
 2. C[t] = w_0 * s[t - 4d]; then for j = 1..8: C[t] = C[t] + w_j * s[t + (j - 4) d], where s outside 0..70 is 0
    and w_j is 2 at the kernel's three positions and -1 elsewhere.
 3. For each of the pair's biases b (features_per_dilation[di] of them, in order): count = number of t with
    C[t] > b (strictly), over t = 0..70 for a padded pair and t = 4d..70-4d otherwise. ppv = Float(count) / Float(n),
    n being the number of t looked at.
 4. z = (ppv - mean[i]) / scale[i] for feature i.
 5. acc = 0; for i = 0..F-1 in order: acc = acc + z_i * w_i (the product rounded, then the sum rounded).
    prediction = intercept + acc.

Step 3 is where float32 and float64 can differ by more than rounding: an output within rounding of a bias can
land on the other side of it, and the feature then moves by 1/n, a jump, not a rounding. validate counts how
often that happens (row L1f).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wristlive.modelfile import Model32
from wristnet import minirocket as mr
from wristnet.windows import CONTACT_INDEX, N_SAMPLES

F32 = np.float32
N_CHANNELS = 6
GAP_S = 0.015  # a step between time stamps longer than 1.5 samples is a gap (Live, added after the review)
BUFFER_SAMPLES = 128  # 1.28 s at 100 a second: the window (0.71 s) plus the finder's look-back and its latency


class StreamError(ValueError):
    """A window that can't be taken from the buffer, or samples the buffer can't hold."""


class RingBuffer:
    """The last `capacity` samples (6 channels, float32), as the watch would keep them. Sample n goes to row
    n mod capacity; `rows(first, count)` gives samples first .. first + count - 1 in order."""

    def __init__(self, capacity: int = BUFFER_SAMPLES):
        if capacity < N_SAMPLES + 1:
            raise StreamError(f"the buffer must hold at least {N_SAMPLES + 1} samples, not {capacity}")
        self.capacity = capacity
        self.data = np.zeros((capacity, N_CHANNELS), dtype=F32)
        self.count = 0  # samples pushed so far; the newest is sample count - 1

    def push(self, sample: np.ndarray) -> None:
        """One sample: gyro x, y, z (rad/s) then user acceleration x, y, z (g), rounded to float32."""
        self.data[self.count % self.capacity] = np.asarray(sample, dtype=np.float64).astype(F32)
        self.count += 1

    def rows(self, first: int, count: int) -> np.ndarray:
        """(count, 6) samples first .. first + count - 1, refused when any has left the buffer or not arrived."""
        if first < self.count - self.capacity or first + count > self.count or first < 0:
            raise StreamError(f"samples {first} to {first + count - 1} are not all in the buffer (it holds "
                              f"{max(0, self.count - self.capacity)} to {self.count - 1})")
        idx = (np.arange(first, first + count) % self.capacity)
        return self.data[idx]

    def bytes(self) -> int:
        return int(self.data.nbytes)


def window(rows: np.ndarray, fraction: float | np.float32) -> np.ndarray:
    """(6, 71) float32 window from buffer rows (72, 6): sample k = a + f * (b - a), a = rows[k], b = rows[k + 1]."""
    rows = np.asarray(rows, dtype=F32)
    if rows.shape != (N_SAMPLES + 1, N_CHANNELS):
        raise StreamError(f"a window needs {N_SAMPLES + 1} buffer rows of 6 channels, not {rows.shape}")
    f = F32(fraction)
    if not (F32(0.0) <= f < F32(1.0)):
        raise StreamError(f"the fraction past the sample must be in [0, 1), not {fraction}")
    a, b = rows[:-1], rows[1:]
    return (a + f * (b - a)).T.copy()


def contact_rows(contact_index: int) -> tuple[int, int]:
    """(first buffer sample, count) a window needs when contact lies just after sample contact_index."""
    return contact_index - CONTACT_INDEX, N_SAMPLES + 1


def _pair_outputs(X: np.ndarray, model: Model32, di: int) -> np.ndarray:
    """(84, windows, 71) float32 C of every kernel at dilation di (steps 1 and 2)."""
    d = int(model.dilations[di])
    n, _, L = X.shape
    members = model.members[di * mr.N_KERNELS:(di + 1) * mr.N_KERNELS]  # (84, 6) float32 0 or 1
    s = np.zeros((mr.N_KERNELS, n, L), dtype=F32)
    for c in range(N_CHANNELS):  # adding 0 for a channel the pair does not use leaves s exactly as it was
        s = s + members[:, c, None, None] * X[None, :, c, :]
    pad = 4 * d
    Y = np.zeros((mr.N_KERNELS, n, L + 2 * pad), dtype=F32)
    Y[:, :, pad:pad + L] = s
    w = model.kernel_weights  # (84, 9) float32
    C = w[:, 0, None, None] * Y[:, :, 0:L]
    for j in range(1, mr.KERNEL_LENGTH):
        C = C + w[:, j, None, None] * Y[:, :, j * d:j * d + L]
    return C


def counts(model: Model32, windows: np.ndarray) -> np.ndarray:
    """(windows, F) int: how many outputs lie strictly above each bias (step 3, before dividing)."""
    X = np.asarray(windows, dtype=F32)
    if X.ndim != 3 or X.shape[1:] != (N_CHANNELS, N_SAMPLES):
        raise StreamError(f"windows must be (n, 6, 71) float32, not {X.shape}")
    out = np.empty((X.shape[0], model.n_features), dtype=np.int64)
    for di in range(model.dilations.size):
        d = int(model.dilations[di])
        nf = int(model.features_per_dilation[di])
        start = model.offset(di)
        C = _pair_outputs(X, model, di)
        b = model.biases[start:start + mr.N_KERNELS * nf].reshape(mr.N_KERNELS, nf)
        padded = model.padded[di * mr.N_KERNELS:(di + 1) * mr.N_KERNELS]
        block = np.empty((X.shape[0], mr.N_KERNELS, nf), dtype=np.int64)
        for k in range(mr.N_KERNELS):
            Ck = C[k] if padded[k] else C[k][:, 4 * d:N_SAMPLES - 4 * d]
            block[:, k, :] = (Ck[:, None, :] > b[k][None, :, None]).sum(axis=2)
        out[:, start:start + mr.N_KERNELS * nf] = block.reshape(X.shape[0], -1)
    return out


def lengths(model: Model32) -> np.ndarray:
    """(F,) how many outputs each feature looks at: 71 for a padded pair, 71 - 8d otherwise."""
    out = np.empty(model.n_features, dtype=np.int64)
    for di in range(model.dilations.size):
        d, nf, start = int(model.dilations[di]), int(model.features_per_dilation[di]), model.offset(di)
        padded = model.padded[di * mr.N_KERNELS:(di + 1) * mr.N_KERNELS]
        out[start:start + mr.N_KERNELS * nf] = np.repeat(np.where(padded, N_SAMPLES, N_SAMPLES - 8 * d), nf)
    return out


def features(model: Model32, windows: np.ndarray) -> np.ndarray:
    """(windows, F) float32 PPV features (step 3)."""
    return counts(model, windows).astype(F32) / lengths(model).astype(F32)


def predict_from_counts(model: Model32, cnt: np.ndarray) -> np.ndarray:
    """(windows,) float32 predictions from PPV counts (steps 3 to 5)."""
    ppv = np.asarray(cnt).astype(F32) / lengths(model).astype(F32)
    z = (ppv - model.mean) / model.scale
    acc = np.zeros(z.shape[0], dtype=F32)
    w = model.weights
    for i in range(model.n_features):
        acc = acc + z[:, i] * w[i]
    return model.intercept + acc


def predict(model: Model32, windows: np.ndarray) -> np.ndarray:
    """(windows,) float32 PREDICTED target for each float32 window (6, 71)."""
    return predict_from_counts(model, counts(model, windows))


class Live:
    """The whole on-watch loop, one sample at a time: the ring buffer, the finder (finder.Streaming), and a
    prediction as soon as a decided contact's window is complete in the buffer (about 0.23 s after contact).
    push() returns the (Fire, float32 prediction) pairs completed by this sample.

    Gaps (added after the review): the buffer assumes one sample every 10 ms. When push() is given each sample's
    time stamp, a step longer than GAP_S between two samples marks a gap, and a contact whose 72 window rows span a
    gap gets no prediction: it goes to `refused`, never to a guess. (The other choice, resampling the watch's
    jittered stamps to an even grid as wrist/load.py does offline, is left to the port; jitter within GAP_S is
    taken as even spacing.) Without time stamps every step is taken as 10 ms."""

    def __init__(self, model: Model32, Q: np.ndarray | None = None, capacity: int = BUFFER_SAMPLES):
        from wristlive import finder

        self.model = model
        self.buffer = RingBuffer(capacity)
        self.finder = finder.Streaming() if Q is None else finder.Streaming(Q=Q)
        self.pending: list = []
        self.dropped: list = []  # contacts whose window had already left the buffer (never with the default size)
        self.refused: list = []  # contacts whose window spans a gap in the time stamps (added after the review)
        self._gaps: list[int] = []  # sample n such that the step from sample n - 1 to n was longer than GAP_S
        self._last_t: float | None = None

    def push(self, gyro: np.ndarray, acc_g: np.ndarray, t_s: float | None = None) -> list[tuple[object, np.float32]]:
        if t_s is not None:
            if self._last_t is not None and float(t_s) - self._last_t > GAP_S:
                self._gaps.append(self.buffer.count)
            self._last_t = float(t_s)
            self._gaps = [g for g in self._gaps if g > self.buffer.count - self.buffer.capacity]
        self.buffer.push(np.concatenate([np.asarray(gyro, dtype=np.float64), np.asarray(acc_g, dtype=np.float64)]))
        fire = self.finder.push(gyro, acc_g)
        if fire is not None:
            self.pending.append(fire)
        done = []
        for f in list(self.pending):
            first, count = contact_rows(f.index)
            if first + count > self.buffer.count:
                continue
            self.pending.remove(f)
            if first < 0 or first < self.buffer.count - self.buffer.capacity:
                self.dropped.append(f)
                continue
            if any(first < g < first + count for g in self._gaps):
                self.refused.append(f)
                continue
            win = window(self.buffer.rows(first, count), f.fraction)
            done.append((f, predict(self.model, win[None])[0]))
        return done


@dataclass(frozen=True)
class Budget:
    """What one prediction costs on the watch, counted from the model's own layout."""

    window_macs: int  # step W
    channel_adds: int  # step 1
    conv_macs: int  # step 2, every one of the nine taps, zeros included
    ridge_macs: int  # step 5
    comparisons: int  # step 3
    divisions: int  # ppv and z
    subtractions: int  # z
    weight_bytes: int  # float32 biases, mean, scale, weights, intercept, plus the small integer tables
    finder_bytes: int  # the finder's constant tables (float32)
    buffer_bytes: int  # the ring buffer
    scratch_bytes: int  # one pair's s and C, and the F features, while predicting

    @property
    def macs(self) -> int:
        """Multiply-adds and adds: steps W, 1, 2 and 5."""
        return self.window_macs + self.channel_adds + self.conv_macs + self.ridge_macs

    @property
    def all_ops(self) -> int:
        return self.macs + self.comparisons + self.divisions + self.subtractions


def budget(model: Model32, finder_bytes: int = 0) -> Budget:
    """Counts for one prediction with this model, the way the steps above are written."""
    F = model.n_features
    P = len(model.channel_sets)
    channel_adds = sum(len(s) for s in model.channel_sets) * N_SAMPLES
    conv = P * mr.KERNEL_LENGTH * N_SAMPLES
    comparisons = int(lengths(model).sum())
    tables = model.dilations.size * 2 * 2 + P * 1 + mr.N_KERNELS * 3  # dilations and counts (int16), channel
    # mask and padded flag per pair packed in one byte, and the three positions of each kernel (one byte each)
    weight_bytes = 4 * (4 * F + 1) + tables
    scratch = 4 * (2 * N_SAMPLES + F)
    return Budget(window_macs=2 * N_CHANNELS * N_SAMPLES, channel_adds=channel_adds, conv_macs=conv, ridge_macs=F,
                  comparisons=comparisons, divisions=2 * F, subtractions=F, weight_bytes=weight_bytes,
                  finder_bytes=finder_bytes, buffer_bytes=4 * N_CHANNELS * BUFFER_SAMPLES, scratch_bytes=scratch)


__all__ = ["BUFFER_SAMPLES", "Budget", "Live", "RingBuffer", "StreamError", "budget", "contact_rows", "counts",
           "features", "lengths", "predict", "predict_from_counts", "window"]
