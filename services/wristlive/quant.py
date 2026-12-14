"""An int8 variant of the model, as a REPORT: how much smaller, and how much worse. Owner: aryan.

The normalisation is folded into the ridge weights (float64, once): v_i = w_i / scale_i and
c = intercept - sum_i mean_i v_i, so a prediction is c + sum_i ppv_i v_i. The v_i are then rounded to int8 with
one step for the whole vector: step = max |v_i| / 127, q_i = round(v_i / step). A prediction is
c + step * (sum_i ppv_i q_i), in float32, summed in feature order. The biases stay float32: they are thresholds
on float32 outputs, and rounding them would change which outputs count. Nothing here is a pass bar.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from wristlive import stream
from wristlive.modelfile import Model32

F32 = np.float32


@dataclass(frozen=True)
class Int8Model:
    q: np.ndarray  # (F,) int8
    step: np.float32
    c: np.float32
    base: Model32  # the float32 model whose biases and layout it keeps

    def weight_bytes(self) -> int:
        """int8 weights, float32 biases, the step and c, and the same small integer tables as the float32 model."""
        F = self.q.size
        full = stream.budget(self.base).weight_bytes
        return full - 4 * (4 * F + 1) + (F + 4 * F + 8)

    def folded_float32_bytes(self) -> int:
        """The same model with the scaling folded in but the weights kept float32 (added after the review): float32
        weights and biases and c, so the share of int8's saving that is only the folding can be seen."""
        F = self.q.size
        full = stream.budget(self.base).weight_bytes
        return full - 4 * (4 * F + 1) + (4 * F + 4 * F + 4)


def quantise(model: Model32, doc: dict) -> Int8Model:
    """The int8 variant of a model document (doc is the exported JSON, read in float64 for the folding)."""
    w = np.asarray(doc["weights"], dtype=np.float64)
    scale = np.asarray(doc["scale"], dtype=np.float64)
    mean = np.asarray(doc["mean"], dtype=np.float64)
    v = w / scale
    c = float(doc["intercept"]) - float(mean @ v)
    top = float(np.abs(v).max())
    step = top / 127.0 if top > 0 else 1.0
    q = np.clip(np.rint(v / step), -127, 127).astype(np.int8)
    return Int8Model(q=q, step=F32(step), c=F32(c), base=model)


def predict(m: Int8Model, counts: np.ndarray) -> np.ndarray:
    """(windows,) float32 predictions of the int8 variant from PPV counts (stream.counts)."""
    ppv = np.asarray(counts).astype(F32) / stream.lengths(m.base).astype(F32)
    q32 = m.q.astype(F32)
    acc = np.zeros(ppv.shape[0], dtype=F32)
    for i in range(q32.size):
        acc = acc + ppv[:, i] * q32[i]
    return m.c + m.step * acc


__all__ = ["Int8Model", "predict", "quantise"]
