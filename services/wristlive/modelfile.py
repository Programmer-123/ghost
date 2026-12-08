"""The plain model file: a fitted wristnet predictor and the contact finder as one versioned JSON document. Owner: aryan.

    export(model, finder_rule)   a dict ready for json.dumps: every number a plain JSON number, lossless
    load(doc)                    the same model back as float32 arrays, ready for wristlive.stream (a ModelError
                                 that says what is wrong when the document is damaged)
    to_wristnet(doc)             the same model back as wristnet's own float64 WristModel

The document holds everything a later Swift port needs and nothing it has to work out: the 84 kernels (as the
three positions that weigh 2), the dilations, each pair's channels and whether it pools over the zero-padded
output, the biases, the normalisation (each feature's training mean and spread), the ridge weights and intercept,
the window layout, what the model predicts, and the finder's rule. Floating values are written as the shortest
decimal that gives back the exact float64 value (Python's repr). A port reads each one as a Double and rounds it
to Float (round to nearest, ties to even); `crc32_float32` is the CRC-32 of those float32 values' little-endian
bytes, so a port can prove it read the same bits. Never commit a fitted model: tests fit a small one each time.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from wristnet import minirocket as mr
from wristnet import ridge
from wristnet.predictor import WristModel
from wristnet.windows import CHANNELS, CONTACT_INDEX, N_SAMPLES, POST_S, PRE_S, RATE_HZ, UNITS

FORMAT = "ghost-wristlive-model"
VERSION = 1
FLOAT_ARRAYS = ("biases", "mean", "scale", "weights")


class ModelError(ValueError):
    """A model document that can't be used: the message says what is wrong and how to get a good one."""


def crc32_float32(values: np.ndarray) -> int:
    """CRC-32 of the values rounded to float32, little-endian: a port checks its parse against this."""
    return zlib.crc32(np.asarray(values, dtype=np.float64).astype("<f4").tobytes()) & 0xFFFFFFFF


def _floats(values: np.ndarray) -> list[float]:
    out = [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]
    if not all(math.isfinite(v) for v in out):
        raise ModelError("the fitted model holds NaN or infinity: refit it on usable windows")
    return out


def export(model: WristModel, finder_rule: dict[str, Any] | None = None, label: str = "MOCK") -> dict[str, Any]:
    """The model (and the finder's rule, when given) as a plain JSON-ready dict. label: MOCK when it was fitted on
    simulated windows, MEASURED inputs otherwise; its predictions are always PREDICTED."""
    t = model.transform
    sk = t.skeleton
    r = model.ridge
    pairs = []
    for di in range(len(sk.dilations)):
        for k in range(mr.N_KERNELS):
            p = di * mr.N_KERNELS + k
            pairs.append({"dilation_index": di, "kernel": k, "channels": [int(c) for c in sk.channel_sets[p]],
                          "padded": bool(mr.uses_padding(di, k))})
    doc: dict[str, Any] = {
        "format": FORMAT, "version": VERSION, "report_only": True,
        "fitted_on": label, "predicts": {"target": model.target, "label": "PREDICTED", "n_train": model.n_train},
        "window": {"rate_hz": RATE_HZ, "pre_s": PRE_S, "post_s": POST_S, "n_samples": N_SAMPLES,
                   "contact_index": CONTACT_INDEX, "channels": list(CHANNELS), "units": list(UNITS)},
        "kernels": {"length": mr.KERNEL_LENGTH, "positions_of_2": mr.KERNEL_INDICES.tolist(),
                    "weight_2": 2.0, "weight_other": -1.0},
        "dilations": [int(d) for d in sk.dilations],
        "features_per_dilation": [int(n) for n in sk.features_per_dilation],
        "pairs": pairs,
        "n_features": int(sk.n_features),
        "biases": _floats(t.biases),
        "mean": _floats(r.scaler.mean),
        "scale": _floats(r.scaler.scale),
        "weights": _floats(r.weights),
        "intercept": float(r.intercept),
        "alpha": float(r.alpha),
        "alpha_index": int(r.alpha_index),
        "seed": int(t.seed),
        "crc32_float32": {name: crc32_float32(v) for name, v in
                          (("biases", t.biases), ("mean", r.scaler.mean), ("scale", r.scaler.scale),
                           ("weights", r.weights), ("intercept", np.array([r.intercept])))},
    }
    if finder_rule is not None:
        doc["finder"] = finder_rule
    return doc


@dataclass(frozen=True)
class Model32:
    """A model document read back: what the float32 streaming code needs, in feature order."""

    target: str
    fitted_on: str
    dilations: np.ndarray  # (D,) int
    features_per_dilation: np.ndarray  # (D,) int
    members: np.ndarray  # (pairs, 6) float32: 1 where a pair uses a channel
    channel_sets: tuple[tuple[int, ...], ...]
    padded: np.ndarray  # (pairs,) bool
    kernel_weights: np.ndarray  # (84, 9) float32
    biases: np.ndarray  # (F,) float32
    mean: np.ndarray  # (F,) float32
    scale: np.ndarray  # (F,) float32
    weights: np.ndarray  # (F,) float32
    intercept: np.float32
    finder: dict[str, Any] | None

    @property
    def n_features(self) -> int:
        return int(self.biases.size)

    def offset(self, di: int) -> int:
        return mr.N_KERNELS * int(self.features_per_dilation[:di].sum())


def _need(doc: dict[str, Any], key: str) -> Any:
    if key not in doc:
        raise ModelError(f"the model document has no {key!r}: export it again with wristlive.modelfile.export")
    return doc[key]


def _array32(doc: dict[str, Any], key: str, n: int) -> np.ndarray:
    raw = _need(doc, key)
    try:
        a64 = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ModelError(f"{key!r} in the model document is not a list of numbers: {exc}") from exc
    if a64.shape != (n,) or not np.isfinite(a64).all():
        raise ModelError(f"{key!r} must hold {n} finite numbers, not shape {a64.shape}")
    a32 = a64.astype(np.float32)
    want = (_need(doc, "crc32_float32") or {}).get(key)
    if want is not None and crc32_float32(a64) != want:
        raise ModelError(f"{key!r} does not match its CRC-32: the file was changed or damaged; export it again")
    return a32


def load(doc: dict[str, Any]) -> Model32:
    """A model document as float32 arrays (each number read as float64, then rounded to float32)."""
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise ModelError(f"this is not a {FORMAT} document")
    if doc.get("version") != VERSION:
        raise ModelError(f"model version {doc.get('version')!r} is not {VERSION}: export it again with this code")
    win = _need(doc, "window")
    if (win.get("n_samples"), win.get("contact_index"), tuple(win.get("channels", ()))) != \
            (N_SAMPLES, CONTACT_INDEX, CHANNELS):
        raise ModelError("the model's window layout is not wristnet's (71 samples, contact at 50, six channels)")
    try:
        dil = np.asarray(_need(doc, "dilations"), dtype=np.int64)
        fpd = np.asarray(_need(doc, "features_per_dilation"), dtype=np.int64)
        pairs = list(_need(doc, "pairs"))
        n = int(_need(doc, "n_features"))
        sets = tuple(tuple(int(c) for c in p["channels"]) for p in pairs)
        padded = np.array([bool(p["padded"]) for p in pairs])
        pos = np.asarray(doc["kernels"]["positions_of_2"], dtype=np.int64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError(f"the model document's layout is damaged ({exc}): export it again") from exc
    if dil.ndim != 1 or fpd.shape != dil.shape or len(pairs) != mr.N_KERNELS * dil.size \
            or n != mr.N_KERNELS * int(fpd.sum()) or pos.shape != (mr.N_KERNELS, 3):
        raise ModelError("the model's dilations, pairs and feature count disagree: export it again")
    if any(not s or min(s) < 0 or max(s) >= len(CHANNELS) or list(s) != sorted(set(s)) for s in sets):
        raise ModelError("a pair's channel list is empty, out of range or not sorted: export it again")
    members = np.zeros((len(pairs), len(CHANNELS)), dtype=np.float32)
    for p, s in enumerate(sets):
        members[p, list(s)] = 1.0
    kw = np.full((mr.N_KERNELS, mr.KERNEL_LENGTH), np.float32(doc["kernels"].get("weight_other", -1.0)),
                 dtype=np.float32)
    kw[np.arange(mr.N_KERNELS)[:, None], pos] = np.float32(doc["kernels"].get("weight_2", 2.0))
    intercept = np.float64(_need(doc, "intercept"))
    if not np.isfinite(intercept):
        raise ModelError("the model's intercept is not a finite number")
    want = (_need(doc, "crc32_float32") or {}).get("intercept")
    if want is not None and crc32_float32(np.array([intercept])) != want:
        raise ModelError("the intercept does not match its CRC-32: the file was changed or damaged")
    return Model32(target=str(doc.get("predicts", {}).get("target", "")), fitted_on=str(doc.get("fitted_on", "")),
                   dilations=dil, features_per_dilation=fpd, members=members, channel_sets=sets, padded=padded,
                   kernel_weights=kw, biases=_array32(doc, "biases", n), mean=_array32(doc, "mean", n),
                   scale=_array32(doc, "scale", n), weights=_array32(doc, "weights", n),
                   intercept=np.float32(intercept), finder=doc.get("finder"))


def to_wristnet(doc: dict[str, Any]) -> WristModel:
    """The document back as wristnet's float64 WristModel (the bias windows, used only when fitting, are empty)."""
    m = load(doc)  # checks the layout and the CRCs
    dil = m.dilations
    skel = mr.Skeleton(input_length=N_SAMPLES, n_channels=len(CHANNELS), dilations=dil,
                       features_per_dilation=m.features_per_dilation,
                       channel_sets=tuple(np.array(s, dtype=np.int64) for s in m.channel_sets),
                       levels=mr.quantile_levels(m.n_features),
                       members=mr.channel_members([np.array(s) for s in m.channel_sets], len(CHANNELS)))
    transform = mr.MiniRocket(skeleton=skel, biases=np.asarray(doc["biases"], dtype=np.float64),
                              bias_windows=np.zeros(0, dtype=np.int64), seed=int(doc.get("seed", 0)))
    scaler = ridge.Scaler(mean=np.asarray(doc["mean"], dtype=np.float64),
                          scale=np.asarray(doc["scale"], dtype=np.float64))
    rm = ridge.RidgeModel(scaler=scaler, weights=np.asarray(doc["weights"], dtype=np.float64),
                          intercept=float(doc["intercept"]), alpha=float(doc.get("alpha", 0.0)),
                          alpha_index=int(doc.get("alpha_index", 0)))
    return WristModel(transform=transform, ridge=rm, target=m.target, n_train=int(doc["predicts"].get("n_train", 0)))


__all__ = ["FORMAT", "Model32", "ModelError", "VERSION", "crc32_float32", "export", "load", "to_wristnet"]
