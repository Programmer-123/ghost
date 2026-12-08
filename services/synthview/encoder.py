"""The feature contract, the STAND-IN encoder and a fake "real" encoder. Owner: aryan.

The contract (the same for every encoder, so the heads cannot tell them apart):

    FeatureSet.features   (frames, dims) float16, dims = grid_h * grid_w * channels, row-major (h, w, channel)
    FeatureSet.meta       {"encoder", "version", "label", "frames", "grid": [h, w], "channels", "dims",
                           "input_size": [w, h], "dtype": "float16", "report_only": true}

The STAND-IN encoder is a fixed, non-learned map, chosen before any head was trained. Each frame is shrunk to
320x180 and cut into a 32 x 18 grid of 10 x 10 pixel cells (20 x 20 at 640x360). Per cell, 14 channels:

    0-8   HOG: the share of the cell's Sobel gradient magnitude in each of 9 unsigned orientation bins
    9     log(1 + the cell's mean gradient magnitude)
    10    log(1 + the cell's mean absolute grey change since the previous frame) (0 on the first frame)
    11    mean brightness (R + G + B) / 765
    12-13 chroma (R - G) / (R + G + B) and (R + G - 2B) / (R + G + B)

A result with it says nothing about a real encoder's accuracy: it only shows that the harness, the heads and the
tests work. The fake encoder (random fixed features with another grid and dimension) exists to prove the head code
reads the grid from the contract and nothing else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from synthview import REPORT_ONLY, STAND_IN

STANDIN_NAME = "standin-hog-motion-colour"
STANDIN_VERSION = "1"
GRID = (18, 32)  # cells (h, w)
WORK = (320, 180)  # the shrunk frame (w, h)
CELL = 10
N_BINS = 9
CHANNELS = 14


class ContractError(ValueError):
    """Features that break the contract: wrong shape, wrong type, meta that does not match."""


@dataclass(frozen=True)
class FeatureSet:
    features: np.ndarray  # (frames, dims) float16
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def grid(self) -> tuple[int, int]:
        g = self.meta["grid"]
        return int(g[0]), int(g[1])

    @property
    def channels(self) -> int:
        return int(self.meta["channels"])

    def cells(self) -> np.ndarray:
        """(frames, grid_h, grid_w, channels) float32."""
        h, w = self.grid
        return self.features.astype(np.float32).reshape(len(self.features), h, w, self.channels)


def make_meta(encoder: str, version: str, label: str, frames: list[int], grid: tuple[int, int], channels: int,
              input_size: tuple[int, int]) -> dict[str, Any]:
    return {"encoder": encoder, "version": version, "label": label, "frames": [int(f) for f in frames],
            "grid": [int(grid[0]), int(grid[1])], "channels": int(channels), "dims": int(grid[0] * grid[1] * channels),
            "input_size": [int(input_size[0]), int(input_size[1])], "dtype": "float16", "report_only": REPORT_ONLY}


def check_contract(fs: FeatureSet) -> FeatureSet:
    """The feature set itself, or ContractError saying what is wrong."""
    need = ("encoder", "version", "label", "frames", "grid", "channels", "dims", "input_size", "dtype")
    missing = [k for k in need if k not in fs.meta]
    if missing:
        raise ContractError(f"the feature JSON lacks {missing}; every encoder must write them all")
    X = fs.features
    if not isinstance(X, np.ndarray) or X.dtype != np.float16 or X.ndim != 2:
        raise ContractError("features must be one (frames, dims) float16 array per clip")
    try:
        h, w = fs.grid
        c, dims = int(fs.meta["channels"]), int(fs.meta["dims"])
        n_frames = len(fs.meta["frames"])
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        raise ContractError(f"the feature JSON's grid, channels, dims or frames are not numbers: {exc}") from exc
    if min(h, w, c) < 1 or h * w * c != dims or X.shape[1] != dims:
        raise ContractError(f"dims {X.shape[1]} do not match grid {h}x{w} x {c} channels ({dims} in the JSON)")
    if X.shape[0] != n_frames:
        raise ContractError(f"{X.shape[0]} feature rows but the JSON names {n_frames} frames")
    if not np.isfinite(X).all():
        raise ContractError("features hold NaN or infinite values")
    if fs.meta["dtype"] != "float16":
        raise ContractError("the JSON must say dtype float16")
    return fs


def _cell_ids() -> np.ndarray:
    """(180, 320) the grid cell each pixel of the shrunk frame falls in."""
    yy, xx = np.mgrid[0:WORK[1], 0:WORK[0]]
    return (yy // CELL) * GRID[1] + xx // CELL


def standin_frame_maps(frames: np.ndarray) -> np.ndarray:
    """(n, 18, 32, 14) float32 STAND-IN cell features of (n, H, W, 3) uint8 BGR frames."""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ContractError("the STAND-IN encoder takes (frames, height, width, 3) uint8 BGR images")
    n = len(frames)
    gh, gw = GRID
    out = np.zeros((n, gh, gw, CHANNELS), np.float32)
    area = float(CELL * CELL)
    mags = np.empty((n, WORK[1], WORK[0]), np.float32)
    bins = np.empty((n, WORK[1], WORK[0]), np.int64)
    prev = None
    for k in range(n):
        small = cv2.resize(frames[k], WORK, interpolation=cv2.INTER_AREA)
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
        mags[k], ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        bins[k] = (ang * (N_BINS / 180.0)).astype(np.int64) % N_BINS
        col = cv2.resize(small.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        b_, g_, r_ = col[..., 0], col[..., 1], col[..., 2]
        tot = b_ + g_ + r_ + 1.0
        out[k, :, :, 11] = tot / 765.0
        out[k, :, :, 12] = (r_ - g_) / tot
        out[k, :, :, 13] = (r_ + g_ - 2.0 * b_) / tot
        if prev is not None:
            out[k, :, :, 10] = np.log1p(cv2.resize(cv2.absdiff(grey, prev), (gw, gh), interpolation=cv2.INTER_AREA))
        prev = grey
    index = ((np.arange(n)[:, None, None] * (gh * gw) + _cell_ids()[None]) * N_BINS + bins).ravel()
    hist = np.bincount(index, weights=mags.ravel(), minlength=n * gh * gw * N_BINS)
    hist = hist.reshape(n, gh, gw, N_BINS).astype(np.float32)
    total = hist.sum(axis=-1)
    out[..., :N_BINS] = hist / (total[..., None] + 1e-3 * area)
    out[..., 9] = np.log1p(total / area)
    return out


def standin_encode(frames: np.ndarray, frame_numbers: list[int] | None = None) -> FeatureSet:
    """The STAND-IN encoder: a fixed feature map, labelled STAND-IN."""
    maps = standin_frame_maps(frames)
    n, h, w = len(frames), frames.shape[1], frames.shape[2]
    nums = list(range(n)) if frame_numbers is None else list(frame_numbers)
    meta = make_meta(STANDIN_NAME, STANDIN_VERSION, STAND_IN, nums, GRID, CHANNELS, (w, h))
    return check_contract(FeatureSet(features=maps.reshape(n, -1).astype(np.float16), meta=meta))


FAKE_GRID = (9, 16)
FAKE_CHANNELS = 24


def fake_real_encode(frames: np.ndarray, frame_numbers: list[int] | None = None, seed: int = 7) -> FeatureSet:
    """A stand-in for a real encoder's output shape: a fixed random projection of each 40 x 40 pixel patch into
    24 channels on a 9 x 16 grid. Random and fixed (the seed), labelled FAKE; it tests the contract only."""
    frames = np.asarray(frames)
    n, H, W = frames.shape[:3]
    gh, gw = FAKE_GRID
    tiny = np.stack([cv2.resize(f, (gw * 4, gh * 4), interpolation=cv2.INTER_AREA) for f in frames])
    patches = tiny.reshape(n, gh, 4, gw, 4, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n, gh, gw, 48)
    proj = np.random.default_rng(seed).normal(size=(48, FAKE_CHANNELS)).astype(np.float32) / 255.0
    feats = np.tanh(patches.astype(np.float32) @ proj)
    nums = list(range(n)) if frame_numbers is None else list(frame_numbers)
    meta = make_meta("fake-real-encoder", "0", "FAKE", nums, FAKE_GRID, FAKE_CHANNELS, (W, H))
    return check_contract(FeatureSet(features=feats.reshape(n, -1).astype(np.float16), meta=meta))


__all__ = ["CHANNELS", "ContractError", "FAKE_CHANNELS", "FAKE_GRID", "FeatureSet", "GRID", "STANDIN_NAME",
           "STANDIN_VERSION", "check_contract", "fake_real_encode", "make_meta", "standin_encode",
           "standin_frame_maps"]
