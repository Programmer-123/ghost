"""The two small heads on top of any encoder's features: T1 the contact frame, T2 the wrist's 2D point. Owner: aryan.

Both read only a FeatureSet (encoder.py), so a STAND-IN encoder and a real one go through exactly the same code.

T1, the contact frame. Each frame becomes a pooled descriptor (per channel: the mean, max and spread over cells,
and the means over a 3 x 3 split of the grid), plus its change since the previous frame. The descriptors are
standardised and reduced by PCA (both fitted on training frames only), stacked over a window of +-w frames, and a
logistic regression (balanced classes) scores "this is the contact frame". The clip's contact frame is the
argmax of the scores' log-odds smoothed with [1, 2, 1] / 4.

T2, the wrist's 2D point at a given frame. Each cell's channels are standardised and reduced by PCA (fitted on
training cells), then a cell is described by its 3 x 3 neighbourhood at that frame and at the frames either side,
plus its place in the grid. A logistic regression scores "the wrist is in this cell" (positives: the true cell;
negatives: random cells and the 8 neighbours), and a ridge regression from the winning cell's description gives
the point's offset inside it. Pixels are in the contract's input_size.

Settings (HeadSettings) were chosen on development seeds only (devtune.py), never on validate's seeds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge

from synthview.encoder import FeatureSet, check_contract


class HeadError(ValueError):
    """A head asked to fit or predict on data it can't use."""


@dataclass(frozen=True)
class HeadSettings:
    t1_window: int = 4
    t1_pca: int = 48
    t1_C: float = 0.01  # devtune.py chose these on development seeds (see the doc)
    t2_pca: int = 16
    t2_C: float = 0.01
    t2_negatives: int = 48
    t2_alpha: float = 10.0
    seed: int = 0


HEADS = HeadSettings()


# ---- T1 ---------------------------------------------------------------------------------------------------

def frame_descriptors(fs: FeatureSet) -> np.ndarray:
    """(frames, 24 * channels) pooled descriptors of one clip: the frame's own, then its change."""
    C = fs.cells()
    n, h, w, c = C.shape
    flat = C.reshape(n, h * w, c)
    parts = [flat.mean(axis=1), flat.max(axis=1), flat.std(axis=1)]
    for rows in np.array_split(np.arange(h), 3):
        for cols in np.array_split(np.arange(w), 3):
            parts.append(C[:, rows][:, :, cols].reshape(n, -1, c).mean(axis=1))
    d = np.concatenate(parts, axis=1)
    dd = np.vstack([np.zeros((1, d.shape[1]), np.float32), np.diff(d, axis=0)])
    return np.concatenate([d, dd], axis=1)


def _window(Z: np.ndarray, w: int) -> np.ndarray:
    n = len(Z)
    idx = np.clip(np.arange(n)[:, None] + np.arange(-w, w + 1)[None, :], 0, n - 1)
    return Z[idx].reshape(n, -1)


class ContactHead:
    """T1: one contact frame per clip."""

    def __init__(self, settings: HeadSettings = HEADS):
        self.s = settings
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.pca: PCA | None = None
        self.clf: LogisticRegression | None = None
        self.dims: int | None = None

    def _z(self, fs: FeatureSet) -> np.ndarray:
        D = frame_descriptors(check_contract(fs))
        if self.dims is not None and D.shape[1] != self.dims:
            raise HeadError("these features do not match the encoder the head was trained on")
        return self.pca.transform((D - self.mu) / self.sd)  # type: ignore[union-attr]

    def fit(self, sets: list[FeatureSet], contacts: list[int]) -> "ContactHead":
        if len(sets) != len(contacts) or len(sets) < 5:
            raise HeadError("T1 needs at least 5 training clips, each with its contact frame")
        Ds = [frame_descriptors(check_contract(fs)) for fs in sets]
        allD = np.vstack(Ds)
        self.dims = allD.shape[1]
        self.mu, self.sd = allD.mean(axis=0), allD.std(axis=0) + 1e-6
        k = min(self.s.t1_pca, allD.shape[1], allD.shape[0] - 1)
        self.pca = PCA(n_components=k, random_state=self.s.seed).fit((allD - self.mu) / self.sd)
        X, y = [], []
        for D, c in zip(Ds, contacts):
            Z = self.pca.transform((D - self.mu) / self.sd)
            X.append(_window(Z, self.s.t1_window))
            lab = np.zeros(len(D), int)
            lab[int(c)] = 1
            y.append(lab)
        self.clf = LogisticRegression(C=self.s.t1_C, class_weight="balanced", max_iter=2000)
        self.clf.fit(np.vstack(X), np.concatenate(y))
        return self

    def scores(self, fs: FeatureSet) -> np.ndarray:
        """Per-frame smoothed log-odds that the frame is the contact frame."""
        if self.clf is None:
            raise HeadError("fit T1 before predicting")
        s = self.clf.decision_function(_window(self._z(fs), self.s.t1_window))
        pad = np.concatenate([s[:1], s, s[-1:]])
        return 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]

    def predict(self, fs: FeatureSet) -> int:
        return int(np.argmax(self.scores(fs)))


# ---- T2 ---------------------------------------------------------------------------------------------------

def _neigh(Z: np.ndarray) -> np.ndarray:
    """(h, w, 9 p) each cell's 3 x 3 neighbourhood (edges repeated) of (h, w, p)."""
    P = np.pad(Z, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = Z.shape[:2]
    return np.concatenate([P[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)],
                          axis=-1)


class WristHead:
    """T2: the hitting wrist's 2D point at a given frame."""

    def __init__(self, settings: HeadSettings = HEADS):
        self.s = settings
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.pca: PCA | None = None
        self.clf: LogisticRegression | None = None
        self.off: Ridge | None = None
        self.grid: tuple[int, int] | None = None
        self.channels: int | None = None

    def _cells(self, fs: FeatureSet, frame: int) -> np.ndarray:
        """(h, w, d) each cell's description at `frame`."""
        C = check_contract(fs).cells()
        if self.grid is not None and (fs.grid != self.grid or fs.channels != self.channels):
            raise HeadError("these features do not match the encoder the head was trained on")
        n, h, w, c = C.shape
        if not 0 <= frame < n:
            raise HeadError(f"frame {frame} is outside the clip's {n} frames")
        parts = []
        for f in (frame - 1, frame, frame + 1):
            f = min(max(f, 0), n - 1)
            Z = self.pca.transform(((C[f].reshape(-1, c) - self.mu) / self.sd)).reshape(h, w, -1)  # type: ignore
            parts.append(_neigh(Z))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        xs, ys = (xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5
        pos = np.stack([xs, ys, xs * xs, ys * ys, xs * ys], axis=-1)
        return np.concatenate(parts + [pos], axis=-1)

    @staticmethod
    def _cell_size(fs: FeatureSet) -> tuple[float, float]:
        h, w = fs.grid
        W, H = fs.meta["input_size"]
        return float(W) / w, float(H) / h

    def fit(self, sets: list[FeatureSet], frames: list[int], points: list[np.ndarray]) -> "WristHead":
        if not (len(sets) == len(frames) == len(points)) or len(sets) < 5:
            raise HeadError("T2 needs at least 5 training clips, each with a frame and a wrist point")
        first = check_contract(sets[0])
        self.grid, self.channels = first.grid, first.channels
        rng = np.random.default_rng(self.s.seed)
        sample = []
        for fs, f in zip(sets, frames):
            C = fs.cells()[int(f)].reshape(-1, fs.channels)
            sample.append(C[rng.choice(len(C), size=min(len(C), 64), replace=False)])
        S = np.vstack(sample)
        self.mu, self.sd = S.mean(axis=0), S.std(axis=0) + 1e-6
        k = min(self.s.t2_pca, S.shape[1], S.shape[0] - 1)
        self.pca = PCA(n_components=k, random_state=self.s.seed).fit((S - self.mu) / self.sd)
        X, y, Xp, off = [], [], [], []
        h, w = self.grid
        for fs, f, pt in zip(sets, frames, points):
            D = self._cells(fs, int(f))
            cw, ch = self._cell_size(fs)
            gx = int(np.clip(np.floor(pt[0] / cw), 0, w - 1))
            gy = int(np.clip(np.floor(pt[1] / ch), 0, h - 1))
            X.append(D[gy, gx])
            y.append(1)
            Xp.append(D[gy, gx])
            off.append([(pt[0] - (gx + 0.5) * cw) / cw, (pt[1] - (gy + 0.5) * ch) / ch])
            neg = {(gy + dy, gx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if (dy or dx) and 0 <= gy + dy < h and 0 <= gx + dx < w}
            want = min(8 + self.s.t2_negatives, h * w - 1)  # all but the wrist's cell on a small grid
            while len(neg) < want:
                cell = (int(rng.integers(h)), int(rng.integers(w)))
                if cell != (gy, gx):
                    neg.add(cell)
            for cy, cx in neg:
                X.append(D[cy, cx])
                y.append(0)
        self.clf = LogisticRegression(C=self.s.t2_C, class_weight="balanced", max_iter=3000)
        self.clf.fit(np.array(X), np.array(y))
        self.off = Ridge(alpha=self.s.t2_alpha).fit(np.array(Xp), np.array(off))
        return self

    def predict(self, fs: FeatureSet, frame: int) -> np.ndarray:
        """(u, v) in the contract's input pixels."""
        if self.clf is None or self.off is None or self.grid is None:
            raise HeadError("fit T2 before predicting")
        D = self._cells(fs, frame)
        h, w = self.grid
        s = self.clf.decision_function(D.reshape(h * w, -1)).reshape(h, w)
        gy, gx = np.unravel_index(int(np.argmax(s)), s.shape)
        dx, dy = np.clip(self.off.predict(D[gy, gx][None])[0], -0.75, 0.75)
        cw, ch = self._cell_size(fs)
        return np.array([(gx + 0.5 + dx) * cw, (gy + 0.5 + dy) * ch])


__all__ = ["ContactHead", "HEADS", "HeadError", "HeadSettings", "WristHead", "frame_descriptors"]
