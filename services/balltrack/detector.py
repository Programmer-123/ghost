"""The learned ball finder: boosted trees on spot features, calibrated, with "not found" when unsure. Owner: aryan.

Training (fit): every spot of every training clip is labelled from the truth: a ball when its refined position is
within POS_PX of the ball's centre (the ball in view, wholly or partly), not a ball when the frame has no ball in
view or the spot is more than NEG_PX away. Spots in between are left out of training, so a label is never a
guess. The model is scikit-learn's HistGradientBoostingClassifier with fixed settings (TREES). It has no n_jobs: it
runs on OpenMP threads, so fitting and scoring run inside threadpoolctl.threadpool_limits(1) (threadpoolctl ships
with scikit-learn), one thread whatever OMP_NUM_THREADS says (added after the review).

Calibration (calibrate): on separate calibration clips, each frame's best spot (highest tree score) is right
when the frame has a ball in view and the spot is within RIGHT_PX (3 px) of its centre. An isotonic regression
from the tree score to "right" turns the score into a confidence. A frame whose best spot is below FIND_MIN
(50%) confidence says "not found"; a frame with no spot says "not found" too.

The model is small and is trained again whenever it is needed (tests, validate). It is never saved to a file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from balltrack.core import FIND_MIN, RIGHT_PX, BalltrackError
from balltrack.features import Spots, Window, find_spots, prepare
from balltrack.render import ABSENT, Clip

POS_PX = 2.0
NEG_PX = 4.0
TREES = {"max_iter": 150, "learning_rate": 0.1, "max_leaf_nodes": 15, "l2_regularization": 1.0,
         "early_stopping": False}


@dataclass
class Frames:
    """A window's per-frame answer: the best spot's position, its confidence and found or not."""

    xy: np.ndarray  # n x 2 (NaN where no spot)
    score: np.ndarray  # n: the tree score of the best spot (0 where none)
    conf: np.ndarray  # n: calibrated confidence (0 where none)
    found: np.ndarray  # n bool: conf >= FIND_MIN


@dataclass
class Model:
    trees: Any
    iso: Any = None
    n_train_spots: int = 0
    n_pos: int = 0
    info: dict[str, Any] = field(default_factory=dict)


_CONTROLLER: list[Any] = []


def one_thread() -> Any:
    """Every OpenMP and BLAS pool held to one thread while the trees fit or score. The controller is made once,
    after scikit-learn has loaded its OpenMP library, so each use does not scan the loaded libraries again."""
    import sklearn.ensemble  # noqa: F401  (loads the OpenMP library the controller must see)
    from threadpoolctl import ThreadpoolController

    if not _CONTROLLER:
        _CONTROLLER.append(ThreadpoolController())
    return _CONTROLLER[0].limit(limits=1)


def clip_spots(clip: Clip) -> tuple[Window, Spots]:
    win = prepare(clip.frames, clip.ball_px)
    return win, find_spots(win)


def labels(clip: Clip, spots: Spots) -> np.ndarray:
    """1 ball, 0 not a ball, -1 left out (between POS_PX and NEG_PX of the ball)."""
    out = np.zeros(spots.k.size, int)
    for m, (k, xy) in enumerate(zip(spots.k, spots.xy)):
        if clip.state[k] == ABSENT or not np.all(np.isfinite(clip.truth[k])):
            continue
        d = float(np.hypot(*(xy - clip.truth[k])))
        out[m] = 1 if d <= POS_PX else (-1 if d <= NEG_PX else 0)
    return out


def training_rows(clips: list[Clip]) -> tuple[np.ndarray, np.ndarray]:
    """The labelled spot rows (X, y) of training clips, spots left out of training dropped."""
    Xs, ys = [], []
    for c in clips:
        _, sp = clip_spots(c)
        y = labels(c, sp)
        keep = y >= 0
        Xs.append(sp.X[keep])
        ys.append(y[keep])
    return np.concatenate(Xs), np.concatenate(ys)


def fit_rows(X: np.ndarray, y: np.ndarray, seed: int) -> Model:
    """Train the trees on labelled rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    if y.sum() < 5 or (y == 0).sum() < 5:
        raise BalltrackError(f"too few training spots to learn from ({int(y.sum())} ball, {int((y == 0).sum())} "
                             "not ball): give more training clips")
    trees = HistGradientBoostingClassifier(random_state=int(seed), **TREES)
    with one_thread():
        trees.fit(X, y)
    return Model(trees=trees, n_train_spots=int(y.size), n_pos=int(y.sum()))


def fit(clips: list[Clip], seed: int, extra: tuple[np.ndarray, np.ndarray] | None = None) -> Model:
    """Train the trees on the training clips' spots, plus extra labelled rows (X, y) when given (--real: the
    spots of hand-clicked frames of other clips)."""
    X, y = training_rows(clips)
    if extra is not None and len(extra[1]):
        X, y = np.concatenate([extra[0], X]), np.concatenate([extra[1], y])
    return fit_rows(X, y, seed)


def best_per_frame(model: Model, win: Window, spots: Spots) -> tuple[np.ndarray, np.ndarray]:
    """(n x 2 best spot position, n tree score) for each frame of the window; NaN and 0 where none."""
    n = win.frames.shape[0]
    xy = np.full((n, 2), np.nan)
    score = np.zeros(n)
    if spots.k.size:
        with one_thread():
            s = model.trees.predict_proba(spots.X)[:, 1]
        for m in np.argsort(s):  # ascending, so the best spot of each frame is written last
            xy[spots.k[m]] = spots.xy[m]
            score[spots.k[m]] = s[m]
    return xy, score


def right(clip: Clip, xy: np.ndarray) -> np.ndarray:
    """Per frame: a ball in view and the point within RIGHT_PX of its centre."""
    ok = np.zeros(len(xy), bool)
    for k in range(len(xy)):
        if clip.state[k] != ABSENT and np.all(np.isfinite(xy[k])) and np.all(np.isfinite(clip.truth[k])):
            ok[k] = float(np.hypot(*(xy[k] - clip.truth[k]))) <= RIGHT_PX
    return ok


def calibration_spots(clips: list[Clip]) -> list[tuple[Clip, Window, Spots]]:
    return [(c, *clip_spots(c)) for c in clips]


def calibrate(model: Model, clips: list[Clip] | list[tuple[Clip, Window, Spots]]) -> Model:
    """Fit the isotonic map from tree score to the share of best spots that are right, on calibration clips
    (or their spots, worked out once by calibration_spots)."""
    from sklearn.isotonic import IsotonicRegression

    xs, ys = [], []
    for item in clips:
        c, win, sp = item if isinstance(item, tuple) else (item, *clip_spots(item))
        xy, s = best_per_frame(model, win, sp)
        has = np.isfinite(xy[:, 0])
        xs.append(s[has])
        ys.append(right(c, xy)[has].astype(float))
    x, y = np.concatenate(xs), np.concatenate(ys)
    if x.size < 10:
        raise BalltrackError("too few calibration frames with a spot: give more calibration clips")
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(x, y)
    model.iso = iso
    model.info["calibration_frames"] = int(x.size)
    return model


def detect(model: Model, frames: np.ndarray, ball_px: float) -> Frames:
    """The detector on one window of grey frames: each frame's best spot, its confidence, found or not."""
    if model.iso is None:
        raise BalltrackError("the model is not calibrated: call calibrate first")
    win = prepare(frames, ball_px)
    return detect_spots(model, win, find_spots(win))


def detect_spots(model: Model, win: Window, sp: Spots) -> Frames:
    """detect, on a window whose spots were already worked out."""
    if model.iso is None:
        raise BalltrackError("the model is not calibrated: call calibrate first")
    xy, s = best_per_frame(model, win, sp)
    conf = np.where(np.isfinite(xy[:, 0]), model.iso.predict(s), 0.0)
    return Frames(xy=xy, score=s, conf=conf, found=conf >= FIND_MIN)


def train(train_clips: list[Clip], cal_clips: list[Clip], seed: int,
          extra: tuple[np.ndarray, np.ndarray] | None = None) -> Model:
    """Fit on the training clips, calibrate on the calibration clips (never the same clips)."""
    if not train_clips or not cal_clips:
        raise BalltrackError("training needs training clips and separate calibration clips")
    if any(a is b for a in train_clips for b in cal_clips):
        raise BalltrackError("a clip is on both the training and the calibration side")
    return calibrate(fit(train_clips, seed, extra), cal_clips)


def click_rows(sp: Spots, k: int, click: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labelled rows from one hand-clicked frame k of a window's spots: spots within POS_PX of the click are the
    ball, those more than NEG_PX away are not. The window's other frames have no label and give no rows."""
    on = sp.k == k
    d = np.hypot(*(sp.xy[on] - np.asarray(click, float)).T) if on.any() else np.zeros(0)
    keep = (d <= POS_PX) | (d > NEG_PX)
    return sp.X[on][keep], (d[keep] <= POS_PX).astype(int)


__all__ = ["Frames", "Model", "NEG_PX", "POS_PX", "TREES", "best_per_frame", "calibrate", "calibration_spots",
           "click_rows", "clip_spots", "detect", "detect_spots", "fit", "fit_rows", "labels", "one_thread", "right",
           "train", "training_rows"]
