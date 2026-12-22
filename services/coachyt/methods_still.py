"""Methods that look at the four stills one by one and learn which of them can settle the question. Owner: aryan.

They train on every question that was ever put to the stills of the open channels, the ones nobody could answer too:
"can't tell" says when not to listen. `still` has the skeleton only. `still_eyes` also gets what an open picture model
sees at each joint, because a skeleton has no racket, no grip and no fingers. The clip's answer is the lean of its
stills, each counting by the square of its chance of being clear, together with the plain measurement counted the same
way.
"""

from __future__ import annotations

import warnings

import numpy as np

from coachyt import eyes, run, signals, simple, vocab
from coachyt.lab import Asked, Side, Spare, method, usual_over_time
from coachyt.methods_aim import KNOWS, weights
from coachyt.pack import AT

DEPTH = 64  # numbers kept of each description


def near_spots() -> np.ndarray:
    """(columns, spots): 1 where the picture spot belongs to the joints a measurement is made of. For the arms also
    the spots past the wrist, where the racket is."""
    names = ("ear", "shoulder", "elbow", "wrist", "finger", "hip", "knee", "ankle", "heel", "toe")
    joint = {AT[0]: "nose"}
    for side, first in (("hitting", 8), ("other", 7)):
        for name, j in zip(names, (first, *(first + k for k in (4, 6, 8, 12, 16, 18, 20, 22, 24)))):
            joint[AT[j]] = f"{name}:{side}"
    out = np.zeros((len(signals.COLUMNS), len(eyes.SPOTS)), np.float32)
    for c, (column, at) in enumerate(zip(signals.COLUMNS, signals.NEEDS)):
        out[c, [eyes.SPOTS.index(joint[a]) for a in at]] = 1
        if any(k in column for k in ("hand", "wrist", "elbow", "arm")):
            far = [i for i, s in enumerate(eyes.SPOTS) if s.startswith("past") and (
                ":" not in column or s.endswith(column.partition(":")[2]))]
            out[c, far] = 1
    return out


def questions(s: Side | Asked, usual: dict) -> dict[str, np.ndarray]:
    """body, ask and about for `stillnet`, in spreads from the usual body for each clip's sport and stroke."""
    mid, wide = (np.stack([usual[p][k] for p in s.place]) for k in (0, 1))
    n = len(s.lines3)
    ask, moments = np.zeros((n, 3, len(signals.COLUMNS)), np.float32), np.zeros((n, len(signals.READ)), np.float32)
    for i, ms in enumerate(s.lines3):
        ms = [m for m in ms if m[1] != "moves"]  # one still says nothing about how much something moves
        if not ms:
            continue
        for v, (c, m, fault, right, _) in zip(weights(ms, wide[i]), ms):
            k = signals.AT_COL[c]
            ask[i, 0, k] += v
            ask[i, 1:, k] = np.clip((np.array([fault, right]) - mid[i, k]) / wide[i, k], -5, 5)
            moments[i, signals.READ.index(m)] += v
    about = np.concatenate([simple.onehot(s.phase, len(run.PHASES)), simple.onehot(s.body, len(vocab.BODY_GROUPS)),
                            simple.onehot(s.sport, len(run.SPORTS)), moments,
                            np.nan_to_num(s.view, nan=0.4)[:, None]], 1).astype(np.float32)
    return {"body": np.clip((s.near - mid[:, None]) / wide[:, None], -4, 4).astype(np.float32), "ask": ask,
            "about": about}


def squeeze(seen: np.ndarray, train: np.ndarray, use: np.ndarray, depth: int = DEPTH, seed: int = 0) -> np.ndarray:
    """The descriptions of the clips `use`, cut to their `depth` strongest directions, which are found on the training
    clips alone: one set for the whole crop, one for the player's box, one for all the joints."""
    rng, out = np.random.default_rng(seed), np.zeros((len(use), *seen.shape[1:3], depth), np.float32)
    some = np.asarray(seen[np.sort(rng.choice(train, min(2000, len(train)), replace=False))], np.float32)
    some = some[np.isfinite(some[:, :, 0, 0])]
    ways = []
    for part in (slice(0, 1), slice(1, 2), slice(2, None)):
        a = some[:, part].reshape(-1, seen.shape[3])
        a = a[rng.choice(len(a), min(20000, len(a)), replace=False)]
        value, way = np.linalg.eigh(np.cov(a.T))
        ways.append((part, a.mean(0), way[:, ::-1][:, :depth] / np.sqrt(np.maximum(value[::-1][:depth], 1e-6))))
    for i in range(0, len(use), 500):
        block = np.asarray(seen[use[i:i + 500]], np.float32)
        for part, mean, way in ways:
            out[i:i + 500, :, part] = np.clip((block[:, :, part] - mean) @ way, -6, 6)
    return out


def _still(pictures: bool, copies: int = 1):
    def f(train: Side, test: Side, spare: Spare, seed: int) -> dict[str, np.ndarray]:
        from coachyt import stillnet

        usual, asked = usual_over_time(train), spare.asked
        asked = asked.take(np.flatnonzero([any(m[1] != "moves" for m in v) for v in asked.lines3]))
        a, b = questions(asked, usual), questions(test, usual)
        a["clip"], b["clip"] = asked.clip, test.clip
        if pictures:
            use = np.unique(np.r_[asked.clip, test.clip])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                kept = squeeze(spare.eyes, np.unique(asked.clip), use, seed=seed)
            for d in (a, b):
                d["clip"], d["eyes"] = np.searchsorted(use, d["clip"]), kept
        lean = np.zeros(len(test))
        for k in range(copies):
            net = stillnet.fit(a, asked.say, near_spots(), seed=seed * copies + k)
            way, clear, plain = stillnet.answer(net, b)
            lean += ((way + plain) * clear ** 2).sum(1) / np.maximum((clear ** 2).sum(1), 1e-9) / copies
        p = 1 / (1 + np.exp(-np.clip(lean, -30, 30)))
        return {"fault": np.c_[1 - p, p]}
    return f


method("still", knows=KNOWS)(_still(False))
method("still_eyes", knows=KNOWS)(_still(True))
method("still_eyes_3", knows=KNOWS)(_still(True, copies=3))
