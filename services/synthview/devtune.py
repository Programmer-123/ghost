"""Choose the head settings on development seeds only, before validate's seeds are ever rendered. Owner: aryan.

    python -m synthview.devtune

Renders 200 MOCK clips from the development seeds (900000 to 900199, never used by validate): 140 to fit, 60 to
score. It tries a small grid for each head and prints the scores and the choice:

    T1  window +-w in {2, 4, 8} frames, PCA in {24, 48}, C in {0.01, 0.1}: the highest share within 2 frames,
        then the smaller mean absolute error, then the smaller window
    T2  PCA in {8, 16}, C in {0.01, 0.1}: the smallest median wrist error

The choice was copied into heads.HEADS before the first validate run (see the doc, section 3). Everything printed
is MOCK and scored on development seeds only.
"""

from __future__ import annotations

import itertools
import sys
import time
from dataclasses import replace

import cv2
import numpy as np

from synthview.encoder import standin_encode
from synthview.heads import HEADS, ContactHead, HeadSettings, WristHead
from synthview.render import render_clip
from synthview.settings import TRAIN, dev_seeds

N_FIT, N_SCORE = 140, 60


def main(argv: list[str] | None = None) -> int:
    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    data = []
    for s in dev_seeds(N_FIT + N_SCORE):
        c = render_clip(s, TRAIN)
        data.append((standin_encode(c.frames), c.truth.contact_frame, c.truth.wrist2d))
    fit, score = data[:N_FIT], data[N_FIT:]
    print(f"[MOCK, development seeds {dev_seeds(1)[0]} to {dev_seeds(1)[0] + N_FIT + N_SCORE - 1}, STAND-IN]")
    best1: tuple | None = None
    for w, k, C in itertools.product((2, 4, 8), (24, 48), (0.01, 0.1)):
        st = replace(HEADS, t1_window=w, t1_pca=k, t1_C=C)
        h = ContactHead(st).fit([d[0] for d in fit], [d[1] for d in fit])
        err = np.array([h.predict(d[0]) - d[1] for d in score])
        rate, mae = float(np.mean(np.abs(err) <= 2)), float(np.mean(np.abs(err)))
        print(f"T1 window {w} pca {k} C {C}: within 2 frames {rate:.3f}, mean abs error {mae:.2f} frames")
        key = (-rate, mae, w)
        if best1 is None or key < best1[0]:
            best1 = (key, st)
    best2: tuple | None = None
    for k, C in itertools.product((8, 16), (0.01, 0.1)):
        st = replace(HEADS, t2_pca=k, t2_C=C)
        h2 = WristHead(st).fit([d[0] for d in fit], [d[1] for d in fit], [d[2] for d in fit])
        e = np.array([np.linalg.norm(h2.predict(d[0], d[1]) - d[2]) for d in score])
        print(f"T2 pca {k} C {C}: median wrist error {np.median(e):.2f} px")
        if best2 is None or float(np.median(e)) < best2[0]:
            best2 = (float(np.median(e)), st)
    assert best1 is not None and best2 is not None
    s1, s2 = best1[1], best2[1]
    chosen = HeadSettings(t1_window=s1.t1_window, t1_pca=s1.t1_pca, t1_C=s1.t1_C, t2_pca=s2.t2_pca, t2_C=s2.t2_C)
    print(f"chosen (MOCK development seeds): {chosen}")
    print(f"in heads.HEADS now: {HEADS}; {'the same' if chosen == HEADS else 'DIFFERENT'}")
    print(f"{time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
