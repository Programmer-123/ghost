"""synthview: synthetic back-wall court clips, a frozen video encoder's feature contract, and small heads.

The renderer draws MOCK clips of a forehand seen from behind (fusion.synth's 3D truth, numpy and opencv only),
with the exact contact frame and wrist point. An encoder turns a clip into one feature array (frames x dims,
float16) plus a small JSON; the STAND-IN encoder here is a fixed HOG, motion and colour map, and the Mac runner
writes the same contract from a real frozen encoder (never run here). Two heads learn the contact frame (T1) and
the hitting wrist's 2D point at contact (T2). validate checks the renderer, the heads and the domain gap, and runs
the pre-registered court test on real clips (PREDICTED) when a data session exists. Everything is report only:
nothing in the coach, the trials, the measuring code or the apps imports this package.
"""

from __future__ import annotations

REPORT_ONLY = True
MOCK, PREDICTED, MEASURED, ASSUMED = "MOCK", "PREDICTED", "MEASURED", "ASSUMED"
STAND_IN = "STAND-IN"
