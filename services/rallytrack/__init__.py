"""rallytrack: the ball in a tennis rally from one phone behind one baseline, one row per shot. Owner: aryan.

Report only: nothing in Ghost imports this package, and every output carries "report_only": true. A phone on a fixed
mount behind one baseline films the rally; the court is clicked once per session; the phone's own sound and, when
there, the Ghost player's Apple Watch add the hit and bounce instants. Offline, after the session, rallytrack gives
one row per shot: the hit instant and who hit, the first bounce's instant and court point with an honest ellipse,
and the call (in, out or unsure). Tennis singles first; the sport numbers sit in sport.py so cricket can follow.

`python -m rallytrack validate --synthetic` reads the registered MOCK bars; `--real` is NOT RUN until hand clicks
exist; `python -m rallytrack run <session>` (or `run --mock`) makes the rows. docs/frontier/RALLYTRACK.md explains it.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread, set before numpy loads
    os.environ.setdefault(_var, "1")
