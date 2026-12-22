"""deliverytrack: one cricket delivery at a time from one phone behind the bowler, one row per delivery. Owner: aryan.

Report only: nothing in Ghost imports this package, and every output carries "report_only": true. A phone on a fixed
mount behind the bowler's stumps films the nets; the pitch's crease corners are clicked once per session; the phone's
own sound and, when there, the bowler's Apple Watch add the pitch, bat and release instants. Offline, after the
session, deliverytrack gives one row per delivery: the pitching point with an honest 2 x 2 covariance, the pitch and
release instants, the release speed with its SD, and the good length call (in, out or unsure). It is the cricket
sibling of rallytrack; the pieces it shares with rallytrack are copied with the source named (rallytrack's own test
forbids any import of rallytrack from outside it).

`python -m deliverytrack validate --synthetic` reads the registered MOCK bars (BARS.md); `--real` is NOT RUN until
hand marks exist; `python -m deliverytrack run <session>` (or `run --mock`) makes the rows.
docs/frontier/DELIVERYTRACK.md explains it.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread, set before numpy loads
    os.environ.setdefault(_var, "1")
