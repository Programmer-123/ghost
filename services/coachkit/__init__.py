"""coachkit: a small box for a tennis coach that reads ball speed by radar and joins it to the phone. Owner: aryan.

Report only: nothing in Ghost imports this package, and every output carries "report_only": true. The box stands
behind the player and gives launch speed. The phone stands behind the far baseline, where the balls land, and
rallytrack places the landings. `join` puts the two on one row per shot and `report` compares before with after.

No radar has been bought or read yet, so every number is MOCK (simulated) or PREDICTED (arithmetic) until one is.
docs/frontier/COACHKIT.md explains it.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread, set before numpy loads
    os.environ.setdefault(_var, "1")
