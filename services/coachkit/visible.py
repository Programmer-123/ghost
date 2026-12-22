"""Can the radar see this ball at all? The arithmetic, before any money is spent. Owner: aryan.

For each ball and board: the chance-of-reading range from the radar equation. PREDICTED, from makers' figures and
ASSUMED ball materials; the two makers' claims for the same board are 14 dB apart, which is a factor of 2.3 in range.
"""

from __future__ import annotations

import math
from typing import Any

from . import mie, parts

NEED_DB = 10.0  # in one 19 ms piece, for a piece that clearly shows the ball
PIECE_S = 0.0192


def reach_m(link_db: float, rcs_dbsm: float) -> float:
    """How far away one piece still clears the noise by NEED_DB, on the beam's middle."""
    return 10.0 ** ((link_db + rcs_dbsm + 10.0 * math.log10(PIECE_S) - NEED_DB) / 40.0)


def table() -> list[dict[str, Any]]:
    out = []
    for board in (parts.OPS243A, parts.OPS243A_LOW, parts.XBAND):
        for ball in ("golf", "tennis", "squash"):
            lo, mid, hi = mie.spread(ball, board.f_hz)
            out.append({"board": board.name, "from": board.link_from, "ghz": board.f_hz / 1e9, "ball": ball,
                        "rcs_dbsm": [round(x, 1) for x in (lo, mid, hi)],
                        "reach_m": [round(reach_m(board.link_db, x), 1) for x in (lo, mid, hi)]})
    return out


def text() -> str:
    rows = [f"{'board':<22}{'going by':<30}{'ball':<8}{'echo, dB of 1 m2 (dim/middle/bright)':<40}reach, m"]
    for r in table():
        rows.append(f"{r['board']:<22}{r['from']:<30}{r['ball']:<8}"
                    f"{' / '.join(f'{x:.0f}' for x in r['rcs_dbsm']):<40}"
                    f"{' / '.join(f'{x:.1f}' for x in r['reach_m'])}")
    rows.append("PREDICTED. No ball or board has been measured. The box stands about 2.5 m behind the hit and needs "
                "to follow the ball for 2 to 3 m more.")
    return "\n".join(rows)
