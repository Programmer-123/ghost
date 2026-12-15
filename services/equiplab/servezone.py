"""Each tennis serve in its called target's zone, or not: serve's zone rule, copied. Owner: aryan.

Copied from serve/zone.py and serve/targets.py (aryan's serve package), with credit, because serve's own isolation
test forbids any importer. A zone is the box a serve's called target (wide, T or body) was given in the serve
table's assumed.target_zones; a zone is cut off at the box's lines (lines are in). Along each axis the margin is
the distance inside the zone's nearer edge, and the verdict is shotq's rule with CLOSE_K sigma of the landing's
own uncertainty (landing_sd_x_m across, landing_sd_y_m along): pass when margin >= CLOSE_K x SD, fail when
margin <= -CLOSE_K x SD, else unsure.

- in: both axes pass. miss: either fails, or the serve is called net. unsure: too close to call, never counted
  in. no_bounce: no landing and not called net, so nothing to judge.

verdict and margins are serve's word for word, and Zone's edges are serve.targets.Zone's; tests/test_servezone.py
checks them against serve's text, and runs `python -m serve mock --targets --run` in its own process to check
that this copy gives serve's own counts per zone on serve's own MOCK table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# serve/court.py and serve/targets.py, copied
CENTRE_LINE_HALF_M = 0.025
BOX_WIDTH_M = 8.23 / 2.0
SERVICE_FROM_NET_M = 6.40
STANDARD_HALF_M = (0.50, 0.75)
SIDE_MIN_M, SIDE_MAX_M = -CENTRE_LINE_HALF_M, BOX_WIDTH_M
DEPTH_MAX_M = SERVICE_FROM_NET_M
# serve/zone.py, copied
CLOSE_K = 2.0
IN, MISS, UNSURE, NO_BOUNCE = "in", "miss", "unsure", "no_bounce"
SIDES = ("deuce", "ad")


class ZoneError(ValueError):
    """A target zone that is not a zone in a service box."""


@dataclass(frozen=True)
class Zone:
    """One called target's zone: its middle and half sizes in box coordinates (serve.targets.Zone's edges)."""
    block: str
    side: str
    from_centre_m: float
    from_net_m: float
    half_width_m: float = STANDARD_HALF_M[0]
    half_depth_m: float = STANDARD_HALF_M[1]

    @property
    def side_lo(self) -> float:
        return max(self.from_centre_m - self.half_width_m, SIDE_MIN_M)

    @property
    def side_hi(self) -> float:
        return min(self.from_centre_m + self.half_width_m, SIDE_MAX_M)

    @property
    def depth_lo(self) -> float:
        return max(self.from_net_m - self.half_depth_m, 0.0)

    @property
    def depth_hi(self) -> float:
        return min(self.from_net_m + self.half_depth_m, DEPTH_MAX_M)


def _f(x: Any) -> float | None:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def verdict(margin: float, unc: float) -> str:
    """shotq's verdict rule, with unc = CLOSE_K x SD."""
    return "pass" if margin >= unc else "fail" if margin <= -unc else "unsure"


def margins(side_m: float, depth_m: float, z: Zone) -> tuple[float, float]:
    """(across, along): how far inside the zone's nearer edge the landing is on each axis (negative: outside)."""
    return min(side_m - z.side_lo, z.side_hi - side_m), min(depth_m - z.depth_lo, z.depth_hi - depth_m)


def zone_from(name: str, entry: Any) -> Zone:
    """One zone from a serve table's assumed.target_zones entry (serve.targets.parse_entry wrote and checked it)."""
    if not isinstance(entry, dict):
        raise ZoneError(f"target zone {name}: expected side, from_centre_m and from_net_m (got {entry!r})")
    side = str(entry.get("side") or "").strip().lower()
    x, y = _f(entry.get("from_centre_m")), _f(entry.get("from_net_m"))
    hw = _f(entry.get("half_width_m", STANDARD_HALF_M[0]))
    hd = _f(entry.get("half_depth_m", STANDARD_HALF_M[1]))
    if side not in SIDES or None in (x, y, hw, hd) or not (hw > 0 and hd > 0):
        raise ZoneError(f"target zone {name}: not a zone in a service box ({entry!r})")
    return Zone(name, side, x, y, hw, hd)


def judge(row: dict[str, Any], z: Zone, k: float = CLOSE_K) -> str:
    """in, miss, unsure or no_bounce for one serve table row against its zone (module doc)."""
    if row.get("in_out") == "net":
        return MISS
    side_m, depth_m = _f(row.get("landing_side_m")), _f(row.get("landing_depth_m"))
    if side_m is None or depth_m is None:
        return NO_BOUNCE
    sd_x, sd_y = _f(row.get("landing_sd_x_m")) or 0.0, _f(row.get("landing_sd_y_m")) or 0.0
    m_side, m_depth = margins(side_m, depth_m, z)
    v_side, v_depth = verdict(m_side, k * sd_x), verdict(m_depth, k * sd_y)
    if v_side == v_depth == "pass":
        return IN
    if "fail" in (v_side, v_depth):
        return MISS
    return UNSURE


__all__ = ["CLOSE_K", "IN", "MISS", "NO_BOUNCE", "UNSURE", "Zone", "ZoneError", "judge", "margins", "verdict",
           "zone_from"]
