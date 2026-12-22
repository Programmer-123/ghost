"""What a block's in-zone deliveries did differently from its misses: targetmode's statistics, unchanged. Owner: aryan.

The test is targetmode.stats.contrast (itself shotq contrast's statistics, pre-registered 13 Dec 2026), imported, not
copied, so the two can never drift apart: Cohen's d of in-zone against missed deliveries, a two-sided permutation p,
Bonferroni over the measures with enough values, and the held-out check over runs of deliveries in bowling order. A
measure "separates" only when p <= ALPHA / m and the held-out check passes. Below MIN_PER_GROUP (8) values in either
group it is "not enough data" and nothing is tested. Deliveries too close to call, and those with no pitching point,
are in neither group. Below the minimum, `leads` gives the largest untested gaps between the groups' medians (at
least LEAD_MIN in each): a place to look, never a finding.

The measures are a bowler's: four body numbers at release from a side-on phone, the bowling arm's peak rotation from
a watch, and the radar's pace. A session has whichever of them it was given (deliveries.py); none is required.
"""

from __future__ import annotations

from typing import Any

from targetmode import stats as tms

MEASURES = ("front_knee_deg", "release_height_m", "trunk_tilt_deg", "run_up_mps", "peak_arm_dps", "pace_kph")
# Each measure in plain words, the unit it is shown in, and the factor from its column's unit.
WORDS = {"front_knee_deg": ("front knee angle at release (bigger is straighter)", "deg", 1.0),
         "release_height_m": ("release height", "cm", 100.0),
         "trunk_tilt_deg": ("trunk tilt at release", "deg", 1.0),
         "run_up_mps": ("run-up speed", "m/s", 1.0),
         "peak_arm_dps": ("peak bowling-arm rotation (watch)", "deg/s", 1.0),
         "pace_kph": ("pace (radar)", "km/h", 1.0)}
MIN_PER_GROUP = tms.MIN_PER_GROUP
LEAD_MIN = tms.LEAD_MIN
ALPHA = tms.ALPHA
SEPARATES, NO_CLEAR, NOT_ENOUGH = tms.SEPARATES, tms.NO_CLEAR, tms.NOT_ENOUGH
Delivery = tms.Drive


def contrast(deliveries: list[tms.Drive], seed: int = 0, n_boot: int = tms.BOOT,
             n_perm: int = tms.PERM) -> dict[str, Any]:
    """targetmode's contrast on one block's in-zone deliveries against its misses, on the bowler's measures."""
    res = tms.contrast(deliveries, seed=seed, n_boot=n_boot, n_perm=n_perm, measures=MEASURES)
    res["test"] = res["test"].replace("shotq contrast's statistics (copied)", "targetmode's statistics (shotq "
                                      "contrast's, copied there)")
    return res


def leads(result: dict[str, Any], k: int = 2) -> list[dict[str, Any]]:
    return tms.leads(result, k)


def separating(result: dict[str, Any]) -> list[dict[str, Any]]:
    return tms.separating(result)


__all__ = ["ALPHA", "Delivery", "LEAD_MIN", "MEASURES", "MIN_PER_GROUP", "WORDS", "contrast", "leads", "separating"]
