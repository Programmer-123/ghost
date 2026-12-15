"""Kit tiers per measure: what the player must have for a measure to count, and "not measured" when they lack it.
Owner: aryan.

A tier names the items it needs. A player's kit is the set of items they have. A measure whose tier the kit does
not cover is reported as NOT MEASURED with no value, even when a number was handed in: it is never guessed and
never carried over from another source.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

KIT_TIERS: dict[str, frozenset[str]] = {
    "phone": frozenset({"phone"}),
    "phone+watch": frozenset({"phone", "watch"}),
    "phone+tape": frozenset({"phone", "tape"}),
    "second_camera": frozenset({"phone", "second_camera"}),
    "launch_monitor": frozenset({"launch_monitor"}),
    "radar": frozenset({"radar"}),
    "bat_sensor": frozenset({"bat_sensor"}),
    "bag_sensor": frozenset({"bag_sensor"}),
    "marked_ball": frozenset({"phone", "marked_ball"}),
    # a v1 pack's sensor the adapter could not place: it counts only when the kit names that exact sensor
    "other": frozenset(),
}
KIT_ITEMS: frozenset[str] = frozenset().union(*KIT_TIERS.values())
NOT_MEASURED = "NOT MEASURED"


def needs(tier: str, sensors: Iterable[str] = ()) -> frozenset[str]:
    """The items a tier needs; for "other", the measure's own sensors."""
    if tier not in KIT_TIERS:
        raise ValueError(f"kit tier {tier!r} is not one of {', '.join(KIT_TIERS)}")
    return frozenset(sensors) if tier == "other" else KIT_TIERS[tier]


def covered(tier: str, kit: Iterable[str], sensors: Iterable[str] = ()) -> bool:
    """Does this kit cover the tier?"""
    want = needs(tier, sensors)
    return bool(want) and want <= frozenset(kit)


@dataclass(frozen=True)
class MeasureReading:
    """One measure as the core reports it: a value with its label, or NOT MEASURED with the reason."""

    id: str
    unit: str
    value: float | None
    label: str  # the value's label, or NOT MEASURED
    reason: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "unit": self.unit, "value": self.value, "label": self.label, "reason": self.reason}


def readings(measures: Iterable[Any], kit: Iterable[str],
             values: Mapping[str, tuple[float | None, str]]) -> list[MeasureReading]:
    """Each measure (anything with id, unit, kit and sensors) as a reading. values maps a measure id to (value,
    label). A measure the kit does not cover, or one with no value, is NOT MEASURED."""
    have = frozenset(kit)
    out = []
    for m in measures:
        if not covered(m.kit, have, m.sensors):
            missing = sorted(needs(m.kit, m.sensors) - have)
            out.append(MeasureReading(m.id, m.unit, None, NOT_MEASURED,
                                      f"needs the {m.kit} kit; missing {', '.join(missing) or 'a sensor'}"))
            continue
        got = values.get(m.id)
        if got is None or got[0] is None:
            out.append(MeasureReading(m.id, m.unit, None, NOT_MEASURED, "no value for this strike"))
        else:
            out.append(MeasureReading(m.id, m.unit, float(got[0]), got[1]))
    return out


__all__ = ["KIT_ITEMS", "KIT_TIERS", "MeasureReading", "NOT_MEASURED", "covered", "needs", "readings"]
