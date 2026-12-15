"""The v1 adapter: a v1 SportPack as a PackV2, with the v1 pack kept inside so the v1 kernel still runs on it.
Owner: aryan.

    v1 Feature  -> Measure (role feature): unit, sensor, kit tier from the sensor's words (or "other")
    v1 Outcome  -> Measure (role outcome), its "better" kept
    v1 Gate     -> QualityGuard (the same flag, value, reason and default)
    target, blocks, world, cues, safe ranges and steps stay on the v1 pack (PackV2.v1)

A v1 pack names no events, rules, faults, physics or levels, so the adapter adds none: one skill named after the
pack, with one event of the type the caller gives (the adapter never guesses it). The v1 pack is not changed.
"""

from __future__ import annotations

from strike.kernel.contact import EVENT_TYPES
from strike.kernel.pack import SportPack
from strike.kernel.pack_v2 import Guards, Measure, PackError, PackV2, Physics, QualityGuard, Skill

# sensor words -> kit tier, first match wins; the words name kit, never a sport
KIT_WORDS: tuple[tuple[str, str], ...] = (("launch monitor", "launch_monitor"), ("radar", "radar"),
                                          ("second camera", "second_camera"), ("watch", "phone+watch"),
                                          ("phone video", "phone"))


def kit_for(sensor: str) -> str:
    """The kit tier a v1 sensor's words point to, or "other" when none fits."""
    words = sensor.lower()
    for key, tier in KIT_WORDS:
        if key in words:
            return tier
    return "other"


def from_v1(pack: SportPack, event_type: str) -> PackV2:
    """The v1 pack as a PackV2. event_type is the kind of its one event (contact.EVENT_TYPES)."""
    if event_type not in EVENT_TYPES:
        raise PackError(f"event type {event_type!r} is not one of {', '.join(EVENT_TYPES)}")
    measures = tuple(Measure(id=f.name, unit=f.unit, event=event_type, sensors=(f.sensor,), kit=kit_for(f.sensor),
                             confidence="unstated", how="from the v1 pack", role="feature")
                     for f in pack.features)
    measures += tuple(Measure(id=o.name, unit=o.unit, event=event_type, sensors=(o.sensor,), kit=kit_for(o.sensor),
                              confidence="unstated", how="from the v1 pack", role="outcome", better=o.better)
                      for o in pack.outcomes)
    guards = Guards(quality=tuple(QualityGuard(g.flag, g.value, g.reason, g.default) for g in pack.gates))
    return PackV2(pack=pack.name, version=2, sport=pack.title, skills=(Skill(pack.name, pack.title, True,
                                                                               (event_type,), (event_type,)),),
                  measures=measures, rules=(), faults=(), physics=Physics(), capture={},
                  levels={"all": "not stated in the v1 pack"}, style_inputs=(), guards=guards,
                  status="adapted from a v1 pack", origin="v1", v1=pack)


__all__ = ["KIT_WORDS", "from_v1", "kit_for"]
