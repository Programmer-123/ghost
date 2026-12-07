"""The sport packs: squash (today's hit table) and two toy worlds, golf_iron and tennis_serve (MOCK). Owner: aryan.

Each sport is two files: <sport>.py declares the pack (features, outcomes, target, gates, blocks) and <sport>_world.py
holds its synthetic world, which exists only to test the plumbing.
"""

from __future__ import annotations

from strike.kernel.pack import SportPack
from strike.packs import golf_iron, squash, tennis_serve


def packs() -> dict[str, SportPack]:
    """Every pack, by name."""
    return {p.name: p for p in (squash.PACK, golf_iron.PACK, tennis_serve.PACK)}


__all__ = ["packs"]
