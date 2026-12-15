"""The sport packs: squash (today's hit table) and seven toy worlds (MOCK). Owner: aryan.

Each sport is two files: <sport>.py declares the pack (features, outcomes, target, gates, blocks) and <sport>_world.py
holds its synthetic world, which exists only to test the plumbing. golf_iron and tennis_serve came first; the five
after them (tennis_forehand, badminton_smash, cricket_bowling, boxing_punch, javelin_throw) share toy.py's plumbing.
"""

from __future__ import annotations

from strike.kernel.pack import SportPack
from strike.packs import golf_iron, squash, tennis_serve
from strike.packs import badminton_smash, boxing_punch, cricket_bowling, javelin_throw, tennis_forehand

# the packs added after the first three, in order
NEW = ("tennis_forehand", "badminton_smash", "cricket_bowling", "boxing_punch", "javelin_throw")


def packs() -> dict[str, SportPack]:
    """Every pack, by name."""
    return {p.name: p for p in (squash.PACK, golf_iron.PACK, tennis_serve.PACK, tennis_forehand.PACK,
                                     badminton_smash.PACK, cricket_bowling.PACK, boxing_punch.PACK, javelin_throw.PACK)}


__all__ = ["NEW", "packs"]
