"""The session plan: which block was told what, and which fix asks for which change. Owner: aryan.

The data days' plan is ten blocks: a normal block at each end and eight instructions between them. An
instruction is an intervention on the swing. INSTRUCTIONS says which feature each one is MEANT to move and which
way. It mirrors model/synthetic.py BLOCKS (a test checks the two agree) and was written before any court data.
A block whose name is in no plan is still an intervention, with no stated target (core.UNKNOWN).

An instruction is a compound treatment: "arm only" is planned to move two features, and any instruction may
move others as well. The first-stage table (analysis.py) shows what actually moved.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from coach.baseline import is_normal_block
from coach.rules_fix import FIX_COLUMNS
from coach.trial_design import FAULT_FIXES

from causal.core import NORMAL, UNKNOWN, CausalError


@dataclass(frozen=True)
class Instruction:
    name: str
    target: str  # the feature the instruction is meant to move
    sign: float  # +1 = the feature should go up, -1 = down
    also: tuple[str, ...]  # other features the plan itself expects to move
    words: str


INSTRUCTIONS: dict[str, Instruction] = {i.name: i for i in (
    Instruction("slow", "hand_speed_mps", -1.0, (), "swing slower"),
    Instruction("hard", "hand_speed_mps", +1.0, (), "swing harder"),
    Instruction("early", "hand_vs_front_foot_m", +1.0, (), "meet the ball early, further in front"),
    Instruction("late", "hand_vs_front_foot_m", -1.0, (), "meet the ball late, further back"),
    Instruction("open", "forearm_roll_deg", -1.0, (), "open the racket face (less forearm roll)"),
    Instruction("closed", "forearm_roll_deg", +1.0, (), "close the racket face (more forearm roll)"),
    Instruction("big-turn", "shoulder_turn_deg", +1.0, (), "turn the shoulders more"),
    Instruction("arm-only", "shoulder_turn_deg", -1.0, ("elbow_deg",), "hit with the arm only, little shoulder turn"),
)}
ALIASES = {"open-face": "open", "closed-face": "closed", "close": "closed", "big-shoulder-turn": "big-turn",
           "bigturn": "big-turn", "armonly": "arm-only", "arm": "arm-only", "fast": "hard", "soft": "slow"}
TARGET_FEATURES: tuple[str, ...] = tuple(dict.fromkeys(i.target for i in INSTRUCTIONS.values()))


def canonical(block: str) -> str:
    """A block's name in the plan's spelling: small letters, hyphens, a trailing count dropped ("Open 2" -> open)."""
    s = re.sub(r"[\s_]+", "-", str(block).strip().lower())
    s = re.sub(r"-?\d+$", "", s).strip("-")
    return ALIASES.get(s, s)


def kind_of(block: str, plan: dict[str, str] | None = None) -> str:
    """NORMAL, an instruction's name, or UNKNOWN. `plan` maps a block's own name to "normal" or an instruction,
    for a session whose blocks are named B01, B02 and so on."""
    if plan is not None and str(block) in plan:
        want = canonical(plan[str(block)])
        if want == NORMAL or is_normal_block(want):
            return NORMAL
        if want not in INSTRUCTIONS:
            raise CausalError(f"the plan gives block {block!r} the instruction {plan[str(block)]!r}, which is not "
                              f"one of {', '.join(INSTRUCTIONS)} or normal")
        return want
    if is_normal_block(block):
        return NORMAL
    c = canonical(block)
    return c if c in INSTRUCTIONS else UNKNOWN


def fix_changes() -> dict[str, tuple[str, float, str]]:
    """{fix: (feature it changes, sign of the change, the fault it names)} for every fix in the blind trial's
    map (coach.trial_design.FAULT_FIXES), with the feature and sign from coach.rules_fix.FIX_COLUMNS."""
    out = {}
    for fault, fixes in FAULT_FIXES.items():
        for fix in fixes:
            column, sign = FIX_COLUMNS[fix]
            if column is not None:
                out[fix] = (column, float(sign), fault)
    return out


__all__ = ["ALIASES", "INSTRUCTIONS", "Instruction", "TARGET_FEATURES", "canonical", "fix_changes", "kind_of"]
