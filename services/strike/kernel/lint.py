"""Pack lint: what every sport pack must declare before the kernel trusts it. Owner: aryan.

    every feature   a unit, a sensor, and a cue for each direction
    changeable      a safe range (finite, low below high), at least one direction (+1 or -1), a largest step above
                    zero and a smallest step from zero up to the largest
    every outcome   a unit, a sensor, and what "better" means (one of pack.BETTER)
    names           unique, and never both a feature and an outcome
    target          a name, a unit, outcomes the pack has, an aim for each, and a finite loss at that aim
    gates           a flag and a reason
    blocks          at least one; each a unique name, an instruction, and only the pack's features
    world           at least one planted fault, each one of the world's candidates

lint returns the problems in plain words; an empty list means the pack is fine.
"""

from __future__ import annotations

import math

import numpy as np

from strike.kernel.pack import BETTER, SportPack


def _blank(text: object) -> bool:
    return not isinstance(text, str) or not text.strip()


def lint(pack: SportPack) -> list[str]:
    """Every problem with this pack, in plain words (empty when there is none)."""
    problems: list[str] = []
    if _blank(pack.name) or _blank(pack.title):
        problems.append("the pack needs a name and a title")
    names = list(pack.feature_names) + list(pack.outcome_names)
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        problems.append(f"names used more than once (as features or outcomes): {twice}")
    if not pack.features or not pack.outcomes:
        problems.append("the pack needs at least one feature and one outcome")
    for f in pack.features:
        for what, text in (("unit", f.unit), ("sensor", f.sensor), ("cue to lower it", f.cue_down),
                           ("cue to raise it", f.cue_up)):
            if _blank(text):
                problems.append(f"feature {f.name}: no {what}")
        if not f.changeable:
            continue
        r = f.safe_range
        if r is None:
            problems.append(f"feature {f.name}: the player can change it, but it has no safe range")
        elif len(r) != 2 or not all(math.isfinite(v) for v in r) or not r[0] < r[1]:
            problems.append(f"feature {f.name}: its safe range {r} is not two finite numbers, low then high")
        ways = f.directions
        if not ways or any(d not in (-1, 1) for d in ways) or len(set(ways)) != len(ways):
            problems.append(f"feature {f.name}: its directions {f.directions} must be +1, -1 or both, each once")
        if not f.max_step > 0:
            problems.append(f"feature {f.name}: its largest step must be above zero")
        if not 0 <= f.min_step <= f.max_step:
            problems.append(f"feature {f.name}: its smallest step must be from zero up to its largest step")
    for o in pack.outcomes:
        for what, text in (("unit", o.unit), ("sensor", o.sensor)):
            if _blank(text):
                problems.append(f"outcome {o.name}: no {what}")
        if o.better not in BETTER:
            problems.append(f"outcome {o.name}: 'better' is {o.better!r}, not one of {', '.join(BETTER)}")
    t = pack.target
    if _blank(t.name) or _blank(t.unit):
        problems.append("the target needs a name and a unit")
    strangers = [c for c in t.outcomes if c not in pack.outcome_names]
    if not t.outcomes or strangers:
        problems.append(f"the target's outcomes {list(t.outcomes)} must be some of the pack's outcomes")
    elif any(c not in t.aim for c in t.outcomes):
        problems.append(f"the target needs an aim for each of its outcomes {list(t.outcomes)}")
    else:
        try:
            at_aim = np.asarray(t.loss({c: np.array([float(t.aim[c])]) for c in t.outcomes}), dtype=float)
            if at_aim.shape != (1,) or not np.isfinite(at_aim).all():
                problems.append("the target's loss at its own aim is not one finite number")
        except (TypeError, ValueError, KeyError, ArithmeticError) as exc:
            problems.append(f"the target's loss fails at its own aim: {exc}")
    for g in pack.gates:
        if _blank(g.flag) or _blank(g.reason):
            problems.append(f"a gate needs a flag and a reason: {g}")
    if not pack.blocks:
        problems.append("the pack needs a block protocol (at least one block)")
    block_names = [b.name for b in pack.blocks]
    for b in pack.blocks:
        if _blank(b.name) or _blank(b.instruction):
            problems.append(f"block {b.name!r}: needs a name and an instruction")
        if block_names.count(b.name) > 1:
            problems.append(f"block {b.name!r}: the name is used more than once")
        strangers = [v for v in b.varies if v not in pack.feature_names]
        if strangers:
            problems.append(f"block {b.name!r}: varies {strangers}, which are not features of the pack")
    faults, candidates = getattr(pack.world, "faults", ()), getattr(pack.world, "candidates", ())
    if not faults:
        problems.append("the pack's world plants no faults, so the fix search can't be checked")
    elif any(f not in candidates for f in faults):
        problems.append(f"the world's faults {list(faults)} must all be among its candidates {list(candidates)}")
    return problems


__all__ = ["lint"]
