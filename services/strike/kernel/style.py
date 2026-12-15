"""Style inputs and own-best targets. Owner: aryan.

A player's style (grip, stance, hand, action type) is their own choice. It picks which of a pack's rules apply
(a rule's `when`), and never sets a target from a textbook. A style target comes only from the player's own best
strikes, by outcome: the median of the measure over the best share of them. Its label follows the strikes' labels
(MOCK when any is MOCK).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from strike.kernel.labels import MEASURED, MOCK, Labelled
from strike.kernel.pack_v2 import PackError, PackV2, Rule


def check_style(pack: PackV2, style: Mapping[str, str]) -> None:
    """Refuse a style input the pack does not have, or a choice it does not offer."""
    inputs = {s.id: s for s in pack.style_inputs}
    for key, choice in style.items():
        if key not in inputs:
            raise PackError(f"the {pack.pack} pack has no style input {key!r}; it has {', '.join(inputs) or 'none'}")
        if choice not in inputs[key].choices:
            raise PackError(f"style input {key}: {choice!r} is not one of {', '.join(inputs[key].choices)}")


def applies(rule: Rule, style: Mapping[str, str]) -> bool:
    """A rule applies unless its `when` names a style input whose given choice is not listed. A style input the
    player has not given leaves the rule in (it is not narrowed by a guess)."""
    return all(style.get(k) is None or style[k] in choices for k, choices in rule.when.items())


def applicable_rules(pack: PackV2, style: Mapping[str, str], level: str | None = None) -> tuple[Rule, ...]:
    """The pack's rules that apply to this player's style (and level, when given)."""
    check_style(pack, style)
    return tuple(r for r in pack.rules if applies(r, style)
                 and (level is None or "all" in r.levels or level in r.levels))


def own_best_target(values: Sequence[Any], outcomes: Sequence[Any], better: str, unit: str,
                    labels: Sequence[str], share: float = 0.25, least: int = 3) -> Labelled:
    """The median of `values` over the best `share` of strikes by outcome (better: "higher" or "lower").

    Strikes with a missing value or outcome are left out. Fewer than `least` best strikes give no target
    (value None): it is never filled in from elsewhere."""
    if better not in ("higher", "lower"):
        raise PackError(f"own best needs better to be higher or lower, got {better!r}")
    if not 0 < share <= 1:
        raise PackError("share must be above 0 and at most 1")
    v = np.asarray([np.nan if x is None else float(x) for x in values], dtype=float)
    o = np.asarray([np.nan if x is None else float(x) for x in outcomes], dtype=float)
    if v.shape != o.shape or len(labels) != v.size:
        raise PackError("values, outcomes and labels must have one entry per strike")
    ok = np.isfinite(v) & np.isfinite(o)
    label = MOCK if MOCK in labels else MEASURED
    n_best = int(np.floor(ok.sum() * share))
    if n_best < least:
        return Labelled(None, unit, label, f"own best: {n_best} best strikes, fewer than {least}")
    order = np.argsort(o[ok], kind="stable")
    if better == "higher":
        order = order[::-1]
    best = v[ok][order[:n_best]]
    return Labelled(float(np.median(best)), unit, label, f"own best: median of the best {n_best} of {int(ok.sum())}")


__all__ = ["applicable_rules", "applies", "check_style", "own_best_target"]
