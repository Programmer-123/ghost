"""The blind trial's design, fixed before the trials run (docs/showcase/CLAIMS.md, C1). Owner: aryan.

Twenty trials on Wed 9 Dec: four each of late contact, early contact, open face, closed face and
"play normally", in a random order the agent never sees. In each trial aryan hits the baseline
balls with the secret condition, the agent names one fix and logs its prediction (or declines),
and on the retest balls aryan KEEPS the condition and changes only what the cue says (decided
2 Dec 2026), so the measured change is the cue's effect, not a return to normal.

C1's main result is "named the injected fault": the agent's logged fix is one of that condition's
fixes in FAULT_FIXES below. Written down now, before any trial, so it can't be chosen afterwards.
A decline names nothing, so on a fault trial it counts as a miss; on a "play normally" trial
declining is the right answer.
"""

from __future__ import annotations

from physics.ghost import FIXES

# The five trial conditions. Saturday's and Sunday's blocks of the same names train and test the model.
CONDITIONS: tuple[str, ...] = ("late", "early", "open", "closed", "normal")
TRIALS_PER_CONDITION = 4
TRIALS = TRIALS_PER_CONDITION * len(CONDITIONS)  # 20
BASELINE_BALLS = 5  # hit with the secret condition, before the agent's turn
RETEST_BALLS = 5  # hit after the cue, still with the condition, changing only what the cue says

# condition -> the fixes that name it. Late contact is fixed by meeting the ball further in front,
# early contact by letting it come further back, an open face (tilted up) by tilting it down, a
# closed face by tilting it up (open_face, or the hackathon's firm_wrist, the same change).
FAULT_FIXES: dict[str, tuple[str, ...]] = {
    "late": ("contact_forward",),
    "early": ("contact_back",),
    "open": ("close_face",),
    "closed": ("open_face", "firm_wrist"),
    "normal": (),
}
assert set(FAULT_FIXES) == set(CONDITIONS)
assert all(f in FIXES for fixes in FAULT_FIXES.values() for f in fixes), "every mapped fix must be a ghost fix"

FAULT_CONDITIONS: tuple[str, ...] = tuple(c for c in CONDITIONS if FAULT_FIXES[c])  # late, early, open, closed
CHANCE_NAMED = 1 / len(FAULT_CONDITIONS)  # naming one of the four faults at random: 1 in 4
# The naive guess C1's prediction error must beat (audit C2). log_prediction writes it into every prediction
# line from the frozen baseline's usual miss, so it is fixed before the retest like the prediction itself.
NAIVE_GUESS = "the miss returns to the usual swing's average"


def named_fault(condition: str, fix: str | None) -> bool:
    """True when the logged fix names the trial's injected fault. A decline (None) never does."""
    if condition not in FAULT_FIXES:
        raise ValueError(f"unknown condition {condition!r}; the conditions are {', '.join(CONDITIONS)}")
    return fix is not None and fix in FAULT_FIXES[condition]


def condition_for_fix(fix: str) -> str | None:
    """The fault a fix names, or None for a fix that names none of the trial's faults."""
    return next((c for c, fixes in FAULT_FIXES.items() if fix in fixes), None)


__all__ = [
    "BASELINE_BALLS", "CHANCE_NAMED", "CONDITIONS", "FAULT_CONDITIONS", "FAULT_FIXES", "NAIVE_GUESS", "RETEST_BALLS",
    "TRIALS", "TRIALS_PER_CONDITION", "condition_for_fix", "named_fault",
]
