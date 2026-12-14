"""ghostgen v2's pre-registered bars and protocol, fixed before any v2 score on real data existed. Owner: aryan.

This file is committed together with split.py, before any v2 code has scored a real swing. The checks
(checks2.py) read their thresholds from here, so a later change to a bar shows up in git as a change to this
file. Never loosen a bar here after a result has been seen.

Real data (REFERENCE pro clips; every v2 number on them is PREDICTED). The bars are judged on the SCORE half
(split.py), run once at the end. The TUNE half is where every design choice was made; its rows are marked
"tuned on". A run on all usable swings is marked "a look, not a test", because v2's design saw v1's results on
them.

    V1  headline. Edit task (turn the player's previous swing into this one from this one's five contact
        features): v2's edit error below v1's model edit AND below the base left unchanged, each by a one-sided
        paired Wilcoxon signed-rank test over the held-out swings with p below 0.05.
    V2  Rebuild task (P1's task: the whole swing from its five contact features): v2, blend included, below the
        averaged ghost (8 nearest own swings), one-sided paired Wilcoxon p below 0.05.
    V3  Safety: v2's rebuild is never worse than the mean swing: the median over swings of (v2 error / mean-swing
        error) at most 1.00, and that median within every player at most 1.05.
    V4  The 80% band covers between 70% and 90% of held-out joint positions.

Simulation (MOCK), each on seed sets 0 and 1:

    VS1 planted shared and personal structure: v2's rebuild (blend included) below v1's and below the averaged
        ghost's, each one-sided paired Wilcoxon p below 0.05.
    VS2 no structure at all (true rank 0, players identical): v2 ties the mean swing, median ratio at most 1.02.
    VS3 the 80% band covers between 75% and 85% of held-out joint positions (on VS1's swings).
    VS4 empirical Bayes pooling: when players share nothing, the share pooled towards the population is at most
        0.10 (for the mean and for the directions); when players are identical it is at least 0.90.

Protocol, fixed now:

- A scored player is a unit (clip, or clip and tracker slot) with MIN_UNIT or more usable swings in the half.
- Population level (basis, prior ranks, between- and within-player spread, personal pooling strength, feature
  noise, the base-swing carry-over, the blend weight): fitted on the half's usable swings with the held-out
  player's whole clip left out (both tracker slots). The held-out player's swings never touch them.
- Personal level: the held-out player's other swings update their own mean and directions through the
  population-level settings. The held-out swing is never among them.
- The blend weight is chosen by nested cross-validation inside the training clips only.
- Features, error, averaged ghost, mean swing and base swing are v1's (evaluate.py), unchanged.
- The band is the posterior predictive (model, the part of the swing outside the basis, and frame noise); a joint
  position is covered when it lies inside the 3-D ellipsoid at the chi-square(3) 80% point.
- A verdict needs MIN_VERDICT_SWINGS held-out swings and MIN_VERDICT_PLAYERS players; else NOT RUN and exit 3.
"""

from __future__ import annotations

P_BAR = 0.05  # V1, V2, VS1
V3_MEDIAN_MAX = 1.00
V3_PLAYER_MAX = 1.05
V4_LO, V4_HI = 0.70, 0.90
BAND_LEVEL = 0.80
VS2_MEDIAN_MAX = 1.02
VS3_LO, VS3_HI = 0.75, 0.85
VS4_NOTHING_MAX = 0.10
VS4_IDENTICAL_MIN = 0.90
MIN_UNIT = 15
MIN_VERDICT_SWINGS = 30
MIN_VERDICT_PLAYERS = 3
PRIOR_RANK_CAP = 48  # the population prior's rank cap (the brief asks for at least 32)
