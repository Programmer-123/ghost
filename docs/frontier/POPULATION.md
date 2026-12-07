# population: what other players teach Ghost about a new one

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package. Every
number below was printed by `python -m population.validate` or `python -m population.power`. Numbers from
simulated players are MOCK (the power table included: it is built on model.synthetic's defaults). Model outputs
for real hits would be PREDICTED; only raw recordings and code measurements are MEASURED. Inputs nobody measured
(how much players differ, and the noise when no session anchors it) are ASSUMED. Only one player exists today,
so no population claim is made anywhere in this file.

## 1. What it is

Today every player starts from zero: Ghost's model of a player learns only from that player's own hits. This
package builds the model that lets players 1 to N give player N+1 a head start (a prior on how their swing moves
the ball), the pipeline that measures how many hits that head start is worth, and the power analysis and GO /
NO-GO rule for the ten-player study planned for January. It sits beside the loop: it reads hit tables and swing
files the measuring step has already written and changes nothing in the coach, the trials or the model they use.

## 2. How it works

### The model (`population/model.py`)

For one outcome (wall height or wall sideways), player p, standardised features x with a leading 1:

    y = x . theta_p + e,          e ~ N(0, s_p^2)           each player their own noise
    theta_p = W z_p + u_p,        u_p ~ N(0, Sigma_u)       Sigma_u diagonal

z_p = (1, height, arm length, forearm share of the arm, shoulder width, torso length, hand), the body metrics
standardised across the training players. The column of W for the 1 is a plain unknown. The body-metric columns
are either plain unknowns (needs many players) or shrunk (the default): W[j, m] ~ N(0, omega_m^2), one width per
metric, fitted with everything else, so a metric that explains nothing is pulled to zero.

- **EM, one stage, on all players' hits at once.** The hidden numbers are every theta_p (and the shrunk columns
  of W). The E step is exact and works on each player's sums (x'x, x'y, y'y). The M step is closed form. The
  fast fit sets W to its exact best value for the current variances before each step (ECME) and jumps ahead
  along the EM path (SQUAREM), keeping a jump only when it does not lower the likelihood. The marginal
  log-likelihood is computed at every step and recorded; U8 checks that it never drops.
- **A new player** gets the prior N(W z_new, Sigma_u + the uncertainty of W z_new), then the conjugate normal
  posterior after their own n hits. Their noise gets a scaled inverse chi-squared prior matched to the other
  players' noise and is re-read from their residuals (two passes). The 80% range for one new ball is a
  Student-t.

### Body metrics (`population/body.py`)

Lengths come from the player's clean hits' swing files (hip-centred, y up, metres, already scaled by the file's
metadata.scale): the median over each file's frames, then the median over hits. Each metric's uncertainty is the
bootstrap sd of that median over hits. When a file's scale_source is "assumed" (no height in session.yaml),
every length also carries a 10% relative scale uncertainty (ASSUMED) and is labelled ASSUMED, and the torso is
the assumed one by construction. Height and hand come from session.yaml when it gives them, otherwise height is
the ankle-to-nose chain over measure.body's CHAIN_PER_HEIGHT.

### Leave one player out and "the prior is worth N hits" (`population/curves.py`)

For each held-out player the model is fitted on the other players only: their hits, their body metrics, the
feature and body-metric standardising and every setting. The held-out player's hits are shuffled; the last
quarter (40 of 120 in the simulations) are test hits that never touch a fit. For each n the four learners see
the player's first n hits: own (the repo's Ridge recipe on those hits alone, no answer under 3 hits), prior (the
population prior alone), prior_own (the posterior) and pooled (one least-squares line through every other
player's hits and these n). The error is the root mean squared error on the test hits; a learning curve is the
median over held-out players.

"The prior is worth N hits" is read off two curves: the prior's error (prior_own at n = 0) is a level, and N is
the first n where the own curve, made non-increasing, comes down to that level, with straight lines between grid
points. If the own curve is already below the level at its first point, N is that point (an upper bound). If it
never comes down to the level, N is printed as "> 80" (the largest n tried) and never extrapolated. The 80%
interval resamples held-out players with replacement (400 times) and takes the 10th and 90th percentiles; a
resample that never crosses counts as infinitely many hits.

### The study's number R and the fix chooser (`population/study.py`, `population/fixdir.py`)

R = (own hits a new player needs before the fix direction is right 7 times in 10, with the population prior) /
(the same without it). For each player held out in turn: the population model (no body metrics, written that way
in advance) is fitted on the others; two faults are taken per shuffle (late and open, or early and closed), five
hits of each set aside as the baseline, and the player's other hits shuffled. For each n both arms see the same
first n hits: with the prior (the posterior) and without (the repo's Ridge on those hits alone). A fix chooser
picks a fix for each fault's five baseline hits; right means the fix names the fault (coach/trial_design.py's
FAULT_FIXES), and a decline is a miss. Each arm's accuracy curve, averaged over players, is made non-decreasing
and N is where it first reaches 0.7 (straight lines between grid points). The 80% interval resamples players.

The fix chooser is a **documented feature-space stand-in**, not the repo's chooser: model.fix.search can run on
a table alone, but the power simulation needs millions of choices. The stand-in follows search step for step
with the repo's constants (fixes and their order, each fix's column and sign, sizes as shares of the room inside
the player's own range, the biggest edit, the low end at the 10th percentile, a decline when no low end is above
zero), and works the low end out from the predicted change's mean and variance (Wilson and Hilferty's formula)
instead of 400 samples. F1 below runs both on mock tables. One change from the coach, in both: the target is the
player's own usual ball (the mean wall point of their normal blocks), not the court target.

### The power table (`population/power.py`)

Studies of P = 6, 10, 15, 20 players with n = 60, 100, 150 hits each are simulated and the study's own analysis
is run on each. Swing features and slopes come from model.synthetic; the noise from model.synthetic too unless
`--from-session NAME` reads a real session's measured noise. How players differ is ASSUMED, on one dial h: for h
up to 0.5 a share h of players have the opposite sign on each slope; above 0.5 every player also gets an own
slope of sd (h - 0.5) times the typical slope. True R for a world is read with the oracle prior (the prior
infinitely many other players would give) on 600 simulated new players with 200 hits each; the world for a
target R is found by interpolation along h and its true R read again on fresh draws, with its Monte Carlo sd.
Each probability carries its Monte Carlo standard error, sqrt(p (1 - p) / studies).

PLACEHOLDER_SECTIONS_3_4

## 5. Limits and assumptions, most serious first

1. **No population data exists.** One player has recorded. Every number in this file is MOCK. The model, the
   rule and the power table are ready for January; nothing here shows that other players help a real new one.
2. **How much players differ is ASSUMED.** The power table's worlds (sign flips, own slopes, a 0.5 spread of
   each player's usual ball and a 0.25 spread of log noise) are guesses, and the dial is one path through a much
   larger space of ways players could differ. P(GO) depends on them. The table answers "if players differ like
   this, how often would the rule say GO", not "how often will it".
3. **True R = 1.0 is not reached by any world on the path.** As players differ more, both arms' accuracy
   flattens below 7 in 10 before the prior stops helping (the calibration rows show it). The R = 1.0 rows are an
   exchangeable null instead (both arms are the own-data learner on independent shuffles). They give the rule's
   false GO rate, not the behaviour of a fitted population prior in a world where it is useless.
4. **U1 fails.** At P = 200 the bar on Sigma_u sits at the sampling floor of a variance estimated from 200
   players (U1f). This is a property of the bar, not something more EM steps can fix.
5. **U9 passes only when body metrics drive nearly all of the spread.** At share 1.0 the prior is worth more than
   80 hits; at 0.8 it is worth about 23 (U9r), below the 30-hit bar. A first exploratory run at share 0.8 (before
   the plan was fixed) gave about 21 hits, so the bar's world was set to the literal reading of "truly drive"
   (share 1.0), and the 0.5 and 0.8 rows are printed beside it so the dependence is plain.
6. **The fix chooser is a stand-in.** It agrees with model.fix.search on the mock tables F1 tried, but the
   power table and the study use the stand-in, and its target is the player's usual ball, not the court target.
   In the study, each arm's fix sizes and target use the player's whole pool (the same for both arms).
7. **The study uses no body metrics** (fixed in advance) and the default plan's fits take a fixed number of
   EM steps (S1 shows how close they are to long fits on one study).
8. **Body metrics from an assumed scale say little.** Without player_height_m in session.yaml every skeleton is
   scaled to the same torso, so lengths are relative and the torso length carries no information.
9. **Not built:** a real second player's run (none exists), body metrics from video at a known scale beyond what
   measure.body already writes, and the repo's own chooser inside the power simulation.
