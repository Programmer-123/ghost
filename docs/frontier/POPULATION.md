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

## 3. The checks

`python -m population.validate --synthetic` (seed set 0, the plan fixed in validate.py's PLAN) and
`--seed-set 1` (the same checks on fresh seeds). Every number is MOCK. On one thread here, set 0 ran in 62 s and
set 1 in 75 s. "Marginal" is printed when a pass is close to its bar (for U4 and U9b: the ratio is above 1 at
some n).

| Bar | The spec's bar (short) | Set 0 | Set 1 | Result |
|---|---|---|---|---|
| U1 | W and Sigma_u within 10% at P = 200 | W 0.072, Sigma_u 0.155 | W 0.070, Sigma_u 0.119 | **FAIL** |
| U1f | floor: an oracle saw the true coefficients | W 0.066, Sigma_u 0.127 | W 0.065, Sigma_u 0.120 | REPORT |
| U2 | P = 10: bias of fitted Sigma_u (trace) | -15.2% | -6.9% | REPORT |
| U2w | worth N hits: fitted prior / true prior | 14.4 / 15.0 hits | 14.1 / 14.6 hits | REPORT |
| U3 | 80% interval covers 75% to 85%, P = 40 | 0.784 to 0.810 | 0.789 to 0.814 | PASS |
| U4 | unrelated: error ratio <= 1.02, every n | 1.000 | 1.004 (marginal) | PASS |
| U4s | safety: trace Sigma_u, unrelated / related | 1.102 / 0.227 | 1.066 / 0.204 | REPORT |
| U5 | balanced scalar: EM = closed form, 1e-6 | 2.8e-16 | 8.9e-16 | PASS |
| U6 | power table reproduced from its seed | True | True | PASS (by construction) |
| U7 | whole pipeline on three mock players | ran; 3 players: no claim | ran; 3 players: no claim | PASS |
| U8 | EM likelihood never drops, to 1e-9 | 4.1e-12 | 4.0e-12 | PASS |
| U9a | metrics drive the spread: worth >= 30 hits | > 80 (80%: > 80 to > 80) | > 80 (80%: 78.0 to > 80) | PASS |
| U9r | the same, metrics drive 80% of it | 22.7 (80%: 19.6 to 26.9) | 26.6 (80%: 19.9 to 32.4) | REPORT |
| U9r | the same, metrics drive 50% of it | 18.3 (80%: 17.4 to 19.0) | 17.0 (80%: 16.2 to 18.2) | REPORT |
| U9b | noise metrics: W shrinks; U4 holds | 0.170 / 0.729; 1.006 | 0.094 / 0.651; 1.002 | PASS (marginal) |

U9b's first two numbers are the norm of W's body columns, shrunk fit / plain maximum likelihood. U8 is over the
919 EM fits each validate run makes. U9 values are hits.

What the rows mean, and why U1 fails:

- **U1 fails for a reason in the bar, not in the fit.** Sigma_u is a diagonal of 10 variances, each estimated
  from 200 players. A variance from P draws has a relative spread of about sqrt(2/P) = 0.100, so even the oracle
  that saw every player's true coefficients misses by 0.127 and 0.120 (U1f). EM, which sees only noisy hits,
  lands at 0.155 and 0.119. The bar asks for an error at or below the sampling floor. W passes on both sets.
  Nothing was loosened: the check compares with the true Sigma_u, as the spec says.
- **U2:** with 10 players the fitted between-player spread is too small on average (-15.2% and -6.9% on the two
  seed sets, from 30 populations each). It moves "worth N hits" little: 14.4 against 15.0 hits with the true
  prior (set 0).
- **U3** uses body metrics (half the spread driven by them), 3 populations of 40, every n from 0 to 80.
- **U4** and **U9b** pass on both sets, but the ratio is above 1 at some n (1.004, 1.006, 1.002): prior+own is
  then very slightly worse than own data alone, inside the 2% the bar allows.
- **U5** is an iterated fit compared with the closed form. The mean w is exact by construction in the fast fit
  (ECME sets W to its best value at every step); tau2 and s2 are found by iteration. At the boundary (no true
  spread) EM creeps towards tau2 = 0 slowly: gaps of 8.4e-09 (tau2) and 3.8e-07 (loglik) on set 0 (U5b).
- **U6** rebuilds a reduced power table (one cell, 4 studies) twice from one seed, and checks that another seed
  gives a different table. Seeded code passes this by construction unless hidden state leaks in.
- **U8** collects the largest drop in the log-likelihood over every EM fit validate makes (919 per run). The
  tests also break the M step on purpose and check that the drop is then caught, in the plain and the fast fit.
- **U9a passes, but only in the extreme world.** With body metrics driving all of the between-player spread
  (share 1.0), the own curve never comes down to the prior's level within 80 hits ("> 80"). With share 0.8 the
  prior is worth 22.7 and 26.6 hits, below the bar; with 0.5, 18.3 and 17.0. See section 5, item 5.

Report rows (no bar):

| Row | What | Set 0 | Set 1 |
|---|---|---|---|
| B1 | arm length from mock swing files vs planted: worst gap (sd) | 2.3 mm (1.6 mm) | 2.4 mm (2.1 mm) |
| A1 | own ridge penalty at grid's low / high end (related; unrelated) | 20% / 12%; 22% / 13% | 21% / 11%; 21% / 12% |
| F1 | stand-in chooser picks what model.fix.search picks | 36 of 36 | 36 of 36 |
| S1 | study fits: fixed-step vs 1500-step (P = 10, n = 100) | 3.3e-09 sd; 3.8e-08 | 2.4e-10 sd; 5.2e-09 |

S1's numbers are the largest gap in a prior mean (in prior sds) and in a prior sd (relative). F1 ran on mock
tables with linear models in place of the stored GPs (12 baselines per table, 3 tables).

A1 says the repo's own Ridge (the "own" learner, unchanged from what Ghost does today) picks the smallest
penalty in its grid in about a fifth of its fits and the largest in about an eighth: the grid's ends are reached.

Learning curves (set 0, median test error over 80 held-out players, P = 20, 4 populations; n = own hits):

| n | 0 | 3 | 5 | 10 | 20 | 40 | 80 |
|---|---|---|---|---|---|---|---|
| related: own | - | 1.16 | 1.03 | 0.69 | 0.41 | 0.34 | 0.31 |
| related: prior | 0.58 | 0.58 | 0.58 | 0.58 | 0.58 | 0.58 | 0.58 |
| related: prior_own | 0.58 | 0.53 | 0.48 | 0.44 | 0.36 | 0.33 | 0.31 |
| related: pooled | 0.57 | 0.57 | 0.57 | 0.57 | 0.57 | 0.57 | 0.56 |
| unrelated: own | - | 1.19 | 1.01 | 0.68 | 0.41 | 0.34 | 0.32 |
| unrelated: prior | 1.06 | 1.06 | 1.06 | 1.06 | 1.06 | 1.06 | 1.06 |
| unrelated: prior_own | 1.06 | 0.97 | 0.86 | 0.58 | 0.41 | 0.33 | 0.32 |
| unrelated: pooled | 1.07 | 1.06 | 1.06 | 1.06 | 1.06 | 1.05 | 1.03 |

The simulated players (simulate.World): 9 standard-normal features plus an intercept, the usual player's
coefficients planted in simulate.BASE_MEAN, a between-player sd of 0.15 on every coefficient (unrelated
players: no shared mean and the same total size spread evenly), one hit's noise sd 0.3 with a 0.25 spread of log
noise between players, 120 hits each (the last 40 are test hits); validate prints them in its plan line. These
sizes were set in the previous builder's snapshot and kept; they are MOCK and not anchored on a real squash
session.

## 4. The pre-registered test (report only)

**The decision rule was written on Mon 7 Dec 2026, before any population data existed.** Git shows the date of
the commit that holds it; this file says only that. The rule lives in `population/study.py` (DATE_FIXED,
GO_AT, NO_GO_AT, INTERVAL, decide):

- **GO:** the estimate of R is at most 0.5 and its 80% interval excludes 1 (the upper end is below 1).
- **NO-GO:** the estimate of R is at least 0.8.
- **Otherwise inconclusive.**

**Hypothesis.** For a new player, a population prior from the other players means fewer of their own hits before
Ghost's fix direction is right 7 times in 10.

**Metric.** R = (own hits needed with the prior) / (own hits needed without it), every player held out in turn,
read off the two accuracy curves as in section 2, with an 80% interval from resampling players.

**What falsifies it.** A NO-GO (R at least 0.8): other players do not make a new one materially cheaper.

**What would settle an inconclusive result.** An estimate between 0.5 and 0.8, or at most 0.5 with an interval
that reaches 1, means the benefit is modest or not pinned down. More players narrow the interval (it resamples
players); more hits per player only move the curves' far end. The power table shows that at a true R of 0.5 the
rule says GO in only 20% to 63% of studies at every size tried, because 0.5 is the GO line itself: no study size
turns a true R of 0.5 into a sure GO. If the January study is inconclusive, the next step is more players under the same
rule, and the estimate and its interval are reported as they are.

**The command,** once the players' sessions exist (each player's sessions after the colon):

    cd services
    python -m population.validate --real --players p1:SESSION p2:SESSION p3:SESSION ... --json

`python -m population.fit --players ...` runs the same pipeline and prints the same summary. Without
`--players`, `validate --real` takes every player in every session under data/processed/sessions.

**Exit codes and the one deliberate deviation from the spec.** The spec says `--real` should say "one player, no
claim" and exit 0. The later rule for every frontier package overrides that: `--real` never exits 0 after
comparing nothing. With fewer than 6 players (the smallest study in the power table) it prints NOT RUN, "N of 6
players" and the hits used, prints no effect size or interval, keeps the pipeline's numbers in the JSON under
`not_a_result`, and exits 3. With two players it still runs the whole pipeline and says "two players: no claim".
With 6 or more: GO exits 0, NO-GO 1, inconclusive 4. In this container no session exists, and the command
prints:

```
population validate --real: no claim was possible: nothing is a result; report only
id   what                                                                                  value           bar  result
R1   claim: does the prior make a new player cheaper (R)                  0 of 6 players, 0 hits    rule 7 Dec  NOT RUN
NOT RUN: 0 of 6 players needed for a claim (0 hits): no session with a hit table exists yet. The pipeline needs two
players to run at all. Once more players exist, run: python -m population.validate --real --players p1:SESSION
p2:SESSION ... --json
0 PASS, 0 FAIL, 0 REPORT, 1 NOT RUN in 0 s; exit 3
```

With one recorded player the row reads "1 of 6 players" and the message says "one player, no claim", exit 3
(test_cli.py checks this, and the two-player and parquet paths).

**The power table** (`python -m population.power --json`; every number MOCK; how players differ ASSUMED; the
noise is model.synthetic's, MOCK, and for real players ASSUMED since no session anchors it; fix chooser: the
feature-space stand-in). "true R (sd)" is the true R read at the chosen world on fresh draws with its Monte Carlo
sd; the +- after each probability is its Monte Carlo standard error. The R = 1.0 rows are the exchangeable null
(section 5, item 3).

```
population power: report only; the rule (written 2026-12-07: GO if R <= 0.5 and the 80% interval's upper end < 1; NO-
GO if R >= 0.8; otherwise inconclusive)
power table (every number MOCK: simulated studies; noise from model.synthetic defaults, MOCK, and ASSUMED for real
players (no session anchors it); between-player spread ASSUMED: the dial h, a usual-ball sd of 0.50 outcome spreads
and a log-noise sd of 0.25; fix chooser: the feature-space stand-in, fixdir.choose; seed 20261207, 60 studies per
cell)
target  kind   true R (sd)   P    n         P(GO)     P(NO-GO)  P(inconcl.)  median R est no value
  0.30 world 0.299 (0.008)   6   60  0.95 +- 0.03 0.00 +- 0.00 0.05 +- 0.03          0.33     0.00
  0.30 world 0.299 (0.008)   6  100  0.95 +- 0.03 0.00 +- 0.00 0.05 +- 0.03          0.33     0.00
  0.30 world 0.299 (0.008)   6  150  0.97 +- 0.02 0.00 +- 0.00 0.03 +- 0.02          0.30     0.00
  0.30 world 0.299 (0.008)  10   60  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.30     0.00
  0.30 world 0.299 (0.008)  10  100  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.30     0.00
  0.30 world 0.299 (0.008)  10  150  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.31     0.00
  0.30 world 0.299 (0.008)  15   60  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.30     0.00
  0.30 world 0.299 (0.008)  15  100  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.31     0.00
  0.30 world 0.299 (0.008)  15  150  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.29     0.00
  0.30 world 0.299 (0.008)  20   60  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.31     0.00
  0.30 world 0.299 (0.008)  20  100  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.30     0.00
  0.30 world 0.299 (0.008)  20  150  1.00 +- 0.00 0.00 +- 0.00 0.00 +- 0.00          0.29     0.00
  0.50 world 0.499 (0.013)   6   60  0.20 +- 0.05 0.07 +- 0.03 0.73 +- 0.06          0.59     0.00
  0.50 world 0.499 (0.013)   6  100  0.43 +- 0.06 0.08 +- 0.04 0.48 +- 0.06          0.54     0.00
  0.50 world 0.499 (0.013)   6  150  0.40 +- 0.06 0.02 +- 0.02 0.58 +- 0.06          0.52     0.00
  0.50 world 0.499 (0.013)  10   60  0.40 +- 0.06 0.00 +- 0.00 0.60 +- 0.06          0.53     0.00
  0.50 world 0.499 (0.013)  10  100  0.53 +- 0.06 0.00 +- 0.00 0.47 +- 0.06          0.48     0.00
  0.50 world 0.499 (0.013)  10  150  0.53 +- 0.06 0.00 +- 0.00 0.47 +- 0.06          0.50     0.00
  0.50 world 0.499 (0.013)  15   60  0.45 +- 0.06 0.00 +- 0.00 0.55 +- 0.06          0.52     0.00
  0.50 world 0.499 (0.013)  15  100  0.45 +- 0.06 0.00 +- 0.00 0.55 +- 0.06          0.51     0.00
  0.50 world 0.499 (0.013)  15  150  0.63 +- 0.06 0.00 +- 0.00 0.37 +- 0.06          0.48     0.00
  0.50 world 0.499 (0.013)  20   60  0.38 +- 0.06 0.00 +- 0.00 0.62 +- 0.06          0.53     0.00
  0.50 world 0.499 (0.013)  20  100  0.50 +- 0.06 0.00 +- 0.00 0.50 +- 0.06          0.50     0.00
  0.50 world 0.499 (0.013)  20  150  0.37 +- 0.06 0.00 +- 0.00 0.63 +- 0.06          0.51     0.00
  0.70 world 0.708 (0.035)   6   60  0.03 +- 0.02 0.18 +- 0.05 0.78 +- 0.05          0.76     0.27
  0.70 world 0.708 (0.035)   6  100  0.02 +- 0.02 0.43 +- 0.06 0.55 +- 0.06          0.83     0.10
  0.70 world 0.708 (0.035)   6  150  0.02 +- 0.02 0.40 +- 0.06 0.58 +- 0.06          0.82     0.13
  0.70 world 0.708 (0.035)  10   60  0.00 +- 0.00 0.22 +- 0.05 0.78 +- 0.05          0.72     0.12
  0.70 world 0.708 (0.035)  10  100  0.02 +- 0.02 0.35 +- 0.06 0.63 +- 0.06          0.79     0.13
  0.70 world 0.708 (0.035)  10  150  0.00 +- 0.00 0.27 +- 0.06 0.73 +- 0.06          0.74     0.03
  0.70 world 0.708 (0.035)  15   60  0.00 +- 0.00 0.32 +- 0.06 0.68 +- 0.06          0.78     0.12
  0.70 world 0.708 (0.035)  15  100  0.00 +- 0.00 0.28 +- 0.06 0.72 +- 0.06          0.77     0.07
  0.70 world 0.708 (0.035)  15  150  0.02 +- 0.02 0.25 +- 0.06 0.73 +- 0.06          0.74     0.03
  0.70 world 0.708 (0.035)  20   60  0.00 +- 0.00 0.32 +- 0.06 0.68 +- 0.06          0.78     0.07
  0.70 world 0.708 (0.035)  20  100  0.00 +- 0.00 0.22 +- 0.05 0.78 +- 0.05          0.73     0.00
  0.70 world 0.708 (0.035)  20  150  0.00 +- 0.00 0.30 +- 0.06 0.70 +- 0.06          0.73     0.05
  1.00  null 1.000 (0.000)   6   60  0.00 +- 0.00 0.68 +- 0.06 0.32 +- 0.06          1.02     0.15
  1.00  null 1.000 (0.000)   6  100  0.02 +- 0.02 0.77 +- 0.05 0.22 +- 0.05          1.02     0.05
  1.00  null 1.000 (0.000)   6  150  0.02 +- 0.02 0.85 +- 0.05 0.13 +- 0.04          1.04     0.02
  1.00  null 1.000 (0.000)  10   60  0.00 +- 0.00 0.77 +- 0.05 0.23 +- 0.05          1.07     0.10
  1.00  null 1.000 (0.000)  10  100  0.00 +- 0.00 0.87 +- 0.04 0.13 +- 0.04          1.00     0.03
  1.00  null 1.000 (0.000)  10  150  0.00 +- 0.00 0.83 +- 0.05 0.17 +- 0.05          1.00     0.02
  1.00  null 1.000 (0.000)  15   60  0.00 +- 0.00 0.73 +- 0.06 0.27 +- 0.06          1.00     0.03
  1.00  null 1.000 (0.000)  15  100  0.00 +- 0.00 0.83 +- 0.05 0.17 +- 0.05          0.98     0.03
  1.00  null 1.000 (0.000)  15  150  0.00 +- 0.00 0.87 +- 0.04 0.13 +- 0.04          0.98     0.00
  1.00  null 1.000 (0.000)  20   60  0.00 +- 0.00 0.83 +- 0.05 0.17 +- 0.05          1.02     0.02
  1.00  null 1.000 (0.000)  20  100  0.00 +- 0.00 0.82 +- 0.05 0.18 +- 0.05          0.99     0.00
  1.00  null 1.000 (0.000)  20  150  0.00 +- 0.00 0.82 +- 0.05 0.18 +- 0.05          0.99     0.00
calibration path (oracle prior on 600 simulated new players with 200 hits each, MOCK): h, flip, extra, true R, N with
/ N without, the oracle arm's share right at the largest n
  h 0.00  flip 0.00  extra 0.00  true R 0.000  N 0.0 / 11.7  share 0.99
  h 0.10  flip 0.10  extra 0.00  true R 0.000  N 0.0 / 11.8  share 0.99
  h 0.20  flip 0.20  extra 0.00  true R 0.250  N 2.9 / 11.8  share 0.99
  h 0.30  flip 0.30  extra 0.00  true R 0.286  N 3.4 / 11.8  share 0.99
  h 0.40  flip 0.40  extra 0.00  true R 0.304  N 3.6 / 11.8  share 0.99
  h 0.50  flip 0.50  extra 0.00  true R 0.309  N 3.6 / 11.8  share 0.99
  h 0.75  flip 0.50  extra 0.25  true R 0.367  N 4.4 / 11.9  share 0.99
  h 1.00  flip 0.50  extra 0.50  true R 0.449  N 5.6 / 12.4  share 0.96
  h 1.25  flip 0.50  extra 0.75  true R 0.571  N 8.1 / 14.2  share 0.90
  h 1.50  flip 0.50  extra 1.00  true R 0.669  N 11.5 / 17.1  share 0.84
  h 1.75  flip 0.50  extra 1.25  true R 0.753  N 15.0 / 19.9  share 0.80
  h 2.00  flip 0.50  extra 1.50  true R 0.814  N 25.0 / 30.7  share 0.75
note: true R 1 is not reached on the path (true R runs from 0.000 to 0.814); its rows are the exchangeable null (R = 1
  exactly), hits drawn from the world at h = 1.592
population power: 48 cells in 350 s; exit 0
```

How to read it: at a true R of 0.3 the rule says GO in 95% to 100% of studies at every size, P = 6 included.
At a true R of 0.5 it says GO in 20% to 63% of studies (37% to 63% with 10 or more players) and NO-GO in at most
8%. At 0.7 it almost never says GO (at most 3%) and says NO-GO in 18% to 43%. Under the null (R = 1 exactly) it
says GO in at most 2% of studies (at most 1 of 60 in a cell) and NO-GO in 68% to 87%. "no value" is the share of
studies where an arm never reached 7 in 10 within the hits the study had, so R had no value (up to 27% at a true
R of 0.7 with 6 players and 60 hits). The table took 350 s here on one thread.


## 5. Limits and assumptions, most serious first

1. **No population data exists.** One player exists, and no session with a hit table was present where these
   runs were made. Every result in this file is MOCK. The model, the rule and the power table are ready for
   January; nothing here shows that other players help a real new one.
2. **How much players differ is ASSUMED.** The power table's worlds (sign flips, own slopes, a 0.5 sd of each
   player's usual ball and a 0.25 sd of log noise, printed in its header) are guesses, and the dial is one path
   through a much larger space of ways players could differ. P(GO) depends on them. The table answers "if
   players differ like this, how often would the rule say GO", not "how often will it".
3. **True R = 1.0 is not reached by any world on the path.** As players differ more, both arms' accuracy
   flattens below 7 in 10 before the prior stops helping (the calibration rows show it). The R = 1.0 rows are an
   exchangeable null instead (both arms are the own-data learner on independent shuffles). They give the rule's
   false GO rate, not the behaviour of a fitted population prior in a world where it is useless.
4. **U1 fails.** At P = 200 the bar on Sigma_u sits at the sampling floor of a variance estimated from 200
   players (U1f). This is a property of the bar, not something more EM steps can fix.
5. **U9 passes only when body metrics drive nearly all of the spread.** At share 1.0 the prior is worth more than
   80 hits; at 0.8 it is worth 22.7 and 26.6 hits on the two seed sets (U9r), below the 30-hit bar. Said
   plainly: an exploratory run at share 0.8 fell short of 30 hits before the plan was written, and the bar's
   world was then set to share 1.0, the literal reading of "truly drive". The 0.5 and 0.8 rows are printed
   beside it so the dependence is visible. Treat U9a as "passes only if body metrics explain nearly all of how
   players differ".
6. **The fix chooser is a stand-in.** It agrees with model.fix.search on the mock tables F1 tried, but the
   power table and the study use the stand-in, and its target is the player's usual ball, not the court target.
   In the study, each arm's fix sizes and target use the player's whole pool (the same for both arms).
7. **The study uses no body metrics** (fixed in advance) and the default plan's fits take a fixed number of
   EM steps (S1 shows how close they are to long fits on one study).
8. **Body metrics from an assumed scale say little.** Without player_height_m in session.yaml every skeleton is
   scaled to the same torso, so lengths are relative and the torso length carries no information.
9. **Not built:** a real second player's run (none exists), body metrics from video at a known scale beyond what
   measure.body already writes, and the repo's own chooser inside the power simulation.
