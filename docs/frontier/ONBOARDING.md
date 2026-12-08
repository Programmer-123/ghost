# onboarding: how many hits a new player needs, and how to need fewer

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package, and the
`suggest_next_block` tool is declared here but wired in nowhere. Every number below was printed by
`python -m onboarding.validate`. Numbers from simulated players and made-up tables are MOCK. Settings nobody
measured are marked ASSUMED. No court session with this plan exists yet, so the court test in section 4 has not
been run, and nothing in this build was run on a real session.

## 1. What it is

The question a coach or an investor asks first: how many deliberate hits before Ghost's advice for a new player
can be trusted? This package answers it with three metrics computed the same way from any hit table (M1 hits to
gate, M2 hits to direction, M3 the learning curve), and it tries to need fewer hits by choosing the next block of
the data-day plan on purpose. It sits before Ghost's loop: on a player's first data day, before the model the
coach uses has been built.

## 2. How it works

### The metrics (`onboarding/metrics.py`, `onboarding/engine.py`)

Hits are taken in the order they were played (or dealt, in a replay), a whole block at a time. After every
block, a model is trained on the clean drives played so far (n of them) and scored on a held-out day, which is
another session. The held-out day is needed because the repo's gate only opens on swings the model never trained
on (model/store.py: leave one block out never opens it). So every metric needs two sessions.

- **M1, hits to gate.** The smallest n at which the repo's own gate passes. `model.evaluate.evaluate` trains the
  GP on the blocks so far, tests it on the held-out day and runs its 1,000-shuffle test.
  `model.store.held_out_summary` and `model.store.decide` then give the verdict. `decide` refuses rows labelled
  MOCK by design, so on simulated days the verdict is `model.store.verdicts` (each wall outcome beats
  predict-the-average with shuffle p below ALPHA = 0.025) plus decide's own check that no held-out row was
  trained on. This is decide's rule after its label check. Every output prints which route was used. "never" is
  a valid answer.
- **M2, hits to direction.** The smallest n at which the repo's fix chooser names the right fix on at least 7 in
  10 held-out fault trials. A trial is 5 consecutive clean drives of the held-out day's late, early, open or
  closed block (as on the trial day). The chooser is `model.fix.search` on a model built by `model.store.build`.
  It runs on a table alone: when a hit has no skeleton file it shifts the fix's column directly, which is
  search's own method, so no stand-in was needed. "Right" is `coach.trial_design.named_fault`
  (FAULT_FIXES); a decline counts as wrong. Chance is 1 in 4. With 12 trials the bar is 9 right.
- **M3, the learning curve.** The held-out mean absolute error of wall height and wall sideways after every
  block, beside predict-the-average's.

M1 and M2 are counted at block ends, because a block is played whole. So they move in steps of one block (the
median simulated player has 18 clean hits after the warm-up alone and 36 after two blocks, R1).

Intervals are 90%. For one player: M2's comes from 2,000 resamples of the held-out trials within each fault; M3's
band from 1,000 resamples of the held-out day's whole blocks; M1's from 50 resamples of the held-out day's blocks
with the whole gate (shuffle test included) run again on each. The hits played stay fixed and the training day
is never resampled, so an interval says how much the answer depends on which held-out swings scored it. When
every resample gives the same value the interval has zero width, and the output says "zero width" (a * in the
tables): for one player that is not certainty. Over the simulated population, every median has an interval from
2,000 resamples of the players. A "never" counts as infinitely many hits. A median over an even number of players
is the mean of the two middle counts, so it can fall between two counts (set 1's random M2 median is 36.5), and
it is never when either middle count is never. The intervals are order statistics of the resampled medians, with
no interpolation. So a "never" is never averaged with a count into a finite number.

### Choosing the next block (`onboarding/bayes.py`, `onboarding/policies.py`)

For each wall outcome (height, sideways), a Bayesian linear regression on the nine features, standardised on the
warm-up block (its mean, and its spread floored at half the plan's nominal spread):

    y = b0 + z . b + e,   e ~ N(0, s2)
    (b0, b) | s2 ~ N(0, s2 V0),   V0 = diag(1e6, 10, ..., 10),   s2 ~ InvGamma(2, 0.01 m^2)
    V = (V0^-1 + D'D)^-1,   m = V D'y,   a = 2 + n/2,   b' = 0.01 + (y'y - y'D m) / 2

D holds a column of ones and the standardised features of the hits played. For choosing, the noise is held at its
posterior mean s2 = b' / (a - 1), and one more block with rows D_new gives V_new = (V^-1 + D_new'D_new)^-1.

A block is a known shift of the feature distribution. An unplayed block's swings are drawn about the warm-up's
mean plus the plan's intended shift (model/synthetic.py BLOCKS) times how strongly this player made the changes
already played (the median ratio, clipped; the clip is in the JSON's `assumed` block), with the warm-up's spreads.
The shift is unsure by half its size (ASSUMED).

- **D-optimal**: the block with the largest E[log det(V^-1 + D_new'D_new)] - log det(V^-1), over 16 draws of the
  block's swings.
- **Decision-focused**: the block with the largest expected information gain, in bits, about the decision: which
  fix option is best for each of the four trial faults (late, early, open, closed). An option is a change the
  chooser can make (fixes that move one column the same way are one option); each keeps its best size, sized as
  model/fix.py sizes them. Monte Carlo: 4 draws of the block's swings x 8 draws of its balls x 128 posterior draws
  after the update, with 4,096 draws for the entropy now and a Miller-Madow correction for the finite draws.
- **Closed form** for two options decided by the sign of c . b, with mu = c.m, s^2 = c'Sc now and t^2 = c'S_new c
  after the block:

      IG = h(Phi(mu / s)) - E_u[ h(Phi(u / t)) ],   u ~ N(mu, s^2 - t^2)

  with h the binary entropy in bits. The expectation is an 80-node Gauss-Hermite sum. O2 checks the Monte Carlo
  against it.
- **Baselines**: the order as played ("fixed"; in the simulation, the plan's order) and one seeded random order.

Every policy plays the warm-up first, every other block once and whole, and sees only the hits of blocks already
played plus the plan's intent for the rest. When every posterior draw already agrees on every fault's best fix,
no block can tell more: decision-focused scores every block 0 bits and keeps the plan's order.

### Offline replay (`onboarding/replay.py`)

A recorded training day's blocks are cards. Each policy deals them in its own order, and M1 to M3 are scored after
every card on the held-out day. **Confound, printed every time:** a replay cannot undo the order the hits were
really played in. Warm-up, fatigue and learning stay attached to each hit, so a block dealt early in a replay
still holds hits played wherever they really fell in the session.

### The simulator, MOCK (`onboarding/simulate.py`, `onboarding/known.py`)

Each simulated player plays the plan on two days (a training day and a held-out day), 19 hits a block. It mirrors
model/synthetic.py and reuses its exported constants: the court, the usual swing's means and spreads, the ten
blocks and their shifts, the launch slopes and the ball's noise. Each player draws their own version of every one
from a population (ASSUMED log-normal spreads, printed at the top of every validate run). Balls fly with
physics/ball.py's gravity and drag (a test checks the batch flight against coach/rules_fix.py). The simulated
features carry no measurement error: the model sees the very feature values the ball rule used, and the launch is
linear in them plus the ball's noise. So this world is easy (section 5, limit 2). Validate prints the planted
numbers, ASSUMED, at the top of every run.

One deliberate change from model/synthetic.py: each player's usual swing lands on the target, give or take an aim
bias (aim_sd_m, ASSUMED). In model/synthetic.py the usual ball lands 0.49 m below its own target (R3), so a fix that
raises the ball wins for almost every fault and FAULT_FIXES could rarely be the right answer. This change was in
the snapshot 19d6735 that this build started from; git cannot show whether it was made before or after any check
was run. The null world gives each ball to another drive of the same day, as model/synthetic.py's null=True does.

known.py builds made-up days in which both wall points are an exact function of the hand position and the forearm
roll (plus a small noise), and those two features are held still until a chosen block. So M1 and M2 are known
before anything is fitted (O3).

### The coach tool, declared but not wired (`onboarding/tool.py`)

`suggest_next_block(table, remaining_blocks=None)` runs the decision-focused policy one block ahead on the
session's hits so far. It returns `block`, `expected_information_gain` (bits, labelled PREDICTED on real hits and
MOCK on made-up ones), `runner_up` (block and gain), `reason` (one line in plain words), the entropy of the
decision now, and `"report_only": true`. Its declaration `SUGGEST_NEXT_BLOCK` is the plain name, description and
input_schema dict the API takes (as proshape/tools.py writes them; the coach builds its own tools from typed
functions). The input schema:

    {"type": "object", "additionalProperties": false,
     "properties": {"remaining_blocks": {"type": "array", "uniqueItems": true,
                    "items": {"type": "string", "enum": ["normal", "slow", "hard", "early", "late", "open",
                                                         "closed", "big-turn", "arm-only", "normal-2"]},
                    "description": "The plan's blocks not played yet. Leave out to use every plan block the
                                    session has not played."}}}

A test scans every Python file under services/ and fails if anything outside this package imports it.

## 3. The checks

Commands, from `services/`:

    python -m onboarding.validate --synthetic                 # seed set 0, the pre-registered run
    python -m onboarding.validate --synthetic --seed-set 1    # every check again on fresh seeds
    python -m onboarding.validate --real                      # the court test (section 4)

Both seed sets print 3 PASS, 3 FAIL (O1, O2, O6) and 5 REPORT, and exit 1: set 0 in 504 s, set 1 in 475 s, each
on one thread, side by side (over the 4-minute target in COMMON.md, under 10 minutes). No PASS was within 10% of
its bar, so none is marked MARGINAL. Every value is MOCK. Set 0 is the pre-registered run (the snapshot's seeds);
set 1 moves every seed. The same FAILs appear on both. O6 is a timing, and set 1's is close to the bar: one run
of the same code before the last text-only commit printed 19.1 s for set 1, a MARGINAL PASS (limit 6).

| Bar | What | Bar value | Set 0 (MOCK) | Set 1 (MOCK) | Result |
|---|---|---|---|---|---|
| O1 | df M2 / fixed M2, medians | <= 0.75 | 1.00 (1.00 to 1.00, zero width) | the same | FAIL, both |
| O1 | df not worse than random | >= 80% | 88% (82% to 93%) | 86% (80% to 91%) | (part holds) |
| R1 | M2 at warm-up / at block 2, fixed | REPORT | 16 / 47 of 100 | 21 / 44 of 100 | REPORT |
| R1 | df fewer / same / more than fixed | REPORT | 25 / 63 / 12 | 30 / 63 / 7 | REPORT |
| O2 | closed form vs Monte Carlo, worst of 20 | <= 5% each | 5.8% (1.2 se) | 5.5% (2.0 se) | FAIL, both |
| O2b | LOOK: 4 x outer draws (not the verdict) | REPORT | 3.3% | 2.7% | REPORT |
| O3 | known-answer tables (known by construction) | exact, 3 | 3 of 3 | 3 of 3 | PASS |
| O4 | replay on synthetic.session(): MOCK, 4 policies | all | yes | yes | PASS |
| O5 | null world: M1 never | >= 95% | 100 of 100 (100% to 100%, zero width) | 100 of 100 (the same) | PASS |
| O6 | one player's full replay, slower of two | <= 20 s | 34.7 s (CPU 30.1) | 21.4 s (CPU 18.1) | FAIL, both |
| O6 | scoring split: shuffle-test fits / M1 reruns / chooser | REPORT | 15% / 43% / 42% | 23% / 10% / 67% | REPORT |
| O7 | median M2 d-optimal vs df | REPORT | 36 vs 36 | 36 vs 36 | df not better |
| O7 | df fewer / same / more than d-optimal | REPORT | 34 / 50 / 16 | 33 / 50 / 17 | REPORT |
| R2 | median M1, fixed order, clean hits | REPORT | 18 (18 to 18, zero width) | 18 (18 to 18, zero width) | REPORT |
| R2 | median M2: fixed, random, d-opt, df | REPORT | 36, 37, 36, 36 | 36, 36.5, 36, 36 | REPORT |
| R2 | median M3 full session, height / sideways, m | REPORT | 0.057 / 0.097 | 0.060 / 0.096 | REPORT |
| R2 | predict-the-average, height / sideways, m | REPORT | 0.187 / 0.248 | 0.189 / 0.274 | REPORT |
| R3 | synthetic.session()'s usual ball below target | REPORT | 0.49 m | 0.48 m | REPORT |

df is decision-focused; se is the Monte Carlo standard error; CPU is the replay's CPU time in seconds. The O6
split is model.synthetic.session()'s scoring time: the point fits with the gate's 1,000-shuffle test, M1's 50 gate
reruns on resampled held-out days, and the fix chooser's searches. Several medians have zero-width intervals (the
O1 ratio's too): over 100 players many tie at exactly 18 or 36 clean hits, a block's worth.

The intervals of the R2 medians are printed in the validate output (for example M3 wall height 0.054 to 0.059 m
in set 0). In each set, one player per policy never reached M2 (R2).

What the rows say:

- **O1** fails on both sets, and R1 shows why. The median simulated player reaches M2 after two blocks under the
  plan's own order, so the median fixed M2 is 36 clean hits and the bar needs 27 or fewer. Only the warm-up alone
  gives that, and it is the same block for every order. Decision-focused helps the players for whom the plan is
  slow (fewer hits for 25 and 30 players), but it cannot move the median. Its second part, not worse than random,
  holds on both sets (88% and 86%; the lower ends of the intervals are 82% and 80%).
- **O2** fails on both sets by little: one set-up of 20 is just over 5% (5.8% and 5.5%), at 1.2 and 2.0 Monte Carlo
  standard errors. The O2b look with 4 x the draws is under 5% on every set-up, which points to Monte Carlo noise
  at the snapshot's sample size, not to a wrong formula: O2 as pre-registered is underpowered (limit 5). The look
  was chosen after seeing the fail, so it is a look, and O2 stays FAIL.
- **O3** passes, but its answers are known by construction: the check is that the repo's gate, its chooser and the
  counting reproduce what the tables were built to give.
- **O5** passes on both sets: in the null world the gate (decide's rule after its label check, as above) never
  opened for any of the 100 players.
- **O6** fails on both sets (34.7 s with CPU 30.1 s, and 21.4 s with CPU 18.1 s). The CPU time is close to the
  wall time, so it is mostly the replay's own cost: the repo's gate and chooser, run on every block of four
  orders, plus 50 gate reruns for M1's interval. Set 0's session needs 249 rerun fits and set 1's 50, because M1's
  reruns stop once the gate passes; that is why set 1's replay is shorter (limit 6).
- **O7**: decision-focused is not better than D-optimal on the median (36 against 36 on both sets). Paired by
  player it takes fewer hits for 34 and 33 players and more for 16 and 17.
- **The headline (R2), MOCK:** in this simulated world the median player passes the repo's gate after the warm-up
  alone (18 clean hits) and gets the direction right after two blocks (36), far fewer than the 184 clean hits of
  a full model.synthetic.session() day (the O4 replay). The world is easy: the simulated features carry no
  measurement error and the launch is linear in them, with planted numbers that are ASSUMED (launch slopes 0.25
  deg/deg roll, 40 deg/m hand vs front foot, 10 deg/m contact height, 0.15 deg/deg shoulder turn; ball noise sd
  1 m/s, 0.6 deg and 0.6 deg; block shifts 2.5 m/s, 0.15 m, 15 deg roll, 15 deg turn and 10 deg elbow; the full
  list is limit 2). These numbers are about the simulation, not about a real player.

## 4. The pre-registered court test (report only)

Written on Tue 8 Dec 2026, before any session with this plan exists. The spec planned it for Saturday's and
Sunday's sessions (5 and 6 Dec); those days passed without data. aryan records his own forehands on Tue 8 Dec, so
the test is fixed now against whichever data sessions exist when it is run.

- **Hypothesis.** Decision-focused ordering reaches M2 in fewer clean hits than the order as played.
- **Data.** By default, the first two sessions whose name has the role `data` (measure/session_name.py) and that
  hold a hits.parquet, in name order (the date comes first): the earlier is the training day, the later the
  held-out day. Two sessions are needed because the repo's gate opens only on another session. Named sessions may
  be given instead, but only with the role data or pilot. A session with the role trial is never read, and its
  folder is never looked inside.
- **Metric.** M2 for the decision-focused order and for the order as played, each with its 90% interval, from the
  replay of the training day's blocks. The replay also prints M1, M2 and M3 for all four policies, each with its
  interval, and the confound. They are MEASURED for one player and nothing more: code scores the model against
  measured balls. The tool's information gains are model output and would be PREDICTED. The row takes its label
  from the days: MEASURED on real sessions, MOCK on the simulated stand-in days the tests feed it, and "no
  numbers" when nothing was read (then the JSON has no top-level label).
- **Minimum for a verdict.** The training day's warm-up (its first block with a usable hit) needs at least 2
  usable hits, which set each feature's scale, and the day needs at least 4 blocks with at least 5 usable hits
  each (usable: a clean drive with every feature and both wall points, model.data.dataset). The held-out day
  needs at least two 5-ball trials of each of late, early, open and closed. Below that, the row prints NOT RUN
  with "N of M" usable hits and blocks for both days and no M2 at all. With exactly one data session, it is
  counted as the training day and the held-out day is none. The warm-up minimum was added on Tue 8 Dec after the
  independent review, still before any session with this plan exists.
- **Supported** (row PASS, exit 0): decision-focused M2 is smaller than as-played M2. A "never" counts as
  infinitely many hits, so decision-focused reaching M2 when the order as played never does also supports it.
- **Falsified** (row FAIL, exit 1): decision-focused M2 is equal to or larger than as-played M2, with at least
  one of them reached.
- **Not decided** (row UNDECIDED, exit 3): both orders never reach M2. No pair of data sessions, or too few usable
  hits, gives NOT RUN and exit 3. The command never exits 0 after comparing nothing.
- **An error is not a verdict** (exit 2): bad arguments, an input that can't be read, or an input the court path
  stops on (any ValueError, for example the repo's model refusing a table) print the error and exit 2, never 1.
- **Command**, from `services/`, once the sessions are built:

      python -m onboarding.validate --real --json

  or with named sessions:

      python -m onboarding.validate --real --session 2026-12-08-data1 --test-session 2026-12-08-data2 --json

  The full replay comes from `python -m onboarding.replay --session NAME --test-session NAME --json PATH`, and the
  metrics for the order as played from `python -m onboarding.metrics --session NAME --test-session NAME`.
- **What to expect.** In the MOCK population the two orders tied for 63 of 100 players on both seed sets, and
  decision-focused was faster for 25 (set 0) and 30 (set 1) (R1). A tie counts as falsified, so for one real player
  the likely outcome is FALSIFIED, or NOT RUN if only one session is recorded. The prediction stays as the spec
  wrote it.

What `--real` printed in this build (no session exists in this container):

    C1   NOT RUN [no numbers] court test: decision-focused ordering reaches M2 in fewer hits than the order as
                played (one real player, report only): NOT RUN: no pair of data sessions with a hit table (found:
                none); training day: none, so 0 of 0 usable hits and 0 of 0 blocks; held-out day: none, so 0 of 0
                usable hits and 0 of 0 blocks. Nothing was compared
    0 PASS, 0 FAIL, 1 NOT RUN in 0 s; exit 3

Its JSON has no top-level label (null), since nothing was read.

## 5. Limits and assumptions, most serious first

1. **O1 fails.** Under the plan's order most simulated players reach M2 after two blocks (R1, set 0: 16 at the
   warm-up alone, 47 at block 2, of 100), so the median fixed M2 is 36 clean hits and the ratio part needs 27 or
   fewer. Only the warm-up alone gives that, and the warm-up is the same block, with the same answer, for every
   order, so in this world the median ratio cannot move. Decision-focused takes fewer hits than the plan's order
   for 25 of 100 players, the same for 63 and more for 12 (R1, set 0): it helps where the plan is slow, but not on
   the median. That is a property of this easy world (limit 2), not a reason to discount the bar. The bar stands
   and O1 fails. The independent reviewer's probe, run outside this package on harder MOCK worlds (the ball's
   noise multiplied by 2 and by 3), found the ratio part passing there and the not-worse-than-random part failing
   narrowly. Validate did not print those numbers, so none are quoted here. No harder world was added as a row:
   chosen after seeing O1 fail, it could only be a look, and it would add more than the 3 minutes such a look was
   allowed.
2. **The simulated world is easy.** The simulated features carry no measurement error (the model sees the very
   values the ball rule used), and the launch is linear in them. The planted numbers, ASSUMED and printed by
   validate (model/synthetic.py, each scaled per player by ASSUMED population spreads): launch slopes 0.25 deg/deg
   forearm roll, 40 deg/m hand vs front foot, 10 deg/m contact height, 0.15 deg/deg shoulder turn and 4.2
   (m/s)/(m/s) hand speed; ball noise sd 1 m/s speed, 0.6 deg elevation and 0.6 deg direction; block shifts 2.5
   m/s hand speed (slow, hard), 0.15 m hand vs front foot (early, late), 15 deg forearm roll (open, closed), 15 deg
   shoulder turn (big-turn), and 15 deg shoulder turn with 10 deg elbow (arm-only). In this world the median
   simulated player passes the gate after the warm-up alone (M1 18 clean hits) and gets the direction right after
   two blocks (M2 36), against 184 clean hits in a full model.synthetic.session() day (the O4 replay). These are
   MOCK and say nothing about a real player: phone and watch noise on court may be much larger, and real players
   do not follow a linear launch rule.
3. **One player's intervals hold the hits played fixed.** They resample only the held-out day (its trials for M2,
   its blocks for M1 and M3), never the training day, so they say how much the answer depends on which held-out
   swings scored it, not how another session would have gone. When every resample agrees the interval has zero
   width, and the output marks it "zero width" (a * in the tables; the O4 replay prints several). For one player
   on court a zero-width interval is not certainty. The reviewer suggested resampling the training day's blocks
   too, which would move the intervals towards how another session would have gone; this build does not do it.
   The population intervals, over 100 players, are the more honest spread, and they are MOCK.
4. **The decision-focused policy plans with a linear model, but M2 is scored by the repo's GP and fix chooser.**
   The information it maximises is about a linear stand-in's decision, not the chooser's. It is not better than
   D-optimal on the median (O7, set 0: both 36 clean hits; fewer hits for 34, the same for 50, more for 16 of
   100 players).
5. **O2 as pre-registered is underpowered, and it fails.** It asks the worst of 20 set-ups to be within 5% at
   8,000 outer draws each, and at that size Monte Carlo noise alone can fail it. The worst gaps are 5.8% (set 0)
   and 5.5% (set 1), at 1.2 and 2.0 standard errors, and the O2b look with 4 x the outer draws gives 3.3% and
   2.7%, under 5% on every set-up. The look was chosen after seeing the fail, so it is not the verdict, and O2
   stays FAIL.
6. **O6 fails because one replay is slow, and on set 1 it sits close to the bar.** Set 0: 34.7 s wall time for
   model.synthetic.session(), with 30.1 s of CPU time (load average 5.6 on 4 CPUs, with the other seed set running
   beside it), so most of it is the replay's own cost. Dealing the four orders takes 2.4 s; scoring M1 to M3 takes
   28.3 s for 282 GP fits and 396 fix chooser searches. Of the scoring, the 33 point fits with the gate's
   1,000-shuffle test take 4.2 s (15%), M1's 249 gate reruns on resampled held-out days take 12.2 s (43%), and
   the chooser's searches take 11.8 s (42%): the gate with its shuffle test is a little over half, the chooser's
   predictions a little under half. Set 1's session needs only 50 rerun fits (79 in all) and took 21.4 s (CPU
   18.1 s). A run of the same seeds on 9d94614, whose code differs from 9d7bfec only in printed text, did the same
   79 fits in 19.1 s and printed a MARGINAL PASS, so set 1's O6 is within run-to-run timing noise of the bar.
   Fewer reruns or shuffles would be faster, but choosing that after seeing the FAIL is not allowed, so O6 stays
   FAIL.
7. **The court test compares one player once.** A tie counts as falsified. In the simulated population the two
   orders tied for 63 of 100 players (R1, set 0), so "falsified" is the likely outcome even if the policy helps on
   average. One session also gives NOT RUN: the gate needs a held-out day from another session.
8. **M1 and M2 are counted at block ends**, so they move in steps of one block.
9. **Not built.** A population learning curve against n (validate prints M3 at the full session; the per-block
   curve with its band is printed by `onboarding.metrics` and `onboarding.replay` for one player). The tool is not
   wired into the coach, by design, and its declaration is the API's plain dict, not the coach's typed functions.
   Nothing here was run on a real session.

### Deviations from the spec, made on purpose

1. **`--real` exits 3, not 0, when there is no session.** The spec says `--real` should say so and exit 0. The rule
   for every frontier package overrides it: `--real` never exits 0 after comparing nothing. Without a usable pair
   it prints NOT RUN with "N of M" usable hits and blocks, and exits 3.
2. **The court days moved.** The spec's court days (Sat 5 and Sun 6 Dec) passed without data. The court test is
   pre-registered against whichever data sessions exist when it is run (section 4). Nothing was run on a real
   session in this build.
3. **M1 on simulated days uses store.verdicts.** `model.store.decide` refuses rows labelled MOCK by design, so on
   MOCK days the gate is decide's own rule after its label check (each outcome's verdict plus the unseen check).
   On MEASURED days it is decide itself. Every output says which.
4. **Removed from the snapshot**: a sensor ladder ("what adding the watch saves"), a watch-noise world and its two
   pass bars (O8a and O8b), a hand-written "faults first" order and a split-run mode. The spec asks for none of
   them, and their bars were not the spec's.

### What git shows, kept apart from what is claimed

Git shows the snapshot 19d6735 (unreviewed work in progress, based on an old main), a merge of main, and the
commits that made the changes above. After the independent review of 257d315, the commits 06962ac (the write
guard folds case and checks file identity), 5022702 (`--real` exits 2 on an input error and 3 on a warm-up too
short), 51941cb (the court row's label comes from the days; one session is the training day), c3bc7a5 (the
planted numbers printed ASSUMED), eb0f5e5 (O6's time split), ff5541b and 9d7bfec (zero-width intervals marked)
and 9d94614 (a docstring) made its fixes, and the commit that carries this text updated the doc. None of them
changes a bar, a seed, a Monte Carlo size or the simulator. Every number in this doc was printed by the runs on
9d7bfec, except set 1's 19.1 s in limit 6, printed by a run on 9d94614. Git does not show when the snapshot's
simulator settings and seeds were chosen. This build kept them as they were and calls them seed set 0. The only
setting chosen after seeing a result is the O2b look (4 x the outer draws), and it is printed as a look, never as
the verdict. The warm-up minimum of the court test was added after the review, before any session with this plan
exists.
