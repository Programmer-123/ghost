# cues: which words make this player change the swing

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package, and every
output carries `"report_only": true`. Every number below was printed by `python -m cues.validate`, and every one of
them is MOCK (simulated), because no session with a cue log exists yet. The cue wordings are MOCK too: they were
written by hand for this package and aryan has not approved them.

## 1. What it is

Ghost picks one fix and words one cue, but the same fix can be said many ways ("turn your shoulders further",
"show your back to the front wall") and players respond to words very differently. This package logs every
delivered cue with the targeted metric measured by code over the hits before and after it, learns for each player
which wording moves that metric most in the fix's direction, and picks the next wording by Thompson sampling. It
sits beside the loop, after the coach has chosen a fix and `measure/build.py` has written the hit table; it never
asks Claude for anything, and a Claude-worded cue can enter the library only as a text a person has read.

## 2. How it works

**The library** (`library.py`). Each fix moves one hit-table column one way, as `coach/rules_fix.py` FIX_COLUMNS
says (`turn_shoulders_more` raises `shoulder_turn_deg`, `bend_elbow` lowers `elbow_deg`, and so on). Every fix with
a column has four hand-written wordings with ids (`turn_shoulders_more:a` to `:d`), all MOCK. `hold_wrist_cock`
has no column, so it has no cues: the change after its cue cannot be measured. Every wording, and every new one
added with `add_reviewed` (which needs a reviewer's name, STATED), must pass the repo's own spoken-cue check
(`coach/numbers.py` cue_problems: one sentence, a short word limit, no number word it knows), the repo's number
finder (`coach/numbers.py` unsourced_numbers, with no number allowed) and this package's number-word check, which
also splits words on hyphens. cue_problems on its own lets "Turn your shoulders twenty-five degrees more." through,
because it splits words on spaces only; unsourced_numbers catches that text, but not "Turn twenty-five more.", which
has no unit; the number-word check catches both. All three are word lists, so a number written some other way can
still get past. Any longer text that quotes a number goes through `check_explanation`, which uses the repo's
number checker (`coach/numbers.py` unsourced_numbers) against the numbers computed from logged rows.

**The log** (`log.py`). One row per delivered cue: player, session, block, fix, cue id, a hash of the cue's words,
delivery (voice or screen), the targeted metric, the fix's direction d (+1 or -1), k, the metric's mean over the
last k usable hits before the cue and over the next k after it, the ball's miss before and after, the chooser's
LOGGED chance of the wording it picked, and a label. The response is

    response = d * (mean of the next k hits - mean of the last k hits)

On court a row comes from a delivery log plus the session's hit table (`rows_from_table`). It is usable only when
the block has k usable hits (clean drives with the metric, `model/data.py` select_rows) before and after the cue,
and neither window reaches into the previous or next cue's windows; a row whose logged words no longer hash to the
library's words is refused. A row may only be labelled MEASURED (a real hit table) or MOCK; any other label is
refused, so no other number can reach the model.

**The response model** (`model.py`). A row's response is put in the player's own swing sds: z = response / s,
where s is the metric's pooled within-block sd over usable hits (`log.swing_scale`). For one player and one fix
with wordings j:

    z ~ Normal(theta_j, sigma^2)           theta_j ~ Normal(mu, tau^2)           mu ~ Normal(0, 1)   (ASSUMED)

sigma^2 is the pooled within-wording variance, steadied by 4 pseudo-rows at 2 / k (the variance of a difference of
two k-hit means of unit-sd hits). tau is the empirical Bayes step: the value on a grid from 0.05 to 2 that
maximises the marginal likelihood of the wording means with mu integrated out,

    ybar_j ~ Normal(0, D + 11'),   D = diag(tau^2 + sigma^2 / n_j)          (wordings with n_j > 0 only)

and each wording's posterior, given tau and mu's posterior mean, is the normal-normal one:

    precision_j = 1 / tau^2 + n_j / sigma^2,      mean_j = (mu / tau^2 + n_j ybar_j / sigma^2) / precision_j

Only a player's own rows enter that player's posterior. The uncertainty in tau and mu is not carried into it
(plug-in empirical Bayes); section 3 shows what that costs.

**The chooser** (`chooser.py`). Thompson sampling picks each wording with its posterior chance of being the
player's best, estimated from 1000 joint draws. Every allowed wording keeps a chance of at least 0.025, and no
wording is said more than 5 times in a row (on the next pick it has no chance):

    p_j = 0.025 + (1 - 0.025 |allowed|) q_j        q = Thompson's chances over the allowed wordings, renormalised

The pick is drawn from p, and p of the pick is logged. The baselines are epsilon-greedy (the highest posterior
mean, or a random allowed wording with chance 0.1) and the fixed order (the wordings in library order, round and
round).

**The simulator** (`simulate.py`, MOCK). Each player has one fix, the library's fixes in rotation, and the metric's
mean and hit-to-hit sd come from `model/synthetic.py` BASE. The player hits a warm-up block of 12 hits, whose sd is
the player's measured swing scale (`log.swing_scale`, as on court). Then each cue is an episode of 2k hits, k = 3:
k reset hits, the cue, k hits with the cue in mind, five cues to a block. Every hit is

    metric = mean + block level + drift * hit number + Normal(0, swing sd)
             + [the k cued hits] d * (theta + block response) * swing sd

with theta drawn per player and wording from Normal(wording mean, 0.5), wording means 0.5, 0.3, 0.2 and 0 swing
sds, a block level sd of 0.5 (it cancels inside a block), a block response sd of 0.15, a drift of -1 swing sd over
360 hits and no carry-over (rows S0 to S0c). All of these sizes are ASSUMED; nobody has measured how far a spoken
cue moves a swing. The null world gives all of a player's wordings one theta. Rows are Gaussian around the planted
effect, which is the response model's own family (row S3).

**Offline scoring** (`offline.py`). A new stationary policy pi is scored per player p over that player's T rows:

    IPS   phi_p = (1/T) sum_t  pi(a_t) / mu_t * r_t
    DR    phi_p = (1/T) sum_t [ sum_j pi(j) q_p(j) + pi(a_t) / mu_t * (r_t - q_p(a_t)) ]

mu_t is the LOGGED chance of the pick. The reward model q_p is each wording's mean response over the other players
only: players are dealt into 5 folds, and a player's q is fitted on the other folds, so a player's own rows can
never move its own q (row C8; a test perturbs the held-out rows and checks it). The estimate is the mean of phi_p
and its 90% interval is mean +- t sd(phi_p) / sqrt(players), t the two-sided 90% point of Student's t on players - 1
degrees of freedom.

**The court test.** The one-way F of the responses (in swing sds) on the wording labels, with a p value from
dealing the labels out again inside each block: p = (1 + number of dealt F >= observed F) / (1 + deals).

**Labels.** Before and after means are MEASURED on a real hit table and MOCK in the simulator. A posterior fitted
from real rows is "FITTED from MEASURED hits"; the chooser's pick and chances for a real player are PREDICTED; on
MOCK rows both are MOCK. A reviewer's name is STATED. Planted sizes and settings are ASSUMED and printed as numbers.
In the JSON each row carries its own label: on `--real` the counts of rows are MEASURED and the court test is
"FITTED from MEASURED hits"; every `--synthetic` row is MOCK. `--real` prints no posterior and no best-wording
chance at all, because the best-wording claim is not calibrated (C3 FAIL) and is not a finding.

## 3. The checks

Commands, from `services/`:

    python -m cues.validate --synthetic                 # seed set 0, the pre-registered run
    python -m cues.validate --synthetic --seed-set 1    # every simulation again on fresh seeds

**What git shows.** The world, the response model and the chooser first appear in commit 9b49d06 and the plan
(run counts, seeds, claim rules, bars C1 to C6, REPORT rows C7 to C9) in 74d36b3. `model.py` and `chooser.py` have
no code change from 9b49d06 to the final commit, and `offline.py` none from 74d36b3 (a later commit only shortened
the first line of three docstrings). `library.py`'s wordings have not changed since 9b49d06; its number check was
tightened after the review (see below). `log.py` changed after
9b49d06 in the court path only: the window overlap rule (e012390) and the usable-hit gate, which is now the repo's
`model/data.py` select_rows. `simulate.py` changed once, in
e012390, to keep each episode's before and after means for `to_rows`; it consumes the same random numbers, and
both seed sets printed the same values before and after it. No pass condition in `validate.py` changed after
74d36b3. Later commits added the rows marked "[added after results]" (C3f, C3d, C3a, C3o, S3 in 5a45c05; S4 to S6b
in 469f371) and fixed the real path. The review fixes, after the merge commit 1e631ff, moved no bar, world, setting
or registered value. They added row C4b and the notes printed under C1, C2, C3, C4s and C5, moved C4p beside C4c,
added eight spelled-number texts to C6 (so its count grew), tightened the cue number check, and changed `--real`:
input errors now exit 2, no F or p is computed on NOT RUN, R1b (the best wording) is gone, and the read and write
guards follow symlinks.

All 13 commits of the first build (9b49d06 to 66c7bd1) fall within 26 minutes, so git cannot show that the
settings and the plan came before the first full run of set 0. That part rests on the builder's word, below.

**The builder's statement, which git cannot check.** The settings in 9b49d06 were written before any result was
seen, except that one 200-player smoke run of the three policies' regret was made after the code was written and
before that commit. Before 74d36b3 only a small plan was run, to find crashes. The first full run of set 0,
after 74d36b3, showed C3 failing; nothing in the plan, the world or the settings changed after it.

Both runs print MOCK numbers only and both exit 1 because C3 fails. Set 0: 10 PASS (2 of them marginal), 1 FAIL in
95 s; set 1: 10 PASS, 1 FAIL in 95 s (the two ran side by side on one core each).

How the bars are read (fixed in 74d36b3): C1 is the median over players of each player's regret ratio. A claim is
a posterior chance above 0.8 that a wording is the best, looked at after every row: C2 counts a claim on the true
best by the 40th row, C3 any claim by the 60th. C4's truth is the world's mean value of the policy (in degrees of
shoulder turn) and its error is the median over 200 logs of |estimate / truth - 1|. C5's backfire is a true effect
of 0.5 swing sd or more the wrong way; "dropped" means that wording's Thompson chance, before the floor and the
cap, is below 0.05 after the 30th row (row S5). C2 and C5 keep 200 players each from the default world by
rejection sampling. **C5's reading is the builder's, not the spec's plain one.** Read plainly ("a wording that
backfires is dropped by cue 30", any backfire below 0, default world), the pre-registered row is C5a: 78.7% and
70.8%, below 80%. Under that reading C5 fails on both seed sets. validate prints this under the C5 row.

| Id | What (all MOCK) | Bar | Set 0 | Set 1 | Result |
|---|---|---|---|---|---|
| C1 | regret at cue 60, Thompson / fixed order, median of 200 | <= 0.6 | 0.486 | 0.508 | PASS |
| C1e | epsilon-greedy / fixed order, median | REPORT | 0.302 | 0.304 | REPORT |
| C1m | ratio of median regrets, Thompson / fixed | REPORT | 0.448 | 0.514 | REPORT |
| C1a | median regret (swing sds): Thompson; epsilon; fixed | REPORT | 14.9; 11.0; 33.3 | 15.3; 10.8; 29.8 | REPORT |
| C1c | Thompson picks where the run cap gave a wording no chance | REPORT | 5.5% | 4.6% | REPORT |
| C1t | tau at the grid floor; at its ceiling, after the last cue | REPORT | 6.5%; 0.5% | 8.5%; 0.0% | REPORT |
| C2 | best found (P > 0.8) by cue 40, gap >= 1 sd | >= 70% | 99.0% of 200 | 100.0% of 200 | PASS |
| C2i | exact 95% interval of that rate | REPORT | 96.4 to 99.9% | 98.2 to 100.0% | REPORT |
| C2w | a wrong wording claimed within 40 cues | REPORT | 4.5% | 3.5% | REPORT |
| C2d | players drawn to keep these (share with such a gap) | REPORT | 3600 (5.6%) | 3600 (5.6%) | REPORT |
| C3 | null world: best wording claimed by cue 60, 200 players | <= 10% | 30.0% | 33.5% | FAIL |
| C3i | exact 95% interval of that rate | REPORT | 23.7 to 36.9% | 27.0 to 40.5% | REPORT |
| C3e | claimed within 40 cues; claimed at the 60th only | REPORT | 25.0%; 6.5% | 30.0%; 3.0% | REPORT |
| C3t | tau at the grid floor after the last cue | REPORT | 56.0% | 63.5% | REPORT |
| C3f | first false claim at rows 1-10; 11-30; 31-60 (added after results) | REPORT | 17; 26; 17 | 23; 31; 13 | REPORT |
| C3d | those claims still above 0.8 with 20,000 draws (added after results) | REPORT | 49 of 60 | 58 of 67 | REPORT |
| C3a | tau above the grid floor at the first claim (added after results) | REPORT | 60 of 60 | 67 of 67 | REPORT |
| C3o | fixed order, same model: claimed by cue 60 (added after results) | REPORT | 36.0% | 30.0% | REPORT |
| C4 | DR value of 'all wordings evenly', median error, 200 logs | <= 15% | 14.0% | 12.2% | PASS (marg. set 0) |
| C4c | its 90% interval holds the true value | 85% to 95% | 91.0% of 200 | 92.5% of 200 | PASS |
| C4p | coverage of these players' own mean value | REPORT | 98.0% | 97.5% | REPORT |
| C4ci | exact 95% interval of that coverage | REPORT | 86.1 to 94.6% | 87.9 to 95.7% | REPORT |
| C4v | the true value (world mean of the policy, degrees) | REPORT | 0.967 | 0.967 | REPORT |
| C4i | inverse propensity: median error; coverage | REPORT | 13.3%; 89.0% | 13.3%; 93.5% | REPORT |
| C4d | DR of 'always the plain wording': median error; coverage | REPORT | 11.9%; 88.5% | 12.4%; 90.5% | REPORT |
| C4s | logged picks where the run cap gave a wording no chance | REPORT | 5.2% | 5.2% | REPORT |
| C4b | share of capped picks on the planted best (added after results) | REPORT | 85.8% | 86.1% | REPORT |
| C5 | backfire >= 0.5 sd dropped by cue 30 (plain: C5a) | >= 80% | 84.0% of 200 | 88.5% of 200 | PASS (marg. set 0) |
| C5i | exact 95% interval of that rate | REPORT | 78.2 to 88.8% | 83.2 to 92.6% | REPORT |
| C5a | any backfire (below 0), default world: dropped by cue 30 | REPORT | 78.7% of 164 | 70.8% of 154 | REPORT |
| C5p | those players: share of cues 31 to 60 on the worst wording | REPORT | 6.1% | 7.0% | REPORT |
| C6 | Claude-style texts with an invented number refused | all | 211 of 211 | 211 of 211 | PASS (by construction) |
| C6l | library wordings that fail the repo's cue check | 0 | 0 of 40 | 0 of 40 | PASS |
| C6r | cue rows labelled other than MEASURED or MOCK refused | all | 5 of 5 | 5 of 5 | PASS |
| C6x | explanations: computed numbers kept; invented refused | all | 3 of 3; 3 of 3 | 3 of 3; 3 of 3 | PASS |
| C7 | court test, 6 blocks of 5 cues: p < 0.05, default world | REPORT | 14.0% of 200 | 19.5% of 200 | REPORT |
| C7r | default world: players whose log was enough to run it | REPORT | 172 of 200 | 176 of 200 | REPORT |
| C7n | null world: p < 0.05 of those run | REPORT | 1.0% of 198 | 1.5% of 199 | REPORT |
| C7x | exact 95% interval of that size | REPORT | 0.1 to 3.6% | 0.3 to 4.3% | REPORT |
| C8 | held-out player's reward model moved by its own rows | 0 | 0 of 50 | 0 of 50 | PASS (by design) |
| C9 | carry-over 0.3 of the last cue's effect: C1's ratio | REPORT | 0.458 | 0.514 | REPORT |

**Why C3 fails.** In the null world every wording works the same, yet the chooser claimed a best wording for
30.0% and 33.5% of players at some point in their 60 cues. Four printed rows point at the cause:

- It is the model, not Thompson's way of spending cues: saying the wordings in fixed order with the same model
  claims a best wording for 36.0% and 30.0% (C3o).
- Every false claim came while the empirical Bayes spread tau was above the grid floor (C3a: 60 of 60 and 67 of
  67). With four wordings the fitted spread is sometimes large by chance, and the plug-in posterior then treats the
  wordings as truly different, with no allowance for tau's own uncertainty. This is partly the cause, not all of
  it: how much of the rate a posterior over tau would remove is not printed here.
- Looking after every row adds to it: at the 60th row alone the rate is 6.5% and 3.0% (C3e), and the first false
  claims are spread over the whole run (C3f).
- Monte Carlo noise in the chance is a small part: 49 of 60 and 58 of 67 claims stay above 0.8 with 20,000 draws
  (C3d).

So the chooser's "this is your best wording" must not be shown to a player as a finding. The bar is not loosened.
A fix that carries tau's uncertainty (a full posterior over the tau grid) was not tried, because changing the
model after this result would be tuning it to the bar.

**Marginal and by construction.** C4 passes at 14.0% on set 0, within 10% of its 15% bar, and C5 at 84.0%, within
10% of its 80% bar; both pass more clearly on set 1 (12.2%, 88.5%); C5 fails under the spec's plain reading (C5a,
above). C6 passes by construction: every text it tries is refused by the repo's cue check, its number finder and
this package's number-word check (row C6n), which are word lists; a number written some other way can still get
past. C8 passes by design of the fold split; it guards against a coding mistake. C1, C2, C3 and C5 are favoured by
construction, because the simulator draws Gaussian rows around the planted effect, as the model assumes (row S3,
and a note printed under each of those four rows); it adds block response shifts and drift, which the model does
not have. C2 is easy: its players' best wording beats the second by at least 1 swing sd, which only 5.6% of the
world's players have (C2d). C1 depends on the planted spread between wordings; epsilon-greedy does better than
Thompson sampling here (C1e: 0.302 and 0.304).

## 4. The pre-registered court test

Report only: it is never used to change the coach, the model, the library or the trials.

- **Hypothesis.** For this player and this fix, the change in the targeted metric after a cue differs by wording.
- **Data.** Every data session (role `data` in its name) whose folder in `data/processed/sessions` has a cue log
  `cues.jsonl`, one JSON object per delivered cue (`log.Delivery`: player, block, fix, cue_id, cue_hash, delivery,
  hit_no of the first hit after the cue, the LOGGED chance, the policy). The rows are measured from each
  session's hit table (`coach.hits.load_table`). The test uses one player (the one with the most usable rows) and
  one fix (the one with the most usable rows; ties go to library order). A blind trial session is refused and
  nothing opens `data/processed/trials/`: a session folder, hits.parquet, session.yaml or log that resolves there
  after symlinks is refused before any file is opened, for the default sessions folder as for a given one, and so
  is a session folder whose real name (after symlinks) has the role `trial`. No counted code (coach, trial,
  measure, model, web) reads `cues.jsonl`, and it must never be written into a trial session's folder.
- **Metric.** The within-block permutation p of the F of section 2, with 1999 deals (row S6b). Its label is
  "FITTED from MEASURED hits".
- **Minimum sample.** At least 6 blocks with logged cues for one player among the rows that enter, and at least
  two wordings with 5 usable rows each (row S6). Only rows of wordings with 5 or more usable rows enter. Below that
  the command prints NOT RUN, exits 3 and prints "N of M cue rows" (entering of logged); no F or p is computed.
- **Pass bar.** p below 0.05 (exit 0).
- **Falsified.** p of 0.05 or more (exit 1): no evidence that wording mattered for this player. With 6 blocks of 5
  cues the MOCK power is only 14.0% and 19.5%, and the test rejects 1.0% and 1.5% of null players (C7, C7n), so a
  FAIL on the first court data will usually mean "not shown", not "wording does not matter".
- **Command.** `python -m cues.validate --real --json` (the registered run: every data session with a cue log).
  `--session NAME` (repeatable) and `--log PATH` (with one session) run a chosen subset.
- **Now.** No cue log exists, so it prints NOT RUN, "0 of 0 cue rows", and exits 3 (read fine, too little to
  compare). Input errors exit 2: a named sessions folder, session or log that does not exist, a broken log (the
  message says "0 of M cue rows" with M the log's lines), or a hit table or session.yaml that cannot be read.

## 5. Limits and assumptions, most serious first

1. **Everything is MOCK.** No cue has been logged on court. Every planted size is ASSUMED (rows S0 to S0c): how far
   a spoken cue moves a swing metric, how much players differ, the block shifts and the drift. If real wordings
   differ by far less than 0.5 swing sd, no bar here says anything about them.
2. **The best-wording claim is not calibrated (C3 FAIL).** In a world where wording does not matter the chooser
   claimed a best wording for 30.0% and 33.5% of players (C3), partly because the plug-in empirical Bayes spread
   ignores its own uncertainty (C3a, C3o). The chooser can still be used to spread cues sensibly, but its claims
   must not be shown or quoted.
3. **The court test is weak at its minimum sample.** Power 14.0% and 19.5% at 6 blocks of 5 cues, size 1.0% and
   1.5% (C7, C7n). It needs far more cues than one session gives to detect differences of the planted size.
4. **Favoured by construction.** In C1, C2, C3 and C5 the rows are Gaussian around the planted effect, the
   model's own family (S3), and C2 keeps only players with a large gap (C2d). C5 passes only under the builder's
   reading; under the spec's plain reading it is 78.7% and 70.8% (C5a), below 80%.
5. **Offline scoring was checked on logs of 50 players.** C4 passes, marginally on set 0 (14.0%), with 50 players
   per log (row S4) and the truth taken as the world's mean value. One player's log would be much noisier (not
   measured). C4c's truth is the world's mean value; beside it, the interval over-covers these players' own mean
   value (C4p: 98.0% and 97.5%). The run cap gives one wording no chance at 5.2% of logged picks (C4s), and that
   pulls the IPS and DR estimates down: a capped wording has logged chance 0, and it is the planted best in 85.8%
   and 86.1% of capped picks (C4b), so the estimate misses some of the best wording's response. The size of that
   pull is not printed.
6. **The protocol is ASSUMED.** Each cue follows k = 3 reset hits that serve as "before". If a cue's effect lasts
   into the next reset, "before" is no longer a baseline. With 0.3 of the effect carried over, C1's ratio is 0.458
   and 0.514 (C9), but the other bars were not re-run with carry-over.
7. **Thompson sampling is not the best chooser here.** Epsilon-greedy has lower regret (C1e) in this world; C1
   only compares Thompson sampling with the fixed order, as the spec asks.
8. **The wordings are MOCK.** They were written by the builder, not by a coach, and need aryan's approval before
   any is said on court. Nothing here makes or approves a wording live.
9. **The court scale includes cued hits.** On court a row's z divides by the metric's pooled within-block sd over
   every usable hit, cued ones too, so a strong cue inflates it a little. The court test's F does not depend on
   that scale; the posterior means do.
10. **Not built.** The simulator has no ball (the log keeps the ball's miss before and after on court only), voice
   and screen deliveries are logged but not modelled, and nothing in the app writes a cue log yet: the coach still
   says one cue per fix, and this package changes nothing in it. No prior is shared across players.
