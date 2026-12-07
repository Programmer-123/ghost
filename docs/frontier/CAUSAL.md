# causal: does Ghost's advice survive the gap between correlation and intervention?

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package, and every
output carries `"report_only": true`. Every number below was printed by `python -m causal.validate`, and every one of
them is MOCK (simulated), because no court data session exists yet.

## 1. What it is

Ghost's model learns how the ball moves WITH the swing from one hit to the next, but its advice is a claim about what
happens when the player DELIBERATELY changes one thing. The session plan's instructed blocks ("hit early", "open the
face", ...) are deliberate changes, so this package uses them to test the advice: what each instruction did to the
swing, how the hit-to-hit slope compares with the block-to-block slope, what the instructions say as instruments,
and whether the model, fitted without a block, predicts what that block did to the ball. It sits beside the loop,
after `measure/build.py` has written a data session's hit table, and it changes nothing in it.

## 2. How it works

**Input.** One session's clean drives with every feature and outcome (`model.data.dataset` on
`coach.hits.load_table`), each with its block. `plan.py` maps each block to "normal" or one of eight instructions
and the feature it is meant to move (it mirrors `model/synthetic.py` BLOCKS; a test checks it). A blind trial
session (role `trial`, or blocks named T01, T02, ...) is refused, and nothing reads `data/processed/trials/`.

**1. What each instruction did (first stage).** For block b with mean m_b at time t_b, the normal baseline is the
hit-weighted straight line through the two normal blocks' means, read at t_b:

    shift_b = m_b - baseline(t_b)

Its 80% interval resamples hits inside every block (the block bootstrap of the block means). The verdict says
whether the instruction moved its target, by how many within-block spreads, with first-stage F = (shift / se)^2,
and which other features moved (|z| >= 2.5 and at least 0.25 spreads). Every instruction is called a compound
treatment, because it may move several features at once.

**2. Drift, two readings.** Two normal blocks give one gap per number. Reading A treats the gap as a straight-line
drift and takes it out of every shift; its intervals carry hit noise and the line's own uncertainty. Reading B
treats the gap as block-to-block noise: with two normal blocks the 80% interval of a shift is
(m_b - mean of normals) +- t(0.90, 1 d.o.f.) * sqrt(3/4) * |gap|. Nothing in one session can tell the two apart, so
both are printed. Reading B's width is itself random with one degree of freedom.

**3. Two slopes.** Within: the outcome on all features at once with each block's mean removed from every column
(block fixed effects), with an 80% interval from resampling whole blocks. Between: block means of
(y minus the other features' within contributions) on block means of the feature, weighted by hits, with a t
interval on (blocks - 2) d.o.f. The test that they are equal uses

    t = (between - within) / sqrt(se_between^2 + se_within^2),   on (blocks - 2) d.o.f.

When a feature's measurement noise sd s_j is known, the within slope is corrected by the method of moments:

    (S - (n - blocks) diag(s^2)) b = s_xy,   S, s_xy = the within-block sums of products

The hit table has no per-feature uncertainty column, so on court data no slope is corrected and the report says so.
The repo's own within-block slope of launch angle on forearm roll is `scripts/physics_check.py`; it is not repeated.

**4. Instructions as instruments.** The strong instructed blocks' indicators instrument the features they target,
with an intercept and a time trend as controls. With P the projection onto the instruments and M = I - P:

    k-class   b(k) = (X'(I - k M) X)^-1 X'(I - k M) y      k = 1 is 2SLS
    LIML      k = smallest root of det([y X]'[y X] - k [y X]' M [y X]) = 0
    JIVE      x_hat_i = (P X - h_i x_i) / (1 - h_i), h_i = P_ii,  b = (X_hat' X)^-1 X_hat' y

A block is used only if its target moved by at least 0.25 of the feature's within-block spread AND its first-stage
F is at least 16.38 (Stock and Yogo, one instrument, 10% size distortion). Otherwise the report prints "the
instruction did not move this feature" and gives no estimate from it. Intervals hold hit noise only, widened by
sqrt(J / d.o.f.) when the over-identification statistic J says the instruments disagree. The report says when 2SLS,
LIML and JIVE disagree.

**5. Interventional calibration.** For each instructed block b: fit the repo's learned model (the GP,
`model.evaluate.LEARNED`) on every hit EXCEPT block b, predict every hit of block b and of the normal blocks, and
put those predictions through the same baseline:

    predicted_b = mean of predictions over block b - baseline of the predictions over the normal blocks at t_b
    observed_b  = shift_b of the measured outcome

Across blocks the report gives the slope of observed on predicted (1 is perfect), sign agreement, and how many
observed shifts fall inside the GP's stated 80% range. The one-sided p that the slope is above 0 comes from a
refitted permutation: each block's mean (less a straight line fitted to all blocks) is dealt out again among the
instructed blocks, each block's hits moved with it, and every left-out fit is redone on each deal (199 deals in
validate, 1,999 in the report). Shuffling observed shifts against fixed predictions is not valid here, because a
block's prediction is learned partly from its partner block's outcome. RULES (`coach/rules_fix.py`) is asked the
same question by flying every normal-block hit with its launch changed by RULES' assumed slopes times the block's
feature shift; RULES learns nothing from the session, so a plain shuffle is valid for it.

**6. Per fix.** For each fix in `coach.trial_design.FAULT_FIXES`, the evidence is a strong instructed block that moved
the fix's feature in the fix's direction. Supported: the block's observed 80% interval (reading A) lies wholly on the
side the model predicts. Contradicted: wholly on the other side. Not testable: no such block, a predicted change
whose range includes zero, a predicted change smaller than the block's own 80% half-width, or an observed interval
that includes zero. The row also says whether the verdict survives reading B.

**Simulator (`sim.py`, MOCK).** It mirrors `model/synthetic.py`: the same ten blocks, feature means and spreads, and
straight-line slopes that match least squares on `model.synthetic.session` (a test bounds each slope's effect per
spread within 15% of one ball's noise). It adds, all ASSUMED:

    y = y0 + sum_j b_j (x_true_j - base_j) + g m + block noise + drift + hit noise
    x_measured = x_true + noise (noise_sd spreads) + [lambda m on the confounded feature]

m is an unmeasured standard-normal mishit per hit. g is set so that the within slope of wall height on forearm roll
is (1 + planted_bias) times the causal slope (planted_bias = 1.0, lambda = 0.5 spreads). Every instruction also
moves a second feature by 0.5 spreads (a planted spill-over), the outcomes carry block noise (wall height 0.04 m)
and a straight-line drift (wall height 0.04 m first hit to last), and features carry 0.3 spreads of noise.

## 3. The checks

SECTION 3 PENDING

## 4. The pre-registered court test

Report only: it is never used to change the model, the rules or the trials.

- **Hypothesis.** On the data sessions pooled (16 instructed block instances planned: eight in each of two
  sessions), the slope of measured against model-predicted block-mean shift in wall height (`wall_y_m`) is above 0.
- **Metric.** The calibration slope of section 2.5, one intercept per session, with its 80% t interval, and the
  one-sided refitted permutation p.
- **Pass bar.** p below 0.05. The slope's 80% interval is reported against 1.
- **Falsified (advice not supported).** The slope's whole 80% interval lies below 0.5: a deliberate change delivered
  less than half of what the model predicted.
- **No verdict.** Fewer than 12 scored instructed blocks, or any instructed block with fewer than 5 usable hits: the
  command prints NOT RUN, exits 3, and keeps any slope or p only in the JSON, marked not a result. It always prints
  how many of the hit table's rows were usable.
- **Command**, from `services/`, once the data sessions' hit tables exist:

      python -m causal.validate --real --json

  It pools every session in `data/processed/sessions` whose name has the role `data`. To name them:
  `python -m causal.validate --real --session 2026-12-08-data1 --session 2026-12-08-data2 --json`.
  The full six-part report: `python -m causal.report --session NAME [--session NAME2] --json PATH`.

The spec named Saturday 5 and Sunday 6 Dec as the data days. The data is now recorded on Tue 8 Dec, so the test pools
every data session instead of fixing two dates. This was written down before any court data existed.

## 5. Limits and assumptions, most serious first

SECTION 5 PENDING
