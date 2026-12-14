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

**Labels.** On a hit table, block means and shifts are MEASURED. Everything fitted from them (the two slopes, the
instrument estimates, the calibration slope, the per-fix verdicts and the court test's slope) is labelled "FITTED
from MEASURED hits", as the repo labels a slope fitted to measured hits (`coach/physics_check.py`). Model
predictions are PREDICTED. Everything simulated is MOCK.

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
F is at least 16.38 (Stock and Yogo, one instrument, 10% size distortion; row S1). Otherwise the report prints "the
instruction did not move this feature" and gives no estimate from it. Intervals hold hit noise only, widened by
sqrt(J / d.o.f.) whenever the over-identification statistic J is larger than its degrees of freedom. The report
says when 2SLS, LIML and JIVE disagree. Every instrument interval uses a t quantile on the over-identification
d.o.f. (instruments minus features) whenever that is above 0, widened or not; with exactly as many instruments as
features it uses the normal quantile.

**5. Interventional calibration.** For each instructed block b: fit the repo's learned model (the GP,
`model.evaluate.LEARNED`) on every hit EXCEPT block b, predict every hit of block b and of the normal blocks, and
put those predictions through the same baseline:

    predicted_b = mean of predictions over block b - baseline of the predictions over the normal blocks at t_b
    observed_b  = shift_b of the measured outcome

Across blocks the report gives the slope of observed on predicted (1 is perfect), sign agreement, and how many
observed shifts fall inside the GP's stated 80% range. The one-sided p that the slope is above 0 comes from a
refitted permutation: each block's mean (less a straight line fitted to all blocks) is dealt out again among the
instructed blocks, each block's hits moved with it, and every left-out fit is redone on each deal (199 deals in
validate, 1,999 in the report; row S1b). Shuffling observed shifts against fixed predictions is not justified
here, because a block's prediction is learned partly from its partner block's outcome; how far that shortcut's size
is off is not measured. RULES (`coach/rules_fix.py`) is
asked the same question by flying every normal-block hit with its launch changed by RULES' assumed slopes times the
block's feature shift; RULES learns nothing from the session, so a plain shuffle is valid for it.

**6. Per fix.** For each fix in `coach.trial_design.FAULT_FIXES`, the evidence is a strong instructed block that moved
the fix's feature in the fix's direction. Supported: the block's observed 80% interval (reading A) lies wholly on the
side the model predicts. Contradicted: wholly on the other side. Not testable: no such block, a predicted change
whose range includes zero, a predicted change smaller than the block's own 80% half-width, or an observed interval
that includes zero. The row also says whether the verdict survives reading B.

**Simulator (`sim.py`, MOCK).** It mirrors `model/synthetic.py`: the same ten blocks, feature means and spreads, and
straight-line slopes that match least squares on `model.synthetic.session` (a test checks them against it). It
adds, all ASSUMED:

    y = y0 + sum_j b_j (x_true_j - base_j) + g m + block noise + drift + hit noise
    x_measured = x_true + noise (noise_sd spreads) + [lambda m on the confounded feature]

m is an unmeasured standard-normal mishit per hit. g is set so that the within slope of wall height on forearm roll
is (1 + planted_bias) times the causal slope (planted_bias = 1.0, lambda = 0.5 spreads). Every instruction also
moves a second feature by 0.5 spreads (a planted spill-over), the outcomes carry block noise (wall height 0.04 m)
and a straight-line drift (wall height 0.04 m first hit to last), and features carry 0.3 spreads of noise.

## 3. The checks

Commands, from `services/`:

    python -m causal.validate --synthetic                 # seed set 0, the pre-registered run
    python -m causal.validate --synthetic --seed-set 1    # every simulation again on fresh seeds

Seed set 0 is the pre-registered run; seed set 1 re-runs every check on new simulated sessions.

**What git shows.** `validate.py` first appears in commit 4d7449e (7 Dec, 23:26 UTC), already with the bars of C1 to
C8 and their worlds, run counts and seeds. Comparing that commit's pass conditions with today's shows two changes:
C4 now counts feature leaks apart from block leaks (the same leaks fail it), and R1 also needs its interval not
wholly below 0.5 (a fix after the independent review). REPORT rows came in later commits (c71c87b, de216c0, d540c3d,
e756708, 8fbc72a) and, after the review, 87a20be added C3f, C3v, C3w, C3x, C4f, C4g and C4e as a Monte Carlo.
Git cannot show what ran before 4d7449e.

**The builder's own statement, which git cannot check.** The worlds, run counts and seeds of the bars were set
before the first full run, and no bar changed after a result was seen. One change was tried against a result and
reverted before any commit: a floor on reading B's width, which made C5 fall to 1.9%, below its 2% bar (a number
from that reverted code, which no current command prints). The kept reading B is the exact t on one d.o.f., which
was already in the 3 Dec snapshot (0d98db1, `stats.py`).

Both runs print MOCK numbers only and both exit 1. Set 0: 8 PASS, 2 FAIL, 48 REPORT in 277 s. Set 1: 7 PASS, 3 FAIL,
49 REPORT in 277 s (the two ran side by side). Rows S1 to S1c print the report's settings quoted in sections 2 and
4. The default MOCK world (rows S0 to S0c, ASSUMED) plants a +100% within bias through a mishit that pushes measured
forearm roll by 0.5 spreads, feature noise of 0.3 spreads, a spill-over of 0.5 spreads, 19 hits per block, and on
wall height a block noise sd of 0.04 m, a drift of 0.04 m and a causal slope of -0.0224 m per degree of roll. The
causal world has no mishit and no feature noise, and keeps the spill-over, drift and block noise.

| Id | What (all MOCK) | Bar | Set 0 | Set 1 | Result |
|---|---|---|---|---|---|
| C1 | confounded, 200 runs: LIML median error (within's) | 25%; w +100% | +13.4% (+101%) | +16.6% (+103%) | PASS |
| C1w | within's median error, +100% planted (by construction) | REPORT | +101.3% | +103.1% | REPORT |
| C1s | instrument limit's error from the spill-over | REPORT | +14.1% | +14.1% | REPORT |
| C1e | 2SLS / JIVE median errors | REPORT | +14.8% / +12.1% | +18.0% / +15.6% | REPORT |
| C1c | LIML 80% interval holds causal slope; disagreements | REPORT | 75.0%; 0 of 200 | 77.5%; 0 of 200 | REPORT |
| C1m | mishit push (m/sd); block wall sd vs generator | REPORT | 0.38; 0.41 vs 0.16 | 0.38; 0.41 vs 0.16 | REPORT |
| C2 | causal, 400 runs: within = between rejected at 5% | 2% to 8% | 2.2% | 3.0% | PASS (marginal set 0) |
| C2i | exact 95% interval of that rate | REPORT | 1.0 to 4.2% | 1.6 to 5.2% | REPORT |
| C2s | median stated se over sd across runs | REPORT | 1.05 | 0.98 | REPORT |
| C2a | all 12 targeted feature x outcome pairs | REPORT | 2.9% of 4800 | 2.9% of 4800 | REPORT |
| C3 | causal, 80 sessions: median calibration slope | 0.8 to 1.2 | 1.030 | 1.035 | PASS |
| C3c | confounded (+100% bias): median calibration slope | below 0.6 | 0.707 | 0.682 | FAIL |
| C3f | same sessions, open and closed predicted at 2x planted | REPORT | 0.495 | 0.492 | REPORT |
| C3g | predicted / planted, open and closed: causal; confounded | REPORT | 0.96; 1.37 | 0.96; 1.43 | REPORT |
| C3p | causal: power at 8 blocks; at 16 | REPORT | 100.0%; 100.0% | 100.0%; 100.0% | REPORT |
| C3q | confounded: power at 8; at 16 | REPORT | 100.0%; 100.0% | 98.8%; 100.0% | REPORT |
| C3m | confounded: "not supported" at 8; at 16 | REPORT | 1.2%; 0.0% | 0.0%; 0.0% | REPORT |
| C3h | half strength: median slope; power at 8; at 16 | REPORT | 1.04; 100%; 100% | 1.00; 100%; 100% | REPORT |
| C3k | +50% bias: median slope; power at 8; at 16 | REPORT | 0.79; 100%; 100% | 0.80; 100%; 100% | REPORT |
| C3z | no effect on ball, 60 runs: p < 0.05 (95% CI) | REPORT | 8.3% (2.8 to 18.4%) | 1.7% (0.0 to 8.9%) | REPORT |
| C3w | no effect, 180 sessions: p < 0.05 at 8; 16 pooled | REPORT | 5.0%; 4.4% | 2.8%; 5.6% | REPORT |
| C3x | exact 95% intervals, 8; 16 | REPORT | 2.3 to 9.3%; 1.2 to 11.0% | 0.9 to 6.4%; 1.8 to 12.5% | REPORT |
| C3v | no effect: "not supported" at 8; at 16 | REPORT | 18.9%; 25.6% | 23.9%; 27.8% | REPORT |
| C3r | causal: GP's stated range holds; with ball noise | REPORT | 47.1%; 55.0% | 42.9%; 51.2% | REPORT |
| C3e | GP settings at an end of the search grid | REPORT | 237 of 240 | 240 of 240 | REPORT |
| C3e1 | of which: noise share at its floor | REPORT | 237 | 240 | REPORT |
| C3s | causal: signs agree | REPORT | 79.4% | 78.4% | REPORT |
| C4 | weak instructions: leaking blocks; features estimated | 0, every run | 0 of 600; 0 | 1 of 600; 0 | FAIL (set 1) |
| C4e | same gate, 20 more sets: block leaks per set | REPORT | 0.35 (7 of 12000) | 0.30 (6 of 12000) | REPORT |
| C4f | those 20 sets that would FAIL C4 | REPORT | 6 of 20 | 5 of 20 | REPORT |
| C4g | those sets: features estimated, no instruction moved them | REPORT | 4 | 3 | REPORT |
| C4x | set 1's leak (slow, 0.1 planted): measured, F | REPORT | none | -1.18 sd; F 20 | REPORT |
| C4s | default world: blocks strong enough | REPORT | 100.0% of 400 | 100.0% of 400 | REPORT |
| C5 | drift, inert: false effects, reading B only | 2% to 8% | 5.0% of 9600 | 5.1% of 9600 | PASS for B only |
| C5i | exact 95% interval of that rate | REPORT | 4.6 to 5.5% | 4.7 to 5.6% | REPORT |
| C5a | same sessions, reading A (first stage, per-fix verdicts) | REPORT | 10.8% | 10.6% | REPORT |
| C5b | same drift, no block noise, reading A | REPORT | 6.0% | 5.7% | REPORT |
| C6 | noise 0.5 sd known: corrected median error (raw) | within 15% | +1.7% (-20%) | +1.7% (-20%) | PASS |
| C6r | single runs within 15% | REPORT | 94.5% | 93.0% | REPORT |
| C6b | noise 1 sd: corrected median error (raw) | REPORT | +16.2% (-50%) | +10.6% (-49%) | REPORT |
| C7 | end to end on model.synthetic.session() | 6 of 6, MOCK | 6 of 6, MOCK | 6 of 6, MOCK | PASS |
| C8 | bootstrap 80% intervals, feature shifts | 72% to 88% | 77.8% of 14400 | 77.4% of 14400 | PASS |
| C8o | the same bar, outcome shifts | 72% to 88% | 68.9% of 4800 | 69.6% of 4800 | FAIL |
| C8b | outcome shifts, reading B | REPORT | 82.9% | 81.5% | REPORT |
| C8f | feature shifts, feature block noise 0.3 sd | REPORT | 56.2% | 55.9% | REPORT |
| F1 | per fix, causal, 20 sessions: supported / contradicted / untestable | REPORT | 100/0/0 | 100/0/0 | REPORT |
| F2 | causal: firm verdicts against the planted direction | REPORT | 0 of 100 | 0 of 100 | REPORT |
| F1c | per fix, confounded: supported / contradicted / untestable | REPORT | 94/0/6 | 98/0/2 | REPORT |
| F2c | confounded: firm verdicts against the planted direction | REPORT | 0 of 94 | 0 of 98 | REPORT |

**Why C3c fails.** In the confounded world the within slope is about twice the causal slope (C1w), but the model's
predicted shifts for the open and closed blocks are only 1.37 and 1.43 times the planted shift (C3g). The model is
fitted with one block left out, so the other forearm-roll block stays in training and shows the causal response
from block to block; the model ends up between the two slopes. With a +50% within bias the median slope is 0.79 and
0.80 (C3k). So the calibration slope sees confounding only in part, and the court test's "not supported" line
fired in at most 1.2% of confounded sessions (C3m). Even a model that carried the whole +100% bias on the open and
closed blocks, with the other six blocks as fitted, would score only 0.495 and 0.492 (C3f), because six of the eight
blocks are not confounded. So the below-0.6 bar sits at the ceiling of what this design can show with 8 blocks. The
bar is not loosened; this is reported as a limit.

**Why C8o fails.** The block bootstrap resamples hits inside blocks, so it holds hit noise and nothing else. The
outcomes carry block noise (S0c), and their intervals hold 68.9% and 69.6%. Reading B, which takes its noise from
the gap between the normal blocks, holds 82.9% and 81.5% (C8b). The features, with no block noise planted, hold
77.8% and 77.4% (C8), and fall to 56.2% and 55.9% once feature block noise is planted (C8f).

**Why C4 passes on set 0 and fails on set 1.** The gate sees only the measured shift. In one block of 600 on set 1
the slow block (0.1 spreads planted) measured -1.18 spreads with first-stage F 20 (C4x), so it passed the gate.
Running the same gate on 20 further sets of 200 runs gives 0.35 and 0.30 block leaks per set (C4e), plus 4 and 3
features given an estimate (C4g), and C4 would FAIL on 6 and 5 of those 20 sets (C4f). So set 0's PASS is luck of the
draw, not a robust pass, and set 1's FAIL is not a fluke either: a leak turns up in about a quarter to a third of
sets. An earlier version of C4e summed normal tails with the estimated se treated as known and understated the
leaks; it was replaced after the review. No rule on measured data can promise zero leaks in every run; a stricter F
line would make leaks rarer, but changing it after seeing this result would be tuning, so it stays.

**Marginal and by construction.** C2 passes at 2.2% on set 0, within 10% of its 2% floor, and its exact interval
(1.0 to 4.2%) excludes 5%: the test that the two slopes are equal is conservative (C2a: 2.9% over all 12 pairs). The
stated se is about right in median (C2s: 1.05 and 0.98), so the cause is not an inflated median se; it is not
diagnosed further. C1's within part holds by construction of the mishit (C1w). C5 passes for reading B only: it
checks that the planted drift does not break reading B, which is exact without drift; reading A, which the first
stage and the per-fix verdicts use, gives 10.8% and 10.6% (C5a), which would FAIL the same bar. C8's features carry
no block noise, so it checks the bootstrap's small-sample calibration at 19 hits per block, not block noise. C7 is a
plumbing check.

## 4. The pre-registered court test

Report only: it is never used to change the model, the rules or the trials.

- **The registered test is the default run:** `python -m causal.validate --real --json`, which pools every session
  in `data/processed/sessions` whose name has the role `data` (16 instructed block instances planned: eight in each
  of two sessions). A run on a `--session` subset still prints its slope, but row R1r says "NO: a --session subset"
  and the message says it is NOT the registered test.
- **Hypothesis.** The slope of measured against model-predicted block-mean shift in wall height (`wall_y_m`) is
  above 0.
- **Metric.** The calibration slope of section 2.5, one intercept per session, with its 80% t interval, and the
  one-sided refitted permutation p. Its label is "FITTED from MEASURED hits / PREDICTED".
- **Pass bar.** p below 0.05 AND the slope's 80% interval not wholly below 0.5. The interval is reported against 1.
  The bar tests direction only: a model with a +100% within bias has p below 0.05 in 100% and 98.8% of MOCK
  sessions at 8 blocks (C3q) and is "not supported" in at most 1.2% (C3m).
- **Falsified (advice not supported), a FAIL.** The slope's whole 80% interval lies below 0.5: a deliberate change
  delivered less than half of what the model predicted. This is a FAIL even when p is below 0.05. A p of 0.05 or
  more is also a FAIL.
- **No verdict.** Fewer than 12 scored instructed blocks, any instructed block with fewer than 5 usable hits
  (row S1c), or any block whose name is in no plan: the command prints NOT RUN, exits 3, and keeps any slope or p
  only in the JSON, marked not a result. It always prints how many of the hit table's rows were usable.
- **Block names.** A block is named by its instruction as in `model/synthetic.py` (normal, normal-2, slow, hard,
  open, closed, ...), or the blocks are mapped with `--plan plan.json` (`{"B01": "normal", "B02": "slow", ...}`)
  when they are named B01, B02, and so on. A block whose name is in no plan has no stated instruction, so it is not
  scored as an instructed instance: it stops the test instead.
- The full six-part report: `python -m causal.report --session NAME [--session NAME2] [--plan plan.json] --json`.

The spec named Saturday 5 and Sunday 6 Dec as the data days. The data is now recorded on Tue 8 Dec, so the test pools
every data session instead of fixing two dates. This was written down before any court data existed.

## 5. Limits and assumptions, most serious first

1. **Everything is MOCK.** No court data session exists. Every planted size is ASSUMED (S0 to S0c). The
   instructions move their features as much as `model/synthetic.py` plans, so the power of 100% (C3p) is for those
   sizes; at half strength it is still 100% (C3h), but real instructions, block noise and mishits may differ.
2. **The court test checks direction only, and is weak against confounding.** A model whose within slope is twice
   too steep scores about 0.7, not below 0.6 (C3c FAIL, C3g), passes the court test's p in 100% and 98.8% of
   sessions at 8 blocks (C3q), and is "not supported" in at most 1.2% (C3m). Even the whole bias on the two roll
   blocks would score only 0.495 and 0.492 (C3f). So a pass on court data shows that the predicted shifts point the
   right way across instructed blocks; it does not show that their size is right, nor that the advice is causal.
   A slope near 0.7 is what a strongly confounded model looks like here.
3. **The falsification line is weak.** In a world where the swing does nothing to the ball, the verdict "not
   supported" came in only 18.9% and 23.9% of sessions at 8 blocks, and 25.6% and 27.8% at the court test's 16 pooled
   blocks (C3v). In the rest R1 FAILs as "undecided" unless p falls below 0.05 by chance (C3w). So a FAIL on court
   data will usually say that the advice was not shown right, not that it was shown wrong.
4. **The permutation test's size rests on few runs.** At 8 blocks it rejected 8.3% (2.8 to 18.4%) and 1.7% (0.0 to
   8.9%) of 60 null sessions (C3z, C3y); with 180 null sessions, 5.0% and 2.8% at 8 blocks, and 4.4% (1.2 to 11.0%)
   and 5.6% (1.8 to 12.5%) at 16 pooled blocks, the size the court test uses (C3w, C3x). That is consistent with
   5%, but 90 pooled pairs cannot rule out a size up to the intervals' upper ends. Each p has 199 re-deals in
   validate (S1b).
5. **Two normal blocks cannot separate drift from block noise.** Reading A's intervals (used by the first stage and
   the per-fix verdicts) ignore block noise: 10.8% and 10.6% false effects at a nominal 5% (C5a) and 68.9% and 69.6%
   coverage at a nominal 80% (C8o). Reading B is right on average (C5, C8b), but its width is random with one degree
   of freedom. C5 is a PASS for reading B only.
6. **The GP's stated ranges are not calibrated.** This is the trial model (`model.evaluate.LEARNED`) in a MOCK world.
   Its ranges held 47.1% and 42.9% of measured shifts (C3r), and its fitted noise share sat at the floor of the
   repo's search grid in 237 and 240 of 240 left-out fits (C3e, C3e1). A fit at the grid's edge is not at its
   likelihood optimum, so its own uncertainty is not right either: its "80%" ranges must not be read as 80% ranges.
   They also hold no block noise.
7. **The weak-instruction gate is data-driven.** It lets a weak instruction through when its block lands far from
   normal by chance: 0.35 and 0.30 block leaks per set of 200 runs (C4e), and C4 would FAIL on 6 and 5 of 20 further
   sets (C4f). Choosing which blocks are strong from the same data also biases the instrument estimate a little;
   that is not measured here.
8. **Instructions are compound treatments.** A planted spill-over that moves the ball biases the instrument estimate
   by +14.1% (C1s), and nothing in one session can remove that bias. The instrument intervals hold hit noise only:
   the LIML 80% interval held the causal slope in 75.0% and 77.5% of runs (C1c).
9. **The planted confounder is large.** It moves wall height by 0.38 m per sd and makes the within-block wall sd
   0.41 m against 0.16 m in the repo's generator (C1m). A smaller confounder would be harder still for the
   calibration slope to see (C3k).
10. **The test that the two slopes are equal is conservative** (C2: 2.2% and 3.0%; C2a: 2.9%).
11. **The noise correction needs a known noise sd.** The hit table has no per-feature uncertainty column, so on court
    data no slope is corrected. At a reliability of 0.5 the corrected error grows to +16.2% and +10.6% (C6b).
12. **Per-fix verdicts check direction, not size.** No firm verdict pointed against the planted direction (F2, F2c),
    but the confounded world, whose model overstates the roll effect, got "supported" almost as often (F1c: 94 and
    98 of 100) as the causal world (F1: 100 of 100). They also read a block that moved a feature away from normal as
    evidence for a fix that moves it back (they assume the ball responds the same way both ways), use one block per
    fix, and use reading A. There is no spec bar for them.
13. **Spec differences, stated openly.** The spec says `--real` exits 0 when no session exists; it exits 3 with
    NOT RUN instead, because a check that compared nothing must not look like a pass. The spec named Sat 5 and
    Sun 6 Dec; the registered test now pools every data session, and a `--session` subset is not the registered
    test (section 4).
14. **Not built.** RULES is not calibrated in the simulator: `sim.py` makes no launch columns, so RULES runs only on a
    hit table (C7 runs it on `model.synthetic.session`). No estimate of real feature noise. Nothing reads trial data.
