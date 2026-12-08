# wristnet: what the raw wrist signal knows that three numbers do not

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package.
Every number below was printed by `python -m wristnet.validate`, and every one of them is MOCK (simulated), because
no court session with a watch exists yet.

## 1. What it is

Ghost reads three numbers from the Apple Watch at contact: forearm roll, roll rate and heading change. wristnet
asks whether the whole watch signal around contact (0.5 s before to 0.2 s after, six channels, 100 a second)
predicts the ball, or the camera's own measurements, better than those three numbers. It sits beside the loop,
after `measure/build.py` has written a session's hit table and watch clock fits, and it changes nothing in it.

## 2. How it works

**Windows.** For each hit, the contact time goes onto the watch's clock exactly as `measure/watch.py` does it
(contact less the sound delay, through the fitted clock line). The six channels (rotation rate x, y, z in rad/s,
user acceleration x, y, z in g, watch axes) are linearly interpolated onto 71 times, contact + (k - 50) / 100 s,
so the window lines up with contact more finely than one sample. Each window keeps flags: grid samples next to a
reading at or above 98% of full scale (clipped), gaps, and the sync's stated uncertainty.

**Features: MiniRocket** (Dempster, Schmidt and Webb, 2021), written in numpy in `minirocket.py`. 84 fixed
kernels of length 9 (three weights of 2, six of -1). Dilations d spread so the span 8d + 1 fits the window. For
each kernel, dilation and a random set of channels, the convolution is

    c(t) = sum over taps j = 0..8 of w_j x(t + (j - 4) d),

biases b are quantiles of c on training windows only, and each feature is the proportion of positive values,
PPV = mean over t of [c(t) > b]. That gives 9,996 numbers between 0 and 1 per window. `slow.py` writes the same
definition out with plain loops, and the fast code must match it (bar W5).

**Model.** Ridge regression on the features, each column scaled on the training rows. The penalty is chosen by
leave-one-block-out cross-validation inside the training fold. In the dual form, with Z the scaled training
features, K = Z Z^T = U diag(s) U^T and penalty a:

    held-out prediction  y_new = mean(y) + Z_new Z^T U diag(1 / (s + a)) U^T (y - mean(y))

**Baselines, on the same folds.** (1) ridge on the three numbers (the "scalar" baseline the bars use), (2) ridge
on 72 summary statistics (mean, spread, minimum, maximum per channel in three sub-windows), (3) ridge on the
window's first 10 principal components (fitted inside the fold), (4) the nine features the trial model reads, and
(5) the nine, then MiniRocket on what they leave.

**Scoring.** Blocks are held out whole. R squared is pooled over every held-out row:
R^2 = 1 - sum (y - y_hat)^2 / sum (y - mean y)^2. The gain is R^2(MiniRocket) - R^2(scalar). Its p value
shuffles the target within blocks B times and refits everything on each shuffle:
p = (1 + number of shuffled gains >= the real gain) / (B + 1).

**Simulator** (`simulate.py`, MOCK). Built on `wrist/synth.py` and `sync/synth.py`: 10 blocks of 20 forehands,
a forearm roll whose fastest moment is tau ms from contact (mean 10 ms, spread 12 ms, ASSUMED), the racket's knock
at contact, sensor noise, jittered time stamps resampled to an even grid as `wrist/load.py` does. The three
numbers come from the repo's own `measure/watch.watch_numbers` on that recording. The planted outcome is wall
height with a known share of its within-block spread on tau:

    y = 1.75 + u_block + gamma (tau - 10 ms) + e,   gamma = 0.24 sqrt(share) / 12 m per ms,
    e ~ N(0, 0.24^2 (1 - share))

At share 0.25 that is 1 cm of wall height per ms of roll timing. That size is ASSUMED, not measured.

## 3. The checks

Commands, from `services/`:

    python -m wristnet.validate --synthetic                 # seed set 0, the pre-registered run
    python -m wristnet.validate --synthetic --seed-set 1    # the simulations again on fresh seeds

Seed set 0 is the plan fixed before any result was seen. Seed set 1 re-runs every simulation check on new
sessions to show which results hold; W5, W6 and W7 use the same fixed seeds in both sets. Both print MOCK numbers
only. Both exit 1, because W4a fails (and W3 too on set 1). The runs took 119 s and 114 s on one thread.

| Bar | What | Bar value | Set 0 (MOCK) | Set 1 (MOCK) | Result |
|---|---|---|---|---|---|
| W1 | gain over 3 numbers, 25% planted, 50 runs | >= 0.10 | +0.119 (sd 0.088) | +0.119 (sd 0.070) | PASS, marginal |
| W1s | standard error of W1's mean, by session | REPORT | 0.016 | 0.011 | REPORT |
| W2 | null: share of p > 0.05, 300 nulls, 99 shuffles | >= 93% | 94.0% | 96.0% | PASS, marginal |
| W3 | +-10 ms misalignment: share of W1's gain lost | <= 20% | 18.4% | 28.5% | NOT MET |
| W4 | 2000 deg/s clipping, gyro's own flag, 0 false | all, 0 false | 313/313, 0 false | 292/292, 0 false | PASS |
| W4e | the same gyro clips, either sensor's flag | REPORT | 313/313 | 292/292 | REPORT |
| W4a | added: 32 g (ASSUMED) clipping, its own flag | all | 362/365 | 332/333 | FAIL |
| W4b | the same accelerometer clips, either flag | REPORT | 363/365 | 332/333 | REPORT |
| W4f | features and the 3 numbers finite with clipping | True | True | True | PASS |
| W4c | windows flagged; share of window samples flagged | REPORT | 52.5%; 3.39% | 52.4%; 3.18% | REPORT |
| W4g | fast world gain, unclipped to clipped | REPORT | +0.132 to +0.135 | +0.113 to +0.110 | REPORT |
| W5 | fast transform = slow reference | <= 1e-9 | 1.1e-13 | 1.1e-13 | PASS |
| W5b | fold engine = plain fit and transform, bit for bit | True | True | True | PASS |
| W6 | fit 300 windows | <= 10 s | 1.31 s | 1.28 s | PASS |
| W6p | one prediction, median | <= 5 ms | 4.32 ms | 3.73 ms | PASS, marginal |
| W7 | same seed: same windows, features, predictions | True | True | True | PASS |
| W8 | leak: biases / scaling on all rows change R^2 | != 0; True | -0.0109 / -0.0055 | -0.0039 / -0.0004 | PASS |
| W9 | watch alone to camera elbow_deg (in the motion) | REPORT | +0.970 | +0.968 | REPORT |
| W9 | watch alone to camera hand_speed_mps (in the motion) | REPORT | +0.806 | +0.809 | REPORT |
| W9 | watch alone to camera hand_vs_front_foot_m (via blocks) | REPORT | -0.160 | -0.159 | REPORT |
| W9 | watch alone to camera contact_height_m (not in it) | REPORT | -0.017 | -0.032 | REPORT |

Set 0 totals: 11 PASS, 1 FAIL, 26 REPORT. Set 1 totals: 10 PASS, 2 FAIL, 26 REPORT. **W3 is treated as NOT MET**:
it passes on seed set 0 and fails on seed set 1.

What the rows mean, in plain words:

- **W1.** With a planted roll-timing effect, MiniRocket plus ridge beats ridge on the three numbers by +0.119 R^2
  on average in both seed sets. The five draws of one session share its swings, so the standard error is worked
  out from the ten session means (W1s): 0.016 on set 0 and 0.011 on set 1. The pass is close, and single 200-hit
  sessions vary a lot. One session found the effect at p < 0.05 in 80% of draws on set 0 and 92% on set 1.
- **Held-out R^2 of each model on the W1 runs (REPORT).** Set 0: MiniRocket +0.094, scalar -0.024, summary
  +0.110, PCA +0.161, nine -0.034, nine+window +0.075. Set 1: MiniRocket +0.105, scalar -0.014, summary +0.121,
  PCA +0.174, nine -0.022, nine+window +0.084. **The simpler PCA and summary baselines read the window better than
  MiniRocket in this simulation.** So the raw window does carry the planted signal, but MiniRocket is not the best
  way to read it at 200 hits.
- **Window on top of the nine features (W1n, REPORT):** +0.109 (set 0), +0.106 (set 1).
- **W1b (REPORT):** wall height on roll timing and on the measured forearm roll, a quarter each: gain +0.148
  (set 0), +0.125 (set 1).
- **W2.** Under the null the gain's p value is above 0.05 in 94.0% (set 0) and 96.0% (set 1) of 300 simulations.
  An exact 5% test expects 95%, and with 300 runs that share has a standard error of sqrt(0.05 x 0.95 / 300),
  about 1.3 points, so the 93% bar is close: a correct test fails it now and then by chance.
- **W2b (REPORT):** when wall height depends only on the measured forearm roll (one of the three numbers), the gain
  is called significant rarely: p > 0.05 in 99.7% (set 0) and 99.3% (set 1) of 300.
- **W3.** A random +-10 ms misalignment per hit cost 18.4% of the gain on set 0 (+0.119 to +0.097) but 28.5% on
  set 1 (+0.121 to +0.086). **W3 is not met: it fails on fresh seeds.** Timing errors of 10 ms may cost more than
  a fifth of the gain.
- **W4.** Every window whose gyro reading reached 2000 deg/s was flagged by the gyro's own flag, with no false
  flags. **W4a** is a check the spec did not ask for, and it fails: the accelerometer's own flag caught 362 of 365
  clips on set 0 and 332 of 333 on set 1; with either sensor's flag counted it was 363 of 365 and 332 of 333
  (W4b). A probe outside validate found the cause: a missed clip lasted about one raw sample just above 32 g, and
  resampling to the even 100-a-second grid, as `wrist/load.py` does, smoothed it below 98% of full scale, so no
  grid sample was flagged. The gain with clipping stayed about the same (W4g).
- **W6p** depends on the machine's load: 4.32 ms on one run, 3.73 ms on the other, against 5 ms.
- **W8.** Fitting the biases or the scaling on all rows changed the held-out score (here it lowered it), and a
  second test shows the fold fit gives the same biases, scaling, penalty and weights when the held-out rows are
  replaced by noise. That fold fit (`evaluate.fold_fit`) is a copy of the scoring path, not the path itself, so a
  unit test also checks the scoring path directly: changing the held-out windows and targets leaves the training
  kernel, the penalty and the held-out predictions exactly as they were. The "not zero" bar is weak; the two
  tests carry the claim.
- **W9.** The watch alone recovers the elbow angle (+0.970) and hand speed (+0.806), cannot recover the hand
  against the front foot (-0.160), and cannot recover contact height (-0.017). The hand against the front foot
  varies within blocks too, but in the simulator it is linked to the motion only through the block shifts, and
  blocks are held out. These results follow from how the simulator was built: the elbow angle sets the watch's
  turning radius, and the camera's hand speed is a fixed multiple of the peak rotation rate plus noise (both
  ASSUMED in the simulator). They show the pipeline can learn a link that is there and refuses one that is not.
  They do not show a real watch can stand in for the camera.
- **The sweep (S, REPORT, set 0 then set 1):** mean gain with the share of spread on roll timing at 0%: -0.001 and
  -0.001; 5%: +0.004 and -0.015; 10%: +0.002 and -0.003; 20%: +0.074 and +0.055; 25%: +0.119 and +0.119;
  30%: +0.193 and +0.162; 50%: +0.360 and +0.336. At 5% and 10% the effect is rarely and unreliably detected:
  p < 0.05 in 17% and 30% of 30 runs on set 0, and in 0% and 13% of 30 runs on set 1.

## 4. The pre-registered court test (report only)

- **Hypothesis.** On wall height, MiniRocket plus ridge on the raw watch windows beats ridge on the three watch
  numbers when it is trained on Saturday's session and tested on Sunday's.
- **Metric.** R^2(MiniRocket) - R^2(three numbers) on Sunday's held-out hits, with a p value from 999 shuffles of
  wall height within blocks.
- **What the p value tests.** Shuffling wall height within blocks tests the null "the window is unrelated to wall
  height within blocks". It does not test "the window adds nothing beyond the three numbers": when wall height
  depends on the three numbers alone, shuffling breaks that link too. W2b is the only check against false passes
  of that kind (p > 0.05 in 99.7% and 99.3% of 300 runs in simulation).
- **Pass bar.** Gain above 0 and p below 0.05, with at least 20 usable Sunday hits (clean drives with a watch
  window, the three numbers and a measured wall height). The 20-hit minimum was added on 4 Dec, before any court
  data existed.
- **What falsifies it.** A gain at or below 0, or p at or above 0.05. Then the three numbers stay, and the result
  is written as: the raw signal added nothing measurable at this sample rate.
- **No verdict.** If either session is missing, the windows cannot be cut, the hits cannot be scored (too few, or
  a training session with only one block, so the penalty cannot be chosen by leaving a block out), or Sunday has
  fewer than 20 usable hits, the check prints NOT RUN with "N of M" usable hits and exits 3. Under 20 Sunday hits
  the row shows "no verdict: N of M Sunday hits (need 20)" and no gain or p value; the scores stay in the JSON
  only, marked as not a result. It never exits 0 after comparing nothing.
- **Command**, from `services/`, once both sessions are built (use the real folder names if they differ):

      python -m wristnet.validate --real --session 2026-12-05-data1 --test-session 2026-12-06-data2 --json

  Exit codes: 0 PASS, 1 FAIL, 3 NOT RUN. Inputs from real recordings are MEASURED; every score is PREDICTED (MOCK
  when the inputs are MOCK). `python -m wristnet.fit --session NAME --test-session NAME --json` prints the same
  scores for every model, including the summary and PCA baselines and the camera numbers as targets, and exits 3
  in the same no-verdict cases.
- **Today** (4 Dec, in this container) it prints `C1 ... 0 of 0 hits compared ... NOT RUN` and exits 3, because no
  court session exists.

## 5. Limits and assumptions, most serious first

1. **No real data.** Every number above is MOCK. The planted effect (1 cm of wall height per ms of roll timing,
   12 ms of timing spread) is ASSUMED. Nothing here says the real watch signal carries more than the three numbers.
2. **W3 is not met**: it fails on fresh seeds (28.5% against 20%). A real sync error of about 10 ms could cost more
   than a fifth of any gain. The real clock fit's stated uncertainty should be read off the windows' flags before
   trusting a court result. The fast unit tests of W1 and W3 run the easy case (twice the planted share), where
   misalignment costs less; they do not stand in for the validate run.
3. **MiniRocket is not the best reader of the window in simulation.** PCA and summary statistics beat it. The
   court test compares MiniRocket with the three numbers only, as the spec says, so a court PASS would show the
   window adds something, not that MiniRocket is the right model. `fit` prints the other baselines beside it.
4. **W1 and W2 pass narrowly** (marginal), and one 200-hit session detects the planted effect only 80% to 92% of
   the time. A court FAIL at 200 hits would be weak evidence that the window adds nothing.
5. **The shuffle test's null is "unrelated within blocks"**, not "nothing beyond the three numbers" (section 4);
   only W2b checks the second kind of false pass, and only in simulation.
6. **Brief accelerometer clips can go unflagged** (W4a): the flag reads the recording after it has been resampled to
   the even grid, and 32 g is an ASSUMED full scale. No clipped real sample has been seen yet.
7. **W9 is circular in simulation**: it recovers links the simulator planted.
8. **The real-session reader (`io.windows`) is tested only on MOCK sessions written to a temporary folder**, never
   on a real watch export.
9. **Not built.** No watch-only product mode is wired into Ghost, by design (report only). No other ball targets
   than those the hit table already has. W6 timing has no unit test, because tests must not depend on the clock.
