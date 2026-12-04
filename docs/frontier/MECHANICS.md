# mechanics: where a swing's speed comes from, and why shots scatter

Report only. Nothing in Ghost's coach, trial runner, measuring code or trial model imports this package.
Every number below was printed by `python -m mechanics.validate`. Numbers from simulated swings and sessions are
MOCK. Numbers worked out from the three committed real swings are PREDICTED (the skeleton is a pose model's
output, and no ground truth exists for them). Inputs nobody measured are marked ASSUMED. No court session with a
watch exists yet, so the court test below has not been run.

## 1. What it is

Two physics instruments that read files Ghost already writes. The kinetic chain splits the racket hand's speed
at contact into what the pelvis, the trunk, the upper arm and the forearm each give it, times the peaks of the
chain, and gives a band (never one number) for racket-head speed. The scatter law is a hypothesis fixed before
the court data exists: shot-to-shot scatter in wall height grows with how fast the forearm rolls at contact,
because a timing slip dt turns into a face-angle slip of (roll rate) x dt. Both sit beside the loop, after the
measuring step has written swing files and a hit table, and change nothing in it.

## 2. How it works

### A. The kinetic chain (`mechanics/chain.py`)

Swing files are hip-centred, so every speed here is relative to the hip centre. How the whole body travels
across the floor is not in the file, and it is not guessed. With H the hip centre and S, E, W the racket-side
shoulder, elbow and wrist, r_S = S - H:

    v_W = v_S + d/dt(E - S) + d/dt(W - E)                          exact
    v_S = w_pelvis x r_S + (w_thorax - w_pelvis) x r_S + rest       exact: this line defines "rest"

- w_pelvis is the turn rate of the frame carried by the hip line and the vertical; w_thorax that of the frame
  carried by the shoulder line and the spine (mid-hip to mid-shoulder). For a frame with axes e1, e2, e3 the
  code uses w = (de2 . e3) e1 + (de3 . e1) e2 + (de1 . e2) e3.
- Each term is projected on the unit direction of v_W at contact, so the five parts (pelvis, trunk, rest, upper
  arm, forearm) are speeds that add up to the hand's speed exactly.
- Every position and every rate comes from one linear operator: a local quadratic fit in time over a window in
  seconds (half window 18 ms at contact), with weights 1 - u^2, valid for uneven frame times. Because it is
  linear, D(a + b) = D a + D b to rounding, so the identity survives noise and smoothing (M1).
- A second table, the lever view, asks how much of the hand's speed each turn drives: the pelvis and trunk act
  on the whole lever from the hips to the wrist, and the arm gets what it does on top of the thorax. It also
  adds up exactly.
- Timing: the pelvis and thorax turn rates (about the vertical), the upper arm's and forearm's angular speeds
  (|r x v| / |r|^2, which misses spin about the bone's own length) and the hand's speed are each timed on a curve
  smoothed over a longer window (80, 80, 60, 45 and 30 ms), refined by a parabola. The report gives each peak's
  time and value, the order, a hips-to-hand score from -1 to +1 (pairs in order minus pairs out of order, over
  the 10 pairs), the lags, and how far each peak moves when its window is halved. With a watch window it adds
  the roll-rate peak.
- Racket-head speed is a band, labelled PREDICTED (MOCK on a made-up swing), relative to the hips. The lower
  edge treats the racket as rigid along the forearm line, at the ASSUMED reach (wrist to the middle of the
  strings, 0.40 to 0.50 m) that gives least. The upper edge adds the fastest ASSUMED release of the wrist
  (0 to 35 rad/s) times the reach.
- Uncertainty: the joints are redrawn 200 times with ASSUMED noise of 5 mm on each axis and three times that
  (15 mm) along the camera's depth axis, and everything is worked out again. The spread is the sd printed beside
  each number.

### B. The scatter law (`mechanics/scatter.py`)

    H-scatter:   Var(e) = s0^2 + (c rho)^2,     c = share x k_launch x s_t

- e is the out-of-fold residual of wall height (wall_y_m): the repo's ridge on the nine features
  (model.evaluate.lobo and held_out_predictions), each hit predicted with its whole block held out. Scaling and
  the ridge penalty are chosen inside the training fold by the repo's own learner.
- rho is |roll_rate_dps| at contact in rad/s. k_launch is metres of wall height per radian of launch angle,
  from flying the repo's ball (coach.rules_fix.fly_to_front_wall) a little above and below the session's
  median launch. The share of a forearm roll that reaches the launch angle is ASSUMED: 0.3 from
  coach/rules_fix.py ELEV_MODELS, varied by 50% either way (AIM_K_SPREAD), so s_t is reported as a range over
  0.15 to 0.45. s_t scales as 1 / share.
- a and b, both at least 0, are fitted in e_i ~ N(0, a + b rho_i^2) by maximum likelihood, profiled over the
  share of variance the roll term carries. c = sqrt(b), s_t = c / (share x k_launch).
- Primary test (pre-registered): the likelihood ratio for b = 0, with its p value from 999 shuffles of rho
  among the hits of the same block. alpha 0.05.
- Beside it, report only: b's 95% profile-likelihood interval, a within-block bootstrap of c, the ceiling (the
  jitter that alone would give all the scatter seen), the session's own power to see a 2 ms jitter (made-up
  sessions on its own hits, blocks and roll rates with the law planted), a block-level check (rank correlation
  of the blocks' mean rho^2 with their residual variance, with its own low power printed), the law with hand
  speed squared added to the variance, the law on residuals centred within blocks, the law on residuals of a
  model not shown the forearm's roll angle, and, when a watch window exists for every hit (`--windows`), the
  direct check: the sd of (contact time minus the time of peak roll rate), block means removed.

Worked example of the units (S4 prints it and checks the code against it to 1e-9): a roll rate of 1800 deg/s
is 31.4159 rad/s. With share 0.3, k_launch 5 m/rad and s_t 2 ms, c = 0.3 x 5 m/rad x 2 ms = 0.0030 m per rad/s.
The roll term's sd is c x rho = 0.0942 m. With s0 = 0.06 m the total sd is 0.1117 m. (These inputs are a
made-up example, MOCK.)

## 3. The checks

Commands, from `services/`:

    python -m mechanics.validate --synthetic                 # seed set 0, the pre-registered run
    python -m mechanics.validate --synthetic --seed-set 1    # every check again on fresh seeds
    python -m mechanics.validate --real                      # the committed swings, and the court test

Both seed sets print 13 PASS, 0 FAIL and 14 REPORT, exit 0, in 134 s (set 0) and 118 s (set 1) on one thread.
A PASS within 10% of its bar is printed MARGINAL (for a share, within 10% of the bar or half the room left to
100%, whichever is nearer the bar); none was. Every value is MOCK except M8, R1 and R2 (PREDICTED).

| Bar | What | Bar value | Set 0 (MOCK) | Set 1 (MOCK) | Result |
|---|---|---|---|---|---|
| M1 | parts sum to the hand's speed, with and without noise, 200 swings | <= 1e-9 | 4.9e-16 | 5.3e-16 | PASS |
| M2 | each share against the truth, no noise, 240 fps (worst part, worst swing) | <= 3 points | 2.05 | 1.97 | PASS |
| M2b | as M2, pelvis and trunk peaking 45 and 35 ms before contact (worst) | REPORT | 1.80 | 2.12 | REPORT |
| M3 | peak order right: clean / 5 mm noise (15 mm in depth) | >= 95% / 80% | 100.0% / 94.8% | 99.5% / 94.2% | PASS |
| M4 | median peak-time error with that noise (worst of five signals) | <= 8 ms | 5.3 ms | 5.0 ms | PASS |
| M5 | 60 fps against 240 fps, change in each share (worst) | <= 10 points | 6.97 | 6.55 | PASS |
| M6 | a mirrored left-hander's swing, 20 noisy swings (worst difference) | <= 1e-9 | 0.0e+00 | 0.0e+00 | PASS |
| M7 | thinned to every 4th outside the contact window (by construction) | <= 2 points | 2.0e-13 | 1.4e-13 | PASS |
| M8 | the three committed swing files (two recordings) run end to end (PREDICTED) | REPORT | 3 of 3 | 3 of 3 | REPORT |
| S1 | planted s_t 1, 2, 3 ms, n = 190, 30% spread (median error) | <= 30% | 22, 12, 8% | 26, 10, 9% | PASS |
| S2 | false alarms with no law, 400 sessions each, two spreads of rho | 2% to 8% | 5.5%, 6.2% | 3.5%, 5.8% | PASS |
| S3 | the power table drawn again from its seed | identical | identical | identical | PASS |
| S4 | the worked example above against the code | <= 1e-9 | 1.4e-17 | 1.4e-17 | PASS |
| S5 | the report runs on model.synthetic.session() and its null, labelled MOCK | both | both | both | PASS |
| S6 | b fitted / true b: in-sample, out of fold (400 x 60 hits) | see note | 0.66, 0.92 | 0.69, 0.96 | PASS |

S6's bar: the in-sample ratio is below 1 by more than 2 standard errors, the out-of-fold ratio is nearer 1, and
a held-out block does not move its own predictions. The standard errors are +-0.02 and +-0.03 (set 0) and +-0.03
and +-0.04 (set 1). S6 also moves one held-out block's wall heights by 10 m: its held-out predictions moved by
1.4e-15 m (set 0) and 1.1e-15 m (set 1), so a block never reaches its own prediction. On S1 the 1 ms row is the
weakest (26% on set 1, against a bar of 30%).

**Reports with no bar** (set 0, then set 1, all MOCK):

- A0, the nominal made-up swing's planted truth, the same in both sets: true peaks pelvis turn rate 508 deg/s at
  -120 ms, thorax 802 deg/s at -98 ms, upper arm 1265 deg/s at -61 ms, forearm 1844 deg/s at -19 ms; hand speed
  14.5 m/s at its peak and 9.5 m/s at contact; true shares at contact pelvis 1.9%, trunk 2.8%, rest 0.0%, upper
  arm 24.4%, forearm 70.9%.
- M2b, the reviewer's late-turn variant of M2 (100 swings, no noise, 240 fps; median true shares pelvis 9.1% /
  9.1%, trunk 6.0% / 6.1%): worst errors pelvis 0.39 / 0.50, trunk 0.45 / 0.47, rest 0.19 / 0.21, upper arm 1.11 /
  1.34, forearm 1.80 / 2.12 points. M2's bar is unchanged; this row shows the split when the pelvis and trunk
  matter more.
- M7 prints that it passes by construction: the contact fit (+-18 ms) stays inside the window a hit file keeps
  whole (150 ms before to 100 ms after contact). A2 is the informative number.
- A1, one swing's noise on the nominal swing: sd of the shares pelvis 7.6 / 7.8, trunk 9.8 / 10.5, rest 3.5 /
  3.2, upper arm 5.2 / 5.1, forearm 4.5 / 4.2 points; hand speed 0.39 / 0.41 m/s.
- A2, files thinned like a real hit file, with noise: order right 93.8% / 90.5%; thinning alone moves a peak by
  up to 10.7 / 10.3 ms.
- A3, order right with noise when the two nearest true peaks are under 10 ms apart: 93.0% / 88.7%; otherwise
  95.3% / 96.3%.
- A4, a racket shoulder that slides 3 cm forward on the thorax: worst share errors up to 1.7 / 1.9 points.
- A5, the lever view against the truth, no noise: 2.29 / 2.16 points worst.
- A6, the printed peak values read low, no noise (median): pelvis -2.7% / -2.7%, thorax -3.7% / -3.6%, upper arm
  -6.2% / -6.3%, forearm -10.1% / -10.3%, hand speed -5.6% / -5.7%.
- S3, the power table (share of made-up sessions with p < 0.05; 300 sessions a cell, good to about +-3 points;
  residuals drawn from the law with the made-up session's s0 = 0.0687 m, mean roll rate 1493 deg/s, k_launch
  5.099 m/rad, share 0.3 ASSUMED; set 0):

  | n | spread of rho | 0.5 ms | 1 ms | 2 ms | 3 ms |
  |---|---|---|---|---|---|
  | 190 | 5% | 6% | 7% | 11% | 13% |
  | 190 | 15% | 4% | 16% | 42% | 65% |
  | 190 | 30% | 10% | 36% | 92% | 98% |
  | 280 | 5% | 4% | 9% | 12% | 21% |
  | 280 | 15% | 6% | 22% | 59% | 83% |
  | 280 | 30% | 13% | 48% | 96% | 100% |

  Set 1 (its own world: s0 0.0655 m, 1485 deg/s, 5.103 m/rad) gives 8%, 49%, 91% at 2 ms and n = 190 for the
  three spreads, and 13%, 66%, 97% at n = 280.
- B1, the table's shortcut against whole made-up sessions (flown balls, ridge held out by block), 2 ms, n = 190:
  95% / 91% whole against 93% / 94% from residuals alone at a 30% spread; 17% / 12% against 16% / 19% at the
  made-up session's own spread.
- B5, false alarms when one session's swings and roll rates are held fixed and only the noise is redrawn: 2% to
  10% (set 0) and 4% to 9% (set 1) across the eight sessions, from 100 runs each; the largest has a standard error
  of +-3.0 points (set 0) and +-2.9 points (set 1).
- B2, a watch that sees the slip in the roll angle it reports (median fit): a 2 ms player jitter with a perfect
  watch clock reads 0.00 ms from the nine-feature residuals and 1.91 / 2.01 ms with the roll angle left out; a
  2 ms watch clock error with no player jitter reads 1.70 / 1.81 ms from the nine features.
- B3, power at the made-up session's own spread of rho (5.6% within blocks), 190 hits, 2 ms: 11% / 15%. One
  added roll-rate block of 40 drives at a 30% spread: 40% / 46%; of 60 drives: 59% / 56%; 40 drives at a 50%
  spread: 66% / 71%.
- B4, the direct check on made-up watch windows at 100 samples a second: planted 0 ms reads 0.90 / 0.84 ms (the
  sampling floor); planted 2 ms reads 2.23 / 2.40 ms.
- S5, on model.synthetic.session(): 184 hits, p = 0.523 / 0.522, power for 2 ms 20% / 21%, verdict NOT DECIDED.

**`--real`** today prints M8 (3 of 3 swings ran; their tables follow, PREDICTED, no claim is made from these old
hackathon recordings), R1 (the identity on the real swings with 50 noise redraws: 4.4e-16 over 3 of 3 swings,
bar 1e-9, PASS), R2 (each real swing mirrored: 0.0e+00 over 3 of 3, bar 1e-9, PASS) and C1 NOT RUN (0 of 0 hits
compared), and exits 3.

## 4. The pre-registered court test (report only)

- **Hypothesis.** H-scatter: Var(e) = s0^2 + (c rho)^2 with b = c^2 > 0, on the out-of-fold residuals of wall
  height defined in section 2.
- **Data.** Saturday's and Sunday's sessions (2026-12-05-data1 and 2026-12-06-data2) pooled: the clean drives the
  model uses (model.data.dataset), with a measured wall height and a watch roll rate. Blocks are held out whole
  and shuffles stay inside a block (a block is session plus block when sessions are pooled).
- **Metric.** The likelihood ratio for b = 0, with its p value from 999 shuffles of rho within blocks.
  alpha 0.05. For one fixed session the real false-alarm rate measured up to about 10% (B5: up to 10% over 100
  noise redraws of each of eight made-up sessions), so a p just under 0.05 carries more risk than 5%.
- **What this test measures.** The roll angle at contact is one of the nine features (measure/watch.py builds
  it from the watch's orientation at the moment of contact). A timing slip changes that angle, so the nine-feature
  model absorbs the slip. What the primary test mainly sees is the watch clock's per-hit error times rho, not the
  player's timing jitter (B2: a planted 2 ms player jitter reads 0.00 ms; a 2 ms clock error alone reads 1.70 ms).
  The row "model not shown the roll angle" (residuals of a model without the roll angle, centred within blocks)
  is the pre-registered secondary read of the player. It is REPORT only, with no verdict. Its power has not been
  computed, and it is expected to be lower than B3's, because the planned spread of roll angle moves into s0.
- **Minimum.** At least 150 usable hits, fixed on 4 Dec before any court data exists. Below that the row prints
  NOT RUN with "N of M hits usable" and no effect size or p value; the fit stays in the JSON under `not_a_result`.
- **Supported** (row PASS, exit 0): p < 0.05. It means the scatter left after the nine features grows with the
  roll rate. That scatter includes the watch clock's per-hit error (B2), so it is not a measure of the player's
  jitter, and the false-alarm risk for one session is nearer 10% than 5% (B5).
- **Falsified** (row FAIL, exit 1): p >= 0.05, b's 95% interval includes 0, and this session's own simulated
  power for a 2 ms slip at the middle share is at least 80% (the power table worked out for the session itself:
  its own hits, blocks and roll rates). It says only that no rho-scaled scatter is left after the nine features.
  It does not falsify a player jitter, because the simulated power plants the slip in the residuals, where the
  nine features cannot absorb it, while a real slip moves the roll angle and is absorbed (B2).
- **Not decided** (row UNDECIDED, exit 3): p >= 0.05 but that power is under 80%, or the test and b's interval
  disagree. Missing sessions also give NOT RUN and exit 3. The command never exits 0 after comparing nothing.
- **Command**, from `services/`, once both sessions are built:

      python -m mechanics.validate --real --session 2026-12-05-data1 2026-12-06-data2 --json

  The full report (fit, interval, ceiling, power, secondary check and sensitivities) comes from
  `python -m mechanics.scatter --session 2026-12-05-data1 2026-12-06-data2 --json PATH`. The inputs are MEASURED
  by the measuring step; every fitted number is PREDICTED.
- **What to expect.** At the made-up session's spread of roll rate, the power for 2 ms is 11% (B3, set 0), so the
  likely honest outcome is NOT DECIDED. If the court sessions show the same low power, the recommendation is a
  "roll-rate block" in a January session: about 40 to 60 extra drives with the forearm rolled slower and faster
  on purpose, which raises the power for 2 ms to 40% to 59% (B3, set 0) at a 30% spread. This is for January
  only. Saturday's plan does not change.

## 5. Limits and assumptions, most serious first

1. **The primary test mainly sees the watch clock, not the player.** The nine features include the forearm's roll
   angle at contact. If the watch reads that angle at the true moment of contact, the model already explains the
   timing slip, and the residuals carry the watch clock's error instead (B2: a planted 2 ms jitter reads 0.00 ms; a
   2 ms clock error with no jitter reads 1.70 ms). So neither SUPPORTED nor FALSIFIED is a statement about the
   player. The row "model not shown the roll angle" and the direct check are the reads of the player, and both are
   report only.
2. **False alarms in one fixed session can reach about 10%** (B5), not the nominal 5%: scatter that differs from
   hit to hit for other reasons can line up with the roll rate, and a within-block shuffle cannot tell. S2's 5.5%
   and 6.2% are averages over many sessions.
3. **Low power at a normal spread of roll rate.** With the made-up session's 5.6% within-block spread, the
   primary test sees a 2 ms slip in 11% to 15% of sessions (B3). The court test will most likely not decide.
4. **The share is ASSUMED.** How much of a forearm roll reaches the launch angle is not measured (0.3, varied
   from 0.15 to 0.45). Every jitter scales as 1 / share. S1 plants and fits with the same share, so it does not
   test this.
5. **One camera's depth.** The split uses the pose model's depth, the weakest axis. With the ASSUMED noise one
   swing's pelvis and trunk shares carry an sd of 7.6 to 10.5 points (A1). The noise model is white and
   independent frame to frame; real pose noise is correlated in time and may be larger.
6. **The simulator is simple and its swing was set by hand.** Rigid segments, each angle a smooth step with a
   bell-shaped rate. The nominal swing was set by hand to look like a club drive (A0: peaks of 508, 802, 1265 and
   1844 deg/s, a hand at 9.5 m/s at contact); nothing shows it was fixed before the estimator first ran. 200 swings
   are drawn around it. In it the pelvis and trunk give only 1.9% and 2.8% of the hand's speed at contact (their
   turns peak 100 ms and more before contact), so M2's 3-point bar tests those two parts weakly. M2b runs the same
   split on swings whose pelvis and trunk peak late, so they matter more; it is REPORT only. A real body (a moving
   shoulder blade, a bending spine) puts motion into "rest" (A4: a 3 cm slide changes the shares by up to 1.9
   points).
7. **M7 passes by construction.** The split at contact uses only frames within 18 ms of contact, all of which a
   thinned file keeps, so thinning cannot move it. Thinning does move the peak times (by up to 10.7 ms, A2).
8. **Peak values read low** by 2.7% to 10.3% (A6) because the curves are smoothed before their peaks are read.
   Peaks at the edge of the search span are flagged EDGE.
9. **Racket-head speed is a wide band** with two ASSUMED inputs and no racket in the file. It is relative to the
   hips. It is never one number.
10. **The "3 of 3" real swings are two recordings from the old hackathon: one forehand and one backhand.**
    public/swings/swing_fh_over_rotation.json is a forehand from iPhone clip IMG_2115 with an acted, flagged
    over-rotation (public/swings/catalogue.json labels it "Forehand · over-rotation (acted and flagged)").
    public/swings/swing_2116_bh_stereo.json and data/samples/swing_sample.json are the same backhand recording
    (IMG_2116, id sample_2116_backhand_stereo, the same hips and shoulders); in the public copy the hitting wrist was
    guessed (its metadata says so). They are at a lower frame rate (the fit at contact spans +-20.83 ms and +-20.75
    ms on the first two, against the 18 ms asked for). M8, R1 and R2 only show that the code runs on them and that
    the identities hold. No claim is made from their tables.
11. **The direct check is an upper bound.** It holds the watch clock's error and the error of finding a peak at
    100 samples a second (a 0.84 to 0.90 ms floor in B4). Watch windows must be supplied as JSON (`--windows`);
    this package does not cut them from a session.

Not built: whole-body travel (not in the file), spin about each bone's own length, a racket model, and the
cutting of watch windows from a session's watch files.
