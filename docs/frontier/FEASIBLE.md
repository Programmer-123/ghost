# feasible: can this player's body actually make the ghost's swing?

Report only. Nothing in Ghost's coach, trial runner, measuring code, model or web app imports this package, and it
never changes a ghost or a fix. Every number below was printed by `python -m feasible.validate`. Numbers from
simulated players are MOCK. Verdicts on real swings are PREDICTED. Settings nobody measured (segment masses and
inertias, the racket, the body mass, the population ranges of motion, the joint noise, the simulator's sizes) are
ASSUMED and printed with that word. No court session of aryan's exists in this container, so no ghost has been
checked against a real player envelope, and the court test in section 4 has not been run. An independent review
(MERGE AFTER FIXES) changed the bone rule, the population table and how real verdicts are made after the first
results were seen; every row those changes move prints its value under the registered rules beside the new one.

## 1. What it is

The ghost shows the player a swing they have not played yet, and nothing checked that their body can play it: an
edit can push a joint past its range, ask for a joint speed the player has never reached, or make the arm whip
faster than the trunk can drive it. This package learns each player's capacity envelope from their own measured
swings, checks a ghost against it, and answers FEASIBLE, STRETCH or INFEASIBLE, naming the joint that binds and
by how much. It sits beside the coach's ghost (`physics.ghost.apply_fix`, and the ghostgen v2 ghost when a data
session exists) as a side report; a counted veto would be a separate decision after the Thu 10 Dec submission.

## 2. How it works

**Joint signals** (`signals.py`). Seven hinge angles, each from the repo's own code in `physics/metrics.py` on the
skeleton array of `physics/skeleton.py`: the front knee (hip-knee-ankle) and front hip (shoulder-hip-knee) inside
angles, the trunk's lean from the vertical, the shoulder line's heading from its heading at contact
(`shoulder_yaw`), the hitting shoulder (hip-shoulder-elbow), the elbow (`elbow_angle`) and the wrist
(`wrist_angle`). The front leg is the one opposite the hitting hand, and the shoulder turn is signed by the hand, so
a left-hander reads like a right-hander. One cubic Savitzky-Golay fit smooths each angle and gives its angular speed
and acceleration. The setting asks for 25 ms, which is 7 frames (29.2 ms) at 240 fps and 5 frames (41.7 ms) at the
120 fps of the committed swings (validate prints both). Peaks are read from 150 ms before contact to 100 ms after:
the run of evenly spaced frames the measuring step writes into each session swing file
(`metadata.full_rate_frames`). A short gap (`GAP_FRAMES` in `core.py`) is filled by straight lines; a longer gap
drops that joint.

**Joint power** (`dynamics.py`). A planar four-link chain: the trunk turns about the vertical, and the upper arm,
the forearm and the hand with the racket swing in one plane on top of it (ASSUMED). With
q = (shoulder turn, 180 - shoulder angle, 180 - elbow angle, 180 - wrist angle) and absolute link angles
theta_k = q_1 + ... + q_k, the equations of motion of a planar chain are

    Q_k = sum_l A_kl [cos(theta_k - theta_l) theta''_l + sin(theta_k - theta_l) theta'_l^2],
    A_kl = sum_i m_i a_ik a_il + I_k delta_kl,    a_ik = L_k (k < i), c_i (k = i), 0 (k > i),

the joint torque is tau_j = Q_j + ... + Q_4 and the joint power is P_j = tau_j q'_j. Lengths are the swing's own
median bone lengths. Masses, centres and radii of gyration are ASSUMED from de Leva 1996 (J Biomech 29:1223, Table
4, male), printed by validate: trunk 0.4346 of body mass with radius of gyration 0.171 of its length (ASSUMED, not
checked against de Leva's table: no source in the repo confirms it), upper arm 0.0271 (centre 0.5772, radius 0.285),
forearm 0.0162 (0.4574, 0.276), hand 0.0061 (0.7900, 0.628). The racket is ASSUMED: 0.15 kg, 0.686 m, centre 0.36 m
from the wrist, a uniform rod. Body mass is ASSUMED 70 kg unless the session's `session.yaml` gives `body_mass_kg`.
Gravity is left out. Because the ghost and the envelope use the same masses, a verdict on power depends on how the
mass is shared between segments, not on the body mass itself (the racket's fixed mass is the one exception).

**The envelope** (`envelope.py`). Per player and joint: the range of motion (the 0.95 quantile of the swings'
highest angles and the 0.05 quantile of their lowest, widened on each side by 15% of the range's width) and the
peak angular speed, peak angular acceleration and, for the four chain joints, peak joint power (the 0.95 quantile
of the swings' peaks, times 1.15). A player needs at least 10 usable swings for an envelope. With fewer, only the
ASSUMED population ranges of motion are checked, from the AAOS normal values (Greene and Heckman 1994) turned into
inside angles and rounded: knee 40 to 180 deg, hip 60 to 180, trunk lean 0 to 90, shoulder 0 to 180, elbow 35 to
180; the shoulder turn has none. The wrist (100 to 180 when registered) was taken out after the review saw the real
output: the repo's wrist angle is MediaPipe's elbow-wrist-index angle, not the anatomical one. Every row that uses
the population table says so.

**The verdict** (`check.py`). Each check's excess is a share: peak / limit - 1 for a peak, and for a range how far
the ghost's lowest or highest angle goes past it divided by the range's width. FEASIBLE when no excess is above 0,
STRETCH when the largest is at most 10%, INFEASIBLE above that. The binding joint is the one with the largest
excess, printed with its excess in %. Bones: a ghost frame fails when a bone is longer than the base swing's own
longest for that bone, over its whole even run, plus 2% of its median; such a ghost is INFEASIBLE whatever its
joints do, and the change is printed as a share of the bone. This is the review's one-sided rule, which follows
`physics/ghost.py`: its edits rotate segments, and its time shift "never lengthens" a bone. The registered rule (any
bone changing by more than 2% of its median, frame by frame inside the window) misfired on time-shifted ghosts
(section 5, limit 4); validate still computes it and prints its value beside every row it changes. The
proximal-to-distal order of peak speeds (shoulder turn, shoulder, elbow, wrist) is a REPORT only, because the
evidence for that order in squash is weaker than for the limits.

**On real data** (changed after the review saw the real output), only the ranges of motion decide a verdict;
speed, acceleration and power excesses are printed beside it as REPORT, because F3 shows they drown in the ASSUMED
noise. A ghost is judged only on checks its own swing passes: every limit the base swing itself breaks is dropped
from its ghosts and printed, and a ghost left with no deciding check is UNUSABLE and leaves the tallies. Each row
prints how many checks decided it.

**How the settings were fixed.** The quantile (0.95), the stretch share (10%) and the minimum swings (10) were fixed
before any run. The filter and the margin were chosen by `python -m feasible.devtune` on development seeds (from
900000, kept apart from validate's seed sets by `SEED_STEP` in `validate.py`), from filters 25, 41 and 61 ms and
margins 5, 10, 15 and 20%, by a rule fixed before the sweep: the setting whose worst distance above its bar, over
F1a, F1b, F2a and F2b with and without noise, is largest. devtune prints DEV rows, never PASS or FAIL; validate
prints the grid and the choice on its settings line. By devtune's own output, no setting in that grid reached every
bar with noise; the rule picked 25 ms and 15%. They were committed (ac5377f) before the first validate run.
The review's re-run of devtune shows what decided it: the worst cell was the noisy F1a, which no setting reaches, so
the clean F2 bars never steered the margin, and that is why F2 sits on its bar. Next time the clean bars should be
ranked first. devtune keeps the registered bone rule, so a re-run still gives the committed choice.

**The simulator, MOCK** (`sim.py`). A MOCK player is seven joint motions plus the pelvis's turn, each a
minimum-jerk move (theta = start + amount (10 s^3 - 15 s^4 + 6 s^5)). Forward kinematics builds the repo's 35-point
skeleton (hip-centred, y up, facing +z, metres) so that each hinge angle the repo measures equals the motion's
angle exactly (a unit test checks this). Each swing draws its motions near the player's own, with a
shared effort; the ASSUMED spreads are printed. The planted envelope is the extremes of 300 noise-free swings.
A planted ghost pushes one joint by a larger amount or a shorter move until its largest excess over the planted
envelope is the planted share (25 to 60%), and is kept only when every other joint stays inside. The F2b ghosts
are the repo's own `physics.ghost.apply_fix`, at the coach's `SIZE_STEPS` (model/fix.py) times an ASSUMED room.

**The forward model for F4.** F4 runs the package's own chain forwards under planted torques (a push and an equal
brake per joint), builds the skeleton from the resulting angles, measures it the way a real swing is measured, and
recovers the peak powers by the inverse dynamics. It checks the inverse dynamics against the package's own forward
model, with the same masses and lengths, so it passes partly by construction; validate prints that beside F4. What
it does test is the filter, the differentiation and the angle bookkeeping.

## 3. The checks

The final runs were made on commit 6f25a29: seed set 0 (the registered verdict), seed set 1 (fresh seeds) and
`--real`. Every synthetic number is MOCK. Validate prints its MARGINAL rule in its header: a PASS within 10% of its
bar is marked MARGINAL; for a share that must reach a bar b that means below b + min(0.1 b, half of 1 - b), so for a
90% bar below 95%, for a 95% bar below 97.5%, and a 100% bar has no MARGINAL band; for a number that must stay at
most b, above 0.9 b.

After the review, validate computes every synthetic row twice, under the review's bone rule and under the registered
one, and a row whose value differs prints the registered value beside the new one. A row that passed only because of
the fix would be marked "PASSES ONLY AFTER THE REVIEW'S BONE FIX" and left out of the PASS count; none did. Bars,
worlds and seeds are as registered. Of the bar rows only F3.2b changed, and it still FAILs.

| id | what (MOCK) | bar | seed set 0 (verdict) | seed set 1 |
|---|---|---|---|---|
| F1a | planted ghosts 25 to 60% past one joint: INFEASIBLE | >= 90% | 240/240 = 100.0% PASS | 240/240 = 100.0% PASS |
| F1b | of those, the binding joint named correctly | >= 90% | 240/240 = 100.0% PASS | 240/240 = 100.0% PASS |
| F2a | held-out normal swings: FEASIBLE | >= 95% | 455/480 = 94.8% FAIL | 456/480 = 95.0% MARGINAL PASS |
| F2b | apply_fix ghosts inside the envelope: FEASIBLE | >= 95% | 167/176 = 94.9% FAIL | 172/178 = 96.6% MARGINAL PASS |
| F3.1a | F1a with the ASSUMED joint noise | >= 90% | 63/240 = 26.2% FAIL | 74/240 = 30.8% FAIL |
| F3.1b | F1b with the noise | >= 90% | 36/63 = 57.1% FAIL | 45/74 = 60.8% FAIL |
| F3.2a | F2a with the noise | >= 95% | 329/480 = 68.5% FAIL | 327/480 = 68.1% FAIL |
| F3.2b | F2b with the noise (2) | >= 95% | 135/176 = 76.7% FAIL | 135/178 = 75.8% FAIL |
| F4 | planted peak powers recovered, median error (1) | <= 10% | 2.3% PASS | 2.6% PASS |
| F5 | left-handed mirror: same verdict and binding joint | >= 100% | 252/252 = 100.0% PASS | 252/252 = 100.0% PASS |
| F6 | time to check one ghost, 95th percentile, one thread | < 50 ms | 13.9 ms PASS | 13.2 ms PASS |

(1) F4 PASSES PARTLY BY CONSTRUCTION, and validate prints that beside it: the inverse dynamics is checked against
the package's own forward model, with the same masses and lengths. The pooled median hides the wrist. Row R8 (added
after the review) prints each joint's own median: set 0 shoulder turn 1.4%, shoulder 2.3%, elbow 2.5%, wrist 10.0%;
set 1 1.3%, 2.5%, 2.6%, wrist 10.7%. On both sets R8 says the wrist alone misses the 10% bar (on set 0 it prints
10.0%, just over) and the other three meet it. Worst wrist errors: 24.2% and 20.9%.

(2) Changed by the review's bone rule. Under the registered rule F3.2b was 80/176 = 45.5% (set 0) and 84/178 = 47.2%
(set 1); validate prints both values in the row.

Summary lines, as printed:

- seed set 0: `5 PASS, 6 FAIL, 11 REPORT; FAILED: F2a, F2b, F3.1a, F3.1b, F3.2a, F3.2b in 254 s; exit 1`
- seed set 1:
  `7 PASS, 4 FAIL, 11 REPORT; FAILED: F3.1a, F3.1b, F3.2a, F3.2b; MARGINAL: F2a, F2b in 250 s; exit 1`

REPORT rows (no bar; set 0, then set 1):

- R1, planted ghosts made with exactly one joint past the planted envelope: 240 of 316 tries; 240 of 328.
- R2, `apply_fix` ghosts left out of F2b because they go past the planted envelope: 110 of 288 (2 sizes refused by
  `apply_fix`); 109 of 288 (1 refused).
- R3, `apply_fix` ghosts that keep the base swing's order of peak speeds: 162/176 = 92.0%; 155/178 = 87.1%.
- R4, the mismatch world (registered before the results; the player reaches capacity only in rare efforts):
  R4.1a 80/80 = 100.0% and 80/80 = 100.0%; R4.1b 80/80 = 100.0% and 80/80 = 100.0%; R4.2a 141/160 = 88.1% and
  147/160 = 91.9%; R4.2b 54/58 = 93.1% and 60/68 = 88.2%. Against F2's 95% bar, both R4.2 rows would fail.
- R5, how much the ASSUMED noise inflates each learned limit (median over players): acceleration x18.82 (elbow) to
  x144.35 (hip) on set 0 and x17.71 to x153.80 on set 1; power x62.78 to x90.03 and x58.89 to x82.90; speed x3.03 to
  x16.58 and x3.09 to x16.36; range-of-motion width x1.05 to x1.45 and x1.05 to x1.50.
- R6, what bound the held-out swings and `apply_fix` ghosts that were not FEASIBLE, noise-free (added after seed set
  0's results were seen). Set 0, held-out swings: shoulder_turn power 4 INFEASIBLE and 2 STRETCH, wrist power 5
  STRETCH, elbow power 1 INFEASIBLE and 4 STRETCH, shoulder power 3 STRETCH, and ranges of motion only twice (knee 1,
  shoulder 1). Set 1, held-out swings: shoulder_turn power 2 INFEASIBLE and 3 STRETCH, shoulder power 4, wrist power
  4, elbow power 3, hip acceleration 3, knee range 2 (all STRETCH). The full lists are in the row.
- R10, what bound the noisy held-out swings and `apply_fix` ghosts that were not FEASIBLE, by quantity (added after
  the review). Set 0: held-out swings (480) accel 50, power 61, rom 6, speed 34; `apply_fix` ghosts (176) accel 10,
  power 13, rom 3, speed 15, and under the registered bone rule accel 8, bones 63, power 12, rom 2, speed 11. Set 1:
  held-out swings accel 49, power 69, rom 3, speed 32; ghosts (178) accel 17, power 19, rom 1, speed 6, and under the
  registered rule accel 15, bones 56, power 16, rom 1, speed 6.

**Real data** (`--real`, PREDICTED, every row REPORT or NOT RUN), summary line as printed:
`0 PASS, 0 FAIL, 2 REPORT, 2 NOT RUN; 0 of 65 ghosts checked against a player envelope in 2 s; exit 3`.

The real verdicts changed after the review saw the first real output, and P1 prints the old tally beside the new one.
The two committed swings each count as a one-swing player, so only the ASSUMED population ranges are checked, and
only ranges of motion decide. With the wrist out of the table, each swing itself passes the population ranges
(binding knee rom -1.4% for `swing_fh_over_rotation.json` and elbow rom -1.8% for the 2116 backhand, 5 range checks
each), so no check is dropped from their ghosts and none is UNUSABLE. Of the 65 ghosts, 60 are FEASIBLE and 5
STRETCH, all on the backhand's elbow range (+0.1% to +4.3%: `bend_elbow` 5, 7.5 and 10 deg, `contact_forward` 0.0125
m and `contact_back` 0.0375 m). Under the rules as registered, P1 prints that the same 65 were all INFEASIBLE. No
ghost fails the bone rule now, so R7 prints nothing. P2 (a player envelope) and C1 (the court test) are NOT RUN: no
data session exists here. R9 (added after the review) measures the committed swings beside the ASSUMED noise:
frame-to-frame jitter of the knee, hip, trunk and shoulder turn is 0.01 to 0.30 deg on the real swings against 1.06
to 3.46 deg under the ASSUMED noise (MOCK, resampled to 120 fps); the elbow 1.03 and 3.01 deg against 3.86, the
wrist 2.25 and 7.08 deg against 9.18; the limb bones change by up to 0.6% and 1.6% inside the window against 23.9%
under the noise. The 2116 file's own metadata says it was smoothed for display (its contact window raw), so R9 does
not measure phone pose noise.

Runtime: `--synthetic` took 254 s (set 0) and 250 s (set 1) on one thread, run one after the other on a shared
machine, over the 4 minutes COMMON.md asks and under 10. Package tests: 78 passed in 15.40 s (`python -m pytest
feasible`); with `reference/tests/test_mirror.py`, 105 passed in 24.21 s; with `measure/tests/test_fixes.py`, 92
passed in 18.48 s.

## 4. The pre-registered court test (report only)

Registered on Tue 8 Dec 2026, before any session of aryan's was read by this package. Re-registered the same day,
after the review and still before any session was read: only the ranges of motion decide (speed, acceleration and
power are not part of the test), as for every real verdict.

- Hypothesis: aryan's normal swings stay inside the ranges of motion learned from his own earlier swings.
- Metric: on the oldest data session with at least 20 usable swings (sessions are taken in name order, which starts
  with the date, also when several `--session` flags are given), the envelope is learned from the first half of the
  usable swings in the hit table's time order; the share of the second half called FEASIBLE. A usable swing is every
  hit in the player's table that has a swing file the package can read, not only clean drives.
- Pass bar: at least 95% (the share F2a asks of held-out normal swings in the simulation).
- What falsifies it: fewer than 95% FEASIBLE. Row C1 then prints FAIL with the checks that bound the swings that
  were not FEASIBLE, and `--real` exits 1.
- Command, once the session is built:

      cd services
      python -m feasible.validate --real --session 2026-12-08-data1

  (or with no `--session`, every data session found; the court test takes the oldest with 20 usable swings).
  It exits 3 (NOT RUN) when no ghost can be checked against a player envelope or no session has 20 usable swings.

It is report only: whatever it prints changes no ghost, no fix and nothing the trials count. A FAIL here would say
the player's own ranges of motion, learned from half a session, are too tight or too noisy to use as a veto, not
that the ghost is wrong.

## 5. Limits and assumptions, most serious first

Until real pose noise is measured, only the range-of-motion verdicts can be trusted on real data.

1. **The verdict seed set fails F2 by a hair, and the two seed sets disagree.** On seed set 0 (the verdict)
   F2a is 455 of 480 = 94.8% and F2b 167 of 176 = 94.9%, both FAIL against 95%; on seed set 1 they are 95.0% and
   96.6%, PASS but MARGINAL. So F2 sits on its bar. Row R6 prints what bound the swings that were not FEASIBLE
   (R6 was added after seed set 0's results were seen; it is a REPORT row): mostly peak power and acceleration
   limits, rarely a range of motion. Each swing faces every limit R5 lists at once, and on set 0, 20 of 480
   held-out swings went past one by up to 10% (STRETCH) and 5 by more (INFEASIBLE). The bar was not moved and the
   margin was not re-chosen after the results. Section 2 says why devtune's rule left F2 on its bar.
2. **With the repo's ASSUMED pose noise, every F3 bar fails, for two different reasons.**
   - F3.1 (planted ghosts): 26.2% called INFEASIBLE on set 0. Row R5 explains this one. 5 mm of white noise a
     coordinate a frame, three times that in depth, inflates the learned acceleration limits x18.82 to x144.35 and
     the power limits x62.78 to x90.03 (set 0), so a 25% excess hides inside the noise. The speed limits inflate
     x3.03 to x16.58 and the range-of-motion widths x1.05 to x1.45. R5 prints the rule: a planted 25% excess hides
     inside an inflation above 1.25 / 1.15. Only the shoulder turn (x1.05) and shoulder (x1.06) ranges of motion
     stay under it; the trunk (x1.10) and elbow (x1.14) ranges are just above it, and the knee, hip and wrist ranges
     (x1.43 to x1.45) and every speed, acceleration and power limit are far above it.
   - F3.2 (normal swings and ghosts): inflation cannot explain these, because inflated limits make a normal swing
     easier to pass. The likely cause, which no printed row measures directly, is that a noisy peak varies from swing
     to swing by more than the 15% margin while each swing faces every limit at once. R10 shows what bound them on set
     0: of the 480 noisy held-out swings, power bound 61, acceleration 50, speed 34 and a range of motion 6; of the
     176 noisy apply_fix ghosts, speed 15, power 13, acceleration 10 and a range 3. Under the registered bone rule 63
     of those ghosts were bound by bones, so F3.2b's registered 45.5% was mostly the bone misfire (limit 4); with the
     review's rule it is 76.7%, still a FAIL, bound by the same noisy peaks.
   - The noise is the repo's own ASSUMED level (`mechanics/chain.py`), white from frame to frame. Row R9 (added
     after the review) shows it is far rougher than the two committed real swings (section 3), which may already be
     smoothed, so R9 does not measure phone pose noise either. Until it is measured, the F3 rows say which checks
     would survive this noise level, not which survive real data.
3. **The simulator is the package's own.** In the MOCK players every hinge angle the repo measures equals a
   planted motion exactly, and the planted envelope is the extremes of 300 of the player's own swings. F1 and
   F2 test the method inside that world. The mismatch world (rows R4, registered before the results, a player who
   reaches their capacity only in rare efforts) already lowers F2a to 88.1% (set 0). Real MediaPipe angles are not
   anatomical joint angles: the wrist angle reads the index-finger point. That is why the wrist was taken out of
   the population table after the review saw the real output (both committed swings broke the registered wrist
   range before any fix, +29.7% and +93.0% in the ca1e22f run).
4. **The registered bone rule misfired, and it was replaced after the results were seen.** It compared each bone
   frame by frame with the base swing inside the window. `contact_forward` and `contact_back` replay the whole swing
   a little earlier or later (`physics/ghost.py`), so the comparison set each ghost frame against a different base
   frame. On the real swings the wrist-to-thumb bone is not rigid: the ca1e22f run's R7 showed it moving by up to
   422.9% of its median inside one swing, and all 16 real contact ghosts were INFEASIBLE on bones. The noisy MOCK
   players showed the same misfire, which the first version of this doc missed: F3.2b was 80/176 = 45.5% under the
   registered rule and is 135/176 = 76.7% under the review's rule (set 0), still a FAIL. The review's rule is
   one-sided: a frame fails only when a bone is longer than the base's own longest plus 2% of the bone. A planted
   5% forearm stretch is still caught (a unit test), and the committed forehand's contact ghosts now pass (another
   unit test, which also checks that the registered rule failed them). A ghost that shortens a bone is no longer
   caught; `physics/ghost.py` says only its time shift can shorten one.
5. **The power model is crude and ASSUMED.** One plane for the arm, the trunk's mass on the spine, no gravity, no
   shoulder girdle, de Leva's table (the trunk's radius of gyration, 0.171, is not checked against the table) and an
   ASSUMED racket. Powers are model numbers, not measurements, and on real data they no longer decide a verdict.
   F4 passes partly by construction (the same model forwards and backwards), and R8 shows the wrist alone misses
   its 10% bar on both sets (10.0% and 10.7%, worst 24.2% and 20.9%), probably because its short torque pulses are
   flattened by the filter (no printed row isolates that).
6. **An envelope says "beyond what you have shown", not "beyond what you can do".** A player's capacity is at
   least their swings, but the 0.95 quantile of 20 swings plus 15% can sit below it, so STRETCH and INFEASIBLE can
   fall on ghosts the body could make. That is why it is report only.
7. **The coach's sizes are only partly covered.** The learned model's sizes (`model/fix.py search`) need a stored
   model and the player's own range. On real swings this package checks the fault library's own amounts
   (`coach/faults.py`) and every fix that moves a joint at `SIZE_STEPS` (0.25, 0.5, 0.75, 1.0) times an ASSUMED
   room (10 deg, 30 ms, 0.05 m). The roll fixes (`firm_wrist`, `close_face`, `open_face`) move no joint and are not
   checked.
8. **Real data here is two lone swings.** The committed files hold two distinct swings (`swing_sample.json`
   repeats the 2116 backhand), with no player id, so each is its own player with one swing and only the ASSUMED
   population ranges are checked: `--real` prints NOT RUN, 0 of 65 ghosts checked against a player envelope, and
   exits 3. The ghostgen v2 ghost (its change, the hand 5 cm further in front, is ASSUMED) can only be made from a
   data session; none exists here, so it has not been checked.
9. **Smaller points.** The left-handed mirror for F5 is this package's own (x negated, left and right swapped),
   because the `reference` package may not be imported. The proximal-to-distal order is a REPORT. F6 times the
   check, not `apply_fix` itself. `--synthetic` took more than the 4 minutes COMMON.md asks on this shared
   machine (see the runtime under section 3), and stays under 10.

What was not built: no counted veto, no command that checks one ghost file by itself, no use of the measured watch
data, and no kinetic-chain split from `services/mechanics/` (read, not imported: its signals are not the hinge
angles this package checks).

### What git shows, kept apart from what is claimed

Git shows, before the review: ac5377f (the package, with the settings in `core.py`), 43da493 (the court test, R6 and
more tests), 3ccb3b8 (validate prints the development grid, session names are checked first, faster tests), 957b909
(row R7 in `--real`), 9ff30b4 (validate prints its MARGINAL rule), fdd90e3 (row C1 is printed in `--real`) and
ca1e22f (the first version of this doc). After the review (MERGE AFTER FIXES, at ca1e22f): cd04726 (read and write
guards, exit 2 on input errors), 837142b (the review's bone rule with the registered rule printed beside it, the
wrist out of the population table, R8), 25414df (real verdicts from ranges of motion, dropped limits, UNUSABLE, the
court test re-registered, R9), dc43696 (more tests, doc parts), 6f25a29 (R10) and the doc commit after it. Git
cannot show the order of runs. What is claimed and git cannot prove: devtune ran before ac5377f, and the first
`validate --synthetic` run came after it. Seed sets 0 and 1 were first run on ac5377f; R6 was written after seeing
that run, R7 after seeing the first `--real` output, and R8, R9 and R10, the bone rule, the population table and
the real verdict rules after the review, so all of them are marked as added or changed afterwards. Every number in
section 3 comes from the runs of 6f25a29, except the ca1e22f-run numbers that limits 3 and 4 name as such. Checks
F1 to F6 and R1 to R5 are computed by the same code as in ac5377f, except that the bone rule changed, and validate
prints the registered rule's value beside every row that change moves.
