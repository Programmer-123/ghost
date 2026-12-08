# gradphys: how much each joint moves the wall point, through impact and flight

Report only. Nothing in Ghost's coach, trial runner, measuring code, physics, model or web code imports this
package, and it never changes the coach's fix. Every result number below was printed by
`python -m gradphys.validate`; the rest are the code's own settings (bars, steps, constants). Numbers from
made-up swings are MOCK. Numbers worked out from the committed real swings are PREDICTED (the repo's physics
evaluated at a state that is partly measured from a pose model and partly ASSUMED). Since the review, R1 tags
every input that rests wholly on ASSUMED state "(ASSUMED state)" and prints its ASSUMED notes. No court session
exists yet, so the agreement with the learned model has not run.

## 1. What it is

A second answer to the coach's question "what happens to the ball if the player changes X", from physics rather
than from the player's hits. It is not fully independent of the coach: the face model, k and most of a real
swing's state are ASSUMED inputs the repo shares. It
chains each joint's motion through a kinetic chain to the racket at contact, through the repo's impact rule to
the ball's launch, and through the repo's flight to the front wall, and takes the exact derivative of the wall
point (height and side) and of the ball's speed with respect to every joint angle, every joint's peak time and
the two face angles, with an error bar from the inputs' uncertainty. It sits beside the fix search, after the
measuring step has written swing files: it reads them and prints a report, and the learned model's fix effects
are set beside physics' with their sign agreement and ratio, never with a verdict on which is right.

## 2. How it works

### The chain (`gradphys/chain.py`)

A world is a serial chain of hinges from the hip centre out to the racket. The main world is a right-handed
forehand with nine hinges: pelvis turn, trunk turn on the pelvis, the shoulder's swing, raise and twist, the
elbow (180 = straight, as the hit table), the forearm's roll, the wrist's cock and its sideways bend. The racket's
string centre is 0.45 m past the wrist (physics/skeleton.py RACKET_HEAD_M).

A swing is one input vector: for each hinge its angle at contact (deg), its peak rate (deg/s), when that rate
peaks (ms from contact) and how wide the peak is (ms), plus `face.open` (the face tilted up) and `face.side` (the
face turned towards the forehand wall), both in degrees on top of what the chain gives. Each hinge follows

    theta(t) = angle + rate * width * (tanh((t - peak) / width) - tanh(-peak / width))
    theta'(0) = rate * sech^2(peak / width)

so at contact it sits at `angle` and turns at `rate * sech^2(peak / width)`. A later or earlier peak changes the
racket's speed at contact through the second number.

Forward kinematics with fixed bone lengths: R_0 is the body's turn on the court, then for each hinge
p_j = p_{j-1} + R_{j-1} offset_j and R_j = R_{j-1} Rot(axis_j, angle_j - zero_j). With a_j = R_j axis_j and w_j
the hinge's rate at contact in rad/s, the string centre p_head = p_J + R_J head moves at

    v_head = sum_j w_j a_j x (p_head - p_j)

(exact, not a difference; a test checks it against the time derivative of p_head along the profiles).

### Impact and flight: the repo's own

- Impact: racket.ball.strike, v_out = v_cp + k v_rel - (k + e)(v_rel . n) n, with v_rel = v_in - v_cp, n the face
  normal, e = 0.31 from physics/ball.py's constants and k = 0.6 (ASSUMED in racket/ball.py). For a square hit on a
  ball at rest it is exactly physics.ball.ball_speed_from_racket (1.3077 x the racket speed). The ball is ASSUMED
  at rest at contact, physics.ball's own default.
- Flight: coach.rules_fix.fly_to_front_wall, physics.ball's gravity and drag, a fourth-order Runge-Kutta step of
  0.5 ms and a straight line across the step that reaches the wall.
- Both are written again in `gradphys/cx.py`, because the repo's versions use math.sin and np.linalg.norm, which
  drop an imaginary part. The package's tests check each copy equals the repo function on real input to 1e-12
  or better, and the review's own probe found them equal to rounding on 3,000 random launches.

### Exact derivatives (`gradphys/sens.py`)

Complex step: Im f(x + i h e_k) / h with h = 1e-30 is df/dx_k with no subtraction, so no rounding loss. All 38
inputs are flown at once as 38 complex copies of the swing. Which flight step reaches the wall is decided on the
real part, so every copy stops on the same step as the real ball. Where the crossing moves from one step to the
next, the wall point is continuous but its slope jumps very slightly (the straight line across the step is not
the curve). The finite-difference check (G1) therefore shrinks its step until both sides of every pair reach the
wall on the same step, and counts any pair that never does.

Units: wall height and side in cm, ball speed in m/s, per degree, per deg/s and per ms. Ranking (fixed before any
check ran): inputs in degrees (the hinge angles at contact and the two face angles) ordered by cm of wall height
(or side) per degree; peaks ordered by cm per ms.

### Error bars

Delta method: Cov(out) = J Cov(x) J^T. The input covariance is fusion's sd at contact for the elbow angle and the
trunk turn when fusion runs on a real swing (fusion/core.py read_off, camera only), and otherwise the ASSUMED
camera-only sd, printed as numbers: 3 deg on a hinge the camera sees, 6 deg on one it barely sees (the shoulder's
twist, the forearm's roll, both wrist angles), 10% of each peak rate and width, 5 ms on each peak and 2 deg on
each face angle. Every input sd is treated as independent of the others, and on a real swing only two of them
come from fusion (R1 says so on each swing). Monte Carlo checks it: the swing is redrawn 2,000 times from the same
covariance and flown. A swing whose two sds differ by more than 25% is flagged.

### Real swings (`gradphys/real.py`)

mechanics.chain.chain_input reads the swing file and finds contact. The six chain joints (both hips, both
shoulders, the racket elbow and wrist) are smoothed by mechanics' local fit on a 2 ms grid. Six hinge angles are
solved exactly (the pelvis and trunk turns, the shoulder's swing, raise and twist, the elbow), and the file's own
bones are used, so forward kinematics puts the shoulder, elbow and wrist back where the file has them (R2). Each
hinge's rate is the angle's rate along the fitted velocities, its peak is timed on the grid, its width is ASSUMED
(the nominal swing's) and its height is set so that the bell gives the measured rate at contact exactly. When the
peak is far from contact that height is huge and means little, and R1 warns (bell height over 10 times the rate at
contact; added after the first full run). The forearm's roll, both wrist angles, the racket and the face are
ASSUMED from the nominal swing. The body is turned
to face the front wall and the face is set so the ball leaves along the hit's MEASURED launch when a session has
one, else along an ASSUMED straight drive (8 deg up, straight, from physics.ball's drive spot). A left-hander's
swing is mirrored and worked out as a right-hander's. G5 is a real reflection test of the chain on a mirrored
world, but it passes almost by design; the file-mirroring path for a left-hander is only checked in the tests,
to 1e-6.

### Agreement with the learned model

For the coach's candidate fixes that move one hinge, physics' change is the Jacobian times the change: elbow_deg
moves the elbow angle, shoulder_turn_deg turns the trunk further the way it turns at contact (hips held), and
forearm_roll_deg moves face.open by -0.3 deg per deg (the repo's ASSUMED face model, physics/wrist_face.py with
coach/rules_fix.py ROLL_CLOSES). The size is an ASSUMED 5 deg. The learned model's change is its prediction after
minus before for the same hit: the stored model when the player has one, else the repo's GP fitted on the
session's clean drives (FITTED from MEASURED hits). Sign agreement ("N of M") and the ratio physics / learned are
printed. Neither is called right. R4 also counts the hits it dropped (no finite features, no usable swing file,
no usable chain) and the hits whose measured launch was missing or not finite, where the ASSUMED drive is used.

Changed after the review, before any court data: shoulder_turn_deg is NOT COMPARED on a real session, and R4
prints that with the reason. The hit table's shoulder_turn_deg is the shoulder line's coil from the top of the
backswing to contact (physics/metrics.py), not the trunk-on-pelvis angle at contact this package moves; the
ASSUMED mapping takes its sense from the trunk rate, so it flips on a backhand, and it runs opposite to
coach/rules_fix.py's AIM_MODELS. On the MOCK session (A2) its rows still print, marked as holding by
construction, because mock_session defines the column exactly as physics maps it.

## 3. The checks

Commands, from `services/`:

    python -m gradphys.validate --synthetic                 # seed set 0, the registered run
    python -m gradphys.validate --synthetic --seed-set 1    # every made-up swing drawn again
    python -m gradphys.validate --real                      # the committed swings and any built data session

On the code after the review, both seed sets print 8 PASS, 0 FAIL and 8 REPORT, exit 0, in 166 s (set 0) and
170 s (set 1) on one thread. A PASS within 10% of its bar is printed MARGINAL (for G3, from 95% to 97.5%); none
was. Every value is MOCK. Apart from G4, whose method changed, and G6, which is timed, every barred value is the
same as before the review.

| Bar | What it checks (MOCK) | Bar | Set 0 | Set 1 | Result |
|---|---|---|---|---|---|
| G1 | complex step against central differences (worst) | <= 1e-6 | 1.2e-07 | 1.2e-07 | PASS |
| G2 | delta method against Monte Carlo (median, near linear) | <= 10% | 4.4% | 4.4% | PASS |
| G2f | the 25% flag: rule held, fires when sd x 3 | both | 0/100; 30/30 | 1/100; 30/30 | PASS |
| G3a | face world: face.open first (by construction) | >= 95% | 100.0% | 100.0% | PASS |
| G3b | elbow world: angle.elbow first (by construction) | >= 95% | 100.0% | 100.0% | PASS |
| G4 | units: repo strike and flight by differences, against the code | <= 1e-9 | 7.8e-11 | 7.8e-11 | PASS |
| G5 | mirrored left-hander, side flipped (worst) | <= 1e-9 | 3.3e-14 | 6.8e-14 | PASS |
| G6 | one swing on one thread (worst of 30) | < 0.2 s | 0.045 s | 0.066 s | PASS |

- G1: 100 made-up swings x 3 outputs x 38 inputs; the error is each row's worst gap against its largest one-sd
  effect (each input's ASSUMED sd times its sensitivity).
- G2: 2,000 draws per swing, ASSUMED camera-only input sd, the worse of wall height and side; 98 of 100 swings
  were near linear (a one-sd step's curvature under 10% of the sd) in both sets.
- G2f: flagged 0 of 100 (set 0) and 1 of 100 (set 1) swings at the ASSUMED sd, and 30 of 30 with the sd x 3.
- G3a, G3b: 200 swings each. G5: 21 swings (the nominal one and 20 made-up ones).

G1 needed no smaller step: all 3,800 difference pairs stayed on one flight step in both sets. G2's median
delta-method sd over the swings is 72.9 cm in height and 119.5 cm sideways (set 0; 74.0 and 118.8 cm in set 1),
and 0 (set 0) and 3 (set 1) of 200,000 draws never reached the wall.

**Worked example (G4).** The nominal made-up swing (MOCK) puts the ball 118.7 cm up the front wall at 25.82 m/s.
Its wall height moves 4.1729333129 m per radian of face.open. One degree is pi / 180 radian and one metre is 100
cm, so that is 4.1729333129 x 100 x pi / 180 = 7.2831425777 cm per degree, which is what the code gives per
degree (A1 prints it as +7.28). Since the review G4 works both numbers out independently of the complex-step
code, by central differences through the repo's own racket.ball.strike, physics.ball.launch_direction and
coach.rules_fix.fly_to_front_wall (the package's forward kinematics give only the racket at contact): 7.2831425780
cm per deg at a step of 0.0001 deg, and 4.1729333128 m per rad at a step of 1e-05 rad (x 100 x pi / 180 =
7.2831425775 cm per deg). Against the complex step's 7.2831425777 and the two typed numbers the worst relative
difference is 7.8e-11 (bar 1e-9). Before the review both sides of G4 used the complex step, so it could not catch
a units bug.

**Reports with no bar** (set 0, then set 1, all MOCK):

- G1e, the same comparison entry by entry (every entry at least 1% of its row's largest one-sd effect): 1.8e-06 /
  5.3e-06. G1n, added after the first full run: the central difference against itself at a 10 times larger step on
  the same entries, 2.0e-06 / 5.5e-06. G1s, added after the review: the same entries at the registered step,
  1.8e-06 / 5.3e-06, and at a step of 1e-05, 2.7e-07 / 2.5e-07. So the entry-level gap is the central
  difference's error, not the complex step's; G1's registered reading scales errors by the ASSUMED sd.
- G2a, G2's median over every swing, near linear or not: 4.4% / 4.5%; worst 19.7% / 40.1%. With the input sd x 3
  the median disagreement is 35.6% / 34.7%.
- G3r, two hinges that tilt the lever the same way (an elbow and a shoulder raise on one axis): the elbow ranks
  first in 51.5% / 53.5% of 200 swings, and the shoulder raise's cm per deg over the elbow's has a median of 1.000 /
  0.999 (10th to 90th percentile 0.994 to 1.006 / 0.994 to 1.005). The ranking splits as it should when two inputs
  matter equally.
- A1, the nominal swing: wall height per degree face.open +7.28, shoulder twist -6.95, elbow -6.31 cm; wall side
  per degree shoulder swing -12.02, pelvis -11.99, trunk -11.99 cm; wall height per ms of peak time wrist cock
  +1.664, forearm roll +1.540 cm; ball speed per degree wrist bend +0.295, forearm roll +0.202 m/s; delta-method sd
  71.5 cm in height, 115.8 cm sideways, 3.72 m/s. Redrawn 100 times under the ASSUMED input sd (added after the
  first full run), face.open ranks first in 61% / 60% of them, shoulder twist in 28% / 27% and the elbow in 8% /
  10%, so the order of the top three is itself uncertain.
- A2, the agreement path on a made-up session of 190 swings flown by the main world, with the repo's GP fitted on
  three columns (190 of 190 swings compared both sets). Signs agree on wall height for elbow_deg in 189 / 190 of
  190, forearm_roll_deg 190 / 182 of 190 (ratio physics / learned median 0.91 / 1.70) and shoulder_turn_deg 101 /
  99 of 190 (physics' change is near zero there: median ratio 0.01 / 0.02). On wall side: elbow 190 / 190,
  shoulder turn 190 / 190 (held by construction, and the row says so since the review), forearm roll 91 / 92
  (near zero again). The registered reading's line on this MOCK
  session reads AGREE: the face fix's wall-height change has the same sign in 190 of 190 (100%) / 182 of 190 (96%)
  swings, bar 70%. That says the code path works on a session where both answers come from one world, nothing more.
- A3, added after the review with the two refusals (limit 12): no derivative came near them (largest |peak /
  width| 3.4 / 3.3 against 300, largest face-normal z -0.789 / -0.771 against 0). Real-valued flights past the
  limits, flown exactly as before: 33 / 28 past the peak limit and 335 / 330 past the face limit.

**`--real`** today: `2 PASS (0 MARGINAL), 0 FAIL, 5 REPORT, 1 NOT RUN, 0 SMOKE in 19 s; exit 3`. It reads the 3
committed swing files and finds 0 data sessions. Every number is PREDICTED.

- R1, each swing's top three for wall height in cm per deg: the forehand (swing_fh_over_rotation) elbow -10.39,
  wrist cock (ASSUMED state) +9.40, face.open (ASSUMED state) +8.58, with the elbow first in 100% of 100 redraws
  under the input sd; both backhand copies shoulder raise +12.26, wrist bend (ASSUMED state) +9.74, face.open
  (ASSUMED state) +9.19, with the shoulder raise first in 75% (of 100) and 58% (of the 96 redraws that reached
  the wall). So two of each swing's top three rest wholly on ASSUMED state, and R1 says so since the review. Its
  cm per ms of peak-time line is marked as set by the ASSUMED bell width, and its ASSUMED notes are printed and
  in the JSON. Fusion ran on the camera alone and gave the elbow and trunk an sd at contact of 0.72 to 1.38 deg;
  every input sd is treated as independent.
- R1's far-tail warning (bell height / rate at contact): the forehand's pelvis 11.4; the public backhand's shoulder
  raise 34.1 and elbow 634; the sample copy's shoulder raise 3.62e+06 and elbow 8.7e+08. Since the review each of
  these swings' sd and ranking lines carries a FAR TAIL mark, and R6 sets their height sd (70.1, 112.6 and 232.5
  cm) beside the same with the ASSUMED peak and width sds at zero (69.2, 76.3 and 76.1 cm). See limit 9.
- R2: inverse kinematics puts the joints back to 2.4e-16 m (bar 1e-9 m). R3: mirrored, the sensitivities match
  to 1.6e-15 (bar 1e-9).
- R5: the delta method and Monte Carlo differ by 5.6% (forehand), 28.8% (public backhand, FLAGGED) and 12.5%
  (sample backhand).
- R4: NOT RUN, "0 of 0 swings compared": no data session is built yet, so `--real` exits 3.

## 4. The pre-registered court test (report only)

- **Status.** Report only, by the spec's design: the agreement check never says which answer is right, and its
  result never changes validate's exit code. Only whether anything was compared does: with no swing compared R4
  prints NOT RUN and `--real` exits 3. No data session is built yet, so today R4 prints "0 of 0 swings compared".
- **Hypothesis.** On the data days' clean forehand drives, physics and the learned model move the wall height the
  same way for the face fix: forearm_roll_deg + 5 deg (the face closing at the repo's ASSUMED 0.3 deg of face per
  deg of roll) lowers the wall point in both, or raises it in both.
- **Data.** Every built data session (data/processed/sessions, role "data"; a trial session is refused by its
  name before anything is opened, and data/processed/trials is never opened; since the review a session folder
  or file that links anywhere else is refused too). A hit enters the comparison only
  when it has a swing file, a usable chain (contact, the racket arm in view) and the learned model reads the fix's
  column. The face is set per hit so the ball leaves along that hit's MEASURED launch.
- **Metric.** The share of compared swings where the two changes in wall height have the same sign, pooled over
  the sessions ("N of M"), and beside it the median ratio physics / learned.
- **Minimum.** 30 swings compared on that fix. Below that the reading prints NOT RUN with "N of 30".
- **Bar.** 70%, fixed in this package (validate.py COURT_SHARE) before any court data existed. At or above it the
  line reads AGREE, below it DISAGREE.
- **What would falsify it.** A share under 70% with at least 30 swings compared. That says physics and the learned
  model disagree about which way the face fix moves the ball for this player. It does not say which one is wrong:
  the chain's face, wrist and racket are ASSUMED, and the learned model may have learned a confounded slope.
- **What it really tests** (added after the review, before any court data). Physics' change for the face fix is
  -1.5 deg x J[face.open], and J[face.open] is positive on every swing seen (A1, R1). So physics' sign is set by
  the ASSUMED roll-closes convention, not by the chain: the reading tests the learned model's forearm_roll_deg
  slope against that convention more than it tests the physics chain. The 0.3 deg of face per deg of roll is
  ASSUMED too, so the ratio physics / learned means little.
- **Command**, from `services/`, once a data session is built:

      python -m gradphys.validate --real --json

  (every built data session by default; `--session NAME ...` to name them). The fitted model is the stored one
  when the player has one, else the repo's GP fitted on the session's clean drives, labelled FITTED from
  MEASURED hits. Physics' numbers are PREDICTED.

## 5. Limits and assumptions, most serious first

1. **On a real swing most of the state is ASSUMED.** A camera skeleton gives six hinge angles at contact, their
   rates and their peaks. The forearm's roll, both wrist angles, the racket, the face and the bells' widths come
   from the hand-set nominal swing, and the body is turned so the ball leaves along an ASSUMED straight drive (or
   the hit's MEASURED launch in a session). So a real swing's sensitivities are the repo's physics evaluated at a
   part-assumed state, labelled PREDICTED, with no ball to check them against.
2. **The input error bars are mostly ASSUMED and independent.** Fusion gives an sd at contact for only two inputs
   (the elbow angle and the trunk turn: 0.72 to 1.38 deg on the committed swings, R1). Its full joint
   covariance is not carried into the hinge angles; every other input has the ASSUMED camera-only sd, with no
   correlation between inputs. Real errors are correlated (one depth error moves several angles at once).
3. **The made-up world was set by hand** (MOCK): the hinge layout, the bones, the nominal swing (ball 25.82 m/s,
   wall point 118.7 cm), the spread of the made-up swings (5 deg on each of nine hinges) and the ASSUMED sd. With
   nine independent hinges at 3 to 6 deg the delta-method sd of the wall point is 72.9 cm in height and 119.5 cm
   sideways (G2's median, set 0), and some made-up balls cross where the side walls would be: the repo's flight
   to the front wall does not stop at a side wall, the floor or the tin, and has no spin.
4. **G3 passes by construction**, and says so in its row: in each planted world every other input reaches the
   wall height only by second-order paths. It checks the bookkeeping (the right input, units and rank), not that
   physics finds a subtle effect. A G3 PASS is printed MARGINAL from 95% to 97.5% (a strict 10% band would cover
   every pass); both read 100.0%. G3r shows the ranking splitting about evenly when two hinges tilt the lever the
   same way, and in the main world no single input dominates the wall height (A1: face.open +7.28, shoulder twist
   -6.95, elbow -6.31 cm per deg on the nominal swing).
5. **The pelvis and trunk angles cannot be told apart at contact.** Both turn about the same vertical axis through
   the hip centre, so their angle columns are equal (A1's side row: -11.99 and -11.99 cm per deg); their rates and
   peaks differ. A tie is ranked in the hinges' order.
6. **G1 checks derivatives, not physics.** Both sides of G1 run the same code. G1's registered reading scales each
   error by the ASSUMED sd (each row's error against its largest one-sd effect). Entry by entry the worst gap at
   the registered step is larger than 1e-6 (G1e), and it falls to 2.7e-07 / 2.5e-07 at a 10 times larger step
   (G1s, added after the review), so the gap is the central difference's error, not the complex step's. G1n was
   added after the first full run. The registered G1 row and its step are unchanged.
7. **G2's bar is the median over near-linear swings** (a one-sd step's curvature under 10% of the sd), as the
   spec allows; G2a gives the median over every swing. G2f's first half passes by construction (the flag is the
   rule); its second half (the flag fires when the map is far from linear) can fail.
8. **Everything is relative to the hips.** How the whole body travels at contact is not modelled (ASSUMED still).
9. **The committed swings are two old hackathon recordings,** a forehand (IMG_2115, an acted over-rotation) and a
   backhand (IMG_2116, twice: public/swings and data/samples). The backhand is outside Ghost's scope and is aimed
   here as if it were a forehand drive. Its two copies have the same pose at contact (the same angle sensitivities)
   but differ away from it, so their rate peaks are timed differently. On both, contact sits far out on the elbow's
   rate bell (R1's warning: 634 and 8.7e+08 times the contact rate). There a 10% error in the bell's ASSUMED width
   moves the contact rate in proportion to peak / width. R6 (added after the review) shows it: their height sd is
   112.6 cm and 232.5 cm, and 76.3 cm and 76.1 cm with the ASSUMED peak and width sds set to zero; the shoulder
   raise ranks first in 75% and 58% of redraws, and 97% with none. The forehand barely moves (70.1 against 69.2
   cm). The cm per degree rows do not depend on the width (the review checked it, to rounding); every cm per ms row
   does, so R1 marks those. The delta method and Monte Carlo differ on the backhand by 28.8% and 12.5% (R5 flags
   one). No claim is made from them.
10. **The agreement's mapping is ASSUMED:** the 5 deg fix size and forearm_roll_deg as -0.3 deg of face.open per
   deg. shoulder_turn_deg is NOT COMPARED on a real session since the review (section 2). On the made-up session
   (A2) the signs agree on 182 to 190 of 190 swings where physics' change is large, and about half the time where
   physics says the change is near zero (shoulder turn on wall height, face on wall side); the shoulder turn's
   190 of 190 on wall side holds by construction. A sign count means little where physics' change is near zero;
   the registered reading uses the face fix's wall height, where it is not, but its physics sign is set by the
   ASSUMED convention (section 4).
11. **G6 is wall-clock time** on a machine shared with other jobs.
12. **Two refusals came with the review, for derivatives only.** A derivative is refused when a peak is more than
   300 widths from contact (cosh would overflow and the complex step return NaN) or when the face normal before the
   face angles points away from the front wall (the face aim's arctan would mirror it). A real-valued flight (a
   Monte Carlo draw, a difference step) behaves exactly as before, so no registered value moved. A3 shows no
   derivative came near either limit (largest |peak / width| 3.4 / 3.3, largest normal z -0.789 / -0.771), but
   335 real-valued flights in set 0 and 330 in set 1 passed the face limit and were flown with the mirrored aim,
   as before the review (and 33 / 28 passed the peak limit, where the rate at contact is 0, as before). Those
   draws are inside the registered G2 numbers; A3 does not say which check drew them. On a real swing a refused
   derivative makes R1 print "could not run" with the reason.

Not built: forward-mode dual numbers (complex step was enough), fusion's full covariance carried into the hinge
angles, the forearm roll from the watch, the face from the racket package, whole-body travel, and spin.

What git shows and what is only said. Git shows that validate.py's first commit (098865e) already held every bar,
the seeds (BASE_SEED 20261208), the three planted worlds, the ranking rule and the near-linear rule, and that G1n,
R5 and the registered court reading came in a later commit. What I say, which git cannot show: the nominal swing
was tuned by hand (its rates, its shoulder raise, the elbow world's peak rate) only to give plausible speeds, before
any check ran; before the first full run I looked at a few made-up swings' derivative errors, mirror differences
and four delta-against-Monte-Carlo pairs while writing the code, and changed no setting after that; the worked
example's two numbers in G4 were typed from a smoke run. Git also shows that after the first full runs I added
A1's ranking redraws and R1's far-tail warning (both REPORT lines, marked so when printed), made A1's redraws
follow the seed set, and fixed a bug in the planted face world's aim (6ff1b12: calibration did not undo the face
angles for the gimbal face; G3a read 100.0% before and after), and added a Monte Carlo fallback for a zero sd that no
G2 swing reaches. The tests use their own small seeds (7 to 53), never the validate seeds.

After the review (git shows these, in the commits after fda72d8; no bar, threshold, seed set, world or registered
value moved): the read guard resolves every session folder and file; R1 tags ASSUMED-state inputs, prints its
ASSUMED notes and marks the peak-time rows; a damaged swing file exits 2; G4 is computed by central differences
through the repo's own strike and flight (before, both of its sides used the complex step); shoulder_turn_deg is
NOT COMPARED on a real session; R4 counts dropped hits; --json is checked before the run; and G1s, R6 and A3 are
new REPORT rows, each marked as added after the review.
