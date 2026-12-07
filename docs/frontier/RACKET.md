# RACKET: the racket face and the contact point, from the camera and the watch

Report only. Every number below is MOCK (simulated swings) or PREDICTED (a model's output), resting on ASSUMED
noise levels and racket sizes. No real clip has racket points yet, so nothing here is validated on real data and
nothing here may be shown as MEASURED.

In short: `python -m racket.validate --synthetic` gives 16 PASS, **3 FAIL (R3, R5b, R6)** and 11 REPORT (section 4).
Three of the passes (R2, R2b, R4b) are marginal and fail on another seed. The Saturday advice is **no tape on
counted hits** (section 2).

## 1. What it is

Two things decide where the ball goes and Ghost measures neither: the angle of the racket face at contact and
where on the strings the ball met it. This package estimates both, with error bars, from the back camera, the
watch on the racket wrist, an optional second camera and the measured ball. It sits beside the measuring step
(services/racket/, imported by nothing in the coach, the trials or the model), and its outputs carry
`"report_only": true`.

## 2. The Saturday decision: no tape on counted hits

**No tape on any counted hit.** The counted wall-point finder (services/measure/wall_point.py, a dark-blob ball
finder in Saturday's counted path) was only ever checked on footage without tape. A review's probe on MOCK frames
found that 1 cm bands wrapped round the frame, as bright as the wall or brighter, split the hoop into arcs that
became ball-sized candidates for the finder, which could cause a wrong wall point or a clip marked incomplete. The
probe showed ball-sized candidates only, not a full counted run. Small squares added no candidates there, but
nothing on the counted footage is worth that risk.

**Optional: a separate, non-counted tape block.** If you want racket points, tape the racket only for about 12
hits at the very end of the day, after the last counted clip, under their own session name (for example
`2026-12-05-racket`). (PREDICTED from MOCK swings with ASSUMED pixel noise.)

- **What:** three **2 cm squares** of bright green (or fluorescent) tape on the racket **frame**, never on the
  strings and **never bands** wrapped round the frame. A 1 cm square is only about 2.8 px across at the plan's
  5.06 m from the phone; a 2 cm square is about 5.5 px.
- **Where:** (1) the very top of the hoop (the tip, on the bumper guard); (2) and (3) one on each side of the hoop
  at its widest point.
- **Cost (computed, ASSUMED tape 0.25 kg/m2 and a 165 kg cm2 racket):** three 2 cm squares weigh 0.30 g and add
  0.69 kg cm2 of swing weight (0.42%). (Three 1 cm squares: 0.075 g, 0.10%.)
- **What it buys on that block** (`python -m racket.observe`, sd at contact, error propagation on 30 MOCK swings,
  tape blob 1 px against an ASSUMED 3 px on a bare frame):

| sensors | face_open sd, no tape | face_open sd, tape | face_side sd, no tape / tape | contact point sd (worse axis), no tape / tape |
|---|---|---|---|---|
| back camera alone | 3.55 deg | 1.76 deg | 1.89 / 1.53 deg | 7.2 / 5.5 mm |
| back camera + watch | 2.00 deg | 1.17 deg | 1.72 / 1.38 deg | 6.8 / 5.4 mm |
| back + second camera (over-confident, see R6) | 2.39 deg | 1.05 deg | 1.31 / 1.21 deg | 6.1 / 5.3 mm |
| everything (includes the second camera) | 1.42 deg | 0.86 deg | 1.34 / 1.24 deg | 6.0 / 5.3 mm |

  These are the sds the estimator would state. With two cameras the stated face_open sd is too small: R6 FAILs
  (sd of z 1.82), so read the two-camera rows as optimistic. With the phone and watch, tape cuts the face_open doubt from about 2.0 to 1.2 degrees (0.58 of it) and the
  contact point's from about 7 to 5 mm. The detector found 98.5% of rendered 3 px pure-green squares with 0 to
  12 px of blur and a same-colour distractor (bar R9, MOCK frames).
- **The weak points:**
  - The gain rests on the ASSUMED 3 px for clicking a bare, blurred frame. **Break-even is about 2 px**: the
    review's probe re-ran observe's Table B code at other bare-frame noise levels (PREDICTED, MOCK) and got a
    face_open sd ratio, tape over no tape, of 0.585 at 3 px, 0.775 at 2 px and 0.94 at 1.5 px (no gain). Only the
    3 px row comes from `racket.observe` itself; there is no option to change that noise from the command line.
  - It also rests on other ASSUMED settings in sim.py: a blob's centre is lost along its blur streak by 0.15 of
    the streak for tape and 0.29 for a bare frame; a fixed 10% chance that any point is unseen in a frame; and 3
    tape points against 6 bare-frame points.
  - The detector looks for one colour. The review's probe (MOCK frames with a phone-codec stand-in, 4:2:0 and
    JPEG quality 70, and a duller tape colour than pure green) found 1 cm squares only 25.9% of the time and 2 cm
    squares 94.1%, just under the 95% bar, with the detector still looking for pure green. These rates are the
    review's probe, not a check in validate. So `racket.labelpage --score` now takes `--colour R,G,B` (0 to 255),
    or else learns the tape's colour for each hit from the pixels you clicked on the other hits' tape points
    (never its own, so no hit is scored with a colour learned from its own clicks); it falls back to the old pure
    green (51,255,64) only when neither exists, and says which it used. Whether this closes the gap on codec
    frames is not checked yet.
- **What on court would prove it wrong:** (a) on the taped block, `python -m racket.labelpage --session <block>
  --score` finds the squares in under 95% of the clicked frames from 20 frames before contact to contact (too
  small, too blurred, or hidden), or (b) on a counted session without tape, the label page's repeated frames show
  your clicks agree to **about 2 px or better**, in which case tape buys little. `--score` prints that comparison,
  with a 95% interval. The repeats measure only the random part of a click, so that number is a lower bound on the
  click error: a result just under 2 px does not prove tape is useless.

`racket.observe` prints this decision itself.

## 3. How it works

**The hard truth.** Seen flat-on, a face tilt of d moves points in the string plane along the line of sight, so
the outline changes only by 1 - cos d (0.14% for 3 degrees). Its first-order change is exactly zero (check R1b).
One camera cannot measure the face at the moment it sees the face flat-on. Earlier in the downswing the racket
is seen obliquely and its orientation is fixed; the watch's gyro carries that orientation to contact.

**Racket frame.** Origin at the butt, x along the shaft, y across the hoop, z the face normal. Named points:
butt, grip_top, throat, hoop_left, hoop_right, tip, string_centre. Sizes are ASSUMED (World Squash limits:
length at most 686 mm, head width at most 215 mm); `RacketModel(...)` takes the player's own measurements.

**One frame** (`racket.pose`). Gauss-Newton with damping on SO(3) x R3 for the pose X = R m + t, its 6x6
covariance, and both mirror solutions of the flat racket with their costs. `racket.observe` gives the Cramer-Rao
sd of the face angles against the viewing angle and checks it against Monte Carlo.

**The swing** (`racket.swing`, the core). Over 0.30 s before contact to 0.05 s after, at every camera frame:

    racket orientation   R_k = F_k W(w_k) G,      W(w) = exp([0, w1, w2])
    watch mounting       M = exp([0, mu1, mu2]) M0      (its twist about the forearm is the one unseen gauge)
    gyro factor          r = Log( dR_watch^T  M^T F_j^T F_j+1 M )      dR_watch: the gyro integrated between frames

F is the forearm, w the wrist's two angles, G the grip (one per session), M the watch's mounting (one per
session). Other factors: the racket points in the camera (Huber loss), the wrist and elbow landmarks, optional 3D
points from a second camera, a white-noise-on-jerk motion prior with a break at contact, soft wrist limits, gyro
bias and clock offset. The gyro is read through a cubic spline of its 100-a-second samples (one spline each side
of contact); samples at 98% of full scale are dropped, the gap is filled and its error is inflated with the length
of the hole, and the read-off is flagged as clipped. The solve is Levenberg-Marquardt on the manifold with the
session constants eliminated hit by hit; the covariance is the Laplace approximation and the read-offs (face
angles, racket-head velocity, shaft direction, clipped share of the last 50 ms) get theirs by the delta method,
plus the doubt of the sound-timed contact instant.

**The ball labels the face** (`racket.ball`). A rigid impact at the struck point: the velocity along the normal
reverses with restitution e, the velocity along the strings keeps a share k. Turned round,

    n  is along  v_out - (1 - k) v_cp - k v_in        (e drops out of the direction)

e = 0.31 (range 0.2 to 0.4) comes from the repo's physics/ball.py constants; k = 0.6 (range 0.4 to 0.8) is
ASSUMED from tennis measurements (Cross 2002; Brody, Cross and Lindsey 2002). A per-session calibration (zero and
gain) maps the estimator's face angle, and separately the hit table's forearm_roll_deg, onto the ball-implied
angle, with blocks held out: no hit is ever scored with a calibration that used its own ball. In the checks
(R7c, R7d) the estimator's angles fed to this calibration are simulated estimator noise at its stated sd (the
truth plus the planted zero plus 1.2 degrees of noise), not a solve.

**Contact point** (`racket.contact`). The ball's pixel at the contact instant (a line fitted before, a parabola
after) is back-projected onto the string plane from part C's pose, one ball radius in front: (u, v) with
covariance. Flat-on is the best view for this. The watch's version: the step in roll rate across contact over the
ball's momentum change, calibrated against the camera's v on other blocks.

**Tape markers** (`racket.tape`). Bright blobs with sub-pixel centres and a blur-aware covariance
(s0^2 I + (0.15 L)^2 t t^T for a streak of length L along t). Names are given by matching blobs to rough
predictions under a layout cost, which rejects a distractor of the same colour; a marker with no blob near its
prediction is returned unseen.

**The label page** (`racket.labelpage`). One command, 127.0.0.1 only, in the style of proshape/labelpage.py:
12 hits spread over the session, 4 frames each (20, 10, 5 frames before contact and contact), cropped around the
racket wrist from the measuring code's overlays, plus 2 frames shown twice to measure click repeatability. Points
in a fixed order with a diagram; keys x (can't see it), u (undo), n (next frame); a comment box. Every click is
appended and synced to `data/processed/frontier/racket/labels/<session>.jsonl` at once, so a reload loses nothing.
`--score` runs the tape detector on the clicked frames with the colour from `--colour R,G,B`, else, for each hit,
the colour learned from your clicks on the other hits' tape points (the most vivid pixel within 2 px of each
click, median over clicks; a hit's own clicks are left out), else pure green 51,255,64. It prints which, and
compares your click repeatability (an sd with a chi-square 95% interval, a lower bound on the click error) with
the 2 px break-even.

## 4. The checks

Copied from `python -m racket.validate --synthetic` (one thread). All MOCK. The review reproduced every value
exactly. The convergence flags, camera alone's sd of z (both now printed by validate) and the marginal marks come
from the review's run and its probes on other seeds; validate was not re-run after the print change.

| id | what it checks | value (MOCK) | bar | result |
|---|---|---|---|---|
| R1 | Monte Carlo sd / Cramer-Rao sd, face_open and face_side, 30, 45, 60 deg off the normal | 0.97 to 1.12 (600 frames each) | 0.80 to 1.20 | PASS |
| R1b | flat-on: first-order change of the outline with tilt | 0.0e+00 | at most 1e-6 | PASS |
| R1c | flat-on single-frame Cramer-Rao sd (perspective only, 6 points, 1 px) | 9.5 m: 352 (open), 30 (side) deg; 5.06 m: 100, 8 deg | REPORT | REPORT |
| R2 | one frame at 45 deg, 5 points, 1 px, 6 m: error of the true solution (median) | 2.88 deg | at most 3 deg | PASS (marginal: fails on another seed) |
| R2b | both mirror solutions returned, the true one (within 10 deg) among them | 99.2% of 400 | at least 99% | PASS (marginal: fails on another seed) |
| R2c | the lower-cost solution alone: how often it is the true one, its median error | 90%, 3.1 deg | REPORT | REPORT |
| R3 | hand-over: median face_open error, camera + watch over camera alone | 0.95 (0.96 / 1.01 deg, 30 swings); solves not converged | at most 0.5 | **FAIL** |
| R3b | camera + watch: sd of z, face_open (face_side) | 1.13 (1.07) | 0.8 to 1.3 | PASS |
| R3c | median errors, camera alone / camera + watch; camera alone's sd of z | open 1.01 / 0.96, side 1.09 / 0.74 deg; camera alone sd of z 1.71 (2.49 in the review's flat-on probe) | REPORT | REPORT |
| R4 | gyro clipped before contact: every clipped swing flagged | 16 of 16 (median 40 ms of the last 50 clipped) | all | PASS |
| R4b | clipped: sd of z, face_open | 0.85 (stated sd 1.60 deg, unclipped 0.99) | 0.8 to 1.4 | PASS (marginal: fails on another seed) |
| R4c | clipped: median face_open error without / with a second camera | 1.29 / 0.95 deg | REPORT | REPORT |
| R5 | mounting rotation from 30 swings | 0.60 deg; solves not converged | at most 5 deg | PASS |
| R5b | grip rotation from 30 swings | 7.38 deg (stated sd 2.5) | at most 3 deg | **FAIL** |
| R5c | hand-to-racket turn at contact, W(w) G | 2.07 deg (median) | REPORT | REPORT |
| R6 | two cameras, tape 1 px, no watch: sd of z, face_open and face_side | 1.82 and 0.91 | each 0.8 to 1.3 | **FAIL** |
| R6b | two cameras: stated sd; median error | sd 0.90 / 1.18 deg; error 0.62 / 0.61 deg | REPORT | REPORT |
| R7 | ball-implied normal, planted impact, 0.5 deg launch noise, using the true racket velocity and incoming ball (median) | 0.84 deg (60 hits) | at most 1 deg | PASS |
| R7b | bias if k or e is 30% wrong (median, open / side) | k +30%: 2.26 / 0.62; k -30%: 3.37 / 0.94; e: 0.00 deg | REPORT | REPORT |
| R7c | calibration recovers a planted 4 deg zero, blocks held out (worst block); estimator angles are simulated estimator noise at its stated sd, not a solve | 0.43 deg off (6 blocks, 60 hits) | at most 1 deg | PASS |
| R7d | held-out rms of face_open: calibrated estimator vs calibrated forearm_roll_deg; estimator angles are simulated estimator noise at its stated sd, not a solve | 0.94 vs 3.38 deg | REPORT | REPORT |
| R8 | contact point from the back camera, 1 px (median) | 0.47 cm (30 hits) | at most 1.5 cm | PASS |
| R8b | the watch's own v: sd; median v error camera / watch / both | 1.6 cm (hits spread 2.1 cm); 0.29 / 1.24 / 0.23 cm | REPORT | REPORT |
| R9 | tape detector, blur 0 to 12 px, noise, a distractor: found within 4 px | 98.5% of 330 | at least 95% | PASS |
| R9b | tape detector: median centre error | 0.07 px | at most 1.5 px | PASS |
| R9c | hidden markers wrongly seen; A3 (no markers) | 1 of 30; A3 not built | REPORT | REPORT |
| R10 | one hit, constants held | 0.32 s | at most 2 s | PASS |
| R10b | 30 hits with shared constants | 25.1 s | at most 60 s | PASS |
| R11 | label page: builds, saves each click at once, survives a reload, --score runs | all yes | all yes | PASS |
| V1m | check V1 rehearsed on MOCK clicks (3 px): gyro carry beats the straight line | 17 of 24 pairs (71%; 95% interval about 49% to 87%) | REPORT (real bar 70%) | REPORT |

16 PASS, 3 FAIL, 11 REPORT; 159 s on one thread. The three FAILs, honestly:

- **R3 (hand-over).** With the plan's positions (phone at the back wall centre, hitting spot on the forehand side)
  the back camera sees the face about 27 degrees off its normal at contact, not flat-on, so the camera alone
  already reaches 1.01 degrees and the watch only takes it to 0.96. A flat-on camera does not rescue the bar: the
  review's probe with the camera at (5.4, 0.6, 9.5) m, 20 swings, gave 1.75 degrees for the camera alone and 1.38
  with the watch, a ratio of 0.79. The watch does help face_side (1.09 to 0.74 degrees) and keeps the stated sd
  honest (R3b, 1.13), while the camera alone is over-confident (sd of z 1.71; 2.49 in the flat-on probe). R3 lives
  only in `validate --synthetic`. The test suite no longer has a 4-swing R3 (it passed or failed by chance);
  instead it checks a stable true property: the watch does not make face_open worse and never states a larger
  sd. The bar was not changed.
- **R5b (grip).** A constant offset in the wrist's two angles trades almost freely against the grip's turn: only
  their product W(w) G sets the face, and that is right to 2.07 degrees (R5c). The grip alone is 7.38 degrees off
  while stating 2.5, so its stated sd is too small. The face read-off does not depend on the split.
- **R6 (two cameras).** face_open is over-confident (sd of z 1.82) although the errors are small (0.62 degrees
  median). The review's probe (one seed) points at the cause. It is not the 3 m doubt along each second-camera
  ray: a 30 m doubt made it worse (sd of z 2.29 for face_open). It is the learned motion prior (swing.py,
  `estimate_session`, the `learn_prior` step from about line 995), which over-stiffens the swing when there is no
  gyro. With `learn_prior=False` the two-camera run is calibrated (sd of z 1.14 open, 0.87 side), and so is the
  camera alone (1.71 to 1.12). Candidate fix, for later: learn the motion prior only when the gyro is used. Not
  changed tonight.

**Marginal passes.** The review re-ran three bars on other seeds and they failed: R2 gave 3.00 degrees and R2b
98.2% at seed 3, and R4b gave 0.77 at seed 23. They are marked marginal in the table. No bar was changed.

**Convergence.** In the review's run every session solve behind R3 and R5 stopped at the 25-iteration limit
(`JOINT_ITERATIONS` in swing.py) without converging: converged False and joint_converged False. The R3 and R5
numbers above come from those unconverged solves. `validate` now prints these flags in the R3 and R5 rows; it was
not re-run after that print change, so the flags quoted here are the review's.

No bar was loosened and no failing check was removed. R3, R5b and R6 have no unit test of their own; they live
only in `validate --synthetic`.

## 5. What each sensor can and cannot see

Numbers from `python -m racket.observe` (Cramer-Rao and error propagation, MOCK swings, ASSUMED noise: tape 1 px,
bare frame 3 px, focal 1400 px, the plan's positions: phone 5.06 m from the hitting spot, about 27 degrees off the
face normal at contact) and from `racket.validate` where marked.

| sensor | face angle at contact | contact point on the strings |
|---|---|---|
| back camera, one frame, flat-on | cannot: first-order change of the outline is 0.0; perspective alone leaves sd 352 deg (open) and 30 deg (side) at 9.5 m, 100 and 8 deg at 5.06 m; the hoop is 55 px wide, so a tilt must reach 11 deg to move the outline 1 px, and its sign is never seen | best view for it |
| back camera, one frame, oblique | 27 deg off: sd 3.3 (open), 2.5 (side) deg; 45 deg: 2.1, 1.4 deg (6 points, 1 px, 5.06 m) | (not used) |
| back camera through the swing | tape 1.76 / 1.53 deg; bare 3.55 / 1.89 deg (the estimator's camera-alone sd is over-confident: sd of z 1.71, R3c) | tape 5.5 / 4.2 mm (u / v); bare 7.2 / 5.9 mm; estimator error 0.47 cm median (R8) |
| + watch (gyro carries the racket) | tape 1.17 / 1.38 deg; bare 2.00 / 1.72 deg. The watch alone sees the forearm's turning, never the face: it needs a camera anchor, a grip and a mounting | the watch alone: sd 1.6 cm against a 2.1 cm spread of hits, so it barely beats guessing the middle; added to the camera, 0.29 to 0.23 cm median v error (R8b) |
| + ball calibration | tape 1.25 / 1.47 deg, but with a shared bias of 3.8 deg (open) if the ASSUMED k is 30% off; a hit's own ball alone gives 3.0 / 3.1 deg (diagnosis only) | no |
| + second camera (iPad at the front, backhand side) | tape 1.05 / 1.21 deg; bare 2.39 / 1.31 deg; optimistic: the stated face_open sd is too small with two cameras (R6 FAILs, sd of z 1.82) | tape 5.3 / 3.9 mm |
| everything (includes the second camera, so optimistic too) | tape 0.86 / 1.24 deg; bare 1.42 / 1.34 deg | tape 5.3 / 3.9 mm |

## 6. Pre-registered tests on court data (report only)

No real clip has racket points yet. When the owner's clicks exist, these run unchanged.

**V1. The gyro carries the racket.** Hypothesis: between two clicked frames, the shaft's image direction carried
by the gyro (nominal grip and mounting, wrist held still) is closer to the next clicked frame than a straight-line
extrapolation of the two frames before. Metric: share of frame pairs where it is closer. Bar: at least 70% of
pairs. Falsified by: under 70%. Command:

    python -m racket.labelpage --session 2026-12-05-data1
    python -m racket.validate --real --session 2026-12-05-data1

It needs `data/processed/frontier/racket/inputs/<session>.jsonl` (per hit: contact time and the gyro on the video
clock). The bridge that writes it from the measuring step's watch file and clock fit is NOT built (see limits).

The MOCK rehearsal (V1m) gave 17 of 24 pairs (71%). With 24 pairs the 95% interval is about 49% to 87%, so next to
the 70% bar that is close to a coin flip: a real session needs many more pairs before V1 says much either way.

**V2. Face angle against the ball.** The estimated face angle against the ball-implied face angle: correlation
and held-out error, REPORT only. Not run yet: the full estimator needs the pose landmarks in every frame of the
window, which the bridge does not write yet.

**Saturday to Sunday court test.** Fit the calibration (zero and gain, part D) on Saturday's hits. On Sunday's
hits, the calibrated camera-plus-watch face angle must predict wall height and sideways position better than the
hit table's roll features alone: held-out error lower, paired test (Wilcoxon signed-rank on per-hit squared
errors) p below 0.05. If it does not, the face angle stays experimental and is never shown as MEASURED. **There
is no command for this test yet**, so it cannot be run; it needs V2's bridge first.

## 7. Limits and assumptions, most serious first

1. **No real data.** Every number is MOCK or PREDICTED. The pixel noise (tape 1 px, bare frame 3 px, pose landmarks
   4 to 5 px), the racket's sizes and swing weight, the gyro's noise, bias and scale are ASSUMED.
2. **The simulator and the estimator share one model** (R = F W(w) G, rigid racket, the same impact model).
   The checks show the estimator inverts its own model, not that the model is right, and its error bars are
   honest only in some cases: with the watch they hold (R3b, sd of z 1.13), but the camera alone (sd of z 1.71),
   two cameras (R6, 1.82) and the grip (R5b, 7.38 degrees off while stating 2.5) are over-confident. A flexing
   racket, a strap that slips mid-block, a grip that changes between hits are not modelled.
3. **The tape advice rests on the 3 px assumption** for a bare frame; break-even is about 2 px. The label page's
   repeated frames measure it, as a lower bound (they see only the random part of a click). It also rests on the ASSUMED blur shares (0.15 tape, 0.29 bare), a fixed 10% miss
   rate and 3 tape points against 6 bare-frame points (section 2). Tape stays off counted hits whatever it buys:
   the counted wall-point finder was only checked on footage without tape.
4. **k is ASSUMED** (0.4 to 0.8). If it is 30% off, the ball-implied face_open carries a shared 2.3 to 3.4 degree
   bias (R7b) that no per-session calibration on the ball itself can remove.
5. **R3, R5b and R6 fail** (see section 4); R2, R2b and R4b pass only on this seed; the session solves behind R3
   and R5 did not converge.
6. **The incoming ball** is a default fed-ball velocity with an ASSUMED 1.5 m/s spread per axis.
7. **Camera:** focal length ASSUMED 1400 px until the sidecar's field of view is wired in; no lens distortion and
   no rolling shutter; the second camera's points are rays, not a triangulation.
8. **Not built:** A3 (markerless analysis by synthesis, a stretch goal); the bridge that writes
   `inputs/<session>.jsonl` from the measuring step's watch file and clock fit (services/sync); V2 and the
   Saturday-to-Sunday test as commands.
9. **The label page** is tested only on made-up frames (no video in this container). The crop is centred on the
   racket wrist at contact, so 20 frames earlier the racket may leave it ("can't see it" covers that). Frames are
   read by seeking with OpenCV, which can land a frame off on some .mov files; not checked here.
10. **The tape detector** is tested on rendered pure-green squares on a plain dark background; real court light,
    the phone's video codec, a duller real tape colour, the ball, shirts and the red tin are untested. The colour
    learned from clicks (or `--colour`) is tested only on made-up frames.

## 8. Later ground truth

- Contact point: chalk on the strings or impact tape on the face, photographed after each hit, gives (u, v) to a
  few millimetres and checks bar R8's camera method directly.
- Face angle: a racket-mounted sensor in January gives the face orientation through the swing and checks the
  hand-over (R3) and the ball calibration (R7) on real hits.
