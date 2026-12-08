# gradphys: how much each joint moves the wall point, through impact and flight

Report only. Nothing in Ghost's coach, trial runner, measuring code, physics, model or web code imports this
package, and it never changes the coach's fix. Every number below was printed by `python -m gradphys.validate`.
Numbers from made-up swings are MOCK. Numbers worked out from the committed real swings are PREDICTED (the
repo's physics evaluated at a state that is partly measured from a pose model and partly ASSUMED). Inputs nobody
measured are marked ASSUMED. No court session exists yet, so the agreement with the learned model has not run.

## 1. What it is

A second, independent answer to the coach's question "what happens to the ball if the player changes X". It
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
  drop an imaginary part. Tests check each copy equals the repo function on real input to 1e-12 or better (the
  flight agrees to 0.0 m on the launches tested).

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
each face angle, all independent. Monte Carlo checks it: the swing is redrawn 2,000 times from the same
covariance and flown. A swing whose two sds differ by more than 25% is flagged.

### Real swings (`gradphys/real.py`)

mechanics.chain.chain_input reads the swing file and finds contact. The six chain joints (both hips, both
shoulders, the racket elbow and wrist) are smoothed by mechanics' local fit on a 2 ms grid. Six hinge angles are
solved exactly (the pelvis and trunk turns, the shoulder's swing, raise and twist, the elbow), and the file's own
bones are used, so forward kinematics puts the shoulder, elbow and wrist back where the file has them (R2). Each
hinge's rate is the angle's rate along the fitted velocities, its peak is timed on the grid, its width is ASSUMED
(the nominal swing's) and its height is set so that the bell gives the measured rate at contact exactly. The
forearm's roll, both wrist angles, the racket and the face are ASSUMED from the nominal swing. The body is turned
to face the front wall and the face is set so the ball leaves along the hit's MEASURED launch when a session has
one, else along an ASSUMED straight drive (8 deg up, straight, from physics.ball's drive spot). A left-hander's
swing is mirrored and worked out as a right-hander's (G5 shows that is exact).

### Agreement with the learned model

For the coach's candidate fixes that move one hinge, physics' change is the Jacobian times the change: elbow_deg
moves the elbow angle, shoulder_turn_deg turns the trunk further the way it turns at contact (hips held), and
forearm_roll_deg moves face.open by -0.3 deg per deg (the repo's ASSUMED face model, physics/wrist_face.py with
coach/rules_fix.py ROLL_CLOSES). The size is an ASSUMED 5 deg. The learned model's change is its prediction after
minus before for the same hit: the stored model when the player has one, else the repo's GP fitted on the
session's clean drives (FITTED from MEASURED hits). Sign agreement ("N of M") and the ratio physics / learned are
printed. Neither is called right.

## 3. The checks

PLACEHOLDER_CHECKS

## 4. The pre-registered court test (report only)

PLACEHOLDER_COURT

## 5. Limits and assumptions, most serious first

PLACEHOLDER_LIMITS
