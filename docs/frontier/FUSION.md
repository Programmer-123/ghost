# Fusion: one estimate of a swing, with error bars

Frontier build 1. Code: `services/fusion/`. Owner: aryan.

**REPORT ONLY.** Nothing here is read by the coach, the trial runner, the hit table or
`docs/showcase/results.json`. Every result on this page was printed by `python -m fusion.validate` (section 6:
`python -m fusion.check_speed60`) and carries its label: **MOCK** for simulated swings; for real recordings,
**MEASURED** on a number read off the recorded joints alone and **PREDICTED** on a number read off the fused
estimate (the estimator's output for a real swing).
A line that carries no number about a swing (a check that did not run, a run time) has no label. Settings (a 2 mm
bone tolerance, say) are design choices, not results, and carry no label.

## 1. What it is

`fuse()` takes one swing (the pose model's 33 landmarks in every frame and, when there is one, the watch's
gyro) and finds the single most probable motion of 12 body joints through it, given that bones do not change
length and that joints move smoothly. It returns joint paths whose bones are exactly constant, and a standard
deviation with every number read off them at contact: elbow angle, shoulder turn past the hips, wrist speed,
wrist height, forearm direction and how fast the forearm turns. Any other sensor can be added as one small
class without touching the solver.

Where it sits in Ghost's loop: beside it, for now.

```
phone clip -> pose joints -> swing file --+--> metrics -> coach            the loop today, unchanged
                                          |
watch gyro -> clock fit ------------------+--> fusion.fuse() -> joints with fixed bones,
                                                                numbers with a standard deviation   (report only)
```

It reads what the metrics read (a swing file, and the watch window of the same hit) and writes nothing unless
asked. If the court test in section 4 holds up, the place it would take is between the swing file and the
metrics: a cleaner skeleton for the ghost to stand beside (`FusionResult.to_swing_json()` writes a swing file
the web stage can draw), and an error bar the coach could quote next to each number.

```python
from fusion.core import fuse
from fusion.io import load_swing_json

s = load_swing_json("data/samples/swing_sample.json")
result = fuse(s.times, s.joints, s.visibility, watch=None, hand=s.hand or "R", label=s.label)
result.read_off(s.t_contact)["elbow_angle_deg"]        # (value, standard deviation, "deg")
```

`label` is the inputs' label. The result is an estimate, so for recorded inputs `result.label` is PREDICTED and
`result.inputs_label` keeps MEASURED; the diagnostics and the swing file `to_swing_json()` writes carry both.

## 2. How it works

### The unknowns

For each of about 110 frames and each of 12 joints (shoulders, elbows, wrists, hips, knees, ankles): a position
p and a velocity v, 3 numbers each. Shared by the whole swing: 12 bone lengths L. With a watch: the racket
forearm's rotation R_k in every frame, the fixed rotation R_m from the watch's axes to the forearm's, and the
gyro's bias b. About 8,000 numbers in all. The other 21 landmarks (face, hands, feet) are not solved: they
ride along rigidly with the segment they sit on.

### What is known: factors

Each piece of knowledge is a factor: a residual r that should be near zero, and a noise size. `fuse()` finds
the motion x that makes all of them as small as they can be together,

```
cost(x) = sum over factors of  rho(|W r(x)|),        W^T W = (the factor's noise covariance)^-1
```

where rho is half a square, or Huber's loss where a factor says so. Minimising it is the same as finding the
most probable motion.

| Factor | Residual r | Noise |
|---|---|---|
| Camera | `p - z`, z the pose model's joint | sd_plane across the image and sd_depth along the camera's depth axis, each times `1 + 2 (1 - visibility)`. Huber's loss beyond 2.5 standard deviations. A missing joint has no factor. |
| Bones | `abs(p_a - p_b) - L` | 2 mm. Each L has a weak prior, 5 cm around the median raw length. |
| Hip centre | `(p_left_hip + p_right_hip) / 2` | 1 mm: a swing file is hip-centred. |
| Smooth motion | `[p2 - p1 - dt v1 ; v2 - v1]` between neighbouring frames | covariance `q [[dt^3/3, dt^2/2], [dt^2/2, dt]]`: white noise on acceleration, strength q |
| Forearm axis | `R_k e1 - unit(p_wrist - p_elbow)` | 1 degree |
| Gyro | `Log(dR_k^T  R_m^T R_k^T R_k+1 R_m)` | the gyro's 2 deg/s noise, plus what 100 samples a second and the clock fit's uncertainty cannot say |
| Priors | R_m against the nominal mounting; b | 30 degrees; 1 deg/s |

`dR_k` is the gyro, less its bias, summed over the gap between frames k and k+1. A gap that holds a gyro sample
at 98% of the sensor's range or beyond gets no gyro factor, and its length is added to `saturated_s` in the
diagnostics.

A pose model's depth error is often not fresh in every frame. So the camera factor can also carry a slowly
wandering error b for each joint: `z_depth = p_depth + b + noise`, `b_next = phi b + w`, `phi = exp(-dt / tau)`.
It is tried on every swing and kept only when the swing's own data ask for it (next paragraph).

### The noise sizes come from the swing itself

sd_plane, sd_depth and three values of q (arm, trunk, legs) are not typed in. For one joint along one axis the
model (white noise on acceleration, seen through white noise) gives the probability of the data in closed
form. With `r = q / sd^2`,

```
-2 log p(data | sd, q) = (N - 2) log sd^2 + log|M(r)| + 2 (K - 1) log r + D(r) / sd^2 + constant
```

where M(r) is the chain's banded information matrix for unit noise and D(r) its smallest sum of squares. The
five numbers that make the data most probable are used, fitted on the stretch a swing file keeps at the full
frame rate, where the swing happens. The wandering depth error has two numbers more (its size and its
correlation time); it is kept when it lowers `-2 log p` by more than `2 log N`, the Bayes information
criterion's price for two numbers. The tests check both likelihoods against the textbook covariances.

### Solving it

Gauss-Newton: solve `H step = -gradient`, move, repeat. The first step uses weights that can only overestimate
the curvature; later steps use the cost's true second derivative, so it converges in a few. Rotations move on
their own manifold, `R <- R Exp(step)`. H is banded, because a frame only touches its neighbours, with a small
dense border for the shared unknowns, and is factorised by a banded Cholesky. After the last step every pose
is moved exactly onto the bone lengths.

### Error bars

At the answer, H is the inverse covariance of the estimate (the Laplace approximation). A number read off the
estimate, `f(x)`, gets

```
var f = G^T H^-1 G,        G = df/dx by central differences (the delta method)
```

solving for the few columns of `H^-1` that f touches, never the whole inverse. Between two frames, what the
motion prior leaves unknown inside the gap is added.

### A new sensor is one more class

A `FactorSource` says which unknowns of its own it needs (`blocks`) and gives its `factors`. The solver never
learns what kind of sensor it is. `fuse(..., sources=[...])` takes any number of them. Two ship now, tested in
simulation only: `Points3D` (joint positions with a covariance, on their own time stamps: a second camera, a
depth sensor) and `Range` (the distance from a known point to a joint). Check F13 adds a third without touching
`core.py`, and the tests add a fourth that brings an unknown of its own.

## 3. The checks

```
cd services
python -m fusion.validate --synthetic                 the pass bars F1 to F13, on 200 simulated swings
python -m fusion.validate --real PATH [PATH ...]      checks R1, R3, R4 on swing files
python -m fusion.validate --real --pro 20             the same on 20 windows of the professional pose files
python -m fusion.check_speed60 <session folder>       hand speed at 60 fps against the full-rate fit (section 6)
python -m pytest -q fusion/tests                      fast versions of every bar
```

One line per check: id, PASS / FAIL / REPORT (a REPORT line has no bar), value, bar, plain words, label. The
exit code is 1 when any line FAILs, and 3 when `--real --session` asked for the court test and it gave no verdict
(section 4). `--json PATH` or `--out [DIR]` also writes the table.

The fast tests ran 124 passing and 3 marked as strict expected failures, in 25.16 s on one thread (7 of the 124,
4 to 6 s, are section 6's `fusion/tests/test_check_speed60.py`; without them, 117 in 19.25 s). The three
are F4 lines that fail on the tests' 15 swings as they do in validate: the wrist speed's spread of z (F4.3,
F4c.3), the shoulder turn's mean of z (F4.6, F4c.6) and the wrist speed's mean of z, camera alone (F4c.4).
They are kept visible, not skipped, and the suite goes red if one starts passing unnoticed. F5.3 fails only in
validate and has no fast twin. The tests fuse 15 swings with and without the gyro; the dearer variants behind
F5, F8 and F12 (Markov noise, outliers, 3D points) run on 5 of them only, to keep the tests under 25 s.

### 3.1 Simulated swings (MOCK)

200 swings from `fusion/synth.py`: a 12-joint body with fixed bones plays a forehand-like swing; pose noise
1.5 cm across the image and 6 cm in depth, 3% of joints missing, 2% thrown 30 cm off; a gyro at 100 samples a
second that clips at 2000 deg/s, mounted within 25 degrees of nominal, with a clock up to 3 ms off. z is
(estimate - truth) / stated standard deviation: its spread should be 1 and its mean 0.

```
fusion.validate --synthetic: report only; inputs MOCK
F1a   PASS         0.1476  bar: <= 0.6                 racket-arm position error, fused / raw, camera and gyro (200 swings)  [MOCK]
F1b   PASS         0.1516  bar: <= 0.5                 the same along the depth axis alone  [MOCK]
F1c   REPORT      0.01125  bar: none                   racket-arm position error, fused, camera and gyro (m)  [MOCK]
F1d   REPORT      0.07624  bar: none                   racket-arm position error, raw (m)  [MOCK]
F2    PASS          0.182  bar: <= 0.75                racket-arm position error, fused / raw, camera alone  [MOCK]
F3a   PASS         0.5193  bar: <= 0.7                 forearm direction error at contact, with gyro / camera alone  [MOCK]
F3b   REPORT        1.963  bar: none                   forearm direction error at contact, with gyro (deg, root mean square)  [MOCK]
F3c   REPORT         3.78  bar: none                   forearm direction error at contact, camera alone (deg, root mean square)  [MOCK]
F4.1  PASS         0.9145  bar: 0.85 to 1.2            white noise, camera and gyro: elbow angle at contact, sd of z  [MOCK]
F4.2  PASS         0.1382  bar: <= 0.2                 white noise, camera and gyro: elbow angle at contact, |mean of z|  [MOCK]
F4.3  FAIL         0.5554  bar: 0.85 to 1.2            white noise, camera and gyro: wrist speed at contact, sd of z  [MOCK]
F4.4  PASS         0.1384  bar: <= 0.2                 white noise, camera and gyro: wrist speed at contact, |mean of z|  [MOCK]
F4.5  PASS          1.001  bar: 0.85 to 1.2            white noise, camera and gyro: shoulder-past-hip turn at contact, sd of z  [MOCK]
F4.6  FAIL         0.4784  bar: <= 0.2                 white noise, camera and gyro: shoulder-past-hip turn at contact, |mean of z|  [MOCK]
F4c.1 PASS         0.9514  bar: 0.85 to 1.2            white noise, camera alone: elbow angle at contact, sd of z  [MOCK]
F4c.2 PASS         0.1147  bar: <= 0.2                 white noise, camera alone: elbow angle at contact, |mean of z|  [MOCK]
F4c.3 FAIL         0.6354  bar: 0.85 to 1.2            white noise, camera alone: wrist speed at contact, sd of z  [MOCK]
F4c.4 FAIL         0.2052  bar: <= 0.2                 white noise, camera alone: wrist speed at contact, |mean of z|  [MOCK]
F4c.5 PASS         0.9894  bar: 0.85 to 1.2            white noise, camera alone: shoulder-past-hip turn at contact, sd of z  [MOCK]
F4c.6 FAIL         0.5201  bar: <= 0.2                 white noise, camera alone: shoulder-past-hip turn at contact, |mean of z|  [MOCK]
F4r.1 REPORT       0.8839  bar: none                   white noise, camera and gyro: wrist_height_m, sd of z  [MOCK]
F4r.2 REPORT       0.3998  bar: none                   white noise, camera and gyro: wrist_height_m, |mean of z|  [MOCK]
F4r.3 REPORT       0.3903  bar: none                   white noise, camera and gyro: forearm_cross_rate_dps, sd of z  [MOCK]
F4r.4 REPORT      0.07085  bar: none                   white noise, camera and gyro: forearm_cross_rate_dps, |mean of z|  [MOCK]
F4r.5 REPORT       0.7799  bar: none                   white noise, camera and gyro: forearm_roll_rate_dps, sd of z  [MOCK]
F4r.6 REPORT       0.2416  bar: none                   white noise, camera and gyro: forearm_roll_rate_dps, |mean of z|  [MOCK]
F5p.1 REPORT        2.519  bar: none                   Markov depth noise, white-noise model: elbow angle at contact, sd of z  [MOCK]
F5p.2 REPORT       0.2727  bar: none                   Markov depth noise, white-noise model: elbow angle at contact, |mean of z|  [MOCK]
F5p.3 REPORT        1.195  bar: none                   Markov depth noise, white-noise model: wrist speed at contact, sd of z  [MOCK]
F5p.4 REPORT       0.1384  bar: none                   Markov depth noise, white-noise model: wrist speed at contact, |mean of z|  [MOCK]
F5p.5 REPORT        3.384  bar: none                   Markov depth noise, white-noise model: shoulder-past-hip turn at contact, sd of z  [MOCK]
F5p.6 REPORT       0.2068  bar: none                   Markov depth noise, white-noise model: shoulder-past-hip turn at contact, |mean of z|  [MOCK]
F5.1  PASS          0.941  bar: 0.8 to 1.3             Markov depth noise, depth-bias model (the default): elbow angle at contact, sd of z  [MOCK]
F5.2  REPORT       0.3579  bar: none                   Markov depth noise, depth-bias model (the default): elbow angle at contact, |mean of z|  [MOCK]
F5.3  FAIL         0.7698  bar: 0.8 to 1.3             Markov depth noise, depth-bias model (the default): wrist speed at contact, sd of z  [MOCK]
F5.4  REPORT       0.2067  bar: none                   Markov depth noise, depth-bias model (the default): wrist speed at contact, |mean of z|  [MOCK]
F5.5  PASS          1.063  bar: 0.8 to 1.3             Markov depth noise, depth-bias model (the default): shoulder-past-hip turn at contact, sd of z  [MOCK]
F5.6  REPORT       0.4241  bar: none                   Markov depth noise, depth-bias model (the default): shoulder-past-hip turn at contact, |mean of z|  [MOCK]
F5k   REPORT            1  bar: none                   Markov depth noise: share of swings where the depth-bias model was kept  [MOCK]
F5w   REPORT            0  bar: none                   white noise: share of swings where the depth-bias model was kept  [MOCK]
F6a   PASS      1.665e-16  bar: <= 1e-06               worst gap between an output bone and its length, any frame (m)  [MOCK]
F6b   PASS       0.002148  bar: <= 0.01                bone lengths against the truth, median absolute error (m)  [MOCK]
F7a   PASS          5.457  bar: <= 6                   mounting rotation error, median over the 147 swings that do not clip (deg)  [MOCK]
F7b   REPORT        1.829  bar: none                   its part the data can see: the forearm's axis in watch axes (deg, median)  [MOCK]
F7c   REPORT        4.453  bar: none                   its part no factor sees: the turn about the forearm's own axis (deg, median)  [MOCK]
F7d   REPORT        4.593  bar: none                   the same turn for a perfect estimator with the same prior (deg, median)  [MOCK]
F8    PASS          1.057  bar: <= 1.15                racket-arm error with 5% outliers / with none, camera and gyro  [MOCK]
F9a   PASS         0.8467  bar: <= 1.05                the 53 swings that clip the gyro: arm error with gyro / camera alone  [MOCK]
F9b   PASS        0.02083  bar: > 0                    the smallest saturated_s reported on a swing that clips (s)  [MOCK]
F10a  PASS          0.158  bar: <= 3                   one swing with gyro, median wall-clock seconds on one thread  [MOCK]
F10b  REPORT       0.1564  bar: none                   one swing with gyro, median processor seconds  [MOCK]
F10c  REPORT         7.25  bar: none                   solver iterations with gyro, mean  [MOCK]
F10d  REPORT       0.9993  bar: none                   share of all solves that converged  [MOCK]
F12   PASS         0.3755  bar: <= 0.5                 arm depth error with 3D points added / camera alone  [MOCK]
R2m.a REPORT            1  bar: none                   check R2 rehearsed on 200 simulated swings: share where the camera-only fused forearm agrees with the held-out gyro better than the raw joints  [MOCK]
R2m.b REPORT        138.7  bar: none                   the same: fused against gyro, root mean square (deg/s), median swing  [MOCK]
R2m.c REPORT         2875  bar: none                   the same: raw joints against gyro, root mean square (deg/s), median swing  [MOCK]
F11   PASS        0.01028  bar: <= 0.1                 a rigid forearm turning at a constant 600 deg/s: worst orientation error (deg)  [MOCK]
F13   PASS             16  bar: < 40, and it works     a toy source added through fuse(sources=...) without touching core.py: its lines of code  [MOCK]
M1.1  REPORT        0.878  bar: none                   truth drawn from the model itself (60 draws): elbow angle, sd of z  [MOCK]
M1.2  REPORT      0.06245  bar: none                   truth drawn from the model itself: elbow angle, |mean of z|  [MOCK]
M1.3  REPORT        1.031  bar: none                   truth drawn from the model itself (60 draws): wrist speed, sd of z  [MOCK]
M1.4  REPORT      0.05949  bar: none                   truth drawn from the model itself: wrist speed, |mean of z|  [MOCK]
S1.1  REPORT        0.506  bar: none                   camera alone, 60 swings: elbow angle, mean error at contact (deg)  [MOCK]
S1.2  REPORT       0.8495  bar: none                   the same swings with no noise and the same scales: elbow angle, mean error (deg): the smoother's own bias  [MOCK]
S1.3  REPORT       0.8685  bar: none                   elbow angle: sd of z once each swing's own bias is taken off  [MOCK]
S1.4  REPORT       0.1264  bar: none                   elbow angle: |mean of z| once it is taken off  [MOCK]
S1.5  REPORT       0.1941  bar: none                   camera alone, 60 swings: wrist speed, mean error at contact (m/s)  [MOCK]
S1.6  REPORT       0.1867  bar: none                   the same swings with no noise and the same scales: wrist speed, mean error (m/s): the smoother's own bias  [MOCK]
S1.7  REPORT       0.4759  bar: none                   wrist speed: sd of z once each swing's own bias is taken off  [MOCK]
S1.8  REPORT     0.003827  bar: none                   wrist speed: |mean of z| once it is taken off  [MOCK]
S1.9  REPORT       -1.021  bar: none                   camera alone, 60 swings: shoulder-past-hip turn, mean error at contact (deg)  [MOCK]
S1.10 REPORT      -0.6953  bar: none                   the same swings with no noise and the same scales: shoulder-past-hip turn, mean error (deg): the smoother's own bias  [MOCK]
S1.11 REPORT       0.9644  bar: none                   shoulder-past-hip turn: sd of z once each swing's own bias is taken off  [MOCK]
S1.12 REPORT       0.1166  bar: none                   shoulder-past-hip turn: |mean of z| once it is taken off  [MOCK]
75 lines, 23 PASS, 6 FAIL (F4.3, F4.6, F4c.3, F4c.4, F4c.6, F5.3), 308 s
```

75 lines: 23 PASS, 6 FAIL, the rest REPORT. The run took 308 s on one thread (exit code 1, because lines
FAIL). The command is seeded: run again, it prints the same values, all but the timing lines F10a and F10b.

That count is one draw of 200 swings. The independent review ran the next 200 (`--first-seed 200`, seeds 200
to 399; not re-run for this page) and got 22 PASS and 7 FAIL: F4c.2, the elbow angle's mean of z with the
camera alone, went from 0.1147 here to 0.2101 there, against a bar of 0.2. A mean of z over 200 swings carries
a sampling error of about 0.07 (1 / sqrt(200) when the spread is 1), so the |mean of z| lines near 0.2 can land
either side of the bar by chance.

### 3.2 What passed, what failed, and why

**Passed, against the registered bars.** Raw racket-arm joints are 7.6 cm off (F1d); fused with the gyro they
are 1.1 cm off (F1c), a ratio of 0.1476 against a bar of 0.60 (F1a), and 0.1516 against 0.50 along depth
(F1b). With the camera alone the ratio is 0.182 against 0.75 (F2). The gyro takes the forearm direction error
at contact from 3.78 degrees to 1.963 degrees, a ratio of 0.5193 against 0.70 (F3). Bones are exact (F6a) and
their lengths are right to 2.1 mm (F6b, bar 1 cm). 5% outliers cost 5.7% (F8, bar 15%). On the 53 swings that
clip the gyro, fusing with it is still better than without (F9a 0.8467, bar 1.05) and every one reports its
saturated time (F9b). One swing takes 0.158 s (F10a, bar 3 s). F11, F12 and F13 pass.

**Two passes are narrow** (within 10% of the bar): F4.1, the elbow angle's spread of z with the gyro, 0.9145
against a floor of 0.85, and F7a, the mounting, 5.457 degrees against 6 (limit 4 says why F7a is weak
evidence). F4c.4 fails narrowly the other way: 0.2052 against 0.2. On the review's second 200 seeds the line
that flipped was F4c.2 (above).

**The default noise model was chosen by bar F5, as the brief asked.** Under Markov depth noise the white-noise
model's error bars are 2.5 to 3.4 times too narrow (F5p.1 2.519, F5p.5 3.384). With the wandering depth error
they are 0.941 and 1.063 (F5.1, F5.5). So the default is: try the wandering error on every swing and keep it
when the data prefer it. It was kept in every swing with Markov noise (F5k) and in none with white noise
(F5w).

**Failed: six lines, all in the calibration bars F4 and F5.**

| Line | What | Measured | Bar |
|---|---|---|---|
| F4.3, F4c.3 | wrist speed, spread of z, with the gyro and without | 0.5554, 0.6354 | 0.85 to 1.2 |
| F5.3 | wrist speed, spread of z, Markov noise | 0.7698 | 0.8 to 1.3 |
| F4.6, F4c.6 | shoulder-past-hip turn, mean of z, with the gyro and without | 0.4784, 0.5201 | at most 0.2 |
| F4c.4 | wrist speed, mean of z, camera alone | 0.2052 | at most 0.2 |

A spread below 1 means the stated standard deviation is too wide, not too narrow: the wrist-speed error bar is
about 1.8 times wider than the errors it covers. Nothing was tuned to move these lines. Three sets of REPORT
lines say where they come from:

1. **The arithmetic is right.** When the truth is drawn from the motion prior itself, with the true noise
   scales given to the estimator (M1; the bones are switched off there), the same code gives a spread of 1.031
   for the wrist speed and 0.878 for the elbow angle (60 draws, so each is known to about 0.09), with means of
   0.059 and 0.062. It shows the error-bar arithmetic is right when the model is right, not that the scales
   fitted from a swing are right.
2. **The mean error is the smoother's own.** Fuse the same swings with no noise at all, using the scales each
   noisy swing was given (S1): the wrist speed is still 0.1867 m/s high (0.1941 with noise), the shoulder turn
   0.6953 degrees low (1.021 with noise), the elbow 0.8495 degrees high. Take each swing's own bias off and
   the mean of z is 0.0038, 0.1166 and 0.1264: all inside the bar. The cause is one q for the whole swing: the
   prior treats every moment alike, the middle of a swing is its fastest part, and the estimate rounds the
   peak off a little.
3. **The wrist-speed error bar is too wide even then** (S1.7: 0.4759). White noise on acceleration lets the
   velocity wander at every frequency. A swing's acceleration is smooth, so less is left unknown than the
   model thinks.

For use: read the wrist-speed standard deviation as an upper bound, and expect the shoulder turn at contact to
read about 1 degree low. The fix is a prior that fits a swing (section 5), which the brief did not ask for and
this build does not have.

### 3.3 Real swings (inputs MEASURED, fused numbers PREDICTED, report only)

No truth exists for these, so the checks are about consistency: R1 bone lengths, R3 the wrist path's jerk
(mean squared third difference), R4 the standard deviations stated at contact, R5 what noise was found. R2
needs a watch and did not run.

The three swing files in the repo, run from `services/` with

```
python -m fusion.validate --real ../public/swings/swing_fh_over_rotation.json \
    ../public/swings/swing_2116_bh_stereo.json ../data/samples/swing_sample.json
```

```
fusion.validate --real: report only; inputs MEASURED; lines that read the fused estimate are PREDICTED
R1a   REPORT    0.0001671  bar: none                   raw bone lengths: wobble across frames, sd / mean, median bone, median of 3 swings  [MEASURED]
R1b   PASS      5.071e-16  bar: <= 1e-06               fused bone lengths: the same wobble, worst bone of any swing  [PREDICTED]
R3a   REPORT    0.0004052  bar: none                   wrist path, raw: mean squared third difference (m^2), median of swings  [MEASURED]
R3b   REPORT    6.446e-05  bar: none                   wrist path, fused: the same  [PREDICTED]
R3c   REPORT       0.2051  bar: none                   wrist path: fused / raw, median of swings  [PREDICTED]
R4a   REPORT        1.351  bar: none                   stated sd of the elbow angle at contact (deg), median of swings  [PREDICTED]
R4b   REPORT       0.3819  bar: none                   stated sd of the wrist speed at contact (m/s), median of swings  [PREDICTED]
R4.1  REPORT    see words  bar: none                   swing_fh_over_rotation.json: elbow 141.7 +- 1.4 deg, wrist 8.07 +- 0.49 m/s (95 frames, hand R)  [PREDICTED]
R4.2  REPORT    see words  bar: none                   swing_2116_bh_stereo.json: elbow 146.4 +- 1.4 deg, wrist 8.61 +- 0.38 m/s (132 frames, hand R)  [PREDICTED]
R4.3  REPORT    see words  bar: none                   swing_sample.json: elbow 147.7 +- 0.8 deg, wrist 8.70 +- 0.29 m/s (132 frames, hand R assumed)  [PREDICTED]
R2    REPORT      not run  bar: none                   held-out gyro: no swing here has a watch window, so this check did not run
R5a   REPORT        0.002  bar: none                   noise found across the image (m), median of swings  [PREDICTED]
R5b   REPORT        0.002  bar: none                   white noise found along the depth axis (m), median of swings  [PREDICTED]
R5c   REPORT       0.3333  bar: none                   share of swings where the wandering depth error was kept  [PREDICTED]
R5d   REPORT            1  bar: none                   share of swings whose solve converged  [PREDICTED]
R5e   REPORT       0.2135  bar: none                   seconds for one swing, median
16 lines, 1 PASS, 0 FAIL, 1 s
```

How to read it: these three files came already smoothed and with bones nearly fixed (their raw bone lengths
wobble by 0.017%, R1a). There is almost no noise left in them to find, so the fitted noise sits on its 2 mm
floor (R5a) and the standard deviations in R4 rest on that floor. They are not evidence of accuracy.

20 swing windows cut from the professional pose files (`data/processed/pro_shape`; one window per clip, 0.6 s
before the swing's peak to 0.4 s after; raw pose-model output at broadcast frame rates), run with
`python -m fusion.validate --real --pro 20 --pro-dir <the pro_shape folder>` (in the build container the folder
is outside the repo, so `--pro-dir` names it). The 20 per-window lines R4.1 to R4.20 are left out here:

```
fusion.validate --real: report only; inputs MEASURED; lines that read the fused estimate are PREDICTED
R1a   REPORT      0.05062  bar: none                   raw bone lengths: wobble across frames, sd / mean, median bone, median of 20 swings  [MEASURED]
R1b   PASS      5.366e-16  bar: <= 1e-06               fused bone lengths: the same wobble, worst bone of any swing  [PREDICTED]
R3a   REPORT      0.03084  bar: none                   wrist path, raw: mean squared third difference (m^2), median of swings  [MEASURED]
R3b   REPORT     0.003286  bar: none                   wrist path, fused: the same  [PREDICTED]
R3c   REPORT      0.08075  bar: none                   wrist path: fused / raw, median of swings  [PREDICTED]
R4a   REPORT        2.831  bar: none                   stated sd of the elbow angle at contact (deg), median of swings  [PREDICTED]
R4b   REPORT       0.4017  bar: none                   stated sd of the wrist speed at contact (m/s), median of swings  [PREDICTED]
R2    REPORT      not run  bar: none                   held-out gyro: no swing here has a watch window, so this check did not run
R5a   REPORT     0.002893  bar: none                   noise found across the image (m), median of swings  [PREDICTED]
R5b   REPORT     0.005583  bar: none                   white noise found along the depth axis (m), median of swings  [PREDICTED]
R5c   REPORT          0.7  bar: none                   share of swings where the wandering depth error was kept  [PREDICTED]
R5d   REPORT            1  bar: none                   share of swings whose solve converged  [PREDICTED]
R5e   REPORT       0.1357  bar: none                   seconds for one swing, median
33 lines, 1 PASS, 0 FAIL, 5 s
```

How to read it: raw bone lengths wobble by 5.062% from frame to frame (R1a) and are exact after fusion (R1b).
The wrist path's jerk falls to 0.08075 of raw (R3c). The stated standard deviations at the swing's peak have
medians of 2.831 degrees for the elbow angle and 0.4017 m/s for the wrist speed (R4a, R4b). The wandering
depth error was kept in 70% of the windows (R5c): on real pose output the depth error is not white. The noise
found (2.9 mm across the image, 5.6 mm of white noise in depth) is frame-to-frame scatter only; see limit 1.

## 4. The court test, registered before any court data (check R2)

**Claim.** Fusing the camera's joints with bones and smooth motion, without the gyro, recovers how the
forearm turns better than the raw joints do.

**Referee.** The watch's gyro. It measured the forearm's turning directly, and the fit never saw it.

**Metric, for each hit.** Over the frames of the full-rate stretch that the gyro covers without clipping, the
root-mean-square difference in deg/s between the gyro's turn rate across the forearm's long axis and

- (a) the same rate from the fused joints and velocities (fused with the camera alone);
- (b) the same rate from the raw joints, by central differences.

The hit counts for fusion when (a) is smaller than (b).

**Bar.** Fusion wins in at least 80% of hits, on at least 10 hits.

**Data.** The first court session with a watch: every hit that has a swing file and a watch window. The only
hits left out are the ones the code leaves out by itself: no usable watch window, or fewer than 5 frames to
compare. The command names each hit it left out and why. With 10 to 19 hits the verdict stands and the line
says it is a first look; with fewer than 10, R2a gives the share as REPORT, with no verdict, and the command
exits 3. Line R2f gives the range the share is known to, which is wide for a small session: a handful of hits
can pass or fail by luck.

**Amendment (4 Dec 2026, before any court data).** The first registration gave a verdict on any number of
hits. After review, the 10-hit minimum above was added, so that one or two lucky hits cannot pass or fail the
bar. Nothing else changed: the metric, the 80% bar and the hits it counts are as first registered.

**What would falsify it.** A share below 80%. The claimed gain for the forearm would then not be real on
court, whatever the simulation says.

**Command.**

```
cd services
python -m fusion.validate --real --session <SESSION> --json ../data/processed/frontier/fusion/r2_<SESSION>.json
```

It prints R2a (the share, PASS or FAIL against 0.8 on at least 10 hits, and "N of M hits had a usable watch
window"), R2b to R2e (both root-mean-square differences and both correlations, median hit) and R2f (the range
the share is known to on that many hits). Report only: the result goes on this page and changes nothing else.

**What it does today.** No session with a watch exists yet, so the court test has never run. The command's
answers when it cannot give a verdict:

- a session with no hit table: it stops with exit code 2 and says so;
- a session whose hits give R2 no result: it prints `R2 NOT RUN: 0 of M hits had a usable watch window`, a
  line for each hit with the reason (for example, a watch worn with its crown on the left), and exits 3;
- fewer than 10 hits with a result: it prints `R2 NO VERDICT`, the share as REPORT, and exits 3;
- swing files alone, no session: R2 prints `not run`, and the exit code follows the other lines.

It never prints PASS on nothing. The tests run each case on a made-up session written into a temporary folder.

**Rehearsal (MOCK).** On the 200 simulated swings fusion wins every time (R2m.a = 1): 138.7 deg/s against
2875 deg/s (R2m.b, R2m.c). This is a rehearsal of the code, not a forecast. Simulated raw joints get 6 cm of
fresh depth noise in every frame, which wrecks their differences. A real pose model smooths its own output,
so the raw joints will do far better on court and the bar will be much harder to meet there. The same code
path has also been run through files, on a made-up session, in the tests.

**Two things the test leans on.** The watch reader (limit 5), and the nominal mounting: if the watch's long
axis is off the forearm's by some angle, part of the roll rate leaks into the rate across the axis. That adds
the same error to (a) and (b). If the reader needs a fix when it meets its first real session, fix it by
checking that windows load and the clocks line up, not by watching R2a, and then run the test once.

## 5. Limits and assumptions, most serious first

1. **On real swings the standard deviations are a floor, not the truth.** They cover the noise a swing shows
   from frame to frame. A pose model that puts a wrist 5 cm too deep for half a second does not look like
   noise; it looks like motion, and nothing in one camera's joints can tell the two apart. The wandering depth
   error only catches drifts that come and go inside the quarter second the fit looks at. R2 is the first
   check against anything independent.
2. **Bar F4 fails in part, even in simulation** (section 3.2): wrist-speed error bars about 1.8 times too
   wide, and the shoulder turn about 1 degree low at contact. One stationary prior cannot both follow the
   fastest part of a swing and be honest about how smooth a swing is.
3. **Section 3.1 is simulation.** The simulator's noise is independent from joint to joint, and its swing is
   smooth, with no jolt at impact. Real pose errors are shared between joints and last for many frames, and a
   real impact is a jolt that a smooth-motion prior rounds off. Expect worse on court than the F lines.
4. **The watch's turn about the forearm's own axis cannot be found.** No factor sees it, so it stays where the
   nominal mounting put it. Bar F7 passes at 5.457 degrees only because the simulator mounts the watch within
   25 degrees of nominal in every direction: 4.453 degrees of that error is the unseen turn (F7c), and a
   perfect estimator with the same prior would have 4.593 (F7d). The part the data can see is found to 1.829
   degrees (F7b). No read-off depends on the unseen turn, but `mounting_R` and the forearm's absolute roll
   angle do.
5. **The watch reader is an adapter** (`fusion/io.py`, `load_watch_window`). It was written from the measuring
   code before any court session with a watch existed, and has only read a made-up session. The first real
   session may show a detail it gets wrong. It returns no window, never a guess, for a strapped-on phone or a
   crown on the left.
6. **The error bars are first order.** The delta method on a Laplace approximation is exact for a straight-line
   read-off of a normal estimate. Near a straight arm, or when the shoulder line points along the camera's
   depth axis, the true spread is lopsided and the standard deviation is rough.
7. **One q per joint group for the whole swing**, fitted on the full-rate stretch. A clip with evenly spaced
   frames is fitted over all of its frames.
8. **A swing file that was smoothed upstream gives error bars that mean little** (the three files in 3.3).
9. **A carried landmark goes missing** in a frame where the raw joints of its segment are missing, even though
   the 12 joints themselves are always filled.
10. **`--synthetic` takes 308 s on one thread**, above the 4 minutes asked for: each of the 200 swings is fused
    7 ways. The time grows in step with the number of swings, so `--swings 150` should fit.
11. The optional clock-offset solve (`estimate_offset=True`, off by default) has one light test and no bar.

**Where the build differs from the brief** (each is in the report to the lead with its evidence): the normal
equations are solved by a banded Cholesky with a dense border (`scipy.linalg`), not `scipy.sparse`; the solver
starts from a robust smooth of the raw joints, not the raw joints themselves; a hip-centre factor, a weak
turn prior where the gyro clips, and a gyro noise term for the clock fit's uncertainty were added; the noise
scales are fitted on the full-rate stretch.

**Not built.** A motion prior that fits a swing (white noise on jerk, or a q that changes through the swing).
A factor from the hand landmarks, which could see the watch's turn about the forearm. One solve for a whole
session: bone lengths and the mounting are the same for every hit, and sharing them would tighten both. A
real second sensor: `Points3D` and `Range` are tested in simulation only. Any link to the coach, the hit
table or the web stage.

## 6. Hand speed at 60 fps (`fusion.check_speed60`, a test only)

**REPORT ONLY.** Nothing in measure, the coach, the model or the report reads it. Inputs are **MEASURED**
(swing files, watch), and so are the reference and the plain 60 fps fit (measuring code on them); every fused
speed is **PREDICTED**; simulated swings are **MOCK** throughout.

**Why.** The 20 Dec session is 4K60. A straight line through a 60 fps wrist track is far from the 240 fps hand
speed: `python -m measure.check_speed60` on aryan's 240 fps swings cut to 60 fps (MEASURED, his Mac) gave a
median |rel| of 23.3% (2026-12-03-pilot-test, 128 pairs) and 21.7% (2026-12-04-pilot, 70 pairs), so
measure.build leaves hand speed out below about 81 fps (#155). The question here: does `fuse()` on the same
60 fps frames, with bone lengths, smooth motion and the watch's gyro, come close to the 240 fps number?

**What it compares, for each hit.** The reference v_ref is `measure.check_speed60.hit_speeds`' v_full, measure's
own full-rate fit (contact +-12.5 ms), checked against hits.parquet's hand_speed_mps. The 60 fps cut at phase p is
the full-rate stretch's frames at that phase (every 4th at 240 fps, 2nd at 120): the frames
measure.check_speed60 cuts, about 15 at 60 fps from 150 ms before contact to 100 ms after. Fusion fuses those
frames alone, with the hit's watch window (read by `fusion.io.watch_window_or_reason`, as
`fusion.validate --real --session` reads it) and again with none, and reads `wrist_speed_mps` and its sd at
metadata.t_hit_s. Beside it, the plain 60 fps fit (hit_speeds' v60). rel = (v - v_ref) / v_ref per (hit, phase).

**Same quantity.** Fusion's `wrist_speed_mps` is the racket wrist's speed in the swing file's frame, which
measure/hit_files.py centres on the hips frame by frame, and `fuse()` ties the hip centre to the origin (1 mm);
measure.body's `hand_speed_mps` is the hitting wrist's speed relative to the hips. So it is the same quantity,
read two ways: fusion's at the moment of contact, measure's as a straight line through the frames within 12.5 ms
of it. On noise-free simulated swings the two readings differ by a median 2.14% (90th percentile 4.24%, mean
+0.11%, largest 7.89%; MOCK, 100 swings): almost half of the 5% bar before any noise.

### 6.1 The bars, registered before any run (copied from the registration, never moved)

- **U1, the counted one: real data, aryan's Mac, not run yet.** 2026-12-03-pilot-test and 2026-12-04-pilot, each
  on its own. Fused+watch against v_ref: median |rel| <= 5%, 90th percentile <= 10%, |mean| <= 3%, and the 95%
  interval (+-1.96 sd) holds v_ref in >= 90% of pairs. A session passes only when all four hold; U1 passes only
  when both sessions pass. A session with fewer than 10 hits that have a usable watch window gets NO VERDICT
  (the numbers print as REPORT), the same 10-hit rule as the court test R2. The bars are #152's S3 plus the
  interval; the 10-hit minimum was added at registration.
- **U2, cloud, real, no watch, not counted:** the three committed 120 fps swing files (2 distinct swings), cut to
  60 fps (2 phases), fused camera-only against measure's 120 fps fit. U1's numbers and bars, printed but counted
  for nothing.
- **U3, cloud, MOCK, not counted:** seeds 0 to 99 of `fusion.synth` with the brief's noise, written as swing
  files and run through the same per-hit code with their simulated watch, against (a) the true wrist speed at
  contact and (b) measure's 240 fps fit on the noisy track. **U3b**: the same seeds with less, wandering noise
  (0.5 cm across the image, 2 cm in depth, Markov), same bars, counted for nothing.
- **U4, runtime:** median wall-clock seconds of one 60 fps fuse with the gyro on one thread, over U3's 400.
  Bar: <= 3 s (F10a's).
- **REPORT lines, no bar:** fusion at full rate against v_ref; fusion at 60 fps against itself at full rate; a
  whole-span 60 fps cut (the phase the file's slow frames sit on, over the whole file); the stated sd.

### 6.2 Results

Every number below was printed by the command named with it, from `services/` on one thread
(`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`), in the build container on 15 Dec 2026.

**U3 (MOCK)**, `python -m fusion.check_speed60 --synthetic 100`, 100 swings, 400 pairs (379 for the plain fit,
which needs 3 frames with the wrist seen in its window):

| Against | Way | Median \|rel\| | 90th pct | Mean | 95% interval holds | Verdict |
|---|---|---|---|---|---|---|
| truth | fused+watch | 6.10% | 16.39% | +1.84% | 99.0% | FAIL |
| truth | fused camera-only | 6.50% | 19.29% | +3.31% | 98.5% | FAIL |
| truth | plain 60 fps fit | 15.55% | 48.31% | +7.95% | no interval | FAIL |
| v_ref | fused+watch | 23.69% | 53.11% | +0.09% | 51.0% | FAIL |
| v_ref | fused camera-only | 23.71% | 52.03% | +1.34% | 55.2% | FAIL |
| v_ref | plain 60 fps fit | 24.70% | 66.32% | +5.53% | no interval | FAIL |

REPORT lines (MOCK): fusion at full rate against v_ref, median 23.03% (with the watch) and 23.35% (camera
alone); fusion at 60 fps against itself at full rate, 4.77% (90th percentile 12.03%) and 4.82% (12.35%); the
whole-span cut (median 60 frames) against v_ref, 24.38% and 24.43%. Stated sd at contact, median: 0.753 m/s at
60 fps with the watch, 0.545 at full rate.

**U3b (MOCK)**, `python -m fusion.check_speed60 --synthetic 100 --noise low`, 100 swings, 400 pairs (386):

| Against | Way | Median \|rel\| | 90th pct | Mean | 95% interval holds | Verdict |
|---|---|---|---|---|---|---|
| truth | fused+watch | 3.94% | 9.95% | +1.68% | 99.0% | PASS (narrow: 9.95% against 10%) |
| truth | fused camera-only | 4.46% | 10.73% | +2.12% | 99.0% | FAIL |
| truth | plain 60 fps fit | 6.38% | 18.06% | +3.20% | no interval | FAIL |
| v_ref | fused+watch | 7.05% | 23.92% | -1.11% | 82.8% | FAIL |
| v_ref | fused camera-only | 7.10% | 24.17% | -0.74% | 84.5% | FAIL |
| v_ref | plain 60 fps fit | 7.72% | 26.86% | +0.14% | no interval | FAIL |

REPORT lines (MOCK): fusion at full rate against v_ref, 6.41% and 6.80%; at 60 fps against itself at full rate,
2.85% (90th percentile 7.00%) and 2.99% (7.93%); the whole-span cut against v_ref, 7.40% and 7.88%.

**U2 (real, no watch; fused PREDICTED, the fits MEASURED)**, `python -m fusion.check_speed60 --swing-files
../public/swings/swing_fh_over_rotation.json ../public/swings/swing_2116_bh_stereo.json
../data/samples/swing_sample.json`. The files have no t_hit_s, so contact is their contactFrame's time.
swing_2116_bh_stereo.json has no v_ref (its wrist is seen at visibility 0.32 to 0.39 around contact, and
measure drops joints under 0.5), so the pairs come from swing_fh_over_rotation.json and swing_sample.json: the
2 distinct swings, 4 pairs.

| Way | Median \|rel\| | 90th pct | Mean | 95% interval holds | Verdict (not counted) |
|---|---|---|---|---|---|
| fused camera-only | 4.36% | 5.15% | -1.08% | 100.0% | PASS [PREDICTED] |
| plain 60 fps fit | 5.01% | 11.05% | -6.43% | no interval | FAIL [MEASURED] |

Fusion at full rate against v_ref: median 1.45% (2 pairs) [PREDICTED]. Four pairs from two swings that were
smoothed for display outside 12 frames of contact say only that the command runs on real files and is not
wildly off; they are not evidence either way.

**U4**, from the U3 run: one 60 fps fuse with the gyro, median **0.044 s** (largest 0.198 s, 400 fuses): **PASS**
against 3 s. Camera alone 0.029 s; one full-rate fuse 0.173 s with the gyro, 0.139 s without; all 12 fuses of
one hit together 0.83 s. Run times carry no label.

**U1: not run.** No 240 fps session is in the build container. See 6.4 for the command.

### 6.3 How to read it

1. **Against the truth, fusion at 60 fps is closer than the plain fit**, and the gyro helps a little: with the
   brief's noise a median 6.10% (90th percentile 16.39%) against 15.55% (48.31%), about 2.5 times closer; with
   less noise 3.94% (9.95%) against 6.38% (18.06%), about 1.6 times. That is MOCK: the simulator's swing is
   smooth, with no jolt at impact, and its noise is independent from joint to joint (limit 3).
2. **Against the 240 fps fit, everything fails in simulation, fusion at full rate included** (23.03%, 6.41%).
   The reference is itself a straight line through 6 or 7 noisy frames, and in simulation its own error is the
   larger part of every number in those rows; fusion's 60 fps speed is only 4.77% (2.85%) from its own
   full-rate speed. U1 measures the gap to measure's 240 fps fit, so it carries that fit's own error on aryan's
   frames, plus the 2.14% definition gap. Real pose output is smoother than the simulator's 6 cm white depth
   noise, so the real gap may be nearer U3b's than U3's, but only U1 can say.
3. **The interval is too wide against the truth and too narrow against v_ref.** It holds the truth in 99% of
   pairs (the wrist-speed sd is about 1.8 times too wide, F4.3) and v_ref in 51% to 85%, because it knows
   nothing of the reference's own error. U1's coverage bar compares against v_ref.
4. **More frames did not help.** The whole-span cut (about 60 frames over a second) was no closer to v_ref than
   the 15-frame cut, in either simulation.
5. **No phase stands out**: in each run the four phases' medians are within a few points of each other.

### 6.4 U1 on aryan's Mac

From `services/`, with `~/ghost-env` active, one command per session:

```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m fusion.check_speed60 ../data/processed/sessions/2026-12-03-pilot-test
```
```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m fusion.check_speed60 ../data/processed/sessions/2026-12-04-pilot
```

The counted line is `fused+watch, N pairs from M hits: ...: PASS`, `FAIL` or `NO VERDICT` in the
"against v_ref" block. Add `--per-hit` for every hit's speeds. It exits 0 when it ran, whatever the verdict, and
2 when it cannot read the folder or the path is held out (a `trials` folder anywhere in it, links followed,
is refused before anything is opened). What it reads:

- `data/processed/sessions/<session>/swings/<hit_id>.json` from measure.build: frame times, clipFrame,
  metadata.t_hit_s (a hit with no sound contact is listed under "not read"), full_rate_frames, hand and clip;
- `hits.parquet` beside it: hand_speed_mps for the check, and each hit's clip and sync_unc_ms for the watch;
- `sync/<clip stem>.json` beside it: sync.run's clock fit for the clip, written by measure.build;
- `data/raw/sessions/<session>/`: session.yaml (watch.crown must be right or absent), the clips in phone/ and
  the watch exports in watch/, paired by measure.session.load_session. A Sensor Logger file from a strapped-on
  phone, or a crown on the left, gives no window. `--raw DIR` names another folder of raw sessions.

A hit with no window is listed with the reason under "no watch window" and still counts for the camera-only
line. Fusing takes about a second a hit (U4); reading the watch for each hit comes on top and was not timed.

### 6.5 Limits of this test

1. **A 240 fps track cut to 60 is not a 60 fps clip.** The pose model ran on every 240 fps frame, at that clip's
   resolution and short shutter; a 4K60 clip has more motion blur, other pixels, and the pose tracker runs at
   60. measure.check_speed60 has the same limit.
2. **The reference has its own error** (6.3, point 2), and U1's bars hold fusion to it.
3. **The fused cut is the full-rate stretch alone.** A 60 fps measure.build file would also hold 15 fps frames
   outside it; the whole-span line suggests that does not matter.
4. **Simulated files are not re-centred on their noisy hips**, as measure.build's are; their noise is
   independent from joint to joint and their swing has no impact jolt.
5. **The watch reader has read only made-up sessions** (section 5, limit 5). The test session in
   `fusion/tests/test_check_speed60.py` takes U1's exact path, with a made-up watch.
