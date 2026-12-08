# bodymesh: a body mesh model's joints, refined with 240 fps, fixed bones and the watch

Frontier build 19. Code: `services/bodymesh/`. Owner: aryan.

**REPORT ONLY.** Nothing here is read by the coach, the trial runner, the measuring code, the model or the web
app, and it never changes the counted skeleton or any number in the hit table. Every result on this page was
printed by `python -m bodymesh.validate` and carries its label: **MOCK** for the simulated swings; on court data
the refined joints are **PREDICTED** (the smoother's output for a real swing) and MediaPipe's are **MEASURED**.
Every planted simulation size is printed and marked **ASSUMED**. Settings (a 2 mm bone tolerance, say) are
design choices, not results, and carry no label.

## 1. What it is

A body mesh model (SAM 3D Body for single frames and hands, GVHMR for world-frame motion) gives a whole body
with consistent bones, but it is slow, so it runs on only some frames. This package takes those mesh joints and
refines them into a 240 fps skeleton with one least-squares fit over the clip that also uses the phone's 2D
joints on every frame, bones that keep one length, smooth motion and the watch's turn rate, after testing each
mesh frame for a left-right swap. It then compares the result with MediaPipe on the same hits, with the repo's
own functions for the swing numbers.

Where it sits in Ghost's loop: beside it. The model itself never runs here (PyTorch is allowed only on aryan's
Mac, after the Thu 10 Dec submission), so everything is tested on MOCK swings until the Mac runner has written
model outputs.

```
phone clip -> MediaPipe -> swing file -> metrics -> coach               the loop today, unchanged
     |                         |
     +-> mesh model (Mac) ---> bodymesh.refine (+ 2D joints, bones, watch) -> compare with MediaPipe  (report only)
```

## 2. How it works

### The unknowns and the cost

The unknowns are every refined joint's 3D position in the camera frame (x right, y down, z along the lens) at
every frame of the clip, X[t, j], one length L[b] per bone for the clip, and one number gamma, the mesh model's
depth scale. Fifteen joints are refined: the nose, both shoulders, elbows, wrists, index points, hips, knees and
ankles. Fourteen bones are held: fusion's twelve (shoulder width, hip width, the two trunk sides, the four arm
bones, the four leg bones) and wrist to index on each hand. The nose has no bone, because the head turns.

The fit minimises a sum of squared residuals, each divided by its noise size:

```
2D        (pi(X[t, j]) - uv[t, j]) / sd_2d                         every frame with a 2D joint; pi the pinhole camera
mesh      (S (X[t, j] - hip(X[t])) - (M[m, j] - hip(M[m]))) / sd    frames m where the mesh model ran, hip-centred,
                                                                   S = diag(1, 1, gamma), sd across / along the lens
root      (hip(X[t]) - hip(M[m])) / root_sd                        weak: the mesh's absolute place
bones     (|X[t, a] - X[t, b]| - L[b]) / bone_sd                   every frame, every bone (bone_sd = 2 mm)
lengths   (L[b] - L0[b]) / length_sd                               L0 the median mesh bone (or the player's own)
depth     (gamma - 1) / 0.2                                        weak prior on the mesh's depth scale
smooth    a[t, j] / acc_sd * sqrt(h / h240)                        a the second difference on the frames' own times
watch     (|u[k+1] - u[k]| / h - w_perp(t)) / watch_sd             u the forearm's direction elbow to wrist
```

with pi(x, y, z) = (fx x / z + cx, fy y / z + cy). The 2D, mesh and smoothness terms use Huber's loss (squares
inside the threshold, straight lines beyond), so a thrown 2D point, a bad mesh joint or the arm's large
acceleration near contact is not squared. a[t] = 2 ((X[t+1] - X[t]) / h2 - (X[t] - X[t-1]) / h1) / (h1 + h2),
so uneven frame times (a swing file keeps every 4th frame outside contact) are handled.

Two things the mesh gets wrong that the fit can see are handled before and inside it:

- **Absolute depth.** A body of the right size placed too far along its sight lines looks smaller. The ratio of
  the 2D joints' spread to the projected mesh joints' spread (median over the mesh frames) moves the mesh's hip
  centre to depth / ratio before the fit.
- **Squeezed depth.** A single-view model often flattens depth offsets from the hip. gamma scales the refined
  joints' depth offsets before they are compared with the mesh's, and the 2D joints with fixed bones say how
  much.

### The watch

fusion's watch reader (`fusion.io.watch_window_or_reason`, read only) gives the gyro on the swing file's clock
when fusion can tie the clocks. The gyro's turn rate across the forearm's axis, |w - (w . a) a|, does not depend
on the forearm's roll or on the camera, so it can be compared with how fast the refined forearm's direction
turns. The axis a in the watch's own axes starts at fusion's nominal mounting and its two free numbers are
fitted to the first pass's forearm (a robust fit), because a watch can sit up to 25 degrees off nominal and the
roll rate (up to 2,500 deg/s) would leak into the term. Samples near the gyro's range are left out, and the
clock fit's uncertainty widens each sample's noise size (|dw_perp/dt| times the sync uncertainty). This is the
turn rate, not the full orientation: the watch's roll is invisible to joints.

### Left-right swaps

Each mesh frame is tested for swaps before its joints are fused at full weight. A first pass fits everything
except the watch with a stricter Huber threshold on the mesh (1.5 sizes), so a swapped frame is mostly ignored.
Then for each mesh frame and each group (arms with the shoulders; legs with the hips) the score is the RMS
distance of the mesh group from the first pass (hip-centred) less the same distance with that group's left and
right exchanged. A score above swap_tau calls the group swapped; it is exchanged back and the final pass runs.

### Solving it

Gauss-Newton with Levenberg-Marquardt damping, Huber by reweighting. The joints are stored frame by frame, so
the normal equations are banded (a frame touches only its neighbours) with a dense border of 15 numbers (the
bone lengths and gamma); a banded Cholesky factorisation and the Schur complement solve each step. A test checks
the analytic Jacobian against central differences on every column of a small clip. validate's progress lines
(on stderr) print each world's time on one thread: 30 clips in 15 to 19 s.

### Settings, chosen on development seeds only

`python -m bodymesh.tune` chose them on development seeds (50,000 and up); validate uses seeds 0 to 59 for seed
set 0 and 1,000,000 to 1,000,059 for set 1, so no validate clip was tuned on. The rule (fixed in tune.py before
any validate run): one setting at a time from the starting values, keep the value with the lowest median 3D
error among those whose median elbow error at contact is at most 5 degrees. What I say about the order of
work, which git cannot show: a first rule chose by the 3D error alone; I changed it to this one while still on
the development seeds, before any validate run, when the elbow error there stayed well above 5 degrees. Git shows
only the final rule, in the first commit (33a1ac6), which has no validate output in it. The swap threshold is
the smallest value that flagged no clean development frame. The same commit fixed the MediaPipe-style
baseline's calibration (tune.calibrate_mp, below) and the two mismatch worlds.

One more thing git does not show: the first `--smoke` run used validate's seeds 0 to 2 (3 clips) before smoke
got its own seeds (900,000 and up, second commit). Nothing was changed after it except the smoke seeds.

| setting | start | chosen (12 dev clips) |
|---|---|---|
| Huber threshold on smoothness (sizes) | 2 | 1 |
| acceleration size, elbow, wrist, index (m/s^2) | 150 | 600 |
| acceleration size, other joints (m/s^2) | 40 | 40 |
| mesh noise along the lens (m) | 0.06 | 0.10 |
| 2D noise (px) | 5 | 3 |
| swap threshold (m, 40 dev clips) | 0.05 | 0.02 |

On the development clips the chosen threshold caught 91.7% of swapped (frame, group) pairs with no false flag
(printed by `python -m bodymesh.tune`, not by validate); that is below M3's 95%, before any validate run.

### The mapping table (mesh joints to the repo's layout)

`bodymesh.core.MAPPING`, one table. SMPL and SMPL-X share their first 22 body joints and their order; SAM 3D
Body names its keypoints, and the runner looks each name up in the model's own list at run time and stops if one
is missing. The SAM 3D Body names are COCO-style names, NOT CHECKED against the release.

| repo joint (MediaPipe number) | SMPL / SMPL-X (GVHMR) | SAM 3D Body keypoint | note |
|---|---|---|---|
| nose (0) | SMPL-X nose landmark; SMPL has none | nose | SMPL's head joint is the skull centre |
| left / right shoulder (11, 12) | 16 left_shoulder, 17 right_shoulder | left_shoulder, right_shoulder | |
| left / right elbow (13, 14) | 18, 19 | left_elbow, right_elbow | |
| left / right wrist (15, 16) | 20, 21 | left_wrist, right_wrist | |
| left / right index (19, 20) | SMPL 22, 23; SMPL-X left/right_index1 | index base (NOT CHECKED) | approximate |
| left / right hip (23, 24) | 1, 2 | left_hip, right_hip | a body model's hip sits inside the pelvis |
| left / right knee (25, 26) | 4, 5 | left_knee, right_knee | |
| left / right ankle (27, 28) | 7, 8 | left_ankle, right_ankle | |

### The model-output contract and the Mac runner

One JSON per hit, `data/processed/frontier/bodymesh/outputs/<session>/<hit_id>.json` (git-ignored): for each
processed frame its time on the swing file's clock, its clip frame, the 15 joints in the camera frame in metres
with a confidence each, the camera intrinsics used, and optionally a world-frame root path. Every joint must be
three finite numbers, so a null joint is a damaged file. `contract.from_named_keypoints` converts SAM 3D Body's
named keypoints; `contract.from_smpl_joints` converts the joints GVHMR's SMPL-X (or SMPL) parameters give through
the body model, on the Mac. Neither model is imported here.

`python -m bodymesh.run_model --session S --model sam3d_body|gvhmr [--every 8]` checks every output path first,
then imports torch and the model inside the function; with no torch it exits 2 with a plain message and writes
nothing. Its two model calls are NOT CHECKED against the released code. It never downloads weights or
body-model files, and nothing it writes is committed.

### The candidate models and their licences

Read on 8 Dec 2026 from each project's own published files (L1 to L5 below). Each cell says what the text read
says; this is not legal advice.

| model | code licence | weights licence | body-model dependency | commercial use |
|---|---|---|---|---|
| SAM 3D Body | SAM License (L1) | SAM License (L2) | MHR: Apache License 2.0 (L3) | not barred, with conditions (L1) |
| GVHMR | research and non-profit only (L4) | NOT CHECKED (L5) | SMPL-X and SMPL (L5); terms NOT CHECKED | no (L4) |

- **L1.** https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE, read 8 Dec 2026: the SAM License,
  last updated 19 Nov 2025. It has no non-commercial clause; it grants use, copying, distribution and derivative
  works, with conditions (trade controls, no military or ITAR uses, acknowledge it in publications, pass the
  licence on).
- **L2.** https://github.com/facebookresearch/sam-3d-body/blob/main/README.md, read 8 Dec 2026: "The SAM 3D Body
  model checkpoints and code are licensed under SAM License". The checkpoints need an access request on Hugging
  Face.
- **L3.** https://github.com/facebookresearch/MHR/blob/main/LICENSE, read 8 Dec 2026: Apache License 2.0 for the
  Momentum Human Rig, the body model SAM 3D Body uses. Apache 2.0 allows commercial use.
- **L4.** https://github.com/zju3dv/GVHMR/blob/main/LICENSE, read 8 Dec 2026: "educational, research and
  non-profit purposes only. Any modification based on this work must be open-source and prohibited for
  commercial use". Commercial use needs the authors' permission (the licence gives a contact).
- **L5.** https://github.com/zju3dv/GVHMR/blob/main/docs/INSTALL.md, read 8 Dec 2026: GVHMR predicts SMPL-X
  parameters and uses SMPL for rendering and evaluation; downloading the pretrained models means agreeing to
  "the corresponding licences", which I could not read. The SMPL and SMPL-X terms are NOT CHECKED
  (smpl-x.is.tue.mpg.de and smpl.is.tue.mpg.de were unreachable from here).

## 3. The checks

Commands, from `services/`, on one thread (`OMP_NUM_THREADS=1`):

    python -m bodymesh.validate --synthetic --json                 # seed set 0, the pre-registered run
    python -m bodymesh.validate --synthetic --seed-set 1 --json    # every check again on 60 fresh clips
    python -m bodymesh.validate --real --json                      # the court comparison (section 4)
    python -m bodymesh.validate --smoke                            # 2 clips on their own seeds; prints SMOKE only

Seed set 0 uses seeds 0 to 59 and set 1 uses 1,000,000 to 1,000,059. Each MOCK clip runs from 300 ms before
contact to 120 ms after at 240 fps (S0). Errors are 3D distances per joint and frame after both skeletons are
hip-centred, pooled over the clips. The REPORT worlds (M1g without the watch, X1, X2) use the first 30 clips of
each set, and their rows print the main world's figures on those same clips. MARGINAL means a PASS within 10% of
its bar, as validate prints it: "at least 20% below" is MARGINAL under 22%, "at most 1%" above 0.9%, "at most 2%"
above 1.8%, "at least 95%" when the miss rate is within 10% of the 5% allowed (caught under 95.5%), and "at most
5 deg" above 4.5 deg.

**What git shows.** `validate.py` first appears in 0ea52b1 (8 Dec, 05:29 UTC) with every bar (M1 to M5), the
seeds and the REPORT worlds. The settings, the planted sizes, the baseline's calibration and the two mismatch
worlds are in 33a1ac6 (05:22 UTC), which has no validate code. 6070043 (05:32 UTC) added rows M1h and M2c and
changed M2's description from "favoured by construction" to "by construction for long bones only"; no bar,
world, setting or seed changed. The commit after it adds row S0 (the clip window and camera placement, printed
from the world), makes S4 read fusion.synth's defaults instead of typed values (the same values, plus the gyro
bias), and wraps a line; no other row changes.

**The builder's own statement, which git cannot check.** The first full set 0 run was on 0ea52b1's code; its
JSON (git-ignored) has the same value as the final run below for every bar except M5c's wall time. After it I
added M1h and M2c (each says it was added after the results were seen) and reworded M2; no bar, world, setting
or seed changed. The first `--smoke` run used validate's seeds, as section 2 says.

### 3.1 The MOCK world: every planted size ASSUMED, and where each level comes from

| row | planted (ASSUMED) | where the level comes from |
|---|---|---|
| S0 | -300 to +120 ms at 240 fps; hips up to 0.3 m off the lens axis; lens 0.25 m above the hips | plain assumption |
| S1 | the mesh model on every 8th frame | the spec's MOCK world |
| S1 | mesh noise 2.5 cm per axis, hip-centred, white | plain assumption; no paper's error was read here |
| S1 | depth offsets from the hip squeezed to x0.85 | plain assumption (a single view's flat depth) |
| S1 | the whole mesh body +8% too far along its sight lines | plain assumption |
| S1b | swaps on 5% of mesh frames: both groups 0.5, arms 0.25, legs 0.25 | plain assumption |
| S2 | 2D noise 4.5 px per axis | near fusion's brief of 1.5 cm across the image (M1e) at S2's focal and range |
| S2 | 2% of 2D points thrown 40 px; 3% missing | the shares are fusion's brief (fusion/synth.py); 40 px is assumed |
| S2 | 1400 px focal length; hips 4 to 5.5 m away | plain assumption (a phone behind the player) |
| S3 | MediaPipe-style 0.58 cm across, 2.32 cm in depth | fusion's brief (1.5 / 6 cm) scaled to FUSION.md R1a's 5.06% |
| S3 | its depth error first-order Markov, 0.9 per 1/240 s | fusion's brief; FUSION.md R5c reports a wandering depth |
| S3 | whole-body swaps on 2% of frames; 3% missing | swaps: plain assumption, no measured rate; gaps: fusion's brief |
| S4 | watch: 2 deg/s, 100 Hz, bias <= 1 deg/s, mounting <= 25 deg, clock <= 3 ms | fusion.synth's defaults |
| X1 | mesh noise correlated 0.9 between mesh frames | an assumption chosen to break the white-noise model |
| X2 | a fixed depth offset per joint and clip, 4 cm sd | a joint-definition mismatch the 2D joints cannot see |

The MediaPipe-style scale was fixed on development seeds by `tune.calibrate_mp` so that its median bone wobble
matches the 5.06% FUSION.md R1a measured on raw MediaPipe output; M1f prints the wobble it gives on the validate
clips. X1 and X2 were registered, with their rows, before any validate result.

### 3.2 Results

Every number is MOCK and was printed by validate. Rows marked * were added after the results were seen. A bar of
"20% below" means at least 20% below; "<=" means at most.

| Id | What (all MOCK) | Bar | Set 0 | Set 1 | Result |
|---|---|---|---|---|---|
| M1a | median error vs raw mesh (mesh frames) | 20% below | 20.0 vs 54.9 mm: 63.6% | 20.1 vs 55.4 mm: 63.7% | PASS |
| M1b | median error vs MP-style (every frame) | 20% below | 20.2 vs 20.3 mm: 0.8% | 20.1 vs 20.9 mm: 3.7% | FAIL |
| M1c | raw mesh with swap corrections only (mm) | REPORT | 53.8 | 54.3 | REPORT |
| M1d | raw mesh by straight lines, every frame (mm) | REPORT | 49.6 | 50.7 | REPORT |
| M1e | MP-style at the brief sizes: its error; refined below | REPORT | 52.6 mm; 61.7% | 54.1 mm; 62.8% | REPORT |
| M1f | MP-style median bone wobble (repo: 5.06%) | REPORT | 4.95% | 5.05% | REPORT |
| M1h* | across; along lens (mm): refined vs MP | REPORT | 7.3; 17.2 vs 7.9; 17.6 | 7.4; 17.2 vs 7.9; 18.2 | REPORT |
| M1g | no watch: below mesh; below MP-style (main: 64%; 2%) | REPORT | 61.8%; -2.4% | 63.7%; 2.3% | REPORT |
| X1 | correlated mesh noise: below mesh; below MP-style | REPORT | 52.8%; -23.8% | 53.7%; -24.4% | REPORT |
| X2 | hidden depth offsets: below mesh; below MP-style | REPORT | 50.8%; -47.1% | 51.6%; -51.6% | REPORT |
| M2 | worst bone's length sd / mean, any clip (median clip) | <= 1% | 7.165% (0.304%) | 4.898% (0.315%) | FAIL |
| M2c* | clips over 1%; the worst clip's seed | REPORT | 3 of 60; seed 50 | 2 of 60; seed 1000030 | REPORT |
| M2b | same, medians: raw mesh; MP-style | REPORT | 34.52%; 25.57% | 36.04%; 23.47% | REPORT |
| M3a | swaps caught (95% interval) | >= 95% | 31 of 32: 96.9% (83.8 to 99.9) | 35 of 35: 100% (90.0 to 100) | PASS |
| M3b | false swaps, clean mesh frames (95% interval) | <= 2% | 0 of 737 (0.0 to 0.5%) | 0 of 730 (0.0 to 0.5%) | PASS |
| M3c | missed swaps (seed:mesh frame), printed when any | REPORT | 50:11 | none, not printed | REPORT |
| M4 | elbow at contact: median abs error (90%) | <= 5 deg | 4.96 deg (9.1) | 3.76 deg (10.5) | PASS (MARGINAL set 0) |
| M4b | the same: raw mesh by lines; MP-style (deg) | REPORT | 7.24; 6.94 | 7.58; 6.34 | REPORT |
| C1 | 8 joint angles, median abs error: refined; MP (deg) | REPORT | 2.94; 3.42 | 3.01; 3.40 | REPORT |
| C2 | jitter m^2: truth; refined; MP | REPORT | 1.31e-07; 1.07e-04; 2.98e-01 | 1.14e-07; 1.07e-04; 2.93e-01 | REPORT |
| N1 | elbow_at_contact_deg: refined; MP; mesh by lines | REPORT | 4.96; 6.94; 7.24 | 3.76; 6.34; 7.58 | REPORT |
| N2 | wrist_at_contact_deg (MOCK hand rigid) | REPORT | 8.85; 10.9; 14.8 | 9.32; 11.7; 14.6 | REPORT |
| N3 | shoulder_turn_deg | REPORT | 4.98; 185; 11.3 | 3.91; 95; 11.8 | REPORT |
| N4 | wrist_release_ms (MOCK hand rigid) | REPORT | 79.8; 91.9; 88.5 | 94.1; 97.5; 98.7 | REPORT |
| N5 | stance_open_deg | REPORT | 6.92; 10.4; 9.81 | 6.83; 10.5; 12.5 | REPORT |
| N6 | hand_vs_front_foot_m | REPORT | 0.0291; 0.0237; 0.0313 | 0.0251; 0.0305; 0.0286 | REPORT |
| N7 | hand_speed_mps | REPORT | 0.58; 0.583; 0.808 | 0.478; 0.58; 0.965 | REPORT |
| N8 | contact_height_m | REPORT | 0.00815; 0.0057; 0.0288 | 0.00695; 0.0056; 0.023 | REPORT |
| C3 | final solves that stopped on their own | REPORT | 12% | 15% | REPORT |
| M5a | importing bodymesh imports no torch or body-model package | none | none | none | PASS |
| M5b | files in services/bodymesh that are not .py or .md | none | none | none | PASS |
| M5c | package tests, one thread, fresh interpreter | pass, <= 25 s | 47 passed; 12.5 s | 47 passed; 10.0 s | PASS |

Set 0 printed "7 PASS (1 MARGINAL), 2 FAIL, 31 REPORT, 0 NOT RUN in 106 s; exit 1" and set 1 "7 PASS (0
MARGINAL), 2 FAIL, 30 REPORT, 0 NOT RUN in 101 s; exit 1", each well under the spec's 4 minutes on one thread.
The N rows are median absolute errors against the truth over 60 clips, each skeleton measured with the repo's
own functions in its own metres.

**Why M1b fails.** The MediaPipe-style baseline was scaled so that its bone wobble matches MediaPipe's measured
5.06% (M1f prints 4.95% and 5.05%). At that scale its median 3D error is about the refined joints' own (M1b),
and M1h shows both are mostly error along the lens, of about the same size. At fusion's brief sizes the refined
joints are 61.7% and 62.8% below the baseline (M1e). So the verdict turns on a number nobody has measured: real
MediaPipe's 3D error on these clips. Bone wobble only sees the fast part of an error. The bar was not loosened.

**Why M2 fails.** The bone term holds every bone to about 2 mm, whatever its length; on the short wrist-to-index
bone that is several per cent. M2c shows few clips over 1% (3 and 2 of 60), the median clip far under it, and
the worst bone in both sets is the right wrist to right index. Set 0's worst clip (seed 50) is also the clip
with the one missed swap (M3c 50:11).

**What reads as weak even where it passes.** M3a passes on its point estimate, but the 95% interval of set 0
(83.8 to 99.9%) reaches far below 95%: 32 and 35 swapped frames cannot show a 95% rate firmly. M4 is MARGINAL on
set 0 (4.96 deg), and its 5 deg bar was also the limit in the tuning rule on development seeds, so its pass shows
that the tuning carried over to fresh seeds, not a margin. M3b's threshold was chosen as the smallest that
flagged no clean development frame, so no false swap is what the tuning aimed at. M5a and M5b check structure,
not accuracy, and pass by construction of the package. M1a compares against the raw mesh, which the smoother
starts from, so a pass is expected; its size is the result.

**N3's MediaPipe-style column (185 and 95 deg).** The MediaPipe-style skeleton has whole-body left-right swaps
on 2% of frames (S3). A swapped frame turns the shoulder line by half a turn, and physics.metrics' shoulder_coil
takes the frame furthest from the heading at contact, so a few swapped frames dominate the number. A check run
outside validate on six clips, with the swaps turned off, put the MediaPipe-style shoulder turn back near the
truth; it is not a validate row, so no number from it is given. I found no swap repair in pipeline/, so a real
swing file with such swaps would do the same; how often real MediaPipe swaps in this view is not measured, and
the 2% is an assumption. The refined joints never swap here (their 2D joints carry no swaps; see limit 5).

### 3.3 The court run

`--real` printed row R0, "0 of 0 clips have model outputs; 0 entered", NOT RUN, and the summary "0 PASS (0
MARGINAL), 0 FAIL, 0 REPORT, 1 NOT RUN in 0 s; exit 3". No model output exists yet, so it compared nothing.
Section 4 is the test it will run once the Mac runner has written outputs.

## 4. The pre-registered court test (check R1), registered before any model output exists

Report only, labelled PREDICTED. It needs the Mac runner's outputs, so it cannot run before Thursday.

- **Hypothesis.** On real hits, the refined forearm turns at the rate the watch measures more closely than
  MediaPipe's forearm does.
- **Metric.** For each data-session hit with a model output and a watch window fusion can tie to the clip's
  clock: refit **without** the watch term (so the gyro is held out), then the median over the gyro's samples of
  |forearm turn rate from the joints - the gyro's turn rate across the forearm's nominal axis| for the refined
  joints and for MediaPipe's joints from the swing file. The nominal axis is used for both (no fit to either), so
  the gyro is not used to choose anything. R1 = median over hits of the refined error / median over hits of
  MediaPipe's error.
- **Pass bar.** R1 <= 0.8 (at least 20% closer, M1's margin) over at least 20 hits. Fewer than 20 hits with a
  watch window: NOT RUN, exit 3, the ratio kept in the JSON marked not a result.
- **What would falsify it.** R1 above 0.8 on 20 or more hits: the refinement does not make the forearm's motion
  more right than MediaPipe on court, whatever the MOCK checks say.
- **The comparison rows** (REPORT): the worst bone's length spread, the hitting wrist's jitter, the 8 joint
  angles' differences, and the 8 swing numbers computed both ways with the repo's own functions.
- **Exact command**, from `services/`, once the runner has written outputs for the data sessions:

```
python -m bodymesh.run_model --session 2026-12-05-data1 --model sam3d_body
python -m bodymesh.validate --real --json
```

The default `--real` run reads every data session (role `data` in the folder name) and is the registered test;
`--session` picks a subset. It never opens data/processed/trials, and it exits 3, never 0, when nothing was
compared.

## 5. Limits and assumptions, most serious first

1. **M1b fails, and the verdict against MediaPipe rests on an unmeasured number.** The MediaPipe-style baseline's
   noise was set (before any validate run) so its bone wobble matches the one MediaPipe measurement the repo has,
   5.06% on raw pose output (FUSION.md R1a). That makes its median 3D error 20.3 and 20.9 mm, next to the refined
   joints' 20.2 and 20.1 mm (M1b, M1h). At fusion's brief sizes (1.5 cm across, 6 cm in depth, an assumption
   in the brief) the refined joints are 61.7% and 62.8% below it (M1e). Bone wobble fixes only the frame-to-frame part
   of MediaPipe's error; a slow or fixed depth error barely moves it. So M1b says: against a baseline whose
   error is all fast noise of that size, the refinement does not win. The court test (section 4) is what can
   settle it.
2. **The mesh model's errors are assumed.** Every planted size of the stand-in mesh model (S1, S1b) is a plain
   assumption: no paper's reported error was read for this build (web reading was for licences only). M1a
   passes in the main world and in both mismatch worlds (X1, X2), but its size moves with the error model, and
   against MediaPipe the mismatch worlds lose badly (X1, X2).
3. **M2 fails on a short bone.** The bone term holds each bone to about 2 mm (S5) whatever its length, a far
   larger share of the short wrist-to-index bone than of a forearm. M2c names the bone and the clips. A tighter
   term for short bones would pass M2 by construction; it was not changed after the result.
4. **The solver often stops at its step limit** (12 steps; C3 shows the share that stopped on their own). The
   cost is still falling slowly there, so some results are a few steps short of the minimum.
5. **One simulator for the truth.** The true swing is fusion.synth's: a right-hander, planted feet, the hand
   rigid with the forearm. So the wrist angle never changes in the MOCK world and its rows (N2, N4) only show
   noise. The 2D joints carry noise, thrown points and gaps but never a left-right swap, which real MediaPipe 2D
   joints do have.
6. **A mesh joint is not MediaPipe's landmark.** A body model's hip sits inside the pelvis and its hand joint is
   not MediaPipe's index point. X2 plants a fixed hidden depth offset per joint to show what such a mismatch
   does; a fixed offset across the image is not simulated (the 2D joints would pull it, and their own landmark
   definition would win).
7. **The watch term uses the turn rate across the forearm only**, not its roll or full orientation, and the
   forearm's axis in the watch is fitted to the first pass. In the MOCK world it changes little (M1g against
   M1a and M1b).
8. **The real path is untested on real files.** --real, the contract reader and the runner's conversions are
   tested on MOCK files under pytest's tmp_path only. The runner's two model calls and the SAM 3D Body keypoint
   names are NOT CHECKED against the released code. When a swing file gives no focal length, the runner ASSUMES
   one equal to the frame width.
9. **"The 12 numbers".** The spec asks for the 12 numbers; the repo defines no list of twelve. The comparison
   uses the 8 skeleton numbers the repo computes (physics.metrics.measure's five, hand_vs_front_foot, and
   measure.body.body_numbers' hand speed and contact height), each skeleton in its own metres.
10. **Licences.** The weights licence of GVHMR and the SMPL and SMPL-X terms are NOT CHECKED. Read them before
   running GVHMR, even for research.
11. **What was not built:** no model run, no GVHMR world-frame root path used by the smoother (the contract keeps
   it), no per-player bone lengths from a session (the smoother takes them when given), no second camera.
